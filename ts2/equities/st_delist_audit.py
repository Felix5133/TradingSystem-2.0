"""A-share ST risk-warning cross-source blindspot & extreme delisting writeoff stress audit (`ts2.cli st-delist-audit`).

Cross-verifies three independent ST risk-warning sources strictly read-only:
1. Main execution panel (`history.parquet` + `2026.parquet`) `st` flag
2. Qlib raw ZIP range ST intervals (`gap_hf/st.zip.range`, SHA256-verified)
3. Baostock per-stock daily `isST` CSV archive (`st/manifest.json`, SHA256 + row-count verified)

Quantifies:
- Panel ST blindspot coverage & exact affected stock list (`st_blindspot_codes.csv`)
- Real-world portfolio exposure to ST/halt/writeoff under baseline vs union-ST hard filter
- Tail-risk resilience under deterministic worst-holding-per-year delisting writeoff haircuts (-50% / -80% / -100%)
  across all 4 market-cap bands, equal-weight all-4 long, and 20M CNY post-tax discrete IC/IM market-neutral + RF cash.
"""
from __future__ import annotations

from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun, save_json
from ..audit.stats import evaluate_matrix
from ..config import ALL_BANDS, DataPaths
from ..data.ashare import load_baostock_st_daily, load_cash_dividends, load_qlib_st_intervals
from ..data.store import CausalStore
from .execution import audit_holdings, replay
from .factors import build_ts2_equity_panel
from .hedging_reality import audit_fifo_dividend_withholding_tax, replay_dual_discrete_futures_hedged
from .neutral_allocator import apply_free_margin_cash_yield
from .portfolio import build_targets
from .study import BAND_FLAGSHIP_SCORE

ST_AUDIT_WINDOWS: dict[str, tuple[str, str]] = {
    "2020_2025": ("2020-01-01", "2025-12-31"),
    "2026": ("2026-01-01", "2026-09-30"),
}


def build_union_st_mask(
    panel: pd.DataFrame,
    qlib_st: pd.DataFrame,
    baostock_st: pd.DataFrame,
) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    """Build panel-aligned union ST boolean mask and cross-source blindspot audit tables."""
    if panel.index.names != ["date", "code"]:
        raise ValueError("panel must have MultiIndex (date, code)")

    dates_idx = panel.index.get_level_values("date")
    codes_idx = panel.index.get_level_values("code")
    mask_panel = panel["st"].astype(bool).to_numpy()
    delisted_arr = panel["delisted"].astype(bool).to_numpy() if "delisted" in panel.columns else np.zeros(len(panel), dtype=bool)
    halt_arr = (~panel["tradable"].astype(bool)).to_numpy() if "tradable" in panel.columns else np.zeros(len(panel), dtype=bool)

    panel_code_set = set(codes_idx.unique())
    ever_st_codes = set(codes_idx[mask_panel].unique())
    ever_delist_codes = set(codes_idx[delisted_arr].unique())

    # 1) Qlib interval mask aligned onto panel rows (vectorized per-code slice)
    mask_qlib = np.zeros(len(panel), dtype=bool)
    if not qlib_st.empty:
        q_valid = qlib_st[qlib_st["code"].isin(panel_code_set)]
        if not q_valid.empty:
            date_ns = dates_idx.to_numpy(dtype="datetime64[ns]")
            # Group panel row positions by code for fast exact matching
            order_by_code = np.argsort(codes_idx.to_numpy(dtype=object), kind="mergesort")
            sorted_codes = codes_idx.to_numpy(dtype=object)[order_by_code]
            uniq_codes, first_pos, counts = np.unique(sorted_codes, return_index=True, return_counts=True)
            pos_lookup = {str(c): order_by_code[fp : fp + cnt] for c, fp, cnt in zip(uniq_codes, first_pos, counts)}

            for code, grp in q_valid.groupby("code", sort=True):
                row_positions = pos_lookup.get(str(code))
                if row_positions is None or len(row_positions) == 0:
                    continue
                d_sub = date_ns[row_positions]
                hit = np.zeros(len(row_positions), dtype=bool)
                for st_dt, en_dt in zip(
                    grp["start"].to_numpy(dtype="datetime64[ns]"),
                    grp["end"].to_numpy(dtype="datetime64[ns]"),
                ):
                    hit |= (d_sub >= st_dt) & (d_sub <= en_dt)
                mask_qlib[row_positions[hit]] = True

    # 2) Baostock daily ST mask aligned onto panel index
    mask_bs = np.zeros(len(panel), dtype=bool)
    if not baostock_st.empty:
        bs_flag = baostock_st[baostock_st["is_st"].astype(bool)]
        if not bs_flag.empty:
            bs_keys = pd.MultiIndex.from_arrays(
                [
                    pd.to_datetime(bs_flag["date"]).dt.normalize().astype("datetime64[ns]"),
                    bs_flag["code"].astype(str),
                ],
                names=["date", "code"],
            ).unique()
            mask_bs = panel.index.isin(bs_keys)

    union_arr = mask_panel | mask_qlib | mask_bs
    union_st = pd.Series(union_arr, index=panel.index, name="union_st", dtype=bool)

    cross_rows: list[dict[str, object]] = []
    for src_name, arr in (
        ("panel_native", mask_panel),
        ("qlib_st_range", mask_qlib),
        ("baostock_st_daily", mask_bs),
        ("union_all_3", union_arr),
    ):
        missed = arr & (~mask_panel)
        src_codes = set(codes_idx[arr].unique())
        missed_codes = set(codes_idx[missed].unique())
        cross_rows.append(
            dict(
                source=src_name,
                st_obs_rows=int(arr.sum()),
                unique_st_codes=len(src_codes),
                panel_missed_obs_rows=int(missed.sum()),
                panel_missed_unique_codes=len(missed_codes),
                panel_delisted_codes=len(src_codes & ever_delist_codes),
                panel_halt_obs_rows=int((arr & halt_arr).sum()),
            )
        )
    cross_audit_df = pd.DataFrame(cross_rows)

    blind_mask = (~mask_panel) & (mask_qlib | mask_bs)
    blind_rows: list[dict[str, object]] = []
    if np.any(blind_mask):
        b_df = pd.DataFrame(
            {
                "date": dates_idx[blind_mask],
                "code": codes_idx[blind_mask].astype(str),
                "in_qlib": mask_qlib[blind_mask],
                "in_bs": mask_bs[blind_mask],
            }
        )
        for code, grp in b_df.groupby("code", sort=True):
            c_str = str(code)
            blind_rows.append(
                dict(
                    code=c_str,
                    in_qlib_st=bool(grp["in_qlib"].any()),
                    in_baostock_st=bool(grp["in_bs"].any()),
                    missed_trading_days=int(len(grp)),
                    first_missed_date=str(pd.Timestamp(grp["date"].min()).date()),
                    last_missed_date=str(pd.Timestamp(grp["date"].max()).date()),
                    ever_st_in_panel=(c_str in ever_st_codes),
                    ever_delisted_in_panel=(c_str in ever_delist_codes),
                )
            )
    blindspot_df = pd.DataFrame(
        blind_rows,
        columns=[
            "code",
            "in_qlib_st",
            "in_baostock_st",
            "missed_trading_days",
            "first_missed_date",
            "last_missed_date",
            "ever_st_in_panel",
            "ever_delisted_in_panel",
        ],
    )
    return union_st, cross_audit_df, blindspot_df


def _count_real_st_exposure_days(
    holdings_by_day: dict[pd.Timestamp, dict[str, float]],
    union_st: pd.Series,
) -> int:
    """Count total (date, code) held stock-days where `union_st` is True."""
    st_true_idx = union_st[union_st].index
    if len(st_true_idx) == 0:
        return 0
    st_by_day: dict[pd.Timestamp, set[str]] = {}
    for dt_val, c_val in st_true_idx:
        st_by_day.setdefault(pd.Timestamp(dt_val), set()).add(str(c_val))

    total = 0
    for day in sorted(holdings_by_day.keys()):
        st_codes = st_by_day.get(pd.Timestamp(day))
        if not st_codes:
            continue
        for code, w in holdings_by_day[day].items():
            if w > 0.0 and str(code) in st_codes:
                total += 1
    return total


def select_annual_worst_shock_events(
    panel: pd.DataFrame,
    holdings_by_day: dict[pd.Timestamp, dict[str, float]],
    *,
    max_events_per_year: int = 1,
) -> list[dict[str, object]]:
    """Deterministically select worst held stock shock events per calendar year for delisting stress tests."""
    if max_events_per_year <= 0 or not holdings_by_day:
        return []

    # Organize held dates and weights by (year, code)
    by_year_code: dict[int, dict[str, list[tuple[pd.Timestamp, float]]]] = {}
    for day in sorted(holdings_by_day.keys()):
        ts = pd.Timestamp(day)
        yr = int(ts.year)
        w_map = holdings_by_day[day]
        for code in sorted(w_map.keys()):
            w = float(w_map[code])
            if w > 0.0:
                by_year_code.setdefault(yr, {}).setdefault(str(code), []).append((ts, w))

    # Build lightweight daily return/flag lookup only for held (date, code) pairs
    all_needed_keys: list[tuple[pd.Timestamp, str]] = []
    for yr in sorted(by_year_code.keys()):
        for code in sorted(by_year_code[yr].keys()):
            for ts, _ in by_year_code[yr][code]:
                all_needed_keys.append((ts, code))
    if not all_needed_keys:
        return []

    need_idx = pd.MultiIndex.from_tuples(all_needed_keys, names=["date", "code"]).unique()
    sub = panel.reindex(need_idx)
    if "close" in sub.columns and "pre_close" in sub.columns:
        with np.errstate(divide="ignore", invalid="ignore"):
            day_ret = (sub["close"].astype(float) / sub["pre_close"].astype(float).where(sub["pre_close"].astype(float) > 0) - 1.0)
    else:
        day_ret = pd.Series(0.0, index=sub.index, dtype=float)
    is_st_ser = sub["st"].astype(bool) if "st" in sub.columns else pd.Series(False, index=sub.index)
    is_halt_ser = (~sub["tradable"].astype(bool)) if "tradable" in sub.columns else pd.Series(False, index=sub.index)

    events: list[dict[str, object]] = []
    for yr in sorted(by_year_code.keys()):
        candidates: list[tuple[int, float, str, pd.Timestamp, float, str]] = []
        for code in sorted(by_year_code[yr].keys()):
            entries = by_year_code[yr][code]
            ever_flag = 0
            worst_ret = 1e9
            shock_dt = entries[0][0]
            shock_w = entries[0][1]
            reason = "worst_holding_day_return"
            first_flag_dt: pd.Timestamp | None = None
            first_flag_w = 0.0
            first_flag_reason = ""

            for ts, w in entries:
                key = (ts, code)
                r_val = float(day_ret.get(key, np.nan))
                st_f = bool(is_st_ser.get(key, False))
                ht_f = bool(is_halt_ser.get(key, False))
                if (st_f or ht_f) and first_flag_dt is None:
                    ever_flag = 1
                    first_flag_dt = ts
                    first_flag_w = w
                    first_flag_reason = "held_st_and_halt" if (st_f and ht_f) else ("held_st" if st_f else "held_halt")
                if np.isfinite(r_val) and r_val < worst_ret:
                    worst_ret = r_val
                    shock_dt = ts
                    shock_w = w

            if ever_flag and first_flag_dt is not None:
                ev_dt, ev_w, ev_reason = first_flag_dt, first_flag_w, first_flag_reason
            else:
                ev_dt, ev_w, ev_reason = shock_dt, shock_w, reason
            cmp_ret = worst_ret if np.isfinite(worst_ret) and worst_ret < 1e8 else 0.0
            candidates.append((-ever_flag, cmp_ret, code, ev_dt, ev_w, ev_reason))

        candidates.sort(key=lambda t: (t[0], t[1], t[2]))
        for neg_flag, w_ret, code, ev_dt, ev_w, ev_reason in candidates[:max_events_per_year]:
            events.append(
                dict(
                    year=yr,
                    date=str(ev_dt.date()),
                    code=code,
                    weight_at_shock=float(ev_w),
                    worst_day_ret=float(w_ret),
                    reason=ev_reason,
                )
            )
    return events


def apply_delist_haircut_stress(
    daily_returns: pd.Series,
    holdings_by_day: dict[pd.Timestamp, dict[str, float]],
    shock_events: list[dict[str, object]],
    *,
    haircut_fraction: float,
    initial_capital: float = 1_000_000.0,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Inject deterministic delisting residual-value haircuts onto held positions on shock dates."""
    if not (0.0 <= haircut_fraction <= 1.0):
        raise ValueError(f"haircut_fraction must be within [0, 1], got {haircut_fraction}")

    r_out = daily_returns.astype(float).copy()
    triggered = 0
    total_drag = 0.0
    for ev in shock_events:
        shock_dt = pd.Timestamp(str(ev["date"]))
        if shock_dt not in r_out.index:
            continue
        code = str(ev["code"])
        w = float(holdings_by_day.get(shock_dt, {}).get(code, 0.0))
        if w <= 0.0:
            continue
        if w > 1.0001:
            raise ValueError(f"expected portfolio weight fraction <= 1.0, got {w} for {code} on {shock_dt.date()}")
        drag = w * float(haircut_fraction)
        r_out.loc[shock_dt] = max(-0.9999, float(r_out.loc[shock_dt]) - drag)
        total_drag += drag
        triggered += 1

    eq = float(initial_capital) * (1.0 + r_out).cumprod()
    dd = eq / eq.cummax().clip(lower=float(initial_capital)) - 1.0
    ledger = pd.DataFrame(
        {
            "equity": eq,
            "returns": r_out,
            "drawdown": dd,
            "cash": 0.0,
            "turnover": 0.0,
            "costs": 0.0,
        },
        index=r_out.index,
    )
    meta = dict(
        triggered_events=float(triggered),
        total_haircut_drag=float(total_drag),
        total_haircut_bps=float(total_drag * 10_000.0),
    )
    return ledger, meta


def _summarize_slice(ledger: pd.DataFrame, start: str, end: str) -> dict[str, float]:
    sub = ledger.loc[start:end]
    if len(sub) < 2:
        return dict(net=0.0, annual=0.0, sharpe=0.0, max_drawdown=0.0)
    r = sub["returns"].astype(float)
    wealth = (1.0 + r).cumprod()
    net = float(wealth.iloc[-1] - 1.0)
    n_years = len(r) / 242.0
    annual = float(wealth.iloc[-1] ** (1.0 / n_years) - 1.0) if n_years >= 1.0 else net
    sd = float(r.std(ddof=1))
    sharpe = float(r.mean() / sd * sqrt(242.0)) if sd > 1e-12 else 0.0
    dd = float((wealth / wealth.cummax().clip(lower=1.0) - 1.0).min())
    return dict(net=net, annual=annual, sharpe=sharpe, max_drawdown=dd)


def _shares_holdings_to_weights(
    panel: pd.DataFrame,
    ledger: pd.DataFrame,
    holdings_shares: dict[pd.Timestamp, dict[str, float]],
) -> dict[pd.Timestamp, dict[str, float]]:
    """Convert share-count holdings from `audit_holdings` into daily portfolio weight fractions."""
    if not holdings_shares:
        return {}
    all_keys: list[tuple[pd.Timestamp, str]] = []
    for day in sorted(holdings_shares.keys()):
        ts = pd.Timestamp(day)
        for code in sorted(holdings_shares[day].keys()):
            if float(holdings_shares[day][code]) > 0.0:
                all_keys.append((ts, str(code)))
    if not all_keys:
        return {}
    close_lookup = panel["close"].reindex(pd.MultiIndex.from_tuples(all_keys, names=["date", "code"])).astype(float)
    weights_by_day: dict[pd.Timestamp, dict[str, float]] = {}
    for day in sorted(holdings_shares.keys()):
        ts = pd.Timestamp(day)
        eq = float(ledger.loc[ts, "equity"]) if ts in ledger.index else 0.0
        if eq <= 0.0:
            continue
        w_map: dict[str, float] = {}
        for code in sorted(holdings_shares[day].keys()):
            sh = float(holdings_shares[day][code])
            if sh <= 0.0:
                continue
            px = float(close_lookup.get((ts, str(code)), np.nan))
            if np.isfinite(px) and px > 0.0:
                w = (sh * px) / eq
                if w > 0.0:
                    w_map[str(code)] = float(min(w, 1.0))
        if w_map:
            weights_by_day[ts] = w_map
    return weights_by_day


def run_st_delist_audit_study(
    paths: DataPaths | None = None,
    *,
    capital: float = 20_000_000.0,
) -> Path:
    """Run sealed TS2 v2.9 A-share ST cross-source blindspot & delisting writeoff stress audit."""
    store = CausalStore(paths)
    ds = store.load_ashare()
    qlib_st = load_qlib_st_intervals(store.paths)
    bs_st = load_baostock_st_daily(store.paths)
    dividends = load_cash_dividends(store.paths)

    ends = ds.calendar[~ds.calendar.to_period("M").duplicated(keep="last")]
    monthly_signals = ends[:-1]

    protocol = {
        "track": "equities_st_delist_audit_2_9",
        "capital_cny": float(capital),
        "bands": list(ALL_BANDS),
        "haircut_scenarios": [0.50, 0.80, 1.00],
        "qlib_st_intervals": int(len(qlib_st)),
        "baostock_st_rows": int(len(bs_st)),
        "dividend_events": int(len(dividends)),
        "signal_months": int(len(monthly_signals)),
    }

    with ExperimentRun("ts2_st_delist_audit_v29", protocol, paths=store.paths) as run:
        # 1) Three-source ST blindspot cross-verification
        union_st, cross_audit_df, blindspot_df = build_union_st_mask(ds.panel, qlib_st, bs_st)
        cross_audit_df.to_csv(run.dir / "st_source_cross_audit.csv", index=False)
        blindspot_df.to_csv(run.dir / "st_blindspot_codes.csv", index=False)

        # 2) Build TS2 scored panel once
        _, scored = build_ts2_equity_panel(store, monthly_signals, bands=ALL_BANDS)

        # Mark union_st on scored candidates for hard exclusion variant
        s_keys = pd.MultiIndex.from_arrays(
            [pd.to_datetime(scored["date"]).dt.normalize(), scored["code"].astype(str)],
            names=["date", "code"],
        )
        u_lookup = union_st.reindex(s_keys).fillna(False).to_numpy()
        scored_union = scored.loc[~u_lookup].copy()

        union_panel = ds.panel.copy()
        union_panel["st"] = union_st

        im_close = ds.indices["000852"]["close"].reindex(ds.calendar).ffill()
        ic_close = ds.indices["000905"]["close"].reindex(ds.calendar).ffill()

        scenarios = (
            "baseline_strict",
            "union_st_hard_filter",
            "stress_writeoff_50pct",
            "stress_writeoff_80pct",
            "stress_writeoff_100pct",
        )
        band_ledgers: dict[tuple[str, str], pd.DataFrame] = {}
        band_meta: dict[tuple[str, str], dict[str, float]] = {}

        for band in ALL_BANDS:
            is_small = band == "20-50"
            score_col = BAND_FLAGSHIP_SCORE[band]
            buf = 2 if is_small else 3
            bonus = 0.0 if is_small else 0.06
            w_mode = "equal" if is_small else "score_invvol"

            # A) baseline_strict
            sub_base = scored[scored["band"] == band]
            plan_base = build_targets(
                sub_base,
                score_col,
                monthly_signals,
                industry_neutral=True,
                buffer_mult=buf,
                holding_bonus=bonus,
                entry_gap_exclude_fraction=0.20,
                weighting=w_mode,
            )
            led_pre, ords_base = replay(ds.panel, plan_base, capital=float(capital), cost_mult=1.0)
            holdings_base_sh = audit_holdings(ds.panel, led_pre, ords_base)
            holdings_base = _shares_holdings_to_weights(ds.panel, led_pre, holdings_base_sh)
            led_base, _ = audit_fifo_dividend_withholding_tax(ds.panel, led_pre, ords_base, dividends)
            base_st_days = float(_count_real_st_exposure_days(holdings_base, union_st))
            base_stale_days = float(led_pre["stale"].sum())
            base_writeoff_cny = float(led_pre["writeoff"].sum())

            band_ledgers[(band, "baseline_strict")] = led_base
            band_meta[(band, "baseline_strict")] = dict(
                real_st_exposure_days=base_st_days,
                real_stale_days=base_stale_days,
                real_writeoff_cny=base_writeoff_cny,
                stress_triggered_events=0.0,
                stress_total_haircut_bps=0.0,
            )

            # B) union_st_hard_filter
            sub_uni = scored_union[scored_union["band"] == band]
            plan_uni = build_targets(
                sub_uni,
                score_col,
                monthly_signals,
                industry_neutral=True,
                buffer_mult=buf,
                holding_bonus=bonus,
                entry_gap_exclude_fraction=0.20,
                weighting=w_mode,
            )
            led_u_pre, ords_u = replay(union_panel, plan_uni, capital=float(capital), cost_mult=1.0)
            holdings_u = audit_holdings(union_panel, led_u_pre, ords_u)
            led_u, _ = audit_fifo_dividend_withholding_tax(union_panel, led_u_pre, ords_u, dividends)
            band_ledgers[(band, "union_st_hard_filter")] = led_u
            band_meta[(band, "union_st_hard_filter")] = dict(
                real_st_exposure_days=float(_count_real_st_exposure_days(holdings_u, union_st)),
                real_stale_days=float(led_u_pre["stale"].sum()),
                real_writeoff_cny=float(led_u_pre["writeoff"].sum()),
                stress_triggered_events=0.0,
                stress_total_haircut_bps=0.0,
            )

            # C) Deterministic worst-holding-per-year delisting haircut stress
            shock_events = select_annual_worst_shock_events(ds.panel, holdings_base, max_events_per_year=1)
            for tag, h_frac in (
                ("stress_writeoff_50pct", 0.50),
                ("stress_writeoff_80pct", 0.80),
                ("stress_writeoff_100pct", 1.00),
            ):
                s_led, s_meta = apply_delist_haircut_stress(
                    led_base["returns"],
                    holdings_base,
                    shock_events,
                    haircut_fraction=h_frac,
                    initial_capital=float(capital),
                )
                band_ledgers[(band, tag)] = s_led
                band_meta[(band, tag)] = dict(
                    real_st_exposure_days=base_st_days,
                    real_stale_days=base_stale_days,
                    real_writeoff_cny=base_writeoff_cny,
                    stress_triggered_events=s_meta["triggered_events"],
                    stress_total_haircut_bps=s_meta["total_haircut_bps"],
                )

        # Compose all-4 equal-weight long and 20M CNY post-tax discrete IC/IM neutral + RF cash
        summary_rows: list[dict[str, object]] = []
        daily_frames: list[pd.DataFrame] = []
        eval_returns: dict[str, np.ndarray] = {}

        def _record_series(series_name: str, band_lbl: str, scen: str, led: pd.DataFrame, meta: dict[str, float], base_sr_2025: float) -> None:
            for win_name, (ws, we) in ST_AUDIT_WINDOWS.items():
                st = _summarize_slice(led, ws, we)
                sr_ret = float(st["sharpe"] / base_sr_2025) if (win_name == "2020_2025" and abs(base_sr_2025) > 1e-9) else float("nan")
                summary_rows.append(
                    dict(
                        strategy=series_name,
                        bucket=band_lbl,
                        scenario=scen,
                        window=win_name,
                        net=st["net"],
                        annual=st["annual"],
                        sharpe=st["sharpe"],
                        max_drawdown=st["max_drawdown"],
                        sharpe_retention_vs_base=sr_ret,
                        real_st_exposure_days=int(meta["real_st_exposure_days"]),
                        real_stale_days=int(meta["real_stale_days"]),
                        real_writeoff_cny=meta["real_writeoff_cny"],
                        stress_triggered_events=int(meta["stress_triggered_events"]),
                        stress_total_haircut_bps=meta["stress_total_haircut_bps"],
                    )
                )

        for band in ALL_BANDS:
            base_sr = _summarize_slice(band_ledgers[(band, "baseline_strict")], *ST_AUDIT_WINDOWS["2020_2025"])["sharpe"]
            for scen in scenarios:
                _record_series(f"{band}/{scen}", band, scen, band_ledgers[(band, scen)], band_meta[(band, scen)], base_sr)

        long_base_sr = 0.0
        neu_base_sr = 0.0
        for scen in scenarios:
            # 1) All-4 equal-weight long
            l_ret = pd.concat([band_ledgers[(b, scen)]["returns"] for b in ALL_BANDS], axis=1).mean(axis=1)
            l_ret.iloc[0] = 0.0
            l_eq = float(capital) * (1.0 + l_ret).cumprod()
            l_dd = l_eq / l_eq.cummax().clip(lower=float(capital)) - 1.0
            l_led = pd.DataFrame(
                {"equity": l_eq, "returns": l_ret, "drawdown": l_dd, "cash": 0.0, "turnover": 0.0, "costs": 0.0},
                index=l_ret.index,
            )
            agg_meta = dict(
                real_st_exposure_days=sum(band_meta[(b, scen)]["real_st_exposure_days"] for b in ALL_BANDS),
                real_stale_days=sum(band_meta[(b, scen)]["real_stale_days"] for b in ALL_BANDS),
                real_writeoff_cny=sum(band_meta[(b, scen)]["real_writeoff_cny"] for b in ALL_BANDS),
                stress_triggered_events=sum(band_meta[(b, scen)]["stress_triggered_events"] for b in ALL_BANDS),
                stress_total_haircut_bps=float(np.mean([band_meta[(b, scen)]["stress_total_haircut_bps"] for b in ALL_BANDS])),
            )
            if scen == "baseline_strict":
                long_base_sr = _summarize_slice(l_led, *ST_AUDIT_WINDOWS["2020_2025"])["sharpe"]
            l_key = f"all4_long/{scen}"
            _record_series(l_key, "all4_long", scen, l_led, agg_meta, long_base_sr)
            daily_frames.append(l_led.assign(strategy=l_key).reset_index().rename(columns={"index": "date"}))
            eval_returns[l_key] = l_led["returns"].loc["2020-01-01":"2025-12-31"].to_numpy(dtype=float)

            # 2) 20M CNY post-tax discrete IC/IM neutral + lagged CH-3 free cash
            sm_ret = 0.5 * (band_ledgers[("20-50", scen)]["returns"] + band_ledgers[("50-100", scen)]["returns"])
            ml_ret = 0.5 * (band_ledgers[("100-200", scen)]["returns"] + band_ledgers[("200-500", scen)]["returns"])
            n_led, _ = replay_dual_discrete_futures_hedged(
                sm_ret,
                ml_ret,
                im_close.reindex(sm_ret.index).ffill(),
                ic_close.reindex(ml_ret.index).ffill(),
                capital=float(capital),
                small_mid_weight=0.50,
                equity_alloc=0.80,
                fracture_guard=True,
            )
            n_rf_led, _ = apply_free_margin_cash_yield(n_led, ds.ch3)
            n_rf_led = n_rf_led.copy()
            n_rf_led.iloc[0, n_rf_led.columns.get_loc("returns")] = 0.0
            n_rf_led["equity"] = float(capital) * (1.0 + n_rf_led["returns"]).cumprod()
            n_rf_led["drawdown"] = n_rf_led["equity"] / n_rf_led["equity"].cummax().clip(lower=float(capital)) - 1.0
            n_rf_led["cash"] = n_rf_led["cash"].clip(lower=0.0)
            if scen == "baseline_strict":
                neu_base_sr = _summarize_slice(n_rf_led, *ST_AUDIT_WINDOWS["2020_2025"])["sharpe"]
            n_key = f"neutral_dual_20m/{scen}"
            _record_series(n_key, "neutral_dual_20m", scen, n_rf_led, agg_meta, neu_base_sr)
            daily_frames.append(
                n_rf_led[["equity", "returns", "drawdown", "cash", "turnover", "costs"]]
                .assign(strategy=n_key)
                .reset_index()
                .rename(columns={"index": "date"})
            )
            eval_returns[n_key] = n_rf_led["returns"].loc["2020-01-01":"2025-12-31"].to_numpy(dtype=float)

        pd.DataFrame(summary_rows).to_csv(run.dir / "st_delist_stress_summary.csv", index=False)

        keys = sorted(eval_returns.keys())
        mat = np.column_stack([eval_returns[k] for k in keys])
        inf = evaluate_matrix(mat)
        inf["names"] = keys
        save_json(run.dir / "tests.json", inf)
        mt_rows = [
            dict(
                strategy=nm,
                mean_day_return=doc["mean"],
                sharpe_day=doc["sharpe_per_period"],
                psr=doc["psr"],
                dsr=doc["dsr"],
                hac_p=doc["hac_p"],
                fdr_by=doc["fdr_by"],
                family_pbo=inf["pbo"],
            )
            for nm, doc in zip(keys, inf["columns"])  # type: ignore[arg-type]
        ]
        pd.DataFrame(mt_rows).to_csv(run.dir / "multiple_testing_audit.csv", index=False)

        pd.concat(daily_frames, ignore_index=True).to_parquet(run.dir / "daily.parquet", index=False)
        return run.dir


__all__ = [
    "apply_delist_haircut_stress",
    "build_union_st_mask",
    "run_st_delist_audit_study",
    "select_annual_worst_shock_events",
]
