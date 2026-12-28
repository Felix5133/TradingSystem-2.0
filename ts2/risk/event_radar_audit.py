"""TS 3.0 Stage 5 (v3.4): Real-data causal counterfactual audit for EventRiskRadar (`ts2.cli event-radar-audit`).

Strictly read-only against upstream A-share data (`r3_filings/filings.parquet`, `st/`, `gap_hf/st.zip.range`)
and verified crypto archives (`crypto_raw_root`, `data_staging/crypto_holdout`, `data_staging/crypto_universe`).

Three audit pillars:
1. A-share real announcement/filing event feed -> avoidance alpha (forward 20d & next-rebal excess return)
   and 4-band + all-4 long + 20M post-tax discrete IC/IM neutral counterfactuals.
2. Crypto 10-coin systemic shock feed (lagged `t-1` breadth crashes & extreme negative funding) ->
   cross-track `RiskGuard` overlay counterfactual (`hrp` & `risk_parity`, 1x & 2x crypto friction).
3. Offline OMS `PreTradeRiskGate` linkage verification (block `BUY` on blacklisted/circuit-broken events,
   allow `SELL` exits, SHA256 audit chain integrity).
"""
from __future__ import annotations

from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun, save_json
from ..audit.stats import evaluate_matrix
from ..config import ALL_BANDS, DataPaths
from ..data.ashare import load_baostock_st_daily, load_cash_dividends, load_qlib_st_intervals, sha256_file
from ..data.binance_sync import (
    DEFAULT_CRYPTO_HOLDOUT_STAGING,
    DEFAULT_CRYPTO_UNIVERSE_MONTHS,
    DEFAULT_CRYPTO_UNIVERSE_STAGING,
    DEFAULT_CRYPTO_UNIVERSE_SYMBOLS,
)
from ..data.store import CausalStore
from ..equities.execution import replay
from ..equities.factors import build_ts2_equity_panel
from ..equities.hedging_reality import audit_fifo_dividend_withholding_tax, replay_dual_discrete_futures_hedged
from ..equities.neutral_allocator import apply_free_margin_cash_yield
from ..equities.portfolio import build_targets
from ..equities.st_delist_audit import build_union_st_mask
from ..equities.study import BAND_FLAGSHIP_SCORE
from ..execution.oms import OfflineOMS, OrderIntent, OrderState, PreTradeRiskGate, PreTradeRiskLimits, verify_oms_audit_chain
from ..intraday.carry import simulate_funding_carry
from ..intraday.cross_section import (
    _align_maps,
    _to_daily_returns,
    blend_universe_trend_invvol,
    blend_universe_vol_adaptive,
    load_universe_symbol_bars,
)
from ..intraday.trend import simulate_4h_trend_micro
from .event_radar import (
    DeterministicLexiconEventClassifier,
    EventCategory,
    EventRiskRadar,
    RawAnnouncement,
    build_event_radar_hash_chain,
    verify_event_radar_hash_chain,
    verify_signal_causality,
)
from .guard import replay_guarded_portfolio
from .production_gate import _empirical_var_cvar_loss, align_24x7_crypto_to_trading_sessions

EVENT_AUDIT_WINDOWS: dict[str, tuple[str, str]] = {
    "2020_2025": ("2020-01-01", "2025-12-31"),
    "2026": ("2026-01-01", "2026-09-30"),
}


def _norm_ashare_code(raw: str) -> str:
    s = str(raw).strip()
    if "." in s:
        s = s.split(".")[-1]
    return s.zfill(6) if s.isdigit() else s


def _summarize_slice(ledger: pd.DataFrame, start: str, end: str, periods_per_year: float = 242.0) -> dict[str, float]:
    sub = ledger.loc[start:end]
    if sub.empty or len(sub) < 2:
        return dict(net_return=0.0, cagr=0.0, annual_vol=0.0, sharpe=0.0, max_dd=0.0, cvar99=0.0, n_days=0.0)
    r = sub["returns"].to_numpy(dtype=float)
    r = np.where(np.isfinite(r), r, 0.0)
    eq = np.cumprod(1.0 + r)
    net_ret = float(eq[-1] - 1.0)
    yrs = len(r) / float(periods_per_year)
    cagr = float(eq[-1] ** (1.0 / max(yrs, 1e-6)) - 1.0) if eq[-1] > 0.0 else -1.0
    vol = float(np.std(r, ddof=1) * sqrt(periods_per_year)) if len(r) > 1 else 0.0
    sr = float((np.mean(r) / np.std(r, ddof=1)) * sqrt(periods_per_year)) if len(r) > 1 and np.std(r, ddof=1) > 1e-12 else 0.0
    peak = np.maximum.accumulate(np.maximum(eq, 1.0))
    mdd = float(np.min(eq / peak - 1.0))
    _, cvar99 = _empirical_var_cvar_loss(r, 0.01)
    return dict(
        net_return=net_ret,
        cagr=cagr,
        annual_vol=vol,
        sharpe=sr,
        max_dd=mdd,
        cvar99=float(cvar99),
        n_days=float(len(r)),
    )


def _build_ashare_announcements(
    panel: pd.DataFrame,
    union_st: pd.Series,
    filings_path: Path,
) -> tuple[list[RawAnnouncement], dict[str, int]]:
    """Build strictly point-in-time A-share risk announcements from union ST transitions & filings.parquet."""
    announcements: list[RawAnnouncement] = []
    counts: dict[str, int] = {"st_transition": 0, "neg_book": 0, "cashflow_distress": 0, "restatement_loss": 0}

    # 1) Union ST entry transitions (strictly date-stamped on the first day is_st becomes True)
    st_df = pd.DataFrame(
        {
            "date": panel.index.get_level_values("date"),
            "code": panel.index.get_level_values("code").astype(str),
            "is_st": union_st.to_numpy(dtype=bool),
        }
    ).sort_values(["code", "date"])
    prev_st = st_df.groupby("code", sort=False)["is_st"].shift(1).eq(True).to_numpy(dtype=bool)
    entered = st_df["is_st"].to_numpy(dtype=bool) & (~prev_st)
    ent_df = st_df.loc[entered].sort_values(["date", "code"])
    for d, c in zip(ent_df["date"].to_numpy(), ent_df["code"].to_numpy()):
        ds = pd.Timestamp(d).strftime("%Y-%m-%d")
        cs = _norm_ashare_code(c)
        announcements.append(
            RawAnnouncement(
                event_id=f"ashare_st_{cs}_{ds}",
                published_ts=ds,
                market="ashare",
                symbol=cs,
                title="公司股票交易被实施ST退市风险警示",
                source="union_st_transition",
            )
        )
        counts["st_transition"] += 1

    # 2) Point-in-time filing announcements strictly stamped by `available_date`
    panel_codes = set(_norm_ashare_code(c) for c in panel.index.get_level_values("code").unique())
    filings = pd.read_parquet(filings_path)
    filings = filings.copy()
    filings["norm_code"] = filings["code"].map(_norm_ashare_code)
    filings["avail_dt"] = pd.to_datetime(filings["available_date"], errors="coerce").dt.normalize()
    filings["notice_dt"] = pd.to_datetime(filings["notice_date"], errors="coerce").dt.normalize()
    filings["update_dt"] = pd.to_datetime(filings["update_date"], errors="coerce").dt.normalize()
    filings["report_dt"] = pd.to_datetime(filings["report_date"], errors="coerce").dt.normalize()
    filings = filings[
        filings["norm_code"].isin(panel_codes)
        & filings["avail_dt"].notna()
        & (filings["avail_dt"] >= pd.Timestamp("2019-06-01"))
        & (filings["avail_dt"] <= pd.Timestamp("2026-09-30"))
    ].sort_values(["avail_dt", "norm_code", "report_dt"])

    neg_book_mask = filings["book"].notna() & (filings["book"] <= 0.0)
    nb_df = filings.loc[neg_book_mask]
    for av, rp, cs in zip(nb_df["avail_dt"].to_numpy(), nb_df["report_dt"].to_numpy(), nb_df["norm_code"].to_numpy()):
        ds = pd.Timestamp(av).strftime("%Y-%m-%d")
        rps = pd.Timestamp(rp).strftime("%Y-%m-%d") if pd.notna(rp) else "na"
        announcements.append(
            RawAnnouncement(
                event_id=f"ashare_nb_{cs}_{ds}_{rps}",
                published_ts=ds,
                market="ashare",
                symbol=str(cs),
                title="定期报告披露归母净资产为负存在资不抵债退市风险警示",
                source="r3_filings_parquet",
            )
        )
        counts["neg_book"] += 1

    cfd_mask = (
        (~neg_book_mask)
        & filings["profit"].notna()
        & (filings["profit"] < 0.0)
        & filings["roe"].notna()
        & (filings["roe"] < -15.0)
        & filings["ocfps"].notna()
        & (filings["ocfps"] < 0.0)
    )
    cf_df = filings.loc[cfd_mask]
    for av, rp, cs in zip(cf_df["avail_dt"].to_numpy(), cf_df["report_dt"].to_numpy(), cf_df["norm_code"].to_numpy()):
        ds = pd.Timestamp(av).strftime("%Y-%m-%d")
        rps = pd.Timestamp(rp).strftime("%Y-%m-%d") if pd.notna(rp) else "na"
        announcements.append(
            RawAnnouncement(
                event_id=f"ashare_cfd_{cs}_{ds}_{rps}",
                published_ts=ds,
                market="ashare",
                symbol=str(cs),
                title="定期报告披露业绩大幅亏损且经营现金流为负",
                source="r3_filings_parquet",
            )
        )
        counts["cashflow_distress"] += 1

    delay_days = (filings["update_dt"] - filings["notice_dt"]).dt.days
    rst_mask = (
        (~neg_book_mask)
        & (~cfd_mask)
        & delay_days.notna()
        & (delay_days >= 90)
        & filings["profit"].notna()
        & (filings["profit"] < 0.0)
    )
    rs_df = filings.loc[rst_mask]
    for av, rp, cs in zip(rs_df["avail_dt"].to_numpy(), rs_df["report_dt"].to_numpy(), rs_df["norm_code"].to_numpy()):
        ds = pd.Timestamp(av).strftime("%Y-%m-%d")
        rps = pd.Timestamp(rp).strftime("%Y-%m-%d") if pd.notna(rp) else "na"
        announcements.append(
            RawAnnouncement(
                event_id=f"ashare_rst_{cs}_{ds}_{rps}",
                published_ts=ds,
                market="ashare",
                symbol=str(cs),
                title="前期会计差错更正及财务报告重述亏损公告",
                source="r3_filings_parquet",
            )
        )
        counts["restatement_loss"] += 1

    announcements.sort(key=lambda a: (a.published_ts, a.event_id))
    return announcements, counts


def _build_crypto_systemic_announcements(
    bars_1d_map: dict[str, pd.DataFrame],
    bars_4h_map: dict[str, pd.DataFrame],
) -> tuple[list[RawAnnouncement], dict[str, int]]:
    """Build strictly causal daily crypto systemic shock events stamped at day-end UTC."""
    ret_cols: dict[str, pd.Series] = {}
    for sym, df in sorted(bars_1d_map.items()):
        idx = pd.to_datetime(df["time"].to_numpy(dtype=np.int64), unit="s", utc=True).tz_localize(None).normalize()
        r = pd.Series(df["close"].astype(float).pct_change().to_numpy(dtype=float), index=idx)
        r = r[~r.index.duplicated(keep="last")]
        ret_cols[sym] = r
    ret_df = pd.DataFrame(ret_cols).sort_index()

    fund_cols: dict[str, pd.Series] = {}
    for sym, df in sorted(bars_4h_map.items()):
        if "funding" not in df.columns:
            continue
        idx = pd.to_datetime(df["time"].to_numpy(dtype=np.int64), unit="s", utc=True).tz_localize(None).normalize()
        s = pd.Series(df["funding"].astype(float).to_numpy(dtype=float), index=idx).groupby(level=0).mean()
        fund_cols[sym] = s
    fund_df = pd.DataFrame(fund_cols).reindex(ret_df.index) if fund_cols else pd.DataFrame(index=ret_df.index)

    announcements: list[RawAnnouncement] = []
    counts: dict[str, int] = {"crypto_crash_breadth": 0, "crypto_neg_funding_panic": 0}

    for dt in ret_df.index:
        row = ret_df.loc[dt].dropna()
        if row.empty:
            continue
        ds = pd.Timestamp(dt).strftime("%Y-%m-%d")
        n_crash = int((row <= -0.07).sum())
        btc_ret = float(row["BTCUSDT"]) if "BTCUSDT" in row.index else 0.0
        if n_crash >= 5 or btc_ret <= -0.08:
            announcements.append(
                RawAnnouncement(
                    event_id=f"crypto_crash_{ds}",
                    published_ts=ds,
                    market="crypto",
                    symbol="*",
                    title=f"Crypto market-wide liquidation cascade crash across major perpetuals ({n_crash} coins <= -7%, BTC {btc_ret * 100:.1f}%)",
                    source="crypto_10_universe_1d",
                )
            )
            counts["crypto_crash_breadth"] += 1

        if not fund_df.empty and dt in fund_df.index:
            frow = fund_df.loc[dt].dropna()
            if len(frow) >= 5 and float(frow.mean()) <= -0.0002:
                announcements.append(
                    RawAnnouncement(
                        event_id=f"crypto_negfund_{ds}",
                        published_ts=ds,
                        market="crypto",
                        symbol="*",
                        title=f"Perpetual market extreme negative funding panic and deleveraging (mean {float(frow.mean()) * 10000:.2f} bps/8h)",
                        source="crypto_10_universe_funding",
                    )
                )
                counts["crypto_neg_funding_panic"] += 1

    announcements.sort(key=lambda a: (a.published_ts, a.event_id))
    return announcements, counts


def _scale_targets_with_downweight(
    base_plan: dict[pd.Timestamp, dict[str, float]],
    downweight_by_date: dict[pd.Timestamp, dict[str, float]],
) -> dict[pd.Timestamp, dict[str, float]]:
    """Multiply target weights by asset event multipliers, leaving freed budget in cash."""
    out: dict[pd.Timestamp, dict[str, float]] = {}
    for dt, weights in base_plan.items():
        dm = downweight_by_date.get(dt)
        if not dm:
            out[dt] = dict(weights)
            continue
        adj: dict[str, float] = {}
        for code, w in weights.items():
            mult = float(dm.get(code, 1.0))
            if mult > 1e-6:
                adj[code] = float(w * mult)
        out[dt] = adj
    return out


def _compute_forward_avoidance_alpha(
    panel: pd.DataFrame,
    scored: pd.DataFrame,
    monthly_signals: pd.DatetimeIndex,
    calendar: pd.DatetimeIndex,
    blocked_by_date: dict[pd.Timestamp, set[str]],
    downweight_by_date: dict[pd.Timestamp, dict[str, float]],
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Measure forward 20-trading-day return & crash-rate spread of radar-flagged vs clean stocks."""
    close_wide = panel["close"].unstack("code")
    fwd_20 = close_wide.shift(-20) / close_wide - 1.0

    rows_bucket: dict[str, list[float]] = {"blocked": [], "downweighted": [], "clean": []}
    sig_spreads_blocked: list[float] = []
    sig_spreads_down: list[float] = []

    for dt in monthly_signals:
        if dt not in fwd_20.index:
            continue
        f_row = fwd_20.loc[dt]
        g = scored[scored["date"] == dt]
        if g.empty:
            continue
        codes = g["code"].astype(str).tolist()
        blk_set = blocked_by_date.get(dt, set())
        dw_map = downweight_by_date.get(dt, {})

        r_blk: list[float] = []
        r_dw: list[float] = []
        r_cln: list[float] = []
        for c in codes:
            if c not in f_row.index:
                continue
            val = float(f_row.loc[c])
            if not np.isfinite(val):
                continue
            if c in blk_set:
                r_blk.append(val)
                rows_bucket["blocked"].append(val)
            elif c in dw_map and dw_map[c] < 1.0 - 1e-6:
                r_dw.append(val)
                rows_bucket["downweighted"].append(val)
            else:
                r_cln.append(val)
                rows_bucket["clean"].append(val)

        if r_cln:
            cm = float(np.mean(r_cln))
            if r_blk:
                sig_spreads_blocked.append(cm - float(np.mean(r_blk)))
            if r_dw:
                sig_spreads_down.append(cm - float(np.mean(r_dw)))

    clean_arr = np.asarray(rows_bucket["clean"], dtype=float)
    clean_mean = float(clean_arr.mean()) if len(clean_arr) else 0.0
    clean_crash = float((clean_arr <= -0.15).mean()) if len(clean_arr) else 0.0

    table_rows: list[dict[str, object]] = []
    for bucket in ("clean", "downweighted", "blocked"):
        arr = np.asarray(rows_bucket[bucket], dtype=float)
        if len(arr) == 0:
            table_rows.append(
                dict(
                    bucket=bucket,
                    n_stock_months=0,
                    mean_fwd20d_ret=0.0,
                    median_fwd20d_ret=0.0,
                    crash_15pct_rate=0.0,
                    avoidance_spread_vs_clean_bps=0.0,
                    crash_rate_delta_pct=0.0,
                )
            )
            continue
        mean_r = float(arr.mean())
        crash_r = float((arr <= -0.15).mean())
        table_rows.append(
            dict(
                bucket=bucket,
                n_stock_months=int(len(arr)),
                mean_fwd20d_ret=mean_r,
                median_fwd20d_ret=float(np.median(arr)),
                crash_15pct_rate=crash_r,
                avoidance_spread_vs_clean_bps=float((clean_mean - mean_r) * 10_000.0),
                crash_rate_delta_pct=float((crash_r - clean_crash) * 100.0),
            )
        )

    meta = {
        "blocked_avoidance_mean_bps": float(np.mean(sig_spreads_blocked) * 10_000.0) if sig_spreads_blocked else 0.0,
        "downweighted_avoidance_mean_bps": float(np.mean(sig_spreads_down) * 10_000.0) if sig_spreads_down else 0.0,
        "blocked_stock_months": float(len(rows_bucket["blocked"])),
        "downweighted_stock_months": float(len(rows_bucket["downweighted"])),
        "clean_stock_months": float(len(rows_bucket["clean"])),
    }
    return pd.DataFrame(table_rows), meta


def run_event_radar_audit_study(
    paths: DataPaths | None = None,
    *,
    ashare_capital: float = 20_000_000.0,
) -> Path:
    """Run sealed TS 3.0 v3.4 EventRiskRadar causal counterfactual audit across Track A, Track B & OMS."""
    store = CausalStore(paths)
    ds = store.load_ashare()
    qlib_st = load_qlib_st_intervals(store.paths)
    bs_st = load_baostock_st_daily(store.paths)
    dividends = load_cash_dividends(store.paths)
    filings_path = store.paths.ashare_root / "r3_filings" / "filings.parquet"
    if not filings_path.exists():
        raise FileNotFoundError(f"missing read-only upstream filings archive: {filings_path}")
    filings_sha = sha256_file(filings_path)

    ends = ds.calendar[~ds.calendar.to_period("M").duplicated(keep="last")]
    monthly_signals = ends[:-1]

    sym_list = list(DEFAULT_CRYPTO_UNIVERSE_SYMBOLS)
    months_list = list(DEFAULT_CRYPTO_UNIVERSE_MONTHS)

    protocol = {
        "track": "risk_event_radar_3_4",
        "version": "3.4",
        "ashare_capital_cny": float(ashare_capital),
        "filings_parquet_sha256": filings_sha,
        "crypto_symbols": sym_list,
        "crypto_months_count": len(months_list),
        "strict_before_causality": True,
        "radar_defaults": {
            "block_severity_threshold": 0.50,
            "asset_downweight_alpha": 0.75,
            "min_asset_multiplier": 0.25,
            "systemic_alpha": 0.85,
            "min_portfolio_multiplier": 0.25,
            "circuit_break_threshold": 0.85,
            "max_lookback_days": 120.0,
        },
        "signal_months": int(len(monthly_signals)),
    }

    with ExperimentRun("ts3_event_radar_audit_v34", protocol, paths=store.paths) as run:
        # ---------- 1) Build unified strictly-causal EventRiskRadar ----------
        union_st, _, _ = build_union_st_mask(ds.panel, qlib_st, bs_st)
        a_anns, a_counts = _build_ashare_announcements(ds.panel, union_st, filings_path)

        bars_4h_map: dict[str, pd.DataFrame] = {}
        bars_1d_map: dict[str, pd.DataFrame] = {}
        for sym in sym_list:
            b4, b1, _ = load_universe_symbol_bars(
                sym,
                months_list,
                paths=store.paths,
                universe_dir=DEFAULT_CRYPTO_UNIVERSE_STAGING,
                holdout_dir=DEFAULT_CRYPTO_HOLDOUT_STAGING,
            )
            bars_4h_map[sym] = b4
            bars_1d_map[sym] = b1
        c_anns, c_counts = _build_crypto_systemic_announcements(bars_1d_map, bars_4h_map)

        radar = EventRiskRadar(classifier=DeterministicLexiconEventClassifier())
        a_events = radar.ingest_announcements(a_anns)
        c_events = radar.ingest_announcements(c_anns)
        all_events = radar.events

        # Summarize event feed breakdown
        feed_rows: list[dict[str, object]] = []
        ev_df = pd.DataFrame(
            [
                {
                    "market": e.market,
                    "source": e.source,
                    "category": e.category.value,
                    "scope": e.scope.value,
                    "hard_block": bool(e.hard_block),
                    "severity": float(e.severity),
                }
                for e in all_events
            ]
        )
        if not ev_df.empty:
            for (mkt, src, cat, scp, hb), grp in ev_df.groupby(
                ["market", "source", "category", "scope", "hard_block"], sort=True, observed=True
            ):
                feed_rows.append(
                    dict(
                        market=mkt,
                        source=src,
                        category=cat,
                        scope=scp,
                        hard_block=bool(hb),
                        event_count=int(len(grp)),
                        mean_severity=float(grp["severity"].mean()),
                    )
                )
        pd.DataFrame(feed_rows).to_csv(run.dir / "event_feed_summary.csv", index=False)

        # ---------- 2) Evaluate A-share monthly signals strictly causally ----------
        _, scored = build_ts2_equity_panel(store, monthly_signals, bands=ALL_BANDS)
        blocked_by_date: dict[pd.Timestamp, set[str]] = {}
        downweight_by_date: dict[pd.Timestamp, dict[str, float]] = {}
        monthly_radar_signals = []
        causality_ok = True
        wave_anns: list[RawAnnouncement] = []
        for dt in monthly_signals:
            sig = radar.evaluate(dt, market="ashare", strict_before=True)
            if not verify_signal_causality(all_events, dt, sig, strict_before=True):
                causality_ok = False
            monthly_radar_signals.append(sig)
            blocked_by_date[dt] = set(sig.blocked_symbols)
            downweight_by_date[dt] = {k: v for k, v in sig.asset_weight_multipliers.items() if 0.0 < v < 1.0}

            # Cross-sectional systemic distress wave check (lagged only: uses events < dt)
            pool_codes = set(scored.loc[scored["date"] == dt, "code"].astype(str))
            if pool_codes:
                flagged_cnt = sum(1 for c in pool_codes if c in sig.blocked_symbols)
                if flagged_cnt / float(len(pool_codes)) >= 0.05:
                    ds_s = pd.Timestamp(dt).strftime("%Y-%m-%d")
                    wave_anns.append(
                        RawAnnouncement(
                            event_id=f"ashare_wave_{ds_s}",
                            published_ts=ds_s,
                            market="ashare",
                            symbol="*",
                            title=f"A股系统性暴雷广度激增 ({flagged_cnt}/{len(pool_codes)})",
                            source="ashare_pool_breadth",
                        )
                    )

        if wave_anns:
            radar.ingest_announcements(wave_anns)
        all_events = radar.events

        radar_chain = build_event_radar_hash_chain(monthly_radar_signals)
        radar_chain_check = verify_event_radar_hash_chain(radar_chain)

        # Forward 20d avoidance alpha table
        avoid_df, avoid_meta = _compute_forward_avoidance_alpha(
            ds.panel, scored, monthly_signals, ds.calendar, blocked_by_date, downweight_by_date
        )
        avoid_df.to_csv(run.dir / "event_avoidance_alpha.csv", index=False)

        # ---------- 3) A-share 4-band + all4_long + 20M neutral counterfactuals ----------
        im_close = ds.indices["000852"]["close"].reindex(ds.calendar).ffill()
        ic_close = ds.indices["000905"]["close"].reindex(ds.calendar).ffill()
        scenarios = ("baseline_no_radar", "radar_block_severe", "radar_block_and_downweight")
        band_ledgers: dict[tuple[str, str], pd.DataFrame] = {}
        band_flags: dict[tuple[str, str], float] = {}
        ashare_rows: list[dict[str, object]] = []
        daily_frames: list[pd.DataFrame] = []
        eval_returns: dict[str, np.ndarray] = {}

        for band in ALL_BANDS:
            is_small = band == "20-50"
            score_col = BAND_FLAGSHIP_SCORE[band]
            buf = 2 if is_small else 3
            bonus = 0.0 if is_small else 0.06
            w_mode = "equal" if is_small else "score_invvol"
            sub = scored[scored["band"] == band]

            plan_base = build_targets(
                sub,
                score_col,
                monthly_signals,
                industry_neutral=True,
                buffer_mult=buf,
                holding_bonus=bonus,
                entry_gap_exclude_fraction=0.20,
                weighting=w_mode,
            )
            plan_blk = build_targets(
                sub,
                score_col,
                monthly_signals,
                industry_neutral=True,
                buffer_mult=buf,
                holding_bonus=bonus,
                entry_gap_exclude_fraction=0.20,
                weighting=w_mode,
                event_blocked_by_date=blocked_by_date,
            )
            plan_dw = _scale_targets_with_downweight(plan_blk, downweight_by_date)

            blocked_hits = sum(len(set(plan_base[d].keys()) & blocked_by_date.get(d, set())) for d in monthly_signals)
            dw_hits = sum(len(set(plan_blk[d].keys()) & set(downweight_by_date.get(d, {}).keys())) for d in monthly_signals)

            for scen, plan, hits in (
                ("baseline_no_radar", plan_base, 0.0),
                ("radar_block_severe", plan_blk, float(blocked_hits)),
                ("radar_block_and_downweight", plan_dw, float(blocked_hits + dw_hits)),
            ):
                led_pre, ords = replay(ds.panel, plan, capital=float(ashare_capital), cost_mult=1.0)
                led_tax, _ = audit_fifo_dividend_withholding_tax(ds.panel, led_pre, ords, dividends)
                band_ledgers[(band, scen)] = led_tax
                band_flags[(band, scen)] = hits
                for w_name, (ws, we) in EVENT_AUDIT_WINDOWS.items():
                    st = _summarize_slice(led_tax, ws, we)
                    ashare_rows.append(
                        dict(sleeve=band, scenario=scen, window=w_name, flagged_positions_touched=hits, **st)
                    )

        neutral_ledgers: dict[str, pd.DataFrame] = {}
        for scen in scenarios:
            l_ret = (sum(band_ledgers[(b, scen)]["returns"] for b in ALL_BANDS) / float(len(ALL_BANDS))).copy()
            l_ret.iloc[0] = 0.0
            l_eq = float(ashare_capital) * (1.0 + l_ret).cumprod()
            l_dd = l_eq / l_eq.cummax().clip(lower=float(ashare_capital)) - 1.0
            l_led = pd.DataFrame(
                {"equity": l_eq, "returns": l_ret, "drawdown": l_dd, "cash": 0.0, "turnover": 0.0, "costs": 0.0},
                index=l_ret.index,
            )
            tot_hits = sum(band_flags[(b, scen)] for b in ALL_BANDS)
            for w_name, (ws, we) in EVENT_AUDIT_WINDOWS.items():
                ashare_rows.append(
                    dict(sleeve="all4_long", scenario=scen, window=w_name, flagged_positions_touched=tot_hits, **_summarize_slice(l_led, ws, we))
                )
            lk = f"all4_long/{scen}"
            daily_frames.append(l_led.assign(strategy=lk).reset_index().rename(columns={"index": "date"}))
            eval_returns[lk] = l_led["returns"].loc["2020-01-01":"2025-12-31"].to_numpy(dtype=float)

            sm_ret = 0.5 * (band_ledgers[("20-50", scen)]["returns"] + band_ledgers[("50-100", scen)]["returns"])
            ml_ret = 0.5 * (band_ledgers[("100-200", scen)]["returns"] + band_ledgers[("200-500", scen)]["returns"])
            n_led, _ = replay_dual_discrete_futures_hedged(
                sm_ret,
                ml_ret,
                im_close.reindex(sm_ret.index).ffill(),
                ic_close.reindex(ml_ret.index).ffill(),
                capital=float(ashare_capital),
                small_mid_weight=0.50,
                equity_alloc=0.80,
                fracture_guard=True,
            )
            n_rf, _ = apply_free_margin_cash_yield(n_led, ds.ch3)
            n_rf = n_rf.copy()
            n_rf.iloc[0, n_rf.columns.get_loc("returns")] = 0.0
            n_rf["equity"] = float(ashare_capital) * (1.0 + n_rf["returns"]).cumprod()
            n_rf["drawdown"] = n_rf["equity"] / n_rf["equity"].cummax().clip(lower=float(ashare_capital)) - 1.0
            n_rf["cash"] = n_rf["cash"].clip(lower=0.0)
            neutral_ledgers[scen] = n_rf

            for w_name, (ws, we) in EVENT_AUDIT_WINDOWS.items():
                ashare_rows.append(
                    dict(sleeve="neutral_dual_20m", scenario=scen, window=w_name, flagged_positions_touched=tot_hits, **_summarize_slice(n_rf, ws, we))
                )
            nk = f"neutral_dual_20m/{scen}"
            daily_frames.append(
                n_rf[["equity", "returns", "drawdown", "cash", "turnover", "costs"]]
                .assign(strategy=nk)
                .reset_index()
                .rename(columns={"index": "date"})
            )
            eval_returns[nk] = n_rf["returns"].loc["2020-01-01":"2025-12-31"].to_numpy(dtype=float)

        ashare_comp_df = pd.DataFrame(ashare_rows)
        ashare_comp_df.to_csv(run.dir / "event_radar_ashare_comparison.csv", index=False)

        # ---------- 4) Cross-track RiskGuard overlay counterfactual (2024-01 .. 2026-09) ----------
        crypto_daily_sleeves: dict[str, pd.Series] = {}
        for c_mult in (1.0, 2.0):
            tr_raw: dict[str, pd.DataFrame] = {}
            cr_raw: dict[str, pd.DataFrame] = {}
            for s in sym_list:
                tr_led, _ = simulate_4h_trend_micro(
                    bars_4h_map[s],
                    bars_1d_map[s],
                    micro_gated=True,
                    donchian_entry=20,
                    chandelier_atr_mult=3.2,
                    cost_mult=c_mult,
                )
                cr_led, _ = simulate_funding_carry(bars_4h_map[s], cost_mult=c_mult)
                tr_raw[s] = tr_led
                cr_raw[s] = cr_led
            common_set = set(tr_raw[sym_list[0]]["time"].to_numpy(dtype=np.int64))
            for s in sym_list:
                common_set &= set(tr_raw[s]["time"].to_numpy(dtype=np.int64))
                common_set &= set(cr_raw[s]["time"].to_numpy(dtype=np.int64))
            common_t = sorted(common_set)
            b4_al, tr_al = _align_maps(bars_4h_map, tr_raw, common_t)
            _, cr_al = _align_maps(bars_4h_map, cr_raw, common_t)
            tr_inv = blend_universe_trend_invvol(tr_al, max_symbol_weight=0.25)
            u_core = blend_universe_vol_adaptive(tr_al, cr_al, b4_al)
            tag = "1x" if c_mult == 1.0 else "2x"
            s_core = _to_daily_returns(u_core)
            s_core.index = s_core.index.tz_localize(None)
            s_tr = _to_daily_returns(tr_inv)
            s_tr.index = s_tr.index.tz_localize(None)
            crypto_daily_sleeves[f"crypto_10_core_{tag}"] = s_core
            crypto_daily_sleeves[f"crypto_10_trend_{tag}"] = s_tr

        overlap_dates = ds.calendar[(ds.calendar >= pd.Timestamp("2024-01-01")) & (ds.calendar <= pd.Timestamp("2026-09-30"))]
        eq_base_ov = neutral_ledgers["baseline_no_radar"]["returns"].reindex(overlap_dates).fillna(0.0)
        eq_rad_ov = neutral_ledgers["radar_block_severe"]["returns"].reindex(overlap_dates).fillna(0.0)

        # Strictly causal daily systemic multiplier for trading day t (only sees events strictly < t)
        ev_mult_series = pd.Series(
            [radar.evaluate(dt, strict_before=True).portfolio_risk_multiplier for dt in overlap_dates],
            index=overlap_dates,
            dtype=float,
        )
        crypto_only_mult = pd.Series(
            [radar.evaluate(dt, market="crypto", strict_before=True).portfolio_risk_multiplier for dt in overlap_dates],
            index=overlap_dates,
            dtype=float,
        )

        # Identify worst 5% stress days on aligned crypto core 1x + A-share neutral baseline
        c_core_1x_al = align_24x7_crypto_to_trading_sessions(crypto_daily_sleeves["crypto_10_core_1x"], overlap_dates)
        comb_stress_proxy = 0.5 * eq_base_ov + 0.5 * c_core_1x_al
        stress_thresh = float(np.quantile(comb_stress_proxy.to_numpy(dtype=float), 0.05))
        stress_mask = comb_stress_proxy <= stress_thresh

        cross_rows: list[dict[str, object]] = []
        for c_tag in ("1x", "2x"):
            c_core_al = align_24x7_crypto_to_trading_sessions(crypto_daily_sleeves[f"crypto_10_core_{c_tag}"], overlap_dates)
            c_tr_al = align_24x7_crypto_to_trading_sessions(crypto_daily_sleeves[f"crypto_10_trend_{c_tag}"], overlap_dates)
            mat_base = pd.DataFrame(
                {
                    "eq_neutral_20m": eq_base_ov,
                    f"crypto_10_core_{c_tag}": c_core_al,
                    f"crypto_10_trend_{c_tag}": c_tr_al,
                },
                index=overlap_dates,
            )
            mat_rad = pd.DataFrame(
                {
                    "eq_neutral_20m": eq_rad_ov,
                    f"crypto_10_core_{c_tag}": c_core_al,
                    f"crypto_10_trend_{c_tag}": c_tr_al,
                },
                index=overlap_dates,
            )
            sleeve_mult_df = pd.DataFrame(
                {
                    "eq_neutral_20m": 1.0,
                    f"crypto_10_core_{c_tag}": crypto_only_mult,
                    f"crypto_10_trend_{c_tag}": crypto_only_mult,
                },
                index=overlap_dates,
            )

            for method in ("hrp", "risk_parity"):
                led_b, w_b = replay_guarded_portfolio(
                    mat_base,
                    method=method,
                    lookback=40,
                    rebalance_every=15,
                    periods_per_year=242.0,
                    max_sleeve_weight=0.50,
                    max_tail_cvar=0.025,
                    max_drawdown_stop=0.15,
                    capital=float(ashare_capital),
                )
                led_r, w_r = replay_guarded_portfolio(
                    mat_rad,
                    method=method,
                    lookback=40,
                    rebalance_every=15,
                    periods_per_year=242.0,
                    max_sleeve_weight=0.50,
                    max_tail_cvar=0.025,
                    max_drawdown_stop=0.15,
                    capital=float(ashare_capital),
                    event_risk_multipliers=ev_mult_series,
                    sleeve_event_multipliers=sleeve_mult_df,
                )
                sb = _summarize_slice(led_b, "2024-01-01", "2026-09-30", periods_per_year=242.0)
                sr_m = _summarize_slice(led_r, "2024-01-01", "2026-09-30", periods_per_year=242.0)
                dd_red_bps = (sr_m["max_dd"] - sb["max_dd"]) * 10_000.0
                cvar_red_pct = (sb["cvar99"] - sr_m["cvar99"]) / max(sb["cvar99"], 1e-12)
                stress_mean_b = float(led_b.loc[stress_mask, "returns"].mean()) if stress_mask.any() else 0.0
                stress_mean_r = float(led_r.loc[stress_mask, "returns"].mean()) if stress_mask.any() else 0.0
                trig_days = int(led_r["guard_reasons"].str.contains("event_", regex=False).sum())

                for v_tag, led_v, st_v, w_v, sm_v, t_d in (
                    ("guard_baseline", led_b, sb, w_b, stress_mean_b, 0),
                    ("guard_event_radar", led_r, sr_m, w_r, stress_mean_r, trig_days),
                ):
                    cross_rows.append(
                        dict(
                            crypto_cost=c_tag,
                            method=method,
                            variant=v_tag,
                            net_return=st_v["net_return"],
                            cagr=st_v["cagr"],
                            annual_vol=st_v["annual_vol"],
                            sharpe=st_v["sharpe"],
                            max_dd=st_v["max_dd"],
                            cvar99=st_v["cvar99"],
                            dd_reduction_bps=0.0 if v_tag == "guard_baseline" else float(dd_red_bps),
                            cvar99_reduction_pct=0.0 if v_tag == "guard_baseline" else float(cvar_red_pct),
                            stress_5pct_mean_ret=sm_v,
                            avg_gross=float(w_v.sum(axis=1).mean()),
                            event_overlay_days=int(t_d),
                        )
                    )
                    ck = f"cross_{method}_{c_tag}/{v_tag}"
                    daily_frames.append(
                        led_v[["equity", "returns", "drawdown", "cash", "turnover", "costs"]]
                        .assign(strategy=ck)
                        .reset_index()
                        .rename(columns={"index": "date"})
                    )

        cross_df = pd.DataFrame(cross_rows)
        cross_df.to_csv(run.dir / "event_radar_cross_track_guard.csv", index=False)

        # ---------- 5) Offline OMS PreTradeRiskGate linkage audit ----------
        oms_audit_dir = run.dir / "oms_event_audit"
        gate = PreTradeRiskGate(PreTradeRiskLimits(portfolio_nav=float(ashare_capital)))
        oms = OfflineOMS(gate, audit_dir=oms_audit_dir)

        oms_rows: list[dict[str, object]] = []
        # Pick one real blocked A-share date from history
        sample_blk_dt = next((d for d in monthly_signals if len(blocked_by_date.get(d, set())) > 0), monthly_signals[-1])
        sig_a = radar.evaluate(sample_blk_dt, market="ashare", strict_before=True)
        blk_sym = sorted(sig_a.blocked_symbols)[0] if sig_a.blocked_symbols else "000001"
        dw_sym = next((k for k, v in sig_a.asset_weight_multipliers.items() if 0.0 < v < 1.0), "")
        clean_sym = next(
            (str(c) for c in scored.loc[scored["date"] == sample_blk_dt, "code"].astype(str) if c not in sig_a.blocked_symbols and c not in sig_a.asset_weight_multipliers),
            "600519",
        )
        # Pick one real crypto systemic alert date (prefer ELEVATED/SEVERE 0.35 <= m < 0.90)
        elev_mask = (crypto_only_mult >= 0.35) & (crypto_only_mult < 0.90)
        worst_c_dt = crypto_only_mult.loc[elev_mask].idxmin() if elev_mask.any() else crypto_only_mult.idxmin()
        sig_c = radar.evaluate(worst_c_dt, market="crypto", strict_before=True)
        expected_c_state = (
            OrderState.RISK_REJECTED
            if (sig_c.systemic_alert_level == "CIRCUIT_BREAK" or sig_c.portfolio_risk_multiplier <= 1e-12)
            else OrderState.RISK_APPROVED
        )
        # Deterministic synthetic circuit break check verifying sell-exit preservation
        from .event_radar import EventRiskSignal

        sig_cb = EventRiskSignal(
            as_of_ts="2026-09-30",
            market="crypto",
            blocked_symbols=frozenset({"BTCUSDT"}),
            asset_weight_multipliers={"BTCUSDT": 0.0},
            sector_multipliers={},
            portfolio_risk_multiplier=0.0,
            systemic_alert_level="CIRCUIT_BREAK",
            active_events_count=1,
            active_event_ids=("synthetic_cb_audit",),
        )

        test_cases = [
            ("ashare_blk_buy", OrderIntent("ev_a_blk_buy", blk_sym, "ashare", "BUY", 10_000, 10.0, signal_timestamp=str(sample_blk_dt.date())), sig_a, OrderState.RISK_REJECTED),
            ("ashare_blk_sell_exit", OrderIntent("ev_a_blk_sell", blk_sym, "ashare", "SELL", 10_000, 10.0, signal_timestamp=str(sample_blk_dt.date())), sig_a, OrderState.RISK_APPROVED),
            ("ashare_clean_buy", OrderIntent("ev_a_cln_buy", clean_sym, "ashare", "BUY", 10_000, 20.0, signal_timestamp=str(sample_blk_dt.date())), sig_a, OrderState.RISK_APPROVED),
            ("crypto_sys_buy_scaled_ok", OrderIntent("ev_c_sys_buy_ok", "BTCUSDT", "crypto", "BUY", 1.0, 60_000.0, signal_timestamp=str(worst_c_dt.date())), sig_c, expected_c_state),
            ("crypto_cb_buy_blocked", OrderIntent("ev_c_cb_buy", "ETHUSDT", "crypto", "BUY", 10.0, 3_000.0, signal_timestamp="2026-09-30"), sig_cb, OrderState.RISK_REJECTED),
            ("crypto_cb_sell_exit", OrderIntent("ev_c_cb_sell", "ETHUSDT", "crypto", "SELL", 10.0, 3_000.0, signal_timestamp="2026-09-30"), sig_cb, OrderState.RISK_APPROVED),
        ]
        if dw_sym:
            dw_mult = float(sig_a.asset_weight_multipliers[dw_sym])
            over_notional = gate.limits.max_order_pct_nav * float(ashare_capital) * min(0.99, dw_mult + 0.10)
            test_cases.append(
                (
                    "ashare_downweight_buy_overcap",
                    OrderIntent("ev_a_dw_buy_over", dw_sym, "ashare", "BUY", over_notional / 10.0, 10.0, signal_timestamp=str(sample_blk_dt.date())),
                    sig_a,
                    OrderState.RISK_REJECTED,
                )
            )

        for label, intent, sig_use, expected in test_cases:
            rec = oms.submit_intent(intent, event_signal=sig_use)
            oms_rows.append(
                dict(
                    case_label=label,
                    market=intent.market,
                    symbol=intent.symbol,
                    side=intent.side,
                    alert_level=sig_use.systemic_alert_level,
                    expected_state=expected.value,
                    actual_state=rec.state.value,
                    passed=bool(rec.state == expected),
                    reject_reason=rec.reject_reason,
                )
            )
        oms_chain_check = verify_oms_audit_chain(oms_audit_dir / "oms_audit_chain.jsonl")
        oms_df = pd.DataFrame(oms_rows)
        oms_df.to_csv(run.dir / "event_oms_gate_audit.csv", index=False)

        # ---------- 6) Export standard daily ledger & tests.json ----------
        pd.concat(daily_frames, ignore_index=True).to_parquet(run.dir / "daily.parquet", index=False)

        keys = sorted(eval_returns.keys())
        mat = np.column_stack([eval_returns[k] for k in keys])
        inf = evaluate_matrix(mat)
        inf["names"] = keys

        neu_base_20 = ashare_comp_df[
            (ashare_comp_df["sleeve"] == "neutral_dual_20m")
            & (ashare_comp_df["scenario"] == "baseline_no_radar")
            & (ashare_comp_df["window"] == "2020_2025")
        ].iloc[0]
        neu_blk_20 = ashare_comp_df[
            (ashare_comp_df["sleeve"] == "neutral_dual_20m")
            & (ashare_comp_df["scenario"] == "radar_block_severe")
            & (ashare_comp_df["window"] == "2020_2025")
        ].iloc[0]
        hrp_1x_rad = cross_df[
            (cross_df["crypto_cost"] == "1x") & (cross_df["method"] == "hrp") & (cross_df["variant"] == "guard_event_radar")
        ].iloc[0]
        hrp_1x_base = cross_df[
            (cross_df["crypto_cost"] == "1x") & (cross_df["method"] == "hrp") & (cross_df["variant"] == "guard_baseline")
        ].iloc[0]

        verdict = (
            "EVENT_RADAR_EFFECTIVE"
            if (avoid_meta["blocked_avoidance_mean_bps"] > 0.0 and bool(oms_df["passed"].all()) and bool(oms_chain_check["valid"]))
            else "EVENT_RADAR_NEUTRAL_OR_MIXED"
        )

        inf.update(
            {
                "verdict": verdict,
                "total_events": int(len(all_events)),
                "ashare_events": int(len(a_events)),
                "crypto_events": int(len(c_events)),
                "ashare_wave_events": int(len(wave_anns)),
                "ashare_counts": a_counts,
                "crypto_counts": c_counts,
                "causality_verified": bool(causality_ok),
                "radar_hash_chain_valid": bool(radar_chain_check["valid"]),
                "oms_gate_all_passed": bool(oms_df["passed"].all()),
                "oms_audit_chain_valid": bool(oms_chain_check["valid"]),
                "blocked_avoidance_20d_bps": float(avoid_meta["blocked_avoidance_mean_bps"]),
                "downweighted_avoidance_20d_bps": float(avoid_meta["downweighted_avoidance_mean_bps"]),
                "neutral_base_2020_2025_sharpe": float(neu_base_20["sharpe"]),
                "neutral_radar_2020_2025_sharpe": float(neu_blk_20["sharpe"]),
                "neutral_base_2020_2025_mdd": float(neu_base_20["max_dd"]),
                "neutral_radar_2020_2025_mdd": float(neu_blk_20["max_dd"]),
                "cross_hrp_1x_base_sharpe": float(hrp_1x_base["sharpe"]),
                "cross_hrp_1x_radar_sharpe": float(hrp_1x_rad["sharpe"]),
                "cross_hrp_1x_dd_reduction_bps": float(hrp_1x_rad["dd_reduction_bps"]),
                "cross_hrp_1x_cvar99_reduction_pct": float(hrp_1x_rad["cvar99_reduction_pct"]),
                "cross_hrp_1x_overlay_days": int(hrp_1x_rad["event_overlay_days"]),
            }
        )
        save_json(run.dir / "tests.json", inf)
        return run.dir


__all__ = ["run_event_radar_audit_study"]
