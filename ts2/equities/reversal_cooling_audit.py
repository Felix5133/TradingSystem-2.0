"""Standalone TS 3.0 v3.3 hypothesis test: A-share Residual Reversal + Money-Flow Cooling.

Scientific honesty & anti-snooping protocol:
- This hypothesis originated from reverse-sign observations discovered in `v3.1` (`ts3_pillar2_alpha_v31`)
  on the ALREADY-VIEWED 2020-2025 / 2026.01-09 research window.
- It MUST NEVER be promoted directly to production or labeled Sealed Holdout.
- Programmatic verdict is strictly capped at `CANDIDATE_PENDING_FUTURE_SEALED_HOLDOUT`
  (or `REJECTED_FRICTION_OR_NO_INCREMENT` if 2x friction / diversification tests fail).
- Zero mutations to locked Pillar 1 config (`TS2_RECIPES`, `BAND_FLAGSHIP_SCORE`).
- Zero ex-post weight tuning: `ts3_rev_cool_core` uses equal 1/3 weights; `ts3_mf_cool_only` uses 1/2 each.
"""
from __future__ import annotations

from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun, save_json
from ..audit.stats import ch3_regression, compute_vif_table, evaluate_matrix, hac_se
from ..config import ALL_BANDS, ASHARE_PHASES, DEFAULT_EQUITY_CAPITAL, DataPaths
from ..data.store import CausalStore
from .execution import audit_holdings, replay
from .factor_decay import _monthly_spearman_ic, _monthly_top_minus_bot, compute_forward_horizon_returns
from .factor_expansion import audit_cross_sectional_rank_ic
from .factors import build_ts2_equity_panel
from .hedging_reality import audit_fifo_dividend_withholding_tax
from .neutral_allocator import (
    DEFAULT_NEUTRAL_CAPITAL,
    NEUTRAL_BAND_COLUMNS,
    apply_free_margin_cash_yield,
    replay_dynamic_dual_discrete_futures_hedged,
)
from .ortho import group_pct_rank, orthogonalize_and_rank
from .pillar2_alpha import (
    PILLAR1_CONTROL_FACTORS,
    _blend_daily_ledger,
    compute_moneyflow_high_proximity,
    compute_residual_momentum_60d,
)
from .portfolio import build_targets
from .study import BAND_FLAGSHIP_SCORE, summarize_daily_ledger

REV_COOL_ATOMS: list[str] = [
    "f_resid_rev_ortho",
    "f_cmf_cool_ortho",
    "f_high_pullback_ortho",
]

REV_COOL_RECIPES: dict[str, list[str]] = {
    "ts3_rev_cool_core": list(REV_COOL_ATOMS),
    "ts3_joint_rev_cool_mid": [
        "f_lowvol_blend",
        "f_quality_clean",
        "f_value_ep",
        "f_roe_stability",
        *REV_COOL_ATOMS,
    ],
    "ts3_joint_rev_cool_large": [
        "f_lowvol_blend",
        "f_quality_clean",
        "f_value_blend",
        "f_roe_stability",
        *REV_COOL_ATOMS,
    ],
}


def attach_reversal_cooling_scores(
    scored: pd.DataFrame,
    warmup_adj: pd.DataFrame,
    market_close: pd.Series,
    ohlcv_complete: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Attach strictly causal reversal/cooling raw signals, sequential OLS-orthogonalized ranks & frozen composites."""
    orig_index = scored.index
    drop_existing = [
        c
        for c in ("raw_resid_mom", "raw_cmf_20", "raw_high_prox_60", "raw_resid_rev", "raw_cmf_cool", "raw_high_pullback")
        if c in scored.columns
    ]
    out = scored.drop(columns=drop_existing).copy()

    rmom_df = compute_residual_momentum_60d(warmup_adj, market_close, out)
    mf_df = compute_moneyflow_high_proximity(ohlcv_complete, warmup_adj, out)

    out = out.merge(rmom_df, on=["date", "code"], how="left", validate="1:1")
    out = out.merge(mf_df, on=["date", "code"], how="left", validate="1:1")
    out.index = orig_index

    # Exact negative sign duality relative to pillar2_alpha raw signals
    out["raw_resid_rev"] = -out["raw_resid_mom"]
    out["raw_cmf_cool"] = -out["raw_cmf_20"]
    out["raw_high_pullback"] = -out["raw_high_prox_60"]

    gcols = ("date", "band", "industry")
    slice_cols = ("date", "band")

    out["f_resid_rev_raw"] = group_pct_rank(out, out["raw_resid_rev"], gcols)
    out["f_cmf_cool_raw"] = group_pct_rank(out, out["raw_cmf_cool"], gcols)
    out["f_high_pullback_raw"] = group_pct_rank(out, out["raw_high_pullback"], gcols)

    # Sequential OLS orthogonalization against Pillar 1 anchors and earlier reversal/cooling atoms
    out["f_resid_rev_ortho"] = orthogonalize_and_rank(
        out,
        "f_resid_rev_raw",
        PILLAR1_CONTROL_FACTORS,
        slice_cols=slice_cols,
        rank_cols=gcols,
    )
    out["f_cmf_cool_ortho"] = orthogonalize_and_rank(
        out,
        "f_cmf_cool_raw",
        (*PILLAR1_CONTROL_FACTORS, "f_resid_rev_ortho"),
        slice_cols=slice_cols,
        rank_cols=gcols,
    )
    out["f_high_pullback_ortho"] = orthogonalize_and_rank(
        out,
        "f_high_pullback_raw",
        (*PILLAR1_CONTROL_FACTORS, "f_resid_rev_ortho", "f_cmf_cool_ortho"),
        slice_cols=slice_cols,
        rank_cols=gcols,
    )

    # Frozen equal-weight composites (zero grid search)
    out["ts3_rev_cool_core"] = (
        out["f_resid_rev_ortho"].fillna(0.5)
        + out["f_cmf_cool_ortho"].fillna(0.5)
        + out["f_high_pullback_ortho"].fillna(0.5)
    ) / 3.0
    out["ts3_mf_cool_only"] = 0.5 * out["f_cmf_cool_ortho"].fillna(0.5) + 0.5 * out["f_high_pullback_ortho"].fillna(0.5)

    p1_vals = pd.Series(np.nan, index=out.index, dtype=float)
    for band_name, score_col in BAND_FLAGSHIP_SCORE.items():
        if score_col in out.columns:
            mask = out["band"].astype(str) == band_name
            p1_vals.loc[mask] = out.loc[mask, score_col]
    out["p1_band_score"] = p1_vals
    return out


def audit_reversal_horizon_decay(
    scored: pd.DataFrame,
    warmup_adj: pd.DataFrame,
    signal_dates: pd.DatetimeIndex,
    factors: list[str] | tuple[str, ...],
    horizons: tuple[int, ...] = (1, 2, 3, 6),
) -> pd.DataFrame:
    """Compute overlap-aware Newey-West HAC RankIC & Q5-Q1 spread across 1m/2m/3m/6m forward horizons."""
    fwd_map = compute_forward_horizon_returns(warmup_adj, signal_dates, horizons=horizons)
    valid_factors = [f for f in factors if f in scored.columns]
    base_cols = ["date", "code", *valid_factors]
    rows: list[dict[str, object]] = []

    for h in sorted(horizons):
        fwd_df = fwd_map.get(h)
        if fwd_df is None or fwd_df.empty:
            continue
        merged = scored[base_cols].merge(fwd_df, on=["date", "code"], how="inner")
        if merged.empty:
            continue
        for fcol in valid_factors:
            ic_items: list[tuple[pd.Timestamp, float, float]] = []
            for dt, grp in merged.groupby("date", sort=True, observed=True):
                xv = grp[fcol].to_numpy(dtype=float)
                yv = grp["fwd_ret"].to_numpy(dtype=float)
                ic_val = _monthly_spearman_ic(xv, yv)
                sp_val = _monthly_top_minus_bot(xv, yv, q=0.20)
                if np.isfinite(ic_val):
                    ic_items.append((pd.Timestamp(dt), ic_val, sp_val))
            if not ic_items:
                continue
            ic_df = pd.DataFrame(ic_items, columns=["date", "ic", "spread"]).sort_values("date")
            for win_name, sub in (
                ("2020_2025", ic_df[(ic_df["date"] >= "2020-01-01") & (ic_df["date"] <= "2025-12-31")]),
                ("2020_2026", ic_df[(ic_df["date"] >= "2020-01-01") & (ic_df["date"] <= "2026-09-30")]),
            ):
                n_m = len(sub)
                if n_m < 2:
                    continue
                arr = sub["ic"].to_numpy(dtype=float)
                mean_ic = float(arr.mean())
                std_ic = float(arr.std(ddof=1))
                icir = float(mean_ic / std_ic) if std_ic > 1e-12 else float("nan")
                lags = min(max(int(h), 3), n_m - 1)
                se = float(hac_se(arr, lags))
                hac_t = float(mean_ic / se) if se > 1e-12 else float("nan")
                sp_arr = sub["spread"].dropna().to_numpy(dtype=float)
                rows.append(
                    dict(
                        factor=fcol,
                        horizon_months=int(h),
                        window=win_name,
                        months=int(n_m),
                        mean_ic=mean_ic,
                        icir=icir,
                        hac_lags=int(lags),
                        hac_t=hac_t,
                        ic_pos_ratio=float(np.mean(arr > 0.0)),
                        ls_spread_mean=float(np.mean(sp_arr)) if len(sp_arr) else float("nan"),
                    )
                )
    return pd.DataFrame(rows)


def audit_reversal_yearly_ic(
    scored: pd.DataFrame,
    warmup_adj: pd.DataFrame,
    signal_dates: pd.DatetimeIndex,
    factors: list[str] | tuple[str, ...],
) -> pd.DataFrame:
    """Compute calendar-year 1m Spearman RankIC and Top-Bottom 20% spread stability."""
    fwd_df = compute_forward_horizon_returns(warmup_adj, signal_dates, horizons=(1,)).get(1)
    if fwd_df is None or fwd_df.empty:
        return pd.DataFrame()
    valid_factors = [f for f in factors if f in scored.columns]
    merged = scored[["date", "code", *valid_factors]].merge(fwd_df, on=["date", "code"], how="inner")
    if merged.empty:
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    for fcol in valid_factors:
        m_rows: list[tuple[int, float, float]] = []
        for dt, grp in merged.groupby("date", sort=True, observed=True):
            xv = grp[fcol].to_numpy(dtype=float)
            yv = grp["fwd_ret"].to_numpy(dtype=float)
            ic_val = _monthly_spearman_ic(xv, yv)
            sp_val = _monthly_top_minus_bot(xv, yv, q=0.20)
            if np.isfinite(ic_val):
                m_rows.append((int(pd.Timestamp(dt).year), ic_val, sp_val))
        if not m_rows:
            continue
        mdf = pd.DataFrame(m_rows, columns=["year", "ic", "spread"])
        for yr, ygrp in mdf.groupby("year", sort=True):
            arr = ygrp["ic"].to_numpy(dtype=float)
            sp_arr = ygrp["spread"].dropna().to_numpy(dtype=float)
            rows.append(
                dict(
                    factor=fcol,
                    year=int(yr),
                    months=int(len(arr)),
                    mean_ic=float(np.mean(arr)),
                    ic_pos_ratio=float(np.mean(arr > 0.0)),
                    ls_spread_mean=float(np.mean(sp_arr)) if len(sp_arr) else float("nan"),
                )
            )
    return pd.DataFrame(rows)


def evaluate_reversal_cooling_verdict(
    *,
    p1_1x_sharpe_hist: float,
    pure_2x_sharpe_hist: float,
    dual_80_20_1x_sharpe_hist: float,
    dual_80_20_1x_dd_hist: float,
    p1_1x_dd_hist: float,
    dual_80_20_2x_sharpe_hist: float,
    p1_2x_sharpe_hist: float,
) -> str:
    """Strictly cap verdict below production promotion due to prior-sample hypothesis origin."""
    pure_survives_2x = bool(np.isfinite(pure_2x_sharpe_hist) and pure_2x_sharpe_hist > 0.0)
    adds_sharpe_or_dd = bool(
        (np.isfinite(dual_80_20_1x_sharpe_hist) and dual_80_20_1x_sharpe_hist > p1_1x_sharpe_hist)
        or (
            np.isfinite(dual_80_20_1x_dd_hist)
            and dual_80_20_1x_dd_hist > p1_1x_dd_hist + 0.01
            and dual_80_20_1x_sharpe_hist >= p1_1x_sharpe_hist - 0.03
        )
    )
    survives_2x_combo = bool(np.isfinite(dual_80_20_2x_sharpe_hist) and dual_80_20_2x_sharpe_hist >= p1_2x_sharpe_hist - 0.03)
    if pure_survives_2x and adds_sharpe_or_dd and survives_2x_combo:
        return "CANDIDATE_PENDING_FUTURE_SEALED_HOLDOUT"
    return "REJECTED_FRICTION_OR_NO_INCREMENT"


def _compute_orthogonality_table(
    scored: pd.DataFrame,
    neutral_ledgers: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    dates_s = pd.to_datetime(scored["date"])
    win_masks = {
        "2020_2025": (dates_s >= "2020-01-01") & (dates_s <= "2025-12-31"),
        "2026_01_09": (dates_s >= "2026-01-01") & (dates_s <= "2026-09-30"),
        "2020_2026": (dates_s >= "2020-01-01") & (dates_s <= "2026-09-30"),
    }
    for win_name, mask in win_masks.items():
        sub = scored.loc[mask]
        if sub.empty:
            continue
        for ccol in ("p1_band_score", *PILLAR1_CONTROL_FACTORS):
            if ccol not in sub.columns:
                continue
            corrs: list[float] = []
            for _, grp in sub.groupby(["date", "band"], observed=True):
                pair = grp[["ts3_rev_cool_core", ccol]].dropna()
                if len(pair) >= 20 and pair["ts3_rev_cool_core"].nunique() > 1 and pair[ccol].nunique() > 1:
                    val = float(pair["ts3_rev_cool_core"].corr(pair[ccol], method="spearman"))
                    if np.isfinite(val):
                        corrs.append(val)
            if corrs:
                rows.append(
                    dict(
                        metric_type="cross_sectional_spearman",
                        window=win_name,
                        pair=f"ts3_rev_cool_core_vs_{ccol}",
                        n_obs=len(corrs),
                        mean_corr=float(np.mean(corrs)),
                        max_abs_corr=float(np.max(np.abs(corrs))),
                    )
                )

    for label, k2 in (
        ("rev_cool_pure_1x", "neutral/rev_cool_pure_1x"),
        ("mf_cool_only_1x", "neutral/mf_cool_only_1x"),
    ):
        if "neutral/pillar1_1x" not in neutral_ledgers or k2 not in neutral_ledgers:
            continue
        df = pd.concat(
            [
                neutral_ledgers["neutral/pillar1_1x"]["returns"].iloc[1:].rename("p1"),
                neutral_ledgers[k2]["returns"].iloc[1:].rename("p2"),
            ],
            axis=1,
        ).dropna()
        if df.empty:
            continue
        r_idx = pd.DatetimeIndex(df.index)
        q10 = float(df["p1"].quantile(0.10))
        r_masks = {
            "2020_2025": (r_idx >= "2020-01-01") & (r_idx <= "2025-12-31"),
            "2026_01_09": (r_idx >= "2026-01-01") & (r_idx <= "2026-09-30"),
            "2020_2026": (r_idx >= "2020-01-01") & (r_idx <= "2026-09-30"),
            "p1_worst_10pct_days": df["p1"] <= q10,
        }
        for w_name, rm in r_masks.items():
            sub_r = df.loc[rm]
            if len(sub_r) >= 10:
                cval = float(sub_r["p1"].corr(sub_r["p2"]))
                rows.append(
                    dict(
                        metric_type="daily_return_pearson",
                        window=w_name,
                        pair=f"neutral_20m:{label}_vs_pillar1_1x",
                        n_obs=len(sub_r),
                        mean_corr=cval,
                        max_abs_corr=abs(cval),
                    )
                )
    return pd.DataFrame(rows)


def run_reversal_cooling_study(
    capital: float = DEFAULT_NEUTRAL_CAPITAL,
    paths: DataPaths | None = None,
) -> Path:
    """Execute sealed TS 3.0 v3.3 standalone hypothesis test for A-share Residual Reversal + Money-Flow Cooling."""
    store = CausalStore(paths)
    ds = store.load_ashare()
    dividends = store.load_dividends()

    ends = ds.calendar[~ds.calendar.to_period("M").duplicated(keep="last")]
    monthly_signals = ends[:-1]

    protocol: dict[str, object] = {
        "track": "equities_reversal_cooling_3_3",
        "hypothesis_origin": "reverse-sign empirical observation from v3.1 (ts3_pillar2_alpha_v31) on already-viewed 2020-2025/2026.01-09 window",
        "promotion_blocked_until_future_sealed_holdout": True,
        "capital": float(capital),
        "bands": list(ALL_BANDS),
        "composite_weights": "equal_1_3_frozen_zero_grid_search",
        "pillar1_control_factors": list(PILLAR1_CONTROL_FACTORS),
        "max_vif_ceiling": 1.5,
        "includes_fifo_dividend_tax": True,
    }

    with ExperimentRun("ts3_reversal_cooling_v33", protocol, paths=store.paths) as run:
        _, base_scored = build_ts2_equity_panel(store, monthly_signals, bands=ALL_BANDS)
        ohlcv_complete = store.load_ashare_complete_ohlcv(sorted(base_scored["code"].unique().tolist()))
        scored = attach_reversal_cooling_scores(
            base_scored,
            ds.warmup_adj,
            ds.indices["000300"]["close"],
            ohlcv_complete,
        )

        # 1) VIF audit across pure reversal/cooling and joint recipes
        vif_df = compute_vif_table(scored, REV_COOL_RECIPES)
        vif_df.to_csv(run.dir / "rev_cool_vif_audit.csv", index=False)
        if not vif_df.empty and float(vif_df["vif"].max()) >= 1.5:
            raise ValueError(f"VIF ceiling (>= 1.5) violated in rev/cool recipes: max={vif_df['vif'].max():.4f}")

        # 2) RankIC, multi-horizon decay & calendar-year stability
        ic_cols = [
            "f_resid_rev_raw",
            "f_resid_rev_ortho",
            "f_cmf_cool_raw",
            "f_cmf_cool_ortho",
            "f_high_pullback_raw",
            "f_high_pullback_ortho",
            "ts3_rev_cool_core",
            "ts3_mf_cool_only",
            "p1_band_score",
        ]
        ic_df = audit_cross_sectional_rank_ic(scored, ds.warmup_adj, ic_cols)
        ic_df.to_csv(run.dir / "rev_cool_ic_audit.csv", index=False)

        decay_cols = [*REV_COOL_ATOMS, "f_resid_rev_raw", "ts3_rev_cool_core", "ts3_mf_cool_only", "p1_band_score"]
        decay_df = audit_reversal_horizon_decay(scored, ds.warmup_adj, monthly_signals, decay_cols, horizons=(1, 2, 3, 6))
        decay_df.to_csv(run.dir / "rev_cool_horizon_decay.csv", index=False)

        yearly_df = audit_reversal_yearly_ic(scored, ds.warmup_adj, monthly_signals, decay_cols)
        yearly_df.to_csv(run.dir / "rev_cool_yearly_ic.csv", index=False)

        # 3) Band-level after-tax FIFO long backtests across friction & turnover controls
        band_specs = [
            ("pillar1_1x", "p1_band_score", 3, 0.06, 1.0),
            ("pillar1_2x", "p1_band_score", 3, 0.06, 2.0),
            ("rev_cool_1x", "ts3_rev_cool_core", 3, 0.06, 1.0),
            ("rev_cool_2x", "ts3_rev_cool_core", 3, 0.06, 2.0),
            ("rev_cool_3x", "ts3_rev_cool_core", 3, 0.06, 3.0),
            ("rev_cool_lowturn_1x", "ts3_rev_cool_core", 4, 0.10, 1.0),
            ("rev_cool_lowturn_2x", "ts3_rev_cool_core", 4, 0.10, 2.0),
            ("mf_cool_only_1x", "ts3_mf_cool_only", 3, 0.06, 1.0),
        ]
        band_ledgers: dict[str, dict[str, pd.DataFrame]] = {spec[0]: {} for spec in band_specs}
        band_turnovers: dict[str, dict[str, float]] = {spec[0]: {} for spec in band_specs}
        orders_list: list[pd.DataFrame] = []

        for spec_name, sc_col, buf_m, hold_b, cm_val in band_specs:
            for band in ALL_BANDS:
                sub = scored[scored["band"] == band]
                use_col = BAND_FLAGSHIP_SCORE[band] if sc_col == "p1_band_score" else sc_col
                plan = build_targets(
                    sub,
                    use_col,
                    monthly_signals,
                    industry_neutral=True,
                    buffer_mult=buf_m,
                    holding_bonus=hold_b,
                    entry_gap_exclude_fraction=0.20,
                    weighting="score_invvol",
                )
                led_pre, ords = replay(ds.panel, plan, capital=DEFAULT_EQUITY_CAPITAL, cost_mult=cm_val)
                audit_holdings(ds.panel, led_pre, ords)
                led_post, _ = audit_fifo_dividend_withholding_tax(ds.panel, led_pre, ords, dividends)
                band_ledgers[spec_name][band] = led_post
                hist_blk = led_post.iloc[1:].loc["2020":"2025"]
                band_turnovers[spec_name][band] = float(hist_blk["turnover"].sum() / 6.0)
                if spec_name in ("pillar1_1x", "rev_cool_1x", "rev_cool_lowturn_1x", "mf_cool_only_1x"):
                    orders_list.append(ords.assign(strategy=f"{band}/{spec_name}"))

        # 4) Equal-weighted 4-band long composites
        long_ledgers: dict[str, pd.DataFrame] = {}
        eq_w = {b: 0.25 for b in ALL_BANDS}
        for spec_name in band_ledgers:
            long_ledgers[f"combo/{spec_name}"] = _blend_daily_ledger(band_ledgers[spec_name], eq_w, DEFAULT_EQUITY_CAPITAL)

        def _mix_bands(k1: str, k2: str, w1: float) -> dict[str, pd.DataFrame]:
            return {
                b: _blend_daily_ledger({"a": band_ledgers[k1][b], "b": band_ledgers[k2][b]}, {"a": w1, "b": 1.0 - w1}, DEFAULT_EQUITY_CAPITAL)
                for b in ALL_BANDS
            }

        dual_maps = {
            "dual_80_20_1x": _mix_bands("pillar1_1x", "rev_cool_1x", 0.80),
            "dual_80_20_2x": _mix_bands("pillar1_2x", "rev_cool_2x", 0.80),
            "dual_70_30_1x": _mix_bands("pillar1_1x", "rev_cool_1x", 0.70),
            "dual_70_30_2x": _mix_bands("pillar1_2x", "rev_cool_2x", 0.70),
            "dual_80_20_lowturn_1x": _mix_bands("pillar1_1x", "rev_cool_lowturn_1x", 0.80),
        }
        for d_name, d_map in dual_maps.items():
            long_ledgers[f"combo/{d_name}"] = _blend_daily_ledger(d_map, eq_w, DEFAULT_EQUITY_CAPITAL)

        friction_rows: list[dict[str, object]] = []
        for l_name, led in long_ledgers.items():
            raw_key = l_name.replace("combo/", "")
            avg_turn = (
                float(np.mean(list(band_turnovers[raw_key].values())))
                if raw_key in band_turnovers
                else float("nan")
            )
            for phase, (p_start, p_end) in ASHARE_PHASES.items():
                blk = led.iloc[1:].loc[p_start:p_end]
                n_m = len(blk.index.to_period("M").unique())
                row = summarize_daily_ledger(blk, n_m, annualize=(phase != "new"))
                row.update(phase=phase, strategy=l_name, months=n_m, mean_band_turnover_year=avg_turn)
                friction_rows.append(row)
        pd.DataFrame(friction_rows).to_csv(run.dir / "rev_cool_friction_stress.csv", index=False)

        # 5) 20M CNY post-tax discrete IC+IM market-neutral lines + lagged CH-3 RF cash yield
        im_close = ds.indices["000852"]["close"]
        ic_close = ds.indices["000905"]["close"]
        neutral_specs = [
            ("neutral/pillar1_1x", band_ledgers["pillar1_1x"]),
            ("neutral/pillar1_2x", band_ledgers["pillar1_2x"]),
            ("neutral/rev_cool_pure_1x", band_ledgers["rev_cool_1x"]),
            ("neutral/rev_cool_pure_2x", band_ledgers["rev_cool_2x"]),
            ("neutral/rev_cool_lowturn_1x", band_ledgers["rev_cool_lowturn_1x"]),
            ("neutral/mf_cool_only_1x", band_ledgers["mf_cool_only_1x"]),
            ("neutral/dual_80_20_1x", dual_maps["dual_80_20_1x"]),
            ("neutral/dual_80_20_2x", dual_maps["dual_80_20_2x"]),
            ("neutral/dual_70_30_1x", dual_maps["dual_70_30_1x"]),
            ("neutral/dual_70_30_2x", dual_maps["dual_70_30_2x"]),
            ("neutral/dual_80_20_lowturn_1x", dual_maps["dual_80_20_lowturn_1x"]),
        ]
        neutral_ledgers: dict[str, pd.DataFrame] = {}
        neutral_rows: list[dict[str, object]] = []
        n_lookup: dict[str, dict[str, object]] = {}

        for n_name, b_map in neutral_specs:
            r_mat = pd.DataFrame({b: b_map[b]["returns"] for b in NEUTRAL_BAND_COLUMNS})
            w_eq = pd.DataFrame(0.25, index=r_mat.index, columns=list(NEUTRAL_BAND_COLUMNS))
            disc_led, d_stats = replay_dynamic_dual_discrete_futures_hedged(
                r_mat,
                w_eq,
                im_close,
                ic_close,
                capital=capital,
                fracture_guard=True,
            )
            enh_led, c_stats = apply_free_margin_cash_yield(disc_led, ds.ch3)
            neutral_ledgers[n_name] = enh_led

            row_m: dict[str, object] = {"strategy": n_name, **d_stats, **c_stats}
            for phase_key, (p_start, p_end) in ASHARE_PHASES.items():
                blk = enh_led.iloc[1:].loc[p_start:p_end]
                n_m = len(blk.index.to_period("M").unique())
                st = summarize_daily_ledger(blk, n_m, annualize=(phase_key != "new"))
                for sk in ("net", "annual", "sharpe", "drawdown", "vol_ann"):
                    if sk in st:
                        row_m[f"{sk}_{phase_key}"] = st[sk]
            neutral_rows.append(row_m)
            n_lookup[n_name] = row_m

        pd.DataFrame(neutral_rows).to_csv(run.dir / "rev_cool_neutral_summary.csv", index=False)

        # 6) Orthogonality table
        ortho_df = _compute_orthogonality_table(scored, neutral_ledgers)
        ortho_df.to_csv(run.dir / "rev_cool_orthogonality.csv", index=False)

        # 7) CH-3 attribution & multiple testing on core neutral + long lines
        selected_ledgers = {
            **{k: long_ledgers[k] for k in ("combo/pillar1_1x", "combo/rev_cool_1x", "combo/rev_cool_2x", "combo/mf_cool_only_1x", "combo/dual_80_20_1x", "combo/dual_70_30_1x")},
            **neutral_ledgers,
        }
        monthly_df = pd.DataFrame(
            {
                k: (1.0 + v["returns"].iloc[1:]).groupby(v.index[1:].to_period("M")).prod() - 1.0
                for k, v in selected_ledgers.items()
            }
        )
        monthly_df.index = monthly_df.index.to_timestamp(how="end").normalize()
        monthly_df.to_csv(run.dir / "monthly.csv")

        ch3_rows = []
        for name in selected_ledgers:
            reg = ch3_regression(monthly_df[name].loc["2020":"2025"], ds.ch3)
            reg["strategy"] = name
            ch3_rows.append(reg)
        pd.DataFrame(ch3_rows).to_csv(run.dir / "ch3_attribution.csv", index=False)

        hist_m = monthly_df.loc["2020":"2025"]
        cols = list(hist_m.columns)
        inf = evaluate_matrix(hist_m[cols].to_numpy(dtype=float))
        inf["names"] = cols

        p1_1x = n_lookup["neutral/pillar1_1x"]
        p1_2x = n_lookup["neutral/pillar1_2x"]
        rc_2x = n_lookup["neutral/rev_cool_pure_2x"]
        d80_1x = n_lookup["neutral/dual_80_20_1x"]
        d80_2x = n_lookup["neutral/dual_80_20_2x"]
        verdict = evaluate_reversal_cooling_verdict(
            p1_1x_sharpe_hist=float(p1_1x["sharpe_history"]),
            pure_2x_sharpe_hist=float(rc_2x["sharpe_history"]),
            dual_80_20_1x_sharpe_hist=float(d80_1x["sharpe_history"]),
            dual_80_20_1x_dd_hist=float(d80_1x["drawdown_history"]),
            p1_1x_dd_hist=float(p1_1x["drawdown_history"]),
            dual_80_20_2x_sharpe_hist=float(d80_2x["sharpe_history"]),
            p1_2x_sharpe_hist=float(p1_2x["sharpe_history"]),
        )
        inf["verdict"] = verdict
        inf["hypothesis_origin"] = "viewed_sample_reverse_sign_from_v31"
        inf["promotion_blocked_until_future_sealed_holdout"] = True
        inf["max_vif"] = float(vif_df["vif"].max()) if not vif_df.empty else 0.0
        inf["p1_1x_sharpe_history"] = float(p1_1x["sharpe_history"])
        inf["pure_1x_sharpe_history"] = float(n_lookup["neutral/rev_cool_pure_1x"]["sharpe_history"])
        inf["pure_2x_sharpe_history"] = float(rc_2x["sharpe_history"])
        inf["dual_80_20_1x_sharpe_history"] = float(d80_1x["sharpe_history"])
        inf["dual_80_20_2x_sharpe_history"] = float(d80_2x["sharpe_history"])
        save_json(run.dir / "tests.json", inf)

        mt_rows = [
            dict(
                strategy=nm,
                mean_month_return=doc["mean"],
                sharpe_month=doc["sharpe_per_period"],
                psr=doc["psr"],
                dsr=doc["dsr"],
                hac_p=doc["hac_p"],
                fdr_by=doc["fdr_by"],
                family_pbo=inf["pbo"],
            )
            for nm, doc in zip(cols, inf["columns"])  # type: ignore[arg-type]
        ]
        pd.DataFrame(mt_rows).to_csv(run.dir / "multiple_testing_audit.csv", index=False)

        daily_frames = [
            v[["equity", "returns", "drawdown", "cash", "turnover", "costs"]]
            .assign(strategy=k)
            .reset_index()
            .rename(columns={"index": "date"})
            for k, v in selected_ledgers.items()
        ]
        pd.concat(daily_frames, ignore_index=True).to_parquet(run.dir / "daily.parquet", index=False)
        pd.concat(orders_list, ignore_index=True).to_parquet(run.dir / "execution_orders.parquet", index=False)
        return run.dir


__all__ = [
    "REV_COOL_ATOMS",
    "REV_COOL_RECIPES",
    "attach_reversal_cooling_scores",
    "audit_reversal_horizon_decay",
    "audit_reversal_yearly_ic",
    "evaluate_reversal_cooling_verdict",
    "run_reversal_cooling_study",
]
