"""Cross-track multi-scale execution feasibility audit (`ts2.cli joint-scale-audit`).

Evaluates total portfolio scales `2M / 5M / 10M / 20M / 50M CNY` across:
- Track A hedge vehicles:
  1. `dual_futures_ic_im`: 200-CNY/pt discrete integer-lot IC+IM futures + lagged CH-3 free-margin cash yield
  2. `etf_short_512100_510500`: 100-unit board-lot broad ETF securities-lending short hedge
- Track B `MULTI/4h/vol_adaptive_core`: scale-dependent slippage interpolation between sealed `1x` and `2x` ledgers
- Cross-track allocators under `RiskGuard`: `hrp` and `inst_market_neutral_core`
"""
from __future__ import annotations

from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun
from ..config import ALL_BANDS, DataPaths
from ..data.ashare import verify_experiment_file
from ..data.store import CausalStore
from ..equities.execution import replay
from ..equities.factors import build_ts2_equity_panel
from ..equities.hedging_reality import (
    audit_fifo_dividend_withholding_tax,
    replay_dual_discrete_futures_hedged,
    replay_etf_short_hedged,
)
from ..equities.neutral_allocator import apply_free_margin_cash_yield
from ..equities.portfolio import build_targets
from ..equities.study import BAND_FLAGSHIP_SCORE
from .guard import replay_guarded_portfolio
from .production_gate import (
    _discover_latest_run_by_version,
    align_24x7_crypto_to_trading_sessions,
    compute_circular_block_bootstrap_tail_risk,
    replay_fixed_budget_guarded_portfolio,
)

JOINT_SCALE_CAPITALS: tuple[float, ...] = (
    2_000_000.0,
    5_000_000.0,
    10_000_000.0,
    20_000_000.0,
    50_000_000.0,
)
DEFAULT_ASHARE_ALLOC_RATIO = 0.70


def crypto_scale_cost_multiplier(crypto_capital_cny: float) -> float:
    """Return bounded `[1.0, 2.0]` execution friction multiplier based on Track B capital scale (CNY)."""
    cap = float(crypto_capital_cny)
    if cap <= 0.0:
        raise ValueError(f"crypto_capital_cny must be positive, got {crypto_capital_cny}")
    if cap <= 3_000_000.0:
        return 1.0
    if cap <= 10_000_000.0:
        return 1.25
    return 1.50


def classify_scale_verdict(vehicle: str, rmse_gap: float, mean_lots: float, sharpe: float) -> str:
    """Classify real-world deployment feasibility for a scale-vehicle combination."""
    if vehicle == "dual_futures_ic_im":
        if mean_lots < 1.5 or rmse_gap > 0.20:
            return "SUBSCALE_HIGH_LOT_ERROR"
        if sharpe > 0.5 and rmse_gap <= 0.12:
            return "RECOMMENDED_FUTURES"
        return "FEASIBLE_FUTURES"
    if rmse_gap <= 0.05 and sharpe > 0.5:
        return "FEASIBLE_ETF_SHORT"
    return "HIGH_BORROW_DRAG"


def replay_dual_etf_short_hedged(
    small_mid_returns: pd.Series,
    mid_large_returns: pd.Series,
    etf_1000_df: pd.DataFrame,
    etf_500_df: pd.DataFrame,
    *,
    capital: float = 2_000_000.0,
    small_mid_weight: float = 0.50,
    equity_alloc: float = 0.80,
    annual_borrow_fee: float = 0.0835,
    fracture_guard: bool = True,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Size-matched dual broad ETF 100-unit board-lot short hedge (512100 CSI1000 + 510500 CSI500)."""
    w_sm = float(small_mid_weight)
    w_ml = 1.0 - w_sm
    leg_sm, st_sm = replay_etf_short_hedged(
        small_mid_returns,
        etf_1000_df,
        capital=capital * w_sm,
        equity_alloc=equity_alloc,
        annual_borrow_fee=annual_borrow_fee,
        fracture_guard=fracture_guard,
    )
    leg_ml, st_ml = replay_etf_short_hedged(
        mid_large_returns,
        etf_500_df,
        capital=capital * w_ml,
        equity_alloc=equity_alloc,
        annual_borrow_fee=annual_borrow_fee,
        fracture_guard=fracture_guard,
    )

    eq = leg_sm["equity"] + leg_ml["equity"]
    rets = eq.pct_change(fill_method=None).fillna(0.0)
    rets.iloc[0] = 0.0
    eq_exact = float(capital) * (1.0 + rets).cumprod()
    dd = eq_exact / eq_exact.cummax() - 1.0
    cash = leg_sm["cash"] + leg_ml["cash"]
    prev_eq = eq_exact.shift(1).bfill()
    turnover = (
        leg_sm["turnover"] * leg_sm["equity"].shift(1).bfill()
        + leg_ml["turnover"] * leg_ml["equity"].shift(1).bfill()
    ) / prev_eq
    turnover.iloc[0] = 0.0

    led = pd.DataFrame(
        {
            "equity": eq_exact,
            "returns": rets,
            "drawdown": dd,
            "cash": cash,
            "turnover": turnover,
            "costs": leg_sm["costs"] + leg_ml["costs"],
        },
        index=eq.index,
    )
    combined_rmse = float(sqrt(0.5 * st_sm["rmse_exposure_gap"] ** 2 + 0.5 * st_ml["rmse_exposure_gap"] ** 2))
    stats = dict(
        capital=float(capital),
        mean_short_lots=float(st_sm["mean_short_lots"] + st_ml["mean_short_lots"]),
        rmse_exposure_gap=combined_rmse,
        max_abs_exposure_gap=float(max(st_sm["max_abs_exposure_gap"], st_ml["max_abs_exposure_gap"])),
        peak_margin_utilization=float(max(st_sm.get("peak_margin_utilization", 0.0), st_ml.get("peak_margin_utilization", 0.0))),
        margin_capped_rebalances=0,
        total_rebalances=int(st_sm.get("total_rebalances", 0)),
    )
    return led, stats


def _extract_crypto_daily_returns(rob_daily: pd.DataFrame, strategy_key: str) -> pd.Series:
    sub = rob_daily[rob_daily["strategy"] == strategy_key].copy()
    if sub.empty:
        raise KeyError(f"strategy {strategy_key!r} not found in robustness daily.parquet")
    sub["day"] = pd.to_datetime(sub["time"], unit="s", utc=True).dt.tz_localize(None).dt.normalize()
    s = sub.groupby("day")["returns"].apply(lambda x: float(np.prod(1.0 + x.to_numpy(dtype=float)) - 1.0)).sort_index()
    return s


def _summarize_active_joint(led: pd.DataFrame, n_boot: int, periods_per_year: float = 242.0) -> dict[str, float]:
    act = led.iloc[60:] if len(led) > 80 else led.iloc[1:]
    r = act["returns"].to_numpy(dtype=float)
    wealth = np.cumprod(1.0 + r)
    n_years = len(r) / periods_per_year
    ann_ret = float(wealth[-1] ** (1.0 / max(n_years, 1e-9)) - 1.0)
    sd = float(np.std(r, ddof=1))
    sharpe = float(np.mean(r) / sd * sqrt(periods_per_year)) if sd > 1e-12 else 0.0
    pk = np.maximum.accumulate(np.maximum(wealth, 1.0))
    max_dd = float(np.min(wealth / pk - 1.0))
    calmar = float(ann_ret / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0
    tot_costs = float(led["costs"].sum()) if "costs" in led.columns else 0.0
    tail = compute_circular_block_bootstrap_tail_risk(
        r,
        periods_per_year=periods_per_year,
        n_boot=n_boot,
        seed=20260220,
    )
    return dict(
        annual_return=ann_ret,
        sharpe=sharpe,
        max_drawdown=max_dd,
        calmar=calmar,
        total_costs_cny=tot_costs,
        daily_cvar99_loss=float(tail["daily_cvar99_loss"]),
        prob_annual_loss=float(tail["prob_annual_loss"]),
        prob_dd_exceed_5pct=float(tail["prob_dd_exceed_5pct"]),
    )


def run_joint_scale_audit_study(
    paths: DataPaths | None = None,
    *,
    capitals: tuple[float, ...] = JOINT_SCALE_CAPITALS,
    robustness_exp_dir: Path | None = None,
    equities_exp_dir: Path | None = None,
    n_boot: int = 2000,
) -> Path:
    """Execute sealed TS2 v2.20 cross-track multi-scale feasibility & hedge-vehicle audit."""
    store = CausalStore(paths)
    rob_dir = robustness_exp_dir or _discover_latest_run_by_version(store.paths.experiments_root, "ts2_intraday_robustness_v23")
    eq_dir = equities_exp_dir or _discover_latest_run_by_version(store.paths.experiments_root, "ts2_equities_flagship_v20")

    protocol = {
        "track": "cross_track_joint_scale_audit_2_20",
        "capitals_cny": [float(c) for c in capitals],
        "ashare_alloc_ratio": DEFAULT_ASHARE_ALLOC_RATIO,
        "vehicles": ["dual_futures_ic_im", "etf_short_512100_510500"],
        "allocators": ["hrp", "inst_market_neutral_core"],
        "robustness_exp": rob_dir.name,
        "equities_exp": eq_dir.name,
        "n_boot": int(n_boot),
    }

    with ExperimentRun("ts2_joint_scale_audit_v220", protocol, paths=store.paths) as run:
        # 1) Load sealed Track B & Track A overlay series
        rob_daily = pd.read_parquet(verify_experiment_file(rob_dir, "daily.parquet"))
        c_multi_1x = _extract_crypto_daily_returns(rob_daily, "MULTI/4h/vol_adaptive_core/cost_1x")
        c_multi_2x = _extract_crypto_daily_returns(rob_daily, "MULTI/4h/vol_adaptive_core/cost_2x")
        c_eth_carry = _extract_crypto_daily_returns(rob_daily, "ETHUSDT/4h/funding_carry_8h/cost_1x")

        eq_daily = pd.read_parquet(verify_experiment_file(eq_dir, "daily.parquet"))
        eq_piv = eq_daily.pivot(index="date", columns="strategy", values="returns").sort_index()
        eq_piv.index = pd.to_datetime(eq_piv.index).normalize()
        eq_asym = eq_piv["overlay/all4_asym_downvol"].astype(float)

        # 2) Build A-share panel & monthly band targets ONCE, reuse across all 5 capital scales
        ds = store.load_ashare()
        dividends = store.load_dividends()
        etfs = store.load_etfs()
        ends = ds.calendar[~ds.calendar.to_period("M").duplicated(keep="last")]
        monthly_signals = ends[:-1]
        _, scored = build_ts2_equity_panel(store, monthly_signals, bands=ALL_BANDS)
        im_close = ds.indices["000852"]["close"].astype(float)
        ic_close = ds.indices["000905"]["close"].astype(float)

        band_targets: dict[str, pd.DataFrame] = {}
        for band in ALL_BANDS:
            sub = scored[scored["band"] == band]
            is_small = band == "20-50"
            band_targets[band] = build_targets(
                sub,
                BAND_FLAGSHIP_SCORE[band],
                monthly_signals,
                industry_neutral=True,
                buffer_mult=2 if is_small else 3,
                holding_bonus=0.0 if is_small else 0.06,
                entry_gap_exclude_fraction=0.20,
                weighting="equal" if is_small else "score_invvol",
            )

        # Determine true overlap trading window between A-share and 16m crypto archive
        c_start = c_multi_1x.index.min()
        c_end = c_multi_1x.index.max()
        overlap_dates = eq_asym.index[(eq_asym.index >= c_start) & (eq_asym.index <= c_end)]

        summary_rows: list[dict[str, object]] = []
        plot_frames: list[pd.DataFrame] = []

        for cap in capitals:
            cap_f = float(cap)
            cap_m = int(round(cap_f / 1e6))
            ashare_cap = cap_f * DEFAULT_ASHARE_ALLOC_RATIO
            band_cap = ashare_cap / 4.0
            crypto_cap = cap_f * (1.0 - DEFAULT_ASHARE_ALLOC_RATIO)
            c_mult = crypto_scale_cost_multiplier(crypto_cap)

            band_rets: dict[str, pd.Series] = {}
            for band in ALL_BANDS:
                led_b, ord_b = replay(ds.panel, band_targets[band], capital=band_cap, cost_mult=1.0)
                after_b, _ = audit_fifo_dividend_withholding_tax(ds.panel, led_b, ord_b, dividends)
                band_rets[band] = after_b["returns"].astype(float)

            sm_ret = 0.5 * (band_rets["20-50"] + band_rets["50-100"])
            ml_ret = 0.5 * (band_rets["100-200"] + band_rets["200-500"])

            fut_led, fut_st = replay_dual_discrete_futures_hedged(
                sm_ret, ml_ret, im_close, ic_close, capital=ashare_cap
            )
            fut_rf_led, _ = apply_free_margin_cash_yield(fut_led, ds.ch3)

            etf_led, etf_st = replay_dual_etf_short_hedged(
                sm_ret, ml_ret, etfs["512100"], etfs["510500"], capital=ashare_cap
            )

            c_multi_scaled = (2.0 - c_mult) * c_multi_1x + (c_mult - 1.0) * c_multi_2x
            c_multi_aligned = align_24x7_crypto_to_trading_sessions(c_multi_scaled, overlap_dates)
            c_carry_aligned = align_24x7_crypto_to_trading_sessions(c_eth_carry, overlap_dates)
            eq_asym_ov = eq_asym.reindex(overlap_dates).fillna(0.0)

            vehicles_map = [
                ("dual_futures_ic_im", fut_rf_led["returns"].reindex(overlap_dates).fillna(0.0), fut_st),
                ("etf_short_512100_510500", etf_led["returns"].reindex(overlap_dates).fillna(0.0), etf_st),
            ]

            for v_name, eq_neu_ov, v_st in vehicles_map:
                mat = pd.DataFrame(
                    {
                        "eq_neutral_leg": eq_neu_ov,
                        "eq_asym_overlay": eq_asym_ov,
                        "crypto_multi_scaled": c_multi_aligned,
                        "crypto_eth_carry": c_carry_aligned,
                    },
                    index=overlap_dates,
                )

                led_hrp, _ = replay_guarded_portfolio(
                    mat,
                    method="hrp",
                    lookback=60,
                    rebalance_every=20,
                    periods_per_year=242.0,
                    max_sleeve_weight=0.45,
                    max_tail_cvar=0.025,
                    max_drawdown_stop=0.15,
                    capital=cap_f,
                )
                led_inst, _ = replay_fixed_budget_guarded_portfolio(
                    mat,
                    {"eq_neutral_leg": 0.70, "crypto_multi_scaled": 0.30},
                    lookback=60,
                    rebalance_every=20,
                    periods_per_year=242.0,
                    max_sleeve_weight=0.45,
                    max_tail_cvar=0.025,
                    max_drawdown_stop=0.15,
                    capital=cap_f,
                )

                for alloc_name, j_led in (("hrp", led_hrp), ("inst_market_neutral_core", led_inst)):
                    st_j = _summarize_active_joint(j_led, n_boot=n_boot)
                    verdict = classify_scale_verdict(
                        v_name,
                        float(v_st["rmse_exposure_gap"]),
                        float(v_st["mean_short_lots"]),
                        st_j["sharpe"],
                    )
                    summary_rows.append(
                        dict(
                            capital_cny=cap_f,
                            capital_label=f"{cap_m}M",
                            vehicle=v_name,
                            allocator=alloc_name,
                            crypto_cost_mult=c_mult,
                            mean_short_lots=float(v_st["mean_short_lots"]),
                            rmse_exposure_gap=float(v_st["rmse_exposure_gap"]),
                            max_abs_exposure_gap=float(v_st["max_abs_exposure_gap"]),
                            margin_capped_rebalances=int(v_st["margin_capped_rebalances"]),
                            verdict=verdict,
                            **st_j,
                        )
                    )

                if v_name == "dual_futures_ic_im":
                    df_p = led_hrp.reset_index().rename(columns={"index": "date"})
                    if "date" not in df_p.columns:
                        df_p = df_p.rename(columns={df_p.columns[0]: "date"})
                    plot_frames.append(df_p.assign(strategy=f"hrp/futures/{cap_m}M"))
                elif cap_m == 2:
                    df_p = led_hrp.reset_index().rename(columns={"index": "date"})
                    if "date" not in df_p.columns:
                        df_p = df_p.rename(columns={df_p.columns[0]: "date"})
                    plot_frames.append(df_p.assign(strategy="hrp/etf_short/2M"))

        sum_df = pd.DataFrame(summary_rows)
        sum_df.to_csv(run.dir / "joint_scale_summary.csv", index=False)

        # Build concise 5-row vehicle comparison at HRP level
        cmp_rows: list[dict[str, object]] = []
        hrp_df = sum_df[sum_df["allocator"] == "hrp"]
        for cap in capitals:
            cap_f = float(cap)
            cap_m = int(round(cap_f / 1e6))
            r_fut = hrp_df[(hrp_df["capital_cny"] == cap_f) & (hrp_df["vehicle"] == "dual_futures_ic_im")].iloc[0]
            r_etf = hrp_df[(hrp_df["capital_cny"] == cap_f) & (hrp_df["vehicle"] == "etf_short_512100_510500")].iloc[0]
            fut_viable = str(r_fut["verdict"]) != "SUBSCALE_HIGH_LOT_ERROR"
            rec_vehicle = (
                "dual_futures_ic_im"
                if (fut_viable and float(r_fut["sharpe"]) >= float(r_etf["sharpe"]))
                else "etf_short_512100_510500"
            )
            cmp_rows.append(
                dict(
                    capital_cny=cap_f,
                    capital_label=f"{cap_m}M",
                    crypto_cost_mult=float(r_fut["crypto_cost_mult"]),
                    futures_sharpe=float(r_fut["sharpe"]),
                    futures_annual=float(r_fut["annual_return"]),
                    futures_max_dd=float(r_fut["max_drawdown"]),
                    futures_mean_lots=float(r_fut["mean_short_lots"]),
                    futures_rmse_gap=float(r_fut["rmse_exposure_gap"]),
                    futures_verdict=str(r_fut["verdict"]),
                    etf_sharpe=float(r_etf["sharpe"]),
                    etf_annual=float(r_etf["annual_return"]),
                    etf_max_dd=float(r_etf["max_drawdown"]),
                    etf_rmse_gap=float(r_etf["rmse_exposure_gap"]),
                    sharpe_diff_fut_minus_etf=float(r_fut["sharpe"]) - float(r_etf["sharpe"]),
                    recommended_vehicle=rec_vehicle,
                )
            )
        pd.DataFrame(cmp_rows).to_csv(run.dir / "scale_vehicle_comparison.csv", index=False)

        daily_out = pd.concat(plot_frames, ignore_index=True)
        keep_cols = ["date", "equity", "returns", "drawdown", "cash", "turnover", "costs", "strategy"]
        daily_out[[c for c in keep_cols if c in daily_out.columns]].to_parquet(run.dir / "daily.parquet", index=False)
        return run.dir


__all__ = [
    "DEFAULT_ASHARE_ALLOC_RATIO",
    "JOINT_SCALE_CAPITALS",
    "classify_scale_verdict",
    "crypto_scale_cost_multiplier",
    "replay_dual_etf_short_hedged",
    "run_joint_scale_audit_study",
]
