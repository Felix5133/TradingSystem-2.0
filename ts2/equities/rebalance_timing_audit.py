"""A-share intra-month 4-tranche rebalance timing-luck & execution-lag decay audit (`ts2.cli rebalance-timing-audit`).

Quantifies:
1. Timing-luck invariance across 4 staggered monthly rebalance tranches:
   - `tranche_m_end` (last trading day of month)
   - `tranche_d05` (5th trading day of month)
   - `tranche_d10` (10th trading day of month)
   - `tranche_d15` (15th trading day of month)
   plus equal-weight 4-way staggered blend `tranche_4way_blend`.
2. Signal-to-fill execution lag decay on `tranche_m_end`:
   - `T+1` (`extra_lag=0`), `T+2` (`extra_lag=1`), `T+3` (`extra_lag=2`), `T+5` (`extra_lag=4`).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun
from ..config import ALL_BANDS, DataPaths
from ..data.ashare import load_cash_dividends
from ..data.store import CausalStore
from .execution import audit_holdings, replay
from .factors import build_ts2_equity_panel
from .hedging_reality import audit_fifo_dividend_withholding_tax, replay_dual_discrete_futures_hedged
from .neutral_allocator import apply_free_margin_cash_yield
from .portfolio import build_targets
from .study import BAND_FLAGSHIP_SCORE
from .turnover_frontier import summarize_frontier_curve

TRANCHE_SPECS: tuple[tuple[str, int], ...] = (
    ("tranche_m_end", -1),
    ("tranche_d05", 4),
    ("tranche_d10", 9),
    ("tranche_d15", 14),
)

EXEC_LAG_DAYS: tuple[int, ...] = (0, 1, 2, 4)


def select_monthly_tranche_dates(calendar: pd.DatetimeIndex, day_offset: int) -> pd.DatetimeIndex:
    """Select one trading date per calendar month by 0-based offset (`-1` = month-end), dropping final session."""
    cal = pd.DatetimeIndex(calendar).sort_values()
    if len(cal) < 2:
        raise ValueError("calendar must contain at least 2 trading sessions")
    last_allowed = cal[-2]
    chosen: list[pd.Timestamp] = []
    periods = cal.to_period("M")
    for p in periods.unique():
        m_dates = cal[periods == p]
        if day_offset < 0:
            dt = m_dates[-1]
        else:
            pos = min(int(day_offset), len(m_dates) - 1)
            dt = m_dates[pos]
        if dt <= last_allowed:
            chosen.append(pd.Timestamp(dt).normalize())
    return pd.DatetimeIndex(sorted(set(chosen)))


def shift_plan_signal_dates(
    plan: dict[pd.Timestamp, dict[str, float]],
    calendar: pd.DatetimeIndex,
    extra_lag: int,
) -> dict[pd.Timestamp, dict[str, float]]:
    """Shift each signal date forward by `extra_lag` trading sessions, dropping out-of-range tail signals."""
    lag = int(extra_lag)
    if lag < 0:
        raise ValueError(f"extra_lag must be non-negative, got {extra_lag}")
    if lag == 0:
        return dict(plan)

    cal = pd.DatetimeIndex(calendar).sort_values()
    max_sig_pos = len(cal) - 2  # leave >= 1 session for T+1 execution
    pos_map = {pd.Timestamp(d).normalize(): i for i, d in enumerate(cal)}
    shifted: dict[pd.Timestamp, dict[str, float]] = {}

    for sig_dt in sorted(plan.keys()):
        norm_dt = pd.Timestamp(sig_dt).normalize()
        if norm_dt not in pos_map:
            continue
        new_pos = pos_map[norm_dt] + lag
        if new_pos > max_sig_pos:
            continue
        new_dt = pd.Timestamp(cal[new_pos]).normalize()
        if new_dt in shifted:
            raise ValueError(f"shifted signal date collision at {new_dt.date()}")
        shifted[new_dt] = plan[sig_dt]
    return shifted


def blend_tranche_ledgers(ledgers: list[pd.DataFrame], capital: float) -> pd.DataFrame:
    """Equal-weight daily return blend across staggered rebalance tranche ledgers."""
    if not ledgers:
        raise ValueError("ledgers list cannot be empty")
    ret_df = pd.concat([led["returns"].astype(float) for led in ledgers], axis=1)
    r_blend = ret_df.mean(axis=1).fillna(0.0)
    r_blend.iloc[0] = 0.0
    eq = float(capital) * (1.0 + r_blend).cumprod()
    dd = eq / eq.cummax().clip(lower=float(capital)) - 1.0
    to = pd.concat([led["turnover"].astype(float) for led in ledgers], axis=1).mean(axis=1).fillna(0.0)
    cs = pd.concat([led["costs"].astype(float) for led in ledgers], axis=1).mean(axis=1).fillna(0.0)
    cash = pd.concat([led["cash"].astype(float) for led in ledgers], axis=1).mean(axis=1).fillna(0.0)
    return pd.DataFrame(
        {"equity": eq, "returns": r_blend, "drawdown": dd, "cash": cash, "turnover": to, "costs": cs},
        index=r_blend.index,
    )


def _replay_plans_to_lines(
    ds_panel: pd.DataFrame,
    plan_by_band: dict[str, dict[pd.Timestamp, dict[str, float]]],
    dividends: pd.DataFrame,
    im_close: pd.Series,
    ic_close: pd.Series,
    ch3: pd.DataFrame,
    capital: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    band_leds: dict[str, pd.DataFrame] = {}
    for band in ALL_BANDS:
        led_pre, ords = replay(ds_panel, plan_by_band[band], capital=float(capital), cost_mult=1.0)
        audit_holdings(ds_panel, led_pre, ords)
        led_post, _ = audit_fifo_dividend_withholding_tax(ds_panel, led_pre, ords, dividends)
        band_leds[band] = led_post

    l_ret = pd.concat([band_leds[b]["returns"] for b in ALL_BANDS], axis=1).mean(axis=1)
    l_ret.iloc[0] = 0.0
    l_eq = float(capital) * (1.0 + l_ret).cumprod()
    l_dd = l_eq / l_eq.cummax().clip(lower=float(capital)) - 1.0
    l_to = pd.concat([band_leds[b]["turnover"] for b in ALL_BANDS], axis=1).mean(axis=1)
    l_cost = sum(band_leds[b]["costs"] for b in ALL_BANDS)
    l_led = pd.DataFrame(
        {"equity": l_eq, "returns": l_ret, "drawdown": l_dd, "cash": 0.0, "turnover": l_to, "costs": l_cost},
        index=l_ret.index,
    )

    sm_ret = 0.5 * (band_leds["20-50"]["returns"] + band_leds["50-100"]["returns"])
    ml_ret = 0.5 * (band_leds["100-200"]["returns"] + band_leds["200-500"]["returns"])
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
    n_rf_led, _ = apply_free_margin_cash_yield(n_led, ch3)
    n_rf_led = n_rf_led.copy()
    n_rf_led.iloc[0, n_rf_led.columns.get_loc("returns")] = 0.0
    n_rf_led["equity"] = float(capital) * (1.0 + n_rf_led["returns"]).cumprod()
    n_rf_led["drawdown"] = n_rf_led["equity"] / n_rf_led["equity"].cummax().clip(lower=float(capital)) - 1.0
    n_rf_led["cash"] = n_rf_led["cash"].clip(lower=0.0)
    n_rf_led["turnover"] = l_to.reindex(n_rf_led.index).fillna(0.0) * 0.80
    n_rf_led["costs"] = n_led["costs"]
    return l_led, n_rf_led[["equity", "returns", "drawdown", "cash", "turnover", "costs"]]


def run_rebalance_timing_audit_study(
    paths: DataPaths | None = None,
    *,
    capital: float = 20_000_000.0,
) -> Path:
    """Execute sealed TS2 v2.17 A-share rebalance timing-luck & execution-lag decay audit."""
    store = CausalStore(paths)
    ds = store.load_ashare()
    dividends = load_cash_dividends(store.paths)

    tranche_dates = {
        name: select_monthly_tranche_dates(ds.calendar, offset)
        for name, offset in TRANCHE_SPECS
    }
    union_signals = pd.DatetimeIndex(sorted({d for idx in tranche_dates.values() for d in idx}))

    protocol = {
        "track": "equities_rebalance_timing_2_17",
        "capital_cny": float(capital),
        "tranches": [name for name, _ in TRANCHE_SPECS],
        "exec_extra_lags": list(EXEC_LAG_DAYS),
        "unique_signal_dates": int(len(union_signals)),
    }

    with ExperimentRun("ts2_rebalance_timing_v217", protocol, paths=store.paths) as run:
        _, scored_union = build_ts2_equity_panel(store, union_signals, bands=ALL_BANDS)
        im_close = ds.indices["000852"]["close"].reindex(ds.calendar).ffill()
        ic_close = ds.indices["000905"]["close"].reindex(ds.calendar).ffill()

        tranche_long_leds: dict[str, pd.DataFrame] = {}
        tranche_neu_leds: dict[str, pd.DataFrame] = {}
        mend_plans: dict[str, dict[pd.Timestamp, dict[str, float]]] = {}
        daily_frames: list[pd.DataFrame] = []

        # Experiment A: 4 staggered intra-month rebalance tranches
        for t_name, _ in TRANCHE_SPECS:
            t_sigs = tranche_dates[t_name]
            sub_scored = scored_union[scored_union["date"].isin(t_sigs)]
            plan_by_band: dict[str, dict[pd.Timestamp, dict[str, float]]] = {}
            for band in ALL_BANDS:
                is_small = band == "20-50"
                plan_by_band[band] = build_targets(
                    sub_scored[sub_scored["band"] == band],
                    BAND_FLAGSHIP_SCORE[band],
                    t_sigs,
                    industry_neutral=True,
                    target_n=30,
                    buffer_mult=3,
                    holding_bonus=0.0 if is_small else 0.06,
                    entry_gap_exclude_fraction=0.20,
                    weighting="equal" if is_small else "score_invvol",
                    max_weight=0.05,
                )
            if t_name == "tranche_m_end":
                mend_plans = plan_by_band
            l_led, n_led = _replay_plans_to_lines(
                ds.panel, plan_by_band, dividends, im_close, ic_close, ds.ch3, float(capital)
            )
            tranche_long_leds[t_name] = l_led
            tranche_neu_leds[t_name] = n_led
            daily_frames.append(l_led.assign(strategy=f"all4_long/{t_name}").reset_index().rename(columns={"index": "date"}))
            daily_frames.append(n_led.assign(strategy=f"neutral_dual_20m/{t_name}").reset_index().rename(columns={"index": "date"}))

        blend_long = blend_tranche_ledgers([tranche_long_leds[n] for n, _ in TRANCHE_SPECS], float(capital))
        blend_neu = blend_tranche_ledgers([tranche_neu_leds[n] for n, _ in TRANCHE_SPECS], float(capital))
        tranche_long_leds["tranche_4way_blend"] = blend_long
        tranche_neu_leds["tranche_4way_blend"] = blend_neu
        daily_frames.append(blend_long.assign(strategy="all4_long/tranche_4way_blend").reset_index().rename(columns={"index": "date"}))
        daily_frames.append(blend_neu.assign(strategy="neutral_dual_20m/tranche_4way_blend").reset_index().rename(columns={"index": "date"}))

        timing_rows: list[dict[str, object]] = []
        for p_line, led_map in (("all4_long", tranche_long_leds), ("neutral_dual_20m", tranche_neu_leds)):
            b_led = led_map["tranche_m_end"]
            b_25 = summarize_frontier_curve(b_led, window_start="2020-01-01", window_end="2025-12-31")
            b_ret_25 = b_led["returns"].loc["2020-01-01":"2025-12-31"]
            for t_name in [n for n, _ in TRANCHE_SPECS] + ["tranche_4way_blend"]:
                cur_led = led_map[t_name]
                s25 = summarize_frontier_curve(cur_led, window_start="2020-01-01", window_end="2025-12-31")
                s26 = summarize_frontier_curve(cur_led, window_start="2026-01-01", window_end="2026-09-30")
                corr_v = float(b_ret_25.corr(cur_led["returns"].loc["2020-01-01":"2025-12-31"]))
                sr_ret = float(s25["sharpe"] / b_25["sharpe"]) if abs(b_25["sharpe"]) > 1e-9 else float("nan")
                timing_rows.append(
                    dict(
                        portfolio_line=p_line,
                        tranche=t_name,
                        annual_2020_2025=s25["annual"],
                        sharpe_2020_2025=s25["sharpe"],
                        max_dd_2020_2025=s25["max_drawdown"],
                        turnover_yr_2020_2025=s25["turnover_year"],
                        annual_diff_bps_vs_mend=(s25["annual"] - b_25["annual"]) * 10_000.0,
                        sharpe_retention_vs_mend=sr_ret,
                        daily_corr_vs_mend=corr_v,
                        net_2026=s26["net"],
                    )
                )
        pd.DataFrame(timing_rows).to_csv(run.dir / "rebalance_tranche_timing.csv", index=False)

        # Experiment B: Execution lag decay (T+1, T+2, T+3, T+5) on month-end signals
        lag_rows: list[dict[str, object]] = []
        base_lag_25: dict[str, dict[str, float]] = {}
        for extra_lag in EXEC_LAG_DAYS:
            delay_lbl = f"T+{extra_lag + 1}"
            if extra_lag == 0:
                l_led = tranche_long_leds["tranche_m_end"]
                n_led = tranche_neu_leds["tranche_m_end"]
            else:
                shifted_plans = {
                    band: shift_plan_signal_dates(mend_plans[band], ds.calendar, extra_lag)
                    for band in ALL_BANDS
                }
                l_led, n_led = _replay_plans_to_lines(
                    ds.panel, shifted_plans, dividends, im_close, ic_close, ds.ch3, float(capital)
                )
                if extra_lag == 4:
                    daily_frames.append(l_led.assign(strategy="all4_long/lag_t5").reset_index().rename(columns={"index": "date"}))
                    daily_frames.append(n_led.assign(strategy="neutral_dual_20m/lag_t5").reset_index().rename(columns={"index": "date"}))

            for p_line, led in (("all4_long", l_led), ("neutral_dual_20m", n_led)):
                s25 = summarize_frontier_curve(led, window_start="2020-01-01", window_end="2025-12-31")
                s26 = summarize_frontier_curve(led, window_start="2026-01-01", window_end="2026-09-30")
                if extra_lag == 0:
                    base_lag_25[p_line] = s25
                b_s = base_lag_25[p_line]
                sr_ret = float(s25["sharpe"] / b_s["sharpe"]) if abs(b_s["sharpe"]) > 1e-9 else float("nan")
                lag_rows.append(
                    dict(
                        portfolio_line=p_line,
                        extra_lag_days=int(extra_lag),
                        total_exec_delay_label=delay_lbl,
                        annual_2020_2025=s25["annual"],
                        sharpe_2020_2025=s25["sharpe"],
                        max_dd_2020_2025=s25["max_drawdown"],
                        annual_diff_bps_vs_t1=(s25["annual"] - b_s["annual"]) * 10_000.0,
                        sharpe_retention_vs_t1=sr_ret,
                        net_2026=s26["net"],
                    )
                )
        pd.DataFrame(lag_rows).to_csv(run.dir / "execution_lag_decay.csv", index=False)
        pd.concat(daily_frames, ignore_index=True).to_parquet(run.dir / "daily.parquet", index=False)
        return run.dir


__all__ = [
    "EXEC_LAG_DAYS",
    "TRANCHE_SPECS",
    "blend_tranche_ledgers",
    "run_rebalance_timing_audit_study",
    "select_monthly_tranche_dates",
    "shift_plan_signal_dates",
]
