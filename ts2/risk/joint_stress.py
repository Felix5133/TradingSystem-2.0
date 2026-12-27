"""Cross-track correlation->1 & tail-synchronization stress audit for `RiskGuard` (`ts2.cli joint-stress-audit`).

Deterministically stresses the audited 7-sleeve Track A (post-tax A-share) + Track B (weekend-compounded crypto)
return matrix across 5 regimes (`baseline_empirical`, `corr_shock_05`, `corr_shock_08`, `tail_sync_crisis`,
`vol_spike_2x_corr_07`), comparing unprotected allocation against `apply_hard_risk_guard`.
Zero randomness is used so `--replica` runs are bit-for-bit identical.
"""
from __future__ import annotations

from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun
from ..config import DataPaths
from .allocator import allocate_sleeves
from .guard import replay_guarded_portfolio
from .production_gate import (
    INSTITUTIONAL_BUDGET_METHODS,
    _discover_latest_run_by_version,
    _empirical_var_cvar_loss,
    build_production_sleeve_matrices,
    replay_fixed_budget_guarded_portfolio,
)

STRESS_SCENARIOS: tuple[str, ...] = (
    "baseline_empirical",
    "corr_shock_05",
    "corr_shock_08",
    "tail_sync_crisis",
    "vol_spike_2x_corr_07",
)

STRESS_METHODS: tuple[str, ...] = (
    "hrp",
    "inst_market_neutral_core",
    "inst_balanced_all_weather",
)


def compute_mean_cross_track_corr(returns_df: pd.DataFrame) -> float:
    """Compute average pairwise Pearson correlation between `eq_` and `crypto_` sleeves."""
    if returns_df.shape[1] < 2 or len(returns_df) < 3:
        return 0.0
    corr_mat = returns_df.corr().to_numpy(dtype=float)
    cols = list(returns_df.columns)
    eq_idx = [i for i, c in enumerate(cols) if str(c).startswith("eq_")]
    cr_idx = [i for i, c in enumerate(cols) if str(c).startswith("crypto_")]
    vals: list[float] = []
    if eq_idx and cr_idx:
        for i in eq_idx:
            for j in cr_idx:
                v = float(corr_mat[i, j])
                if np.isfinite(v):
                    vals.append(v)
    else:
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                v = float(corr_mat[i, j])
                if np.isfinite(v):
                    vals.append(v)
    return float(np.mean(vals)) if vals else 0.0


def _mix_common_factor(
    base_returns: pd.DataFrame,
    rho: float,
    vol_mult: float = 1.0,
) -> pd.DataFrame:
    arr = base_returns.to_numpy(dtype=float, copy=True)
    mu = np.mean(arr, axis=0)
    sd_raw = np.std(arr, axis=0, ddof=1)
    sd = np.maximum(sd_raw, 1e-8)
    z = (arr - mu) / sd

    z_common_raw = np.mean(z, axis=1, keepdims=True)
    z_common_sd = max(float(np.std(z_common_raw, ddof=1)), 1e-8)
    z_common = (z_common_raw - np.mean(z_common_raw)) / z_common_sd

    w_self = sqrt(max(0.0, 1.0 - float(rho)))
    w_comm = sqrt(max(0.0, float(rho)))
    z_mix = w_self * z + w_comm * z_common

    z_mix_mu = np.mean(z_mix, axis=0)
    z_mix_sd = np.maximum(np.std(z_mix, axis=0, ddof=1), 1e-8)
    z_mix_norm = (z_mix - z_mix_mu) / z_mix_sd

    stressed = np.clip(mu + float(vol_mult) * sd * z_mix_norm, -0.95, None)
    return pd.DataFrame(stressed, index=base_returns.index.copy(), columns=base_returns.columns.copy())


def build_corr_stress_matrices(base_returns: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build deterministic correlation-shock, tail-synchronization, and vol-spike return matrices."""
    if base_returns.empty or base_returns.shape[1] < 2:
        raise ValueError("base_returns must be non-empty with at least 2 sleeves")

    base_clean = base_returns.astype(float).copy()
    arr = base_clean.to_numpy(dtype=float, copy=True)
    sd = np.maximum(np.std(arr, axis=0, ddof=1), 1e-8)

    # Tail-synchronization crisis: worst 5% sessions post-warmup suffer simultaneous -2*sigma crash
    n_total = len(arr)
    start_idx = 60 if n_total > 65 else 0
    eq_avg_post = np.mean(arr[start_idx:], axis=1)
    n_crash = max(5, int(0.05 * n_total))
    n_crash = min(n_crash, len(eq_avg_post))
    worst_rel = np.argsort(eq_avg_post, kind="mergesort")[:n_crash]
    crash_abs = worst_rel + start_idx

    tail_arr = arr.copy()
    shock_floor = -2.0 * sd
    tail_arr[crash_abs, :] = np.minimum(tail_arr[crash_abs, :], shock_floor[None, :])
    tail_arr = np.clip(tail_arr, -0.95, None)

    return {
        "baseline_empirical": base_clean,
        "corr_shock_05": _mix_common_factor(base_clean, rho=0.50, vol_mult=1.0),
        "corr_shock_08": _mix_common_factor(base_clean, rho=0.80, vol_mult=1.0),
        "tail_sync_crisis": pd.DataFrame(tail_arr, index=base_clean.index.copy(), columns=base_clean.columns.copy()),
        "vol_spike_2x_corr_07": _mix_common_factor(base_clean, rho=0.70, vol_mult=2.0),
    }


def replay_unprotected_portfolio(
    sleeve_returns: pd.DataFrame,
    *,
    method: str,
    lookback: int = 60,
    rebalance_every: int = 20,
    max_sleeve_weight: float = 0.35,
    transfer_fee_bps: float = 2.0,
    capital: float = 1_000_000.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Causal portfolio replay WITHOUT `apply_hard_risk_guard` (control group for stress comparison)."""
    if sleeve_returns.empty or len(sleeve_returns) <= lookback + 2:
        raise ValueError("insufficient sleeve_returns length for unprotected replay")

    idx = sleeve_returns.index
    k = sleeve_returns.shape[1]
    arr = sleeve_returns.to_numpy(dtype=float)

    fixed_w: pd.Series | None = None
    if method in INSTITUTIONAL_BUDGET_METHODS:
        raw_b = pd.Series(0.0, index=sleeve_returns.columns, dtype=float)
        for col, val in sorted(INSTITUTIONAL_BUDGET_METHODS[method].items()):
            if col in raw_b.index and float(val) > 0.0:
                raw_b.at[col] = float(val)
        if float(raw_b.sum()) > 1.0:
            raw_b = raw_b / float(raw_b.sum())
        fixed_w = raw_b

    equity = peak = float(capital)
    prev_w = np.zeros(k, dtype=float)
    proposed = pd.Series(0.0, index=sleeve_returns.columns, dtype=float)
    ledger_rows: list[tuple] = []
    weight_rows: list[np.ndarray] = []

    for i in range(len(idx)):
        if i < lookback:
            ledger_rows.append((equity, 0.0, 0.0, equity, 0.0, 0.0, ""))
            weight_rows.append(np.zeros(k, dtype=float))
            continue

        if (i - lookback) % rebalance_every == 0:
            if fixed_w is not None:
                proposed = fixed_w.copy()
            else:
                hist = sleeve_returns.iloc[i - lookback : i]
                proposed = allocate_sleeves(hist, method=method, cap=max_sleeve_weight)
        else:
            proposed = pd.Series(prev_w, index=sleeve_returns.columns, dtype=float)

        w = np.maximum(proposed.reindex(sleeve_returns.columns).to_numpy(dtype=float, copy=True), 0.0)
        if float(w.sum()) > 1.0:
            w = w / float(w.sum())

        turnover = float(np.abs(w - prev_w).sum())
        fee_rate = turnover * (transfer_fee_bps / 10_000.0)
        gross_ret = float(w @ arr[i])
        net_ret = gross_ret - fee_rate
        prev_eq = equity
        equity *= 1.0 + net_ret
        peak = max(peak, equity)

        grown = w * (1.0 + arr[i])
        prev_w = grown / (1.0 + net_ret) if (1.0 + net_ret) > 1e-9 else np.zeros(k, dtype=float)
        cash_amt = max(0.0, equity * (1.0 - float(w.sum())))
        ledger_rows.append((equity, equity / prev_eq - 1.0, equity / peak - 1.0, cash_amt, turnover, fee_rate * prev_eq, ""))
        weight_rows.append(w.copy())

    ledger = pd.DataFrame(
        ledger_rows,
        index=idx,
        columns=["equity", "returns", "drawdown", "cash", "turnover", "costs", "guard_reasons"],
    )
    weights_df = pd.DataFrame(weight_rows, index=idx, columns=sleeve_returns.columns)
    return ledger, weights_df


def _summarize_stress_run(
    ledger: pd.DataFrame,
    weights_df: pd.DataFrame,
    *,
    scenario: str,
    method: str,
    mode: str,
    mean_corr: float,
    lookback: int,
) -> dict[str, object]:
    r_act = ledger["returns"].iloc[lookback:]
    r_arr = r_act.to_numpy(dtype=float)
    wealth = (1.0 + r_act).cumprod()
    n_years = len(r_act) / 242.0
    net_ret = float(wealth.iloc[-1] - 1.0)
    ann_ret = float(wealth.iloc[-1] ** (1.0 / n_years) - 1.0) if n_years >= 1.0 else net_ret
    sd = float(r_act.std(ddof=1)) if len(r_act) >= 2 else 0.0
    ann_vol = sd * sqrt(242.0)
    sharpe = float(r_act.mean() / sd * sqrt(242.0)) if sd > 1e-12 else 0.0
    max_dd = float((wealth / wealth.cummax().clip(lower=1.0) - 1.0).min())
    _, cvar99 = _empirical_var_cvar_loss(r_arr, 0.01)
    worst_day = float(np.min(r_arr)) if len(r_arr) > 0 else 0.0

    reasons_ser = ledger["guard_reasons"].iloc[lookback:].astype("object").fillna("").astype(str)
    corr_days = int(reasons_ser.str.contains("correlation", regex=False).sum())
    vt_days = int(
        (
            reasons_ser.str.contains("volatility", regex=False)
            | reasons_ser.str.contains("tail", regex=False)
            | reasons_ser.str.contains("stress", regex=False)
        ).sum()
    )
    dd_days = int(
        (
            reasons_ser.str.contains("drawdown", regex=False)
            | reasons_ser.str.contains("daily_loss", regex=False)
        ).sum()
    )

    return dict(
        scenario=scenario,
        method=method,
        mode=mode,
        net_return=net_ret,
        annual_return=ann_ret,
        annual_vol=ann_vol,
        sharpe=sharpe,
        max_drawdown=max_dd,
        daily_cvar99_loss=float(cvar99),
        worst_day_return=worst_day,
        mean_invested=float(weights_df.iloc[lookback:].sum(axis=1).mean()),
        mean_cross_track_corr=float(mean_corr),
        corr_guard_days=corr_days,
        vol_or_tail_guard_days=vt_days,
        drawdown_halt_days=dd_days,
    )


def evaluate_joint_stress_suite(
    base_returns: pd.DataFrame,
    *,
    methods: tuple[str, ...] = STRESS_METHODS,
    lookback: int = 60,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run full 5-scenario x 3-method x (raw vs guarded) stress matrix and protection-delta table."""
    scenarios = build_corr_stress_matrices(base_returns)
    stress_rows: list[dict[str, object]] = []
    delta_rows: list[dict[str, object]] = []
    daily_frames: list[pd.DataFrame] = []

    for sc_name in STRESS_SCENARIOS:
        mat = scenarios[sc_name]
        mean_corr = compute_mean_cross_track_corr(mat)
        for method in methods:
            max_sw = 0.45 if method in INSTITUTIONAL_BUDGET_METHODS else 0.35
            led_raw, w_raw = replay_unprotected_portfolio(
                mat,
                method=method,
                lookback=lookback,
                rebalance_every=20,
                max_sleeve_weight=max_sw,
                transfer_fee_bps=2.0,
            )
            if method in INSTITUTIONAL_BUDGET_METHODS:
                led_grd, w_grd = replay_fixed_budget_guarded_portfolio(
                    mat,
                    INSTITUTIONAL_BUDGET_METHODS[method],
                    lookback=lookback,
                    rebalance_every=20,
                    periods_per_year=242.0,
                    max_sleeve_weight=max_sw,
                    max_drawdown_stop=0.15,
                    transfer_fee_bps=2.0,
                )
            else:
                led_grd, w_grd = replay_guarded_portfolio(
                    mat,
                    method=method,
                    lookback=lookback,
                    rebalance_every=20,
                    periods_per_year=242.0,
                    max_sleeve_weight=max_sw,
                    max_drawdown_stop=0.15,
                    transfer_fee_bps=2.0,
                )

            raw_doc = _summarize_stress_run(
                led_raw, w_raw, scenario=sc_name, method=method, mode="raw_unprotected", mean_corr=mean_corr, lookback=lookback
            )
            grd_doc = _summarize_stress_run(
                led_grd, w_grd, scenario=sc_name, method=method, mode="risk_guarded", mean_corr=mean_corr, lookback=lookback
            )
            stress_rows.append(raw_doc)
            stress_rows.append(grd_doc)

            raw_cvar = float(raw_doc["daily_cvar99_loss"])
            grd_cvar = float(grd_doc["daily_cvar99_loss"])
            cvar_red_pct = float((raw_cvar - grd_cvar) / raw_cvar) if raw_cvar > 1e-12 else 0.0
            delta_rows.append(
                dict(
                    scenario=sc_name,
                    method=method,
                    mean_cross_track_corr=float(mean_corr),
                    raw_max_dd=float(raw_doc["max_drawdown"]),
                    guarded_max_dd=float(grd_doc["max_drawdown"]),
                    dd_reduction_bps=(float(grd_doc["max_drawdown"]) - float(raw_doc["max_drawdown"])) * 10_000.0,
                    raw_cvar99=raw_cvar,
                    guarded_cvar99=grd_cvar,
                    cvar99_reduction_pct=cvar_red_pct,
                    worst_day_saved_bps=(float(grd_doc["worst_day_return"]) - float(raw_doc["worst_day_return"])) * 10_000.0,
                    raw_sharpe=float(raw_doc["sharpe"]),
                    guarded_sharpe=float(grd_doc["sharpe"]),
                    sharpe_delta=float(grd_doc["sharpe"]) - float(raw_doc["sharpe"]),
                    corr_guard_days=int(grd_doc["corr_guard_days"]),
                    vol_or_tail_guard_days=int(grd_doc["vol_or_tail_guard_days"]),
                    drawdown_halt_days=int(grd_doc["drawdown_halt_days"]),
                )
            )

            if method in ("hrp", "inst_market_neutral_core"):
                for tag, led in (("raw", led_raw), ("guarded", led_grd)):
                    daily_frames.append(
                        led[["equity", "returns", "drawdown", "cash", "turnover", "costs"]]
                        .assign(strategy=f"{sc_name}/{method}/{tag}")
                        .reset_index()
                        .rename(columns={"index": "date"})
                    )

    stress_df = pd.DataFrame(stress_rows)
    delta_df = pd.DataFrame(delta_rows)
    daily_df = pd.concat(daily_frames, ignore_index=True) if daily_frames else pd.DataFrame(
        columns=["date", "equity", "returns", "drawdown", "cash", "turnover", "costs", "strategy"]
    )
    return stress_df, delta_df, daily_df


def run_joint_stress_audit_study(
    paths: DataPaths | None = None,
    *,
    neutral_exp_dir: Path | None = None,
    equities_exp_dir: Path | None = None,
    robustness_exp_dir: Path | None = None,
) -> Path:
    """Execute sealed TS2 v2.13 cross-track correlation->1 & tail-sync stress audit."""
    paths = paths or DataPaths()
    neu_dir = neutral_exp_dir or _discover_latest_run_by_version(paths.experiments_root, "ts2_neutral_enhancement_v25")
    eq_dir = equities_exp_dir or _discover_latest_run_by_version(paths.experiments_root, "ts2_equities_flagship_v20")
    rob_dir = robustness_exp_dir or _discover_latest_run_by_version(paths.experiments_root, "ts2_intraday_robustness_v23")

    mat_1x, _ = build_production_sleeve_matrices(neu_dir, eq_dir, rob_dir)

    protocol = {
        "track": "cross_track_corr_stress_2_13",
        "parent_neutral_exp": neu_dir.name,
        "parent_equities_exp": eq_dir.name,
        "parent_robustness_exp": rob_dir.name,
        "window_start": str(mat_1x.index[0].date()),
        "window_end": str(mat_1x.index[-1].date()),
        "trading_days": int(len(mat_1x)),
        "lookback_days": 60,
        "scenarios": list(STRESS_SCENARIOS),
        "methods": list(STRESS_METHODS),
        "sleeves": list(mat_1x.columns),
    }

    with ExperimentRun("ts2_joint_stress_v213", protocol, paths=paths) as run:
        stress_df, delta_df, daily_df = evaluate_joint_stress_suite(mat_1x, methods=STRESS_METHODS, lookback=60)
        stress_df.to_csv(run.dir / "joint_stress_matrix.csv", index=False)
        delta_df.to_csv(run.dir / "guard_protection_delta.csv", index=False)
        daily_df.to_parquet(run.dir / "daily.parquet", index=False)
        return run.dir


__all__ = [
    "STRESS_METHODS",
    "STRESS_SCENARIOS",
    "build_corr_stress_matrices",
    "compute_mean_cross_track_corr",
    "evaluate_joint_stress_suite",
    "replay_unprotected_portfolio",
    "run_joint_stress_audit_study",
]
