"""Production-grade Cross-Track Post-Tax Portfolio Risk Gate 2.8 & Circular Block-Bootstrap Tail-Risk Surface.

Upgrades TS2's cross-track allocation gate from Phase-4 pre-tax continuous-beta sleeves to
empirically validated real-world sleeves:
- Track A Reality Sleeves:
  1. `eq_neutral_equal_rf`: 20M CNY after-tax (FIFO 20/10/0%) + 200-CNY/pt discrete IC/IM integer-lot + lagged CH-3 RF cash
  2. `eq_neutral_downvol_rf`: 20M CNY after-tax discrete dynamic residual-downvol + lagged CH-3 RF cash
  3. `eq_asym_overlay`: Downside-asymmetric MA60 trend-guarded all-4-band long equity sleeve
- Track B Reality Sleeves (weekend-compounded lossless alignment onto A-share trading sessions, under BOTH 1x and 2x friction):
  4. `crypto_multi_vol_adaptive`: BTC+ETH causal inverse-volatility 4H Donchian micro-gated trend + 8H funding carry core
  5. `crypto_btc_trend_micro`: BTC 4H Donchian-20 + Chandelier-3.2 micro-gated trend
  6. `crypto_eth_trend_micro`: ETH 4H Donchian-20 + Chandelier-3.2 micro-gated trend
  7. `crypto_eth_carry_8h`: ETH 8H settled funding-rate delta-neutral carry

Evaluates all 6 shrunk-covariance allocators plus 2 institutional risk-budget cores under `RiskGuard`,
and runs a 2,000-draw vectorized Circular Block Bootstrap (preserving serial volatility clustering)
to quantify VaR/CVaR (95% & 99%), Ulcer Index, Omega Ratio, and 1-year loss/drawdown breach probabilities.
"""
from __future__ import annotations

from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun, save_json
from ..audit.stats import evaluate_matrix
from ..config import DataPaths
from ..data.ashare import verify_experiment_file
from ..desk.portal import discover_audited_runs
from .allocator import ALLOCATION_METHODS
from .guard import apply_hard_risk_guard, replay_guarded_portfolio

INSTITUTIONAL_BUDGET_METHODS: dict[str, dict[str, float]] = {
    "inst_market_neutral_core": {
        "eq_neutral_equal_rf": 0.35,
        "eq_neutral_downvol_rf": 0.35,
        "crypto_multi_vol_adaptive": 0.30,
    },
    "inst_balanced_all_weather": {
        "eq_neutral_equal_rf": 0.30,
        "eq_neutral_downvol_rf": 0.25,
        "eq_asym_overlay": 0.15,
        "crypto_multi_vol_adaptive": 0.30,
    },
}

PRODUCTION_GATE_METHODS: tuple[str, ...] = (
    *ALLOCATION_METHODS,
    "inst_market_neutral_core",
    "inst_balanced_all_weather",
)


def align_24x7_crypto_to_trading_sessions(
    crypto_daily_ret: pd.Series,
    trading_dates: pd.DatetimeIndex,
) -> pd.Series:
    """Losslessly compound 24/7 weekend/holiday crypto returns onto the immediately following trading session."""
    c_ret = crypto_daily_ret.sort_index()
    pos = trading_dates.searchsorted(c_ret.index, side="left")
    valid = pos < len(trading_dates)
    if not np.any(valid):
        return pd.Series(0.0, index=trading_dates, dtype=float)
    mapped_dates = trading_dates[pos[valid]]
    compounded = (1.0 + c_ret.iloc[valid]).groupby(mapped_dates).prod() - 1.0
    return compounded.reindex(trading_dates).fillna(0.0)


def _empirical_var_cvar_loss(returns_arr: np.ndarray, alpha: float) -> tuple[float, float]:
    """Compute historical daily VaR and Expected Shortfall (CVaR) at tail level `alpha` (e.g. 0.05 or 0.01) as positive loss fractions."""
    if len(returns_arr) == 0:
        return 0.0, 0.0
    losses = np.sort(-returns_arr)[::-1]  # descending: worst positive loss first
    tail_n = max(1.0, len(losses) * float(alpha))
    k_int = int(tail_n)
    frac = tail_n - float(k_int)
    idx_var = min(max(k_int - 1, 0), len(losses) - 1)
    var_loss = float(max(0.0, losses[idx_var]))
    if k_int >= len(losses):
        cvar_loss = float(max(0.0, losses.mean()))
    else:
        cvar_loss = float(
            max(0.0, (losses[:k_int].sum() + losses[k_int] * frac) / max(tail_n, 1e-12))
        )
    return var_loss, cvar_loss


def compute_circular_block_bootstrap_tail_risk(
    returns: pd.Series | np.ndarray,
    *,
    periods_per_year: float = 242.0,
    horizon_days: int = 242,
    block_size: int = 10,
    n_boot: int = 2000,
    seed: int = 20260208,
) -> dict[str, float]:
    """Quantify empirical & circular block-bootstrapped tail-risk metrics preserving volatility clustering.

    Parameters
    ----------
    returns:
        1-D sequence of active out-of-warmup period net returns (`> -1.0`).
    periods_per_year:
        Trading sessions per year (`242.0` for A-share aligned calendar).
    horizon_days:
        Simulated forward horizon length per bootstrap path (`242` trading days = 1 year).
    block_size:
        Contiguous circular block length (`10` trading days = 2 weeks).
    n_boot:
        Number of bootstrap Monte Carlo paths (`2000`).
    seed:
        Fixed RNG seed for bit-for-bit reproducibility across runs.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 20:
        raise ValueError(f"require >= 20 valid return observations for tail-risk audit, got {n}")
    if block_size <= 0 or horizon_days <= 0 or n_boot <= 0:
        raise ValueError("block_size, horizon_days, and n_boot must be positive integers")

    # 1) Empirical tail loss, Ulcer Index, and Omega Ratio (threshold = 0%)
    var95, cvar95 = _empirical_var_cvar_loss(r, 0.05)
    var99, cvar99 = _empirical_var_cvar_loss(r, 0.01)

    wealth = np.cumprod(1.0 + r)
    peaks = np.maximum.accumulate(np.maximum(wealth, 1.0))
    dd_series = wealth / peaks - 1.0
    ulcer_idx = float(np.sqrt(np.mean(np.square(dd_series))))

    gains = float(r[r > 0.0].sum())
    losses_abs = float((-r[r < 0.0]).sum())
    omega_0 = float(gains / losses_abs) if losses_abs > 1e-12 else (99.0 if gains > 0.0 else 1.0)

    # 2) Vectorized Circular Block Bootstrap (n_boot x horizon_days)
    rng = np.random.default_rng(int(seed))
    n_blocks = (int(horizon_days) + int(block_size) - 1) // int(block_size)
    starts = rng.integers(0, n, size=(int(n_boot), n_blocks))
    offsets = np.arange(int(block_size), dtype=int)[None, None, :]
    circ_idx = (starts[:, :, None] + offsets) % n
    flat_idx = circ_idx.reshape(int(n_boot), n_blocks * int(block_size))[:, : int(horizon_days)]

    sim_r = r[flat_idx]  # shape: (n_boot, horizon_days)
    sim_wealth = np.cumprod(1.0 + sim_r, axis=1)
    sim_peaks = np.maximum.accumulate(np.maximum(sim_wealth, 1.0), axis=1)
    sim_max_dd = np.min(sim_wealth / sim_peaks - 1.0, axis=1)

    n_years = float(horizon_days) / float(periods_per_year)
    sim_ann_ret = np.power(np.maximum(sim_wealth[:, -1], 1e-12), 1.0 / max(n_years, 1e-9)) - 1.0

    sim_mean = sim_r.mean(axis=1)
    sim_sd = sim_r.std(axis=1, ddof=1)
    sim_sharpe = np.where(sim_sd > 1e-12, sim_mean / np.maximum(sim_sd, 1e-12) * sqrt(periods_per_year), 0.0)

    return {
        "obs_days": float(n),
        "daily_var95_loss": var95,
        "daily_cvar95_loss": cvar95,
        "daily_var99_loss": var99,
        "daily_cvar99_loss": cvar99,
        "ulcer_index": ulcer_idx,
        "omega_ratio_0": omega_0,
        "boot_ci05_ann_return": float(np.quantile(sim_ann_ret, 0.05)),
        "boot_median_ann_return": float(np.quantile(sim_ann_ret, 0.50)),
        "boot_ci95_ann_return": float(np.quantile(sim_ann_ret, 0.95)),
        "boot_ci05_sharpe": float(np.quantile(sim_sharpe, 0.05)),
        "boot_median_sharpe": float(np.quantile(sim_sharpe, 0.50)),
        "boot_ci95_sharpe": float(np.quantile(sim_sharpe, 0.95)),
        "boot_median_max_dd": float(np.quantile(sim_max_dd, 0.50)),
        "boot_worst05_max_dd": float(np.quantile(sim_max_dd, 0.05)),
        "boot_worst01_max_dd": float(np.quantile(sim_max_dd, 0.01)),
        "prob_annual_loss": float(np.mean(sim_wealth[:, -1] < 1.0)),
        "prob_dd_exceed_5pct": float(np.mean(sim_max_dd < -0.05)),
        "prob_dd_exceed_10pct": float(np.mean(sim_max_dd < -0.10)),
    }


def replay_fixed_budget_guarded_portfolio(
    sleeve_returns: pd.DataFrame,
    target_budget: dict[str, float],
    *,
    lookback: int = 60,
    rebalance_every: int = 20,
    periods_per_year: float = 242.0,
    max_sleeve_weight: float = 0.45,
    max_tail_cvar: float = 0.025,
    max_drawdown_stop: float = 0.15,
    transfer_fee_bps: float = 2.0,
    capital: float = 1_000_000.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Causal fixed-risk-budget sleeve replay gated at every step by `apply_hard_risk_guard`."""
    if sleeve_returns.empty or len(sleeve_returns) <= lookback + 2:
        raise ValueError("insufficient sleeve_returns length for fixed-budget guarded replay")

    raw_w = pd.Series(0.0, index=sleeve_returns.columns, dtype=float)
    for col, val in sorted(target_budget.items()):
        if col in raw_w.index and float(val) > 0.0:
            raw_w.at[col] = float(val)
    if float(raw_w.sum()) <= 1e-12:
        raise ValueError("target_budget has zero overlap with available sleeve_returns columns")
    if float(raw_w.sum()) > 1.0:
        raw_w = raw_w / float(raw_w.sum())

    idx = sleeve_returns.index
    k = sleeve_returns.shape[1]
    arr = sleeve_returns.to_numpy(dtype=float)

    equity = peak = day_start = float(capital)
    prev_w = np.zeros(k, dtype=float)
    proposed = pd.Series(0.0, index=sleeve_returns.columns, dtype=float)
    is_dt = isinstance(idx, pd.DatetimeIndex)

    ledger_rows: list[tuple] = []
    weight_rows: list[np.ndarray] = []
    halted = False

    for i in range(len(idx)):
        if is_dt and i > 0 and idx[i].date() != idx[i - 1].date():
            day_start = equity

        if i < lookback:
            ledger_rows.append((equity, 0.0, 0.0, equity, 0.0, 0.0, ""))
            weight_rows.append(np.zeros(k, dtype=float))
            continue

        hist = sleeve_returns.iloc[i - lookback : i]
        if (i - lookback) % rebalance_every == 0:
            proposed = raw_w.copy()
        else:
            proposed = pd.Series(prev_w, index=sleeve_returns.columns, dtype=float)

        safe, state = apply_hard_risk_guard(
            hist,
            proposed,
            equity=equity,
            peak_equity=peak,
            day_start_equity=day_start,
            periods_per_year=periods_per_year,
            max_sleeve_weight=max_sleeve_weight,
            corr_cluster_cap=0.75,
            max_tail_cvar=max_tail_cvar,
            max_drawdown_stop=max_drawdown_stop,
        )
        if "drawdown" in state["reasons"]:
            halted = True
        if halted:
            safe[:] = 0.0

        w = safe.to_numpy(dtype=float)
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
        ledger_rows.append(
            (
                equity,
                equity / prev_eq - 1.0,
                equity / peak - 1.0,
                cash_amt,
                turnover,
                fee_rate * prev_eq,
                "|".join(state["reasons"]),
            )
        )
        weight_rows.append(w.copy())

    ledger = pd.DataFrame(
        ledger_rows,
        index=idx,
        columns=["equity", "returns", "drawdown", "cash", "turnover", "costs", "guard_reasons"],
    )
    weights_df = pd.DataFrame(weight_rows, index=idx, columns=sleeve_returns.columns)
    return ledger, weights_df


def _discover_latest_run_by_version(experiments_root: Path, version: str) -> Path:
    """Locate the latest SHA256-sealed experiment directory matching `protocol.version == version`."""
    runs = discover_audited_runs(experiments_root)
    for r in runs:
        if str(r.get("version")) == version:
            return Path(str(r["path"]))
    raise FileNotFoundError(
        f"no sealed experiment with version={version!r} found in {experiments_root}; run prerequisite study first"
    )


def build_production_sleeve_matrices(
    neutral_exp_dir: Path,
    equities_exp_dir: Path,
    robustness_exp_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build aligned daily sleeve return matrices for `1x` and `2x` joint friction stress across true overlap window."""
    neu_daily = pd.read_parquet(verify_experiment_file(neutral_exp_dir, "daily.parquet"))
    neu_piv = neu_daily.pivot(index="date", columns="strategy", values="returns").sort_index()
    neu_piv.index = pd.to_datetime(neu_piv.index).normalize()

    eq_daily = pd.read_parquet(verify_experiment_file(equities_exp_dir, "daily.parquet"))
    eq_piv = eq_daily.pivot(index="date", columns="strategy", values="returns").sort_index()
    eq_piv.index = pd.to_datetime(eq_piv.index).normalize()

    rob_daily = pd.read_parquet(verify_experiment_file(robustness_exp_dir, "daily.parquet"))
    rob_daily["date"] = pd.to_datetime(rob_daily["time"], unit="s", utc=True).dt.tz_localize(None).dt.normalize()
    in_start = rob_daily["date"].min()
    in_end = rob_daily["date"].max()

    common_dates = neu_piv.index.intersection(eq_piv.index)
    overlap_idx = common_dates[(common_dates >= in_start) & (common_dates <= in_end)]
    if len(overlap_idx) < 120:
        raise ValueError(f"insufficient cross-track overlap sessions ({len(overlap_idx)} < 120)")

    # Base Track A post-tax & asymmetric long sleeves
    eq_base = pd.DataFrame(index=overlap_idx)
    if "neutral/equal_rf_cash" in neu_piv.columns:
        eq_base["eq_neutral_equal_rf"] = neu_piv.loc[overlap_idx, "neutral/equal_rf_cash"].astype(float)
    if "neutral/inv_resid_downvol_rf_cash" in neu_piv.columns:
        eq_base["eq_neutral_downvol_rf"] = neu_piv.loc[overlap_idx, "neutral/inv_resid_downvol_rf_cash"].astype(float)
    if "overlay/all4_asym_downvol" in eq_piv.columns:
        eq_base["eq_asym_overlay"] = eq_piv.loc[overlap_idx, "overlay/all4_asym_downvol"].astype(float)

    # Under 2x joint friction stress, impose an extra 1.5 bps/day (~3.6%/yr) execution/slippage haircut on equity sleeves
    # on top of their existing board-lot commissions, stamp duty, dividend withholding tax, and IC/IM roll drag
    eq_2x = eq_base - 0.00015

    crypto_map = [
        ("MULTI/4h/vol_adaptive_core", "crypto_multi_vol_adaptive"),
        ("BTCUSDT/4h/micro_d20_c3p2", "crypto_btc_trend_micro"),
        ("ETHUSDT/4h/micro_d20_c3p2", "crypto_eth_trend_micro"),
        ("ETHUSDT/4h/funding_carry_8h", "crypto_eth_carry_8h"),
    ]

    mat_1x = eq_base.copy()
    mat_2x = eq_2x.copy()
    for cost_tag, target_df in (("cost_1x", mat_1x), ("cost_2x", mat_2x)):
        for prefix, col_alias in crypto_map:
            full_key = f"{prefix}/{cost_tag}"
            sub = rob_daily.loc[rob_daily["strategy"] == full_key]
            if not sub.empty:
                d_ret = (1.0 + sub["returns"].astype(float)).groupby(sub["date"]).prod() - 1.0
                target_df[col_alias] = align_24x7_crypto_to_trading_sessions(d_ret, overlap_idx)

    return mat_1x.fillna(0.0), mat_2x.fillna(0.0)


def run_production_gate_study(
    paths: DataPaths | None = None,
    *,
    neutral_exp_dir: Path | None = None,
    equities_exp_dir: Path | None = None,
    robustness_exp_dir: Path | None = None,
    n_boot: int = 2000,
) -> Path:
    """Execute sealed Cross-Track Post-Tax Production Risk Gate 2.8 & Block-Bootstrap Tail-Risk study."""
    paths = paths or DataPaths()
    neu_dir = neutral_exp_dir or _discover_latest_run_by_version(paths.experiments_root, "ts2_neutral_enhancement_v25")
    eq_dir = equities_exp_dir or _discover_latest_run_by_version(paths.experiments_root, "ts2_equities_flagship_v20")
    rob_dir = robustness_exp_dir or _discover_latest_run_by_version(paths.experiments_root, "ts2_intraday_robustness_v23")

    mat_1x, mat_2x = build_production_sleeve_matrices(neu_dir, eq_dir, rob_dir)

    protocol = {
        "track": "cross_track_post_tax_production_risk_gate_2_8",
        "parent_neutral_exp": neu_dir.name,
        "parent_equities_exp": eq_dir.name,
        "parent_robustness_exp": rob_dir.name,
        "window_start": str(mat_1x.index[0].date()),
        "window_end": str(mat_1x.index[-1].date()),
        "trading_days": len(mat_1x),
        "lookback_days": 60,
        "active_eval_days": len(mat_1x) - 60,
        "sleeves": list(mat_1x.columns),
        "methods": list(PRODUCTION_GATE_METHODS),
        "friction_regimes": ["cost_1x", "cost_2x"],
        "bootstrap_draws": int(n_boot),
        "bootstrap_block_days": 10,
        "bootstrap_seed": 20260208,
    }

    with ExperimentRun("ts2_production_gate_v28", protocol, paths=paths) as run:
        daily_frames: list[pd.DataFrame] = []
        summary_rows: list[dict[str, object]] = []
        tail_rows: list[dict[str, object]] = []
        eval_1x_returns: dict[str, np.ndarray] = {}
        metrics_by_method_cost: dict[tuple[str, str], dict[str, float]] = {}

        for cost_tag, sleeve_df, tfee_bps in (
            ("cost_1x", mat_1x, 2.0),
            ("cost_2x", mat_2x, 4.0),
        ):
            for idx_m, method in enumerate(PRODUCTION_GATE_METHODS):
                if method in INSTITUTIONAL_BUDGET_METHODS:
                    led, w_df = replay_fixed_budget_guarded_portfolio(
                        sleeve_df,
                        INSTITUTIONAL_BUDGET_METHODS[method],
                        lookback=60,
                        rebalance_every=20,
                        periods_per_year=242.0,
                        max_sleeve_weight=0.45,
                        max_drawdown_stop=0.15,
                        transfer_fee_bps=tfee_bps,
                    )
                else:
                    led, w_df = replay_guarded_portfolio(
                        sleeve_df,
                        method=method,
                        lookback=60,
                        rebalance_every=20,
                        periods_per_year=242.0,
                        max_sleeve_weight=0.35,
                        max_drawdown_stop=0.15,
                        transfer_fee_bps=tfee_bps,
                    )

                if cost_tag == "cost_1x" and method in ("hrp", "inst_market_neutral_core", "inst_balanced_all_weather"):
                    w_df.to_csv(run.dir / f"weights_{method}_{cost_tag}.csv")

                strat_key = f"prod_gate/{method}/{cost_tag}"
                daily_frames.append(
                    led[["equity", "returns", "drawdown", "cash", "turnover", "costs"]]
                    .assign(strategy=strat_key)
                    .reset_index()
                    .rename(columns={"index": "date"})
                )

                r_active = led["returns"].iloc[60:]
                r_arr = r_active.to_numpy(dtype=float)
                if cost_tag == "cost_1x":
                    eval_1x_returns[strat_key] = r_arr

                wealth = (1.0 + r_active).cumprod()
                n_years = len(r_active) / 242.0
                net_ret = float(wealth.iloc[-1] - 1.0)
                ann_ret = float(wealth.iloc[-1] ** (1.0 / n_years) - 1.0) if n_years >= 1.0 else net_ret
                sd = float(r_active.std(ddof=1))
                ann_vol = sd * sqrt(242.0)
                sr = float(r_active.mean() / sd * sqrt(242.0)) if sd > 1e-12 else 0.0
                down = r_active[r_active < 0.0]
                down_sd = float(np.sqrt(np.mean(np.square(down.to_numpy(dtype=float))))) if len(down) > 0 else 0.0
                sortino = float(r_active.mean() / down_sd * sqrt(242.0)) if down_sd > 1e-12 else 0.0
                max_dd = float((wealth / wealth.cummax().clip(lower=1.0) - 1.0).min())
                calmar = float(ann_ret / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0

                summary_rows.append(
                    dict(
                        strategy=strat_key,
                        method=method,
                        friction_regime=cost_tag,
                        net_return=net_ret,
                        annual_return=ann_ret,
                        annual_vol=ann_vol,
                        sharpe=sr,
                        sortino=sortino,
                        max_drawdown=max_dd,
                        calmar=calmar,
                        mean_invested=float(w_df.iloc[60:].sum(axis=1).mean()),
                        total_turnover=float(led["turnover"].sum()),
                    )
                )
                metrics_by_method_cost[(method, cost_tag)] = {
                    "net_return": net_ret,
                    "annual_return": ann_ret,
                    "sharpe": sr,
                    "max_drawdown": max_dd,
                }

                tail_doc = compute_circular_block_bootstrap_tail_risk(
                    r_arr,
                    periods_per_year=242.0,
                    horizon_days=242,
                    block_size=10,
                    n_boot=int(n_boot),
                    seed=20260208 + idx_m * 17 + (0 if cost_tag == "cost_1x" else 1000),
                )
                tail_rows.append(
                    dict(
                        strategy=strat_key,
                        method=method,
                        friction_regime=cost_tag,
                        **tail_doc,
                    )
                )

        pd.DataFrame(summary_rows).to_csv(run.dir / "production_gate_summary.csv", index=False)
        pd.DataFrame(tail_rows).to_csv(run.dir / "bootstrap_tail_risk.csv", index=False)

        ret_rows: list[dict[str, object]] = []
        for method in PRODUCTION_GATE_METHODS:
            m1 = metrics_by_method_cost[(method, "cost_1x")]
            m2 = metrics_by_method_cost[(method, "cost_2x")]
            sr_ret = float(m2["sharpe"] / m1["sharpe"]) if abs(m1["sharpe"]) > 1e-9 else float("nan")
            ret_rows.append(
                dict(
                    method=method,
                    sharpe_1x=m1["sharpe"],
                    sharpe_2x=m2["sharpe"],
                    sharpe_retention_2x=sr_ret,
                    annual_return_1x=m1["annual_return"],
                    annual_return_2x=m2["annual_return"],
                    annual_drag_2x_bps=(m1["annual_return"] - m2["annual_return"]) * 10_000.0,
                    max_dd_1x=m1["max_drawdown"],
                    max_dd_2x=m2["max_drawdown"],
                )
            )
        pd.DataFrame(ret_rows).to_csv(run.dir / "joint_friction_retention.csv", index=False)

        keys_1x = list(eval_1x_returns.keys())
        if keys_1x and len(eval_1x_returns[keys_1x[0]]) >= 30:
            mat_eval = np.column_stack([eval_1x_returns[k] for k in keys_1x])
            inf = evaluate_matrix(mat_eval)
            inf["names"] = keys_1x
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
                for nm, doc in zip(keys_1x, inf["columns"])  # type: ignore[arg-type]
            ]
            pd.DataFrame(mt_rows).to_csv(run.dir / "multiple_testing_audit.csv", index=False)

        pd.concat(daily_frames, ignore_index=True).to_parquet(run.dir / "daily.parquet", index=False)
        return run.dir


__all__ = [
    "INSTITUTIONAL_BUDGET_METHODS",
    "PRODUCTION_GATE_METHODS",
    "align_24x7_crypto_to_trading_sessions",
    "build_production_sleeve_matrices",
    "compute_circular_block_bootstrap_tail_risk",
    "replay_fixed_budget_guarded_portfolio",
    "run_production_gate_study",
]
