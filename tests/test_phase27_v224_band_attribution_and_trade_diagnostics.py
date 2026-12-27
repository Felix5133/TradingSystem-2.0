"""Offline synthetic tests for TS2 v2.24: Track A band attribution & Track B trade-level diagnostics."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from ts2.audit.dossier import collect_executive_dossier
from ts2.audit.registry import ExperimentRun, save_json
from ts2.config import DataPaths
from ts2.equities.band_attribution_audit import (
    compute_band_calendar_and_regime_breakdown,
    compute_band_risk_decomposition,
    compute_dual_leg_hedge_attribution,
    compute_leave_one_band_out,
)
from ts2.intraday.trade_diagnostics import (
    compute_outlier_removal_survival,
    compute_trade_distribution_metrics,
    run_monte_carlo_trade_order_stress,
)


def _synth_band_returns(n: int = 300, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-02", periods=n)
    common = rng.normal(0.0004, 0.008, n)
    data = {
        "20-50": common + rng.normal(0.0003, 0.010, n),
        "50-100": common + rng.normal(0.0002, 0.009, n),
        "100-200": common + rng.normal(0.0001, 0.008, n),
        "200-500": common + rng.normal(0.0001, 0.007, n),
    }
    return pd.DataFrame(data, index=idx)


def test_band_risk_decomposition_math_invariants() -> None:
    df = _synth_band_returns()
    decomp, stats = compute_band_risk_decomposition(df, window_label="history")
    assert len(decomp) == 4
    assert np.isclose(decomp["risk_contrib_pct"].sum(), 1.0, atol=1e-9)
    assert stats["diversification_ratio"] > 1.0
    assert 0.0 < stats["effective_n_risk"] <= 4.0 + 1e-9

    # Identical 4 bands => DR == 1.0, mean pairwise corr == 1.0
    ident = pd.DataFrame({b: df["20-50"] for b in df.columns}, index=df.index)
    _, st_ident = compute_band_risk_decomposition(ident, window_label="ident")
    assert np.isclose(st_ident["diversification_ratio"], 1.0, atol=1e-9)
    assert np.isclose(st_ident["mean_pairwise_corr"], 1.0, atol=1e-9)


def test_lobo_and_tail_correlation_detection() -> None:
    rng = np.random.default_rng(11)
    idx = pd.bdate_range("2020-01-02", periods=250)
    # Band 20-50 is clearly the strongest Sharpe contributor
    df = pd.DataFrame(
        {
            "20-50": rng.normal(0.0040, 0.006, 250),
            "50-100": rng.normal(0.0000, 0.012, 250),
            "100-200": rng.normal(0.0000, 0.012, 250),
            "200-500": rng.normal(0.0000, 0.012, 250),
        },
        index=idx,
    )
    lobo = compute_leave_one_band_out(df)
    drop_small = lobo[(lobo["window"] == "history") & (lobo["dropped_band"] == "20-50")].iloc[0]
    assert float(drop_small["marginal_sharpe_delta"]) > 0.0

    # Inject synchronized crash days in worst 10% benchmark days
    bmk = pd.Series(rng.normal(0.0002, 0.010, 250), index=idx)
    crash_idx = bmk.nsmallest(25).index
    df_tail = pd.DataFrame(rng.normal(0.0, 0.010, (250, 4)), index=idx, columns=df.columns)
    for col in df_tail.columns:
        df_tail.loc[crash_idx, col] = bmk.loc[crash_idx] * 2.0 - 0.03
    yearly_df, tail_df = compute_band_calendar_and_regime_breakdown(df_tail, bmk, roll_window=40)
    assert not yearly_df.empty
    crash_row = tail_df[tail_df["regime"] == "crash_worst_10pct_days"].iloc[0]
    norm_row = tail_df[tail_df["regime"] == "normal_90pct_days"].iloc[0]
    assert float(crash_row["mean_pairwise_corr"]) > float(norm_row["mean_pairwise_corr"])
    assert float(crash_row["tail_corr_jump"]) > 0.0


def test_dual_leg_hedge_attribution_and_dynamic_weights() -> None:
    df = _synth_band_returns(n=120)
    im = df["20-50"] - 0.0005
    ic = df["100-200"] - 0.0003
    dw = pd.DataFrame(
        {
            "date": df.index,
            "20-50": 0.30,
            "50-100": 0.25,
            "100-200": 0.25,
            "200-500": 0.20,
        }
    )
    out = compute_dual_leg_hedge_attribution(df, im, ic, dynamic_weights=dw)
    row_20_50 = out[out["leg"] == "20-50"].iloc[0]
    assert np.isclose(float(row_20_50["mean_dyn_weight"]), 0.30, atol=1e-9)
    assert float(row_20_50["excess_annual"]) > 0.0
    row_sm = out[out["leg"] == "sm_leg"].iloc[0]
    assert np.isclose(float(row_sm["mean_dyn_weight"]), 0.55, atol=1e-9)


def test_trade_distribution_metrics_exact() -> None:
    base_t = 1_700_000_000
    rows = [
        # win +3.0R, 10h
        dict(signal_time=base_t, entry_time=base_t + 3600, exit_time=base_t + 11 * 3600, side="buy", entry=100.0, sl=95.0, tp2=120.0, gross_r=3.1, net_r=3.0, costs=1.0, funding=0.0),
        # loss -1.0R, 5h
        dict(signal_time=base_t + 12 * 3600, entry_time=base_t + 13 * 3600, exit_time=base_t + 18 * 3600, side="sell", entry=100.0, sl=105.0, tp2=98.0, gross_r=-0.9, net_r=-1.0, costs=1.0, funding=0.0),
        # loss -1.5R, 6h (2nd consecutive loss)
        dict(signal_time=base_t + 20 * 3600, entry_time=base_t + 21 * 3600, exit_time=base_t + 27 * 3600, side="buy", entry=100.0, sl=90.0, tp2=102.0, gross_r=-1.4, net_r=-1.5, costs=1.0, funding=0.0),
        # win +2.0R, 8h
        dict(signal_time=base_t + 30 * 3600, entry_time=base_t + 31 * 3600, exit_time=base_t + 39 * 3600, side="sell", entry=100.0, sl=110.0, tp2=70.0, gross_r=2.1, net_r=2.0, costs=1.0, funding=0.0),
        # loss -0.5R, 4h
        dict(signal_time=base_t + 40 * 3600, entry_time=base_t + 41 * 3600, exit_time=base_t + 45 * 3600, side="buy", entry=100.0, sl=95.0, tp2=101.0, gross_r=-0.4, net_r=-0.5, costs=1.0, funding=0.0),
        # win +1.0R, 7h
        dict(signal_time=base_t + 50 * 3600, entry_time=base_t + 51 * 3600, exit_time=base_t + 58 * 3600, side="buy", entry=100.0, sl=95.0, tp2=110.0, gross_r=1.1, net_r=1.0, costs=1.0, funding=0.0),
    ]
    tdf = pd.DataFrame(rows)
    m = compute_trade_distribution_metrics(tdf, strategy_label="TEST")
    assert m["n_trades"] == 6
    assert m["causal_ok"] is True
    assert np.isclose(m["win_rate"], 0.5, atol=1e-9)
    assert np.isclose(m["avg_win_r"], 2.0, atol=1e-9)
    assert np.isclose(m["avg_loss_r"], -1.0, atol=1e-9)
    assert np.isclose(m["payoff_ratio"], 2.0, atol=1e-9)
    assert np.isclose(m["profit_factor"], 2.0, atol=1e-9)
    assert np.isclose(m["total_net_r"], 3.0, atol=1e-9)
    assert m["max_consec_losses"] == 2
    assert np.isclose(m["max_consec_loss_r"], -2.5, atol=1e-9)
    assert np.isclose(m["mean_hold_hours"], (10 + 5 + 6 + 8 + 4 + 7) / 6.0, atol=1e-9)
    assert np.isfinite(m["mean_mfe_r"])
    assert np.isfinite(m["mean_giveback_ratio"])


def test_outlier_removal_survival_monotonicity() -> None:
    tdf = pd.DataFrame({"net_r": [5.0, 4.0, 3.0, 2.0, 1.0, -1.0, -1.0, -0.5, -0.5, 0.5]})
    rows = compute_outlier_removal_survival(tdf, strategy_label="S")
    assert len(rows) == 5
    rem_totals = [r["remaining_net_r"] for r in rows if r["trim_level"] in ("baseline", "drop_top1", "drop_top3", "drop_top5")]
    assert rem_totals == sorted(rem_totals, reverse=True)

    # Small sample (e.g. 2 carry trades) must not crash
    small_rows = compute_outlier_removal_survival(pd.DataFrame({"net_r": [3.0, 1.0]}), strategy_label="CARRY")
    assert any(r["trim_level"] == "baseline" for r in small_rows)
    assert all(r["remaining_trades"] >= 1 for r in small_rows)


def test_monte_carlo_trade_order_deterministic_and_bounds() -> None:
    arr = np.array([3.2, -1.0, -1.0, 2.5, -0.8, 1.5, -1.0, 4.0, -0.9, -1.0, 2.0, -0.7])
    r1 = run_monte_carlo_trade_order_stress(arr, strategy_label="MC", n_sims=400, seed=123)
    r2 = run_monte_carlo_trade_order_stress(arr, strategy_label="MC", n_sims=400, seed=123)
    assert r1 == r2
    assert r1["mc_max_dd_p99"] <= r1["mc_max_dd_p95"] <= r1["mc_max_dd_p50"] <= 0.0

    wins = np.array([1.0, 2.0, 0.5, 1.5])
    rw = run_monte_carlo_trade_order_stress(wins, strategy_label="ALLWIN", n_sims=100, seed=42)
    assert rw["actual_max_dd"] == 0.0
    assert rw["mc_max_dd_p99"] == 0.0


def test_cli_v224_subcommands_help_and_dossier_integration(tmp_path: Path) -> None:
    for cmd in ("band-attribution-audit", "intraday-trade-diagnostics"):
        proc = subprocess.run(
            [sys.executable, "-m", "ts2.cli", cmd, "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{cmd} --help failed: {proc.stderr}"

    paths = DataPaths(
        experiments_root=tmp_path / "experiments",
        paper_root=tmp_path / "paper_desk",
    )
    paths.experiments_root.mkdir(parents=True, exist_ok=True)
    paths.paper_root.mkdir(parents=True, exist_ok=True)

    with ExperimentRun("ts2_band_attribution_v224", {"track": "equities_band_attribution_2_24"}, paths=paths) as r1:
        save_json(
            r1.dir / "tests.json",
            {
                "history_diversification_ratio": 1.12,
                "history_lobo_min_sharpe_retention": 0.91,
                "crash_mean_pairwise_corr": 0.85,
            },
        )
    with ExperimentRun("ts2_intraday_trade_diag_v224", {"track": "intraday_trade_diagnostics_2_24"}, paths=paths) as r2:
        save_json(
            r2.dir / "tests.json",
            {
                "combined_1x_n_trades": 106,
                "combined_1x_profit_factor": 1.65,
                "combined_1x_drop_top3_retention": 0.42,
                "combined_1x_mc_max_dd_p95": -0.145,
            },
        )

    dos = collect_executive_dossier(paths=paths)
    ta_mods = [row["module"] for row in dos["track_a_audit"]]
    tb_mods = [row["module"] for row in dos["track_b_audit"]]
    assert any("v2.24" in m for m in ta_mods)
    assert any("v2.24" in m for m in tb_mods)
