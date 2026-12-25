"""Phase 4 tests: Shrunk-covariance Kelly / Risk-Parity allocators and RiskGuard circuit breakers."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ts2.risk import allocate_sleeves, apply_hard_risk_guard, replay_guarded_portfolio


def test_kelly_holds_cash_on_negative_edge_and_invests_on_positive_edge() -> None:
    rng = np.random.default_rng(101)
    idx = pd.bdate_range("2025-01-01", periods=60)

    # All 3 sleeves losing money -> Kelly MUST choose 100% cash (sum(w) == 0)!
    losing = pd.DataFrame(rng.normal(-0.008, 0.015, size=(60, 3)), index=idx, columns=["s1", "s2", "s3"])
    w_lose = allocate_sleeves(losing, method="kelly", cap=0.40)
    assert float(w_lose.sum()) < 1e-4

    # Sleeve s1 has strong positive edge, s2/s3 negative -> Kelly allocates positively to s1 and <= cap
    mixed = pd.DataFrame(
        {
            "s1": rng.normal(+0.006, 0.012, size=60),
            "s2": rng.normal(-0.005, 0.015, size=60),
            "s3": rng.normal(-0.004, 0.015, size=60),
        },
        index=idx,
    )
    w_mix = allocate_sleeves(mixed, method="kelly", cap=0.35)
    assert float(w_mix["s1"]) > 0.05
    assert float(w_mix["s1"]) <= 0.35 + 1e-8
    assert float(w_mix["s2"]) < 1e-4 and float(w_mix["s3"]) < 1e-4

    # Risk parity & HRP invest fully when k * cap >= 1.0 and weight low-vol sleeve higher than high-vol sleeve
    vol_diff = pd.DataFrame(
        {
            "low_v": rng.normal(0.001, 0.005, size=60),
            "mid_v": rng.normal(0.001, 0.015, size=60),
            "high_v": rng.normal(0.001, 0.030, size=60),
        },
        index=idx,
    )
    for m in ("risk_parity", "hrp", "inverse_vol"):
        wm = allocate_sleeves(vol_diff, method=m, cap=0.60)
        assert pytest.approx(float(wm.sum()), abs=1e-6) == 1.0
        assert wm["low_v"] > wm["mid_v"] > wm["high_v"]


def test_hard_risk_guard_circuit_breakers_and_correlation_cluster_cap() -> None:
    rng = np.random.default_rng(202)
    idx = pd.bdate_range("2025-01-01", periods=60)
    base_factor = rng.normal(0.0005, 0.005, size=60)
    # c1 and c2 are >0.98 correlated; c3 is independent
    hist = pd.DataFrame(
        {
            "c1": base_factor + rng.normal(0, 0.0003, size=60),
            "c2": base_factor + rng.normal(0, 0.0003, size=60),
            "c3": rng.normal(0.0005, 0.005, size=60),
        },
        index=idx,
    )
    proposed = pd.Series({"c1": 0.25, "c2": 0.25, "c3": 0.20})

    # 1) Correlation cluster (c1 + c2 = 0.50 > 0.40 cap) must trigger "correlation" scaling!
    safe, info = apply_hard_risk_guard(
        hist,
        proposed,
        equity=100.0,
        peak_equity=100.0,
        day_start_equity=100.0,
    )
    assert "correlation" in info["reasons"]
    assert float(safe["c1"] + safe["c2"]) <= 0.400001

    # 2) Daily loss >= 2% triggers immediate 0 exposure lock
    safe_dl, info_dl = apply_hard_risk_guard(
        hist,
        proposed,
        equity=97.9,
        peak_equity=100.0,
        day_start_equity=100.0,
    )
    assert "daily_loss" in info_dl["reasons"]
    assert float(safe_dl.sum()) == 0.0

    # 3) Peak drawdown >= 10% triggers hard stop
    safe_dd, info_dd = apply_hard_risk_guard(
        hist,
        proposed,
        equity=89.5,
        peak_equity=100.0,
        day_start_equity=90.0,
    )
    assert "drawdown" in info_dd["reasons"]
    assert float(safe_dd.sum()) == 0.0


def test_replay_guarded_portfolio_causal_accounting() -> None:
    rng = np.random.default_rng(303)
    idx = pd.bdate_range("2024-01-01", periods=140)
    sleeves = pd.DataFrame(
        {
            "ashare_hedged_im": rng.normal(0.0005, 0.0045, size=140),
            "ashare_mid_ortho": rng.normal(0.0007, 0.0095, size=140),
            "intraday_pa_flow": rng.normal(0.0006, 0.0075, size=140),
        },
        index=idx,
    )
    led, w_df = replay_guarded_portfolio(sleeves, method="risk_parity", lookback=40, rebalance_every=15)
    compounded = (1.0 + led["returns"]).cumprod() * 1_000_000.0
    np.testing.assert_allclose(led["equity"].to_numpy(), compounded.to_numpy(), rtol=1e-9)
    assert (w_df.max(axis=1) <= 0.350001).all()
    assert (led["cash"] >= 0.0).all()
