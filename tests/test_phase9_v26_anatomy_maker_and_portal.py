"""Phase 9 (v2.6) tests: Carino 4-Factor Drawdown Anatomy exact additivity,
15m Frozen-VA Passive Maker Reversal zero-lookahead, and Portal SHA256 Replica Pairing."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ts2.audit import ExperimentRun, decompose_drawdown_episodes, evaluate_crisis_stress_windows
from ts2.config import DataPaths
from ts2.data import attach_bar_indicators, resample_bars_causally
from ts2.desk import build_research_portal, discover_audited_runs, pair_audited_runs
from ts2.intraday import simulate_15m_va_maker_reversal


def test_carino_4factor_drawdown_decomposition_exact_additivity() -> None:
    rng = np.random.default_rng(9191)
    dates = pd.bdate_range("2024-01-02", periods=150)
    mkt = pd.Series(rng.normal(0.0003, 0.012, size=150), index=dates)
    style = pd.Series(rng.normal(0.0, 0.015, size=150), index=dates)

    # Inject a severe style crash between days 30..45 and a market crash between days 90..105
    style.iloc[30:45] = -0.022
    mkt.iloc[90:105] = -0.020

    cost_rate = np.full(150, 0.0003)
    cost_rate[0] = 0.0
    r_net = 0.4 * mkt.to_numpy() + 0.6 * style.to_numpy() + rng.normal(0.0005, 0.003, size=150) - cost_rate
    r_net[0] = 0.0
    eq = 1_000_000.0 * np.cumprod(1.0 + r_net)
    pk = np.maximum.accumulate(eq)
    prev_eq = np.concatenate([[eq[0]], eq[:-1]])
    led = pd.DataFrame(
        {
            "equity": eq,
            "returns": r_net,
            "drawdown": eq / pk - 1.0,
            "cash": np.full(150, 200_000.0),
            "costs": cost_rate * prev_eq,
        },
        index=dates,
    )

    ep = decompose_drawdown_episodes(led, mkt, style, top_k=5, min_depth=0.02)
    assert len(ep) >= 2
    summed = (
        ep["market_beta_contrib"]
        + ep["style_basis_contrib"]
        + ep["idiosyncratic_alpha_contrib"]
        + ep["friction_carry_drag"]
    )
    np.testing.assert_allclose(summed.to_numpy(dtype=float), ep["peak_to_trough_return"].to_numpy(dtype=float), atol=1e-11)
    assert (ep["friction_carry_drag"] <= 1e-12).all()

    stress = evaluate_crisis_stress_windows(
        {"test_strat": led},
        [("style_shock", str(dates[28].date()), str(dates[46].date()))],
    )
    assert len(stress) == 1
    assert float(stress["max_drawdown"].iloc[0]) < -0.05


def test_15m_va_maker_reversal_zero_lookahead_and_accounting() -> None:
    rng = np.random.default_rng(2626)
    t0 = 1_735_689_600  # 2025-01-01 UTC
    n = 420  # > 4 days of 15m bars
    times = t0 + np.arange(n) * 900
    # Oscillating range around 1000 with periodic boundary excursions to trigger VA rejections
    phase = np.sin(np.arange(n) * (2.0 * np.pi / 28.0)) * 18.0
    closes = 1000.0 + phase + rng.normal(0.0, 2.2, size=n)
    vols = rng.uniform(80.0, 250.0, size=n)
    buys = vols * np.where(phase > 12.0, 0.35, np.where(phase < -12.0, 0.65, 0.50))

    raw_15m = pd.DataFrame(
        {
            "time": times,
            "open": closes - rng.uniform(-1.0, 1.0, size=n),
            "high": closes + rng.uniform(2.5, 7.5, size=n),
            "low": closes - rng.uniform(2.5, 7.5, size=n),
            "close": closes,
            "volume": vols,
            "taker_buy_volume": buys,
            "trade_count": rng.integers(50, 300, size=n),
        }
    )
    b15 = attach_bar_indicators(raw_15m, "15m")
    b1h = resample_bars_causally(b15, "1h")

    led_m, trd_m = simulate_15m_va_maker_reversal(b15, b1h, passive_maker_execution=True, cost_mult=1.0)
    np.testing.assert_allclose(
        led_m["equity"].to_numpy(),
        10_000.0 * (1.0 + led_m["returns"]).cumprod().to_numpy(),
        rtol=1e-9,
    )
    if len(trd_m) > 0:
        assert (trd_m["signal_time"] < trd_m["entry_time"]).all()

    # Future tampering invariance check
    tamp = raw_15m.copy()
    tamp.loc[320:, ["open", "high", "low", "close"]] *= 4.0
    b15_t = attach_bar_indicators(tamp, "15m")
    b1h_t = resample_bars_causally(b15_t, "1h")
    led_m2, _ = simulate_15m_va_maker_reversal(b15_t, b1h_t, passive_maker_execution=True, cost_mult=1.0)
    pd.testing.assert_frame_equal(led_m.iloc[:310], led_m2.iloc[:310])


def test_portal_sha256_replica_pairing_collapses_identical_runs(tmp_path: Path) -> None:
    paths = DataPaths(experiments_root=tmp_path / "exps")
    for _ in range(2):
        with ExperimentRun("v2.6_pair_test", {"track": "unit_pair"}, paths=paths) as run:
            pd.DataFrame({"a": [1, 2, 3]}).to_csv(run.dir / "summary.csv", index=False)

    raw_runs = discover_audited_runs(paths.experiments_root)
    assert len(raw_runs) == 2
    paired = pair_audited_runs(raw_runs)
    assert len(paired) == 1
    assert paired[0]["replica_matched"] is True
    assert paired[0]["replica_id"] is not None

    portal_p = build_research_portal(paths=paths)
    html = portal_p.read_text(encoding="utf8")
    assert "双跑一致" in html
    assert "http://" not in html and "https://" not in html
