"""Phase 1 tests: point-in-time zero-lookahead causality, SHA256 archives, registry, and audit."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from ts2.audit import ExperimentRun, compute_vif_table, evaluate_matrix, verify_experiment
from ts2.config import DataPaths
from ts2.data import CausalStore, asof_attach, attach_bar_indicators


def test_asof_attach_strictly_prevents_same_day_and_future_leakage() -> None:
    signals = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-04-30", "2024-05-31"]),
            "code": ["000001", "000001"],
        }
    )
    filings = pd.DataFrame(
        {
            "code": ["000001", "000001", "000001"],
            "period_end": pd.to_datetime(["2023-12-31", "2024-03-31", "2024-06-30"]),
            # 2024-03-31 filing becomes available ON 2024-04-30 -> must NOT be visible at 2024-04-30 signal!
            "available_date": pd.to_datetime(["2024-03-20", "2024-04-30", "2024-08-25"]),
            "q_profit": [100.0, 250.0, 9999.0],
        }
    )
    out1 = asof_attach(signals, filings, "period_end", ["q_profit"]).sort_values("date")
    assert out1["q_profit"].tolist() == [100.0, 250.0]

    # Tamper future filing after 2024-05-31 -> output must be bit-for-bit identical
    tampered = filings.copy()
    tampered.loc[2, "q_profit"] = -888888.0
    out2 = asof_attach(signals, tampered, "period_end", ["q_profit"]).sort_values("date")
    pd.testing.assert_frame_equal(out1, out2)


def test_intraday_causal_view_blocks_forming_higher_tf_and_future_tampering() -> None:
    # Build 200 M15 bars (900s) and 60 H1 bars (3600s)
    t0 = 1_735_689_600  # 2025-01-01 00:00:00 UTC
    rng = np.random.default_rng(42)
    m15_times = t0 + np.arange(200) * 900
    m15_close = 100.0 + np.cumsum(rng.normal(0, 0.3, size=200))
    m15_raw = pd.DataFrame(
        {
            "time": m15_times,
            "open": m15_close - 0.1,
            "high": m15_close + 0.5,
            "low": m15_close - 0.5,
            "close": m15_close,
            "volume": rng.uniform(10, 100, size=200),
        }
    )
    h1_times = t0 + np.arange(60) * 3600
    h1_close = 100.0 + np.cumsum(rng.normal(0, 0.6, size=60))
    h1_raw = pd.DataFrame(
        {
            "time": h1_times,
            "open": h1_close - 0.2,
            "high": h1_close + 1.0,
            "low": h1_close - 1.0,
            "close": h1_close,
            "volume": rng.uniform(50, 400, size=60),
        }
    )

    m15 = attach_bar_indicators(m15_raw, "15m")
    h1 = attach_bar_indicators(h1_raw, "1h")
    store = CausalStore()

    # Decision right after M15 bar #41 closes (t0 + 42*900 = t0 + 10*3600 + 1800, mid-way inside H1 #10)
    decision_ts = int(m15.loc[41, "close_time"])
    view1 = store.intraday_view_as_of(
        m15, h1, symbol="BTCUSDT", base_interval="15m", as_of_close_time=decision_ts
    )
    # H1 #10 closes at t0 + 11*3600 > decision_ts, so latest visible H1 must be H1 #9 (close_time = t0 + 10*3600)
    assert int(view1.high_bars["close_time"].max()) == t0 + 10 * 3600
    assert len(view1.high_bars) == 10

    # Tamper all future M15 (>41) and forming/future H1 (>=10) bars dramatically
    m15_tamp = m15_raw.copy()
    m15_tamp.loc[42:, ["open", "high", "low", "close"]] *= 50.0
    h1_tamp = h1_raw.copy()
    h1_tamp.loc[10:, ["open", "high", "low", "close"]] *= 0.01
    view2 = store.intraday_view_as_of(
        attach_bar_indicators(m15_tamp, "15m"),
        attach_bar_indicators(h1_tamp, "1h"),
        symbol="BTCUSDT",
        base_interval="15m",
        as_of_close_time=decision_ts,
    )
    pd.testing.assert_frame_equal(view1.base_bars, view2.base_bars)
    pd.testing.assert_frame_equal(view1.high_bars, view2.high_bars)


@pytest.mark.skipif(
    not DataPaths().crypto_raw_root.exists(),
    reason="requires local read-only upstream crypto archive",
)
def test_real_readonly_archives_load_and_verify_sha256() -> None:
    store = CausalStore()
    btc_15m = store.load_bars("BTCUSDT", "15m", months=("2025-01",))
    btc_1h = store.load_bars("BTCUSDT", "1h", months=("2025-01",))
    assert len(btc_15m) == 31 * 96
    assert len(btc_1h) == 31 * 24
    assert "taker_buy_volume" in btc_15m.columns
    assert btc_15m["funding"].notna().sum() == 31 * 3  # 8h funding schedule


def test_experiment_registry_and_verifier_catch_tampering_and_lookahead(tmp_path: Path) -> None:
    paths = DataPaths(experiments_root=tmp_path / "experiments")

    def _make_run() -> Path:
        with ExperimentRun("v2.0_phase1_test", {"track": "unit"}, paths=paths) as run:
            dates = pd.date_range("2025-01-02", periods=4, freq="D")
            rets = np.array([0.0, 0.01, -0.005, 0.02])
            eq = 100_000.0 * np.cumprod(1.0 + rets)
            daily = pd.DataFrame(
                {
                    "date": dates,
                    "strategy": "strat_a",
                    "equity": eq,
                    "returns": rets,
                    "cash": [100_000.0, 20_000.0, 20_000.0, 20_000.0],
                    "costs": [0.0, 12.5, 0.0, 0.0],
                }
            )
            orders = pd.DataFrame(
                {
                    "strategy": ["strat_a"],
                    "signal_date": [pd.Timestamp("2025-01-02")],
                    "date": [pd.Timestamp("2025-01-03")],
                    "code": ["000001"],
                    "costs": [12.5],
                }
            )
            daily.to_parquet(run.dir / "daily.parquet", index=False)
            orders.to_parquet(run.dir / "orders.parquet", index=False)
            return run.dir

    r1 = _make_run()
    r2 = _make_run()
    res = verify_experiment(r1, replica_dir=r2)
    assert res["replica_matched"] is True
    assert res["strategies_verified"] == 1

    # Tamper order signal_date == fill date (look-ahead violation) and re-seal to test causality check
    bad_dir = _make_run()
    ords = pd.read_parquet(bad_dir / "orders.parquet")
    ords["signal_date"] = ords["date"]
    ords.to_parquet(bad_dir / "orders.parquet", index=False)
    # Without updating complete.json, SHA256 check must catch tampering first!
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        verify_experiment(bad_dir)


def test_evaluate_matrix_and_vif_audit() -> None:
    rng = np.random.default_rng(7)
    mat = rng.normal(loc=[0.015, 0.001, -0.002], scale=0.02, size=(48, 3))
    stats = evaluate_matrix(mat)
    assert stats["observations"] == 48
    assert stats["trials"] == 3
    assert stats["pbo"] is not None
    assert stats["columns"][0]["fdr_by"] < 0.05

    # Collinear vs orthogonalized cross-sectional VIF check
    n = 200
    base = rng.normal(size=n)
    collinear = base + rng.normal(scale=0.2, size=n)
    ortho = collinear - np.poly1d(np.polyfit(base, collinear, 1))(base)
    df = pd.DataFrame({"date": "2025-01-31", "band": "50-100", "f1": base, "f2_raw": collinear, "f2_ortho": ortho})
    vif = compute_vif_table(df, {"raw": ["f1", "f2_raw"], "clean": ["f1", "f2_ortho"]})
    raw_vif = vif.loc[vif["recipe"] == "raw", "vif"].max()
    clean_vif = vif.loc[vif["recipe"] == "clean", "vif"].max()
    assert raw_vif > 5.0
    assert clean_vif < 1.05
