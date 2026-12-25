"""Phase 3 tests: Frozen Value Area zero-leakage, 3-layer CVD, Single-Vote Flow, Options, RR1 & Half-Close."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from ts2.audit import verify_experiment
from ts2.config import DataPaths
from ts2.data import attach_bar_indicators
from ts2.intraday import (
    OrderBookState,
    aggregate_orderflow_vote,
    compute_dynamic_profile,
    compute_options_metrics,
    compute_tradeflow_features,
    detect_micro_events,
    enforce_rr1_bounds,
    evaluate_persistent_heat_walls,
    extract_card_features,
    macro_similarity,
    run_intraday_ablation,
)


def test_frozen_value_area_is_immune_to_current_breakout_extremes() -> None:
    t0 = 1_735_689_600
    n = 40
    # First 38 bars trade tightly inside [99.0, 101.0]; last 2 bars break out above 101.0
    highs = np.full(n, 100.6)
    lows = np.full(n, 99.4)
    closes = np.full(n, 100.0)
    vols = np.full(n, 50.0)
    highs[-2:] = [103.0, 104.0]
    lows[-2:] = [101.2, 102.0]
    closes[-2:] = [102.5, 103.5]
    df1 = attach_bar_indicators(
        pd.DataFrame({"time": t0 + np.arange(n) * 900, "open": closes - 0.1, "high": highs, "low": lows, "close": closes, "volume": vols}),
        "15m",
    )
    vp1 = compute_dynamic_profile(df1, "15m")
    assert vp1["available"] is True
    assert vp1["event"] == "accept_above"

    # Mutate last 2 bars into an extreme 50x volume spike to 180.0 -> frozen_val and frozen_vah MUST NOT CHANGE!
    df2 = df1.copy()
    df2.loc[n - 2 :, "high"] = 180.0
    df2.loc[n - 2 :, "close"] = 175.0
    df2.loc[n - 2 :, "volume"] = 500_000.0
    vp2 = compute_dynamic_profile(df2, "15m")
    assert vp1["frozen_val"] == vp2["frozen_val"]
    assert vp1["frozen_vah"] == vp2["frozen_vah"]


def test_three_layer_cvd_divergence_and_single_vote_collinearity_law() -> None:
    t0 = 1_735_689_600
    n = 30
    times = t0 + np.arange(n) * 900
    closes = np.linspace(100.0, 105.0, n)
    vols = np.full(n, 100.0)
    # Earlier rally had strong taker buying (80/100 -> delta +60), final bar makes new high on net selling (20/100 -> delta -60)
    buys = np.full(n, 65.0)
    buys[10:15] = 85.0
    buys[-5:] = 20.0
    closes[-1] = 108.0  # New 20-bar closing high while CVD fell!

    df = pd.DataFrame(
        {
            "time": times,
            "open": closes - 0.2,
            "high": closes + 0.4,
            "low": closes - 0.4,
            "close": closes,
            "volume": vols,
            "taker_buy_volume": buys,
        }
    )
    tf = compute_tradeflow_features(df, "15m")
    assert tf["available"] is True
    assert tf["divergence"] == "bearish"

    # Single-vote aggregator collapses flow + book + futures taker_ratio into ONE bounded [-1, 1] vote
    vote = aggregate_orderflow_vote(
        flow=tf,
        book={"quality": "live", "ofi_1m": -120.0, "bid_depth": 100.0, "ask_depth": 100.0},
        futures={"taker_ratio": 0.65},
    )
    assert vote["available"] is True
    assert vote["active_submetrics"] == 4
    assert -1.0 <= float(vote["flow_vote"]) < 0.0
    assert vote["direction"] == "bearish"


def test_passive_absorption_orderbook_recovery_and_persistent_heat_walls() -> None:
    ob = OrderBookState(
        bids=[(100.0, 50.0), (99.9, 50.0), (99.8, 50.0), (99.7, 50.0), (99.6, 50.0)],
        asks=[(100.1, 50.0), (100.2, 50.0), (100.3, 50.0), (100.4, 50.0), (100.5, 50.0)],
    )
    # Ask depth starts at 250, gets hit down to 100 (<=80% of 250), then refills to 230 (recovery = 130/150 = 86.7% >= 70%)
    ob.apply_snapshot_update(1010.0, [], [(100.1, 50.0)])
    ob.apply_snapshot_update(1025.0, [], [(100.1, 10.0), (100.2, 10.0), (100.3, 10.0), (100.4, 35.0), (100.5, 35.0)])
    ob.apply_snapshot_update(1045.0, [], [(100.1, 46.0), (100.2, 46.0), (100.3, 46.0), (100.4, 46.0), (100.5, 46.0)])
    feats = ob.features(1050.0)
    assert float(feats["ask_recovery"]) >= 0.70

    # Heavy aggressive buying (+80% imbalance) in last minute, yet price moves <= 1 spread (0.1) -> BUY_ABSORPTION_CANDIDATE
    trades = [(900.0 + i * 5.0, 100.0, 1.0) for i in range(15)] + [
        (1005.0 + i * 5.0, 100.05, 10.0) for i in range(8)
    ]
    events = detect_micro_events(trades, feats, 1050.0)
    assert "BUY_ABSORPTION_CANDIDATE" in events

    # Anti-spoofing heat walls: bin 105 has 5x median volume continuously across 6 minutes
    buckets = {}
    for m_idx in range(6):
        m_ts = 600 + m_idx * 60
        row = {b: (10.0, 10.0, 6) for b in range(95, 106)}
        row[104] = (0.0, 150.0, 6)  # Persistent ask wall above price=100
        buckets[m_ts] = row
    heat = evaluate_persistent_heat_walls(buckets, now_sec=950.0, price=100.0, bin_size=1.0, atr=3.0)
    assert heat["available"] is True
    assert len(heat["ask_walls"]) == 1
    assert heat["ask_walls"][0]["persist_min"] >= 5


def test_options_dual_sided_atm_rr25_and_rr1_sl_lock() -> None:
    contracts = [
        {"strike": 100.0, "side": "C", "iv": 0.50, "delta": 0.52, "oi": 200.0, "gamma": 0.02},
        {"strike": 100.0, "side": "P", "iv": 0.54, "delta": -0.48, "oi": 300.0, "gamma": 0.02},
        {"strike": 110.0, "side": "C", "iv": 0.48, "delta": 0.20, "oi": 500.0, "gamma": 0.01},
        {"strike": 105.0, "side": "C", "iv": 0.49, "delta": 0.30, "oi": 150.0, "gamma": 0.015},
        {"strike": 95.0, "side": "P", "iv": 0.56, "delta": -0.30, "oi": 250.0, "gamma": 0.015},
        {"strike": 90.0, "side": "P", "iv": 0.60, "delta": -0.20, "oi": 600.0, "gamma": 0.01},
    ]
    opt = compute_options_metrics(contracts, index_price=100.2, hours_to_expiry=24.0)
    assert opt["atm_strike"] == 100.0
    assert pytest.approx(opt["atm_iv"]) == 0.52
    # Call 25D = 0.485, Put 25D = 0.58 -> RR25 = -0.095 (bearish put skew)
    assert pytest.approx(opt["rr25"]) == -0.095
    assert opt["net_gex"] is None and opt["position_sign_known"] is False

    # RR1 clamp ONLY moves SL, never entry or tp1!
    sl_far, t1, t2 = enforce_rr1_bounds("buy", entry=100.0, sl=99.0, tp1=103.0, tp2=106.0)
    assert t1 == 103.0 and t2 == 106.0 and pytest.approx(sl_far) == 98.0  # RR1 clamped from 3.0 -> 1.5
    sl_near, t1b, _ = enforce_rr1_bounds("buy", entry=100.0, sl=94.0, tp1=103.0, tp2=106.0)
    assert t1b == 103.0 and pytest.approx(sl_near) == 97.0  # RR1 clamped from 0.5 -> 1.0

    # 23-D macro similarity prevents 7-field profile from overwhelming 2-field options
    f_a = extract_card_features({"profile": {"location": "above_vah", "event": "accept_above"}, "options": {"atm_iv": 0.50}})
    f_b = extract_card_features({"profile": {"location": "above_vah", "event": "accept_above"}, "options": {"atm_iv": 0.75}})
    # Profile section = 1.0, Options section = 0.0 -> Macro average MUST be exactly 0.50!
    assert pytest.approx(macro_similarity(f_a, f_b)) == 0.50


@pytest.mark.skipif(
    not DataPaths().crypto_raw_root.exists(),
    reason="requires local read-only upstream crypto archive",
)
def test_real_binance_intraday_ablation_and_replica_verification(tmp_path: Path) -> None:
    paths = DataPaths(experiments_root=tmp_path / "experiments")
    run1 = run_intraday_ablation(paths=paths, symbols=("BTCUSDT",), months=("2025-01",))
    run2 = run_intraday_ablation(paths=paths, symbols=("BTCUSDT",), months=("2025-01",))
    audit = verify_experiment(run1, replica_dir=run2)
    assert audit["replica_matched"] is True
    assert audit["strategies_verified"] == 8  # 4 ablation variants x 2 cost multipliers (1x, 2x)


@pytest.mark.skipif(
    not DataPaths().crypto_raw_root.exists(),
    reason="requires local read-only upstream crypto archive",
)
def test_causal_4h_resampling_matches_native_archive_and_funding_carry() -> None:
    from ts2.data import CausalStore, resample_bars_causally
    from ts2.intraday import simulate_funding_carry

    store = CausalStore()
    bars_1h = store.load_bars("BTCUSDT", "1h", months=("2025-01",))
    bars_4h_native = store.load_bars("BTCUSDT", "4h", months=("2025-01",))
    bars_4h_synth = resample_bars_causally(bars_1h, "4h")

    assert len(bars_4h_synth) == len(bars_4h_native)
    for col in ("time", "close_time", "open", "high", "low", "close", "volume", "taker_buy_volume", "trade_count", "atr", "ema20"):
        np.testing.assert_allclose(
            bars_4h_synth[col].to_numpy(dtype=float),
            bars_4h_native[col].to_numpy(dtype=float),
            rtol=1e-9,
            atol=1e-9,
            equal_nan=True,
        )

    # Full 16-month 4H & 1D causal synthesis + 8H delta-neutral funding carry under 1x two-leg friction
    full_4h = store.load_bars("BTCUSDT", "4h", months=None)
    full_1d = store.load_bars("BTCUSDT", "1d", months=None)
    assert len(full_4h) > 2800 and len(full_1d) >= 480
    c_led, c_trd = simulate_funding_carry(full_4h, cost_mult=1.0)
    assert float(c_led["equity"].iloc[-1]) > float(c_led["equity"].iloc[0])
    assert float(c_led["drawdown"].min()) > -0.03
    assert len(c_trd) >= 1
    assert (c_trd["signal_time"] < c_trd["entry_time"]).all()

    from ts2.intraday import simulate_4h_trend_micro

    t_led, t_trd = simulate_4h_trend_micro(full_4h, full_1d, micro_gated=True, cost_mult=1.0)
    assert len(t_led) == len(full_4h)
    assert len(t_trd) >= 1
    assert (t_trd["signal_time"] < t_trd["entry_time"]).all()
