"""Phase 19 (v2.16) offline synthetic contract tests:
- `apply_wick_expansion` OHLC/ATR invariants
- `simulate_4h_trend_micro` default-parameter backward compatibility
- Adverse `extra_stop_slip_bps` strictly reduces stop-exit net R & equity
- `entry_delay_bars=1` strictly shifts entry_time >= 2 bars past signal_time
- Dossier indexing for real Track B & v2.16 track names
- CLI --help & portal rendering for `exec_stress_scenarios.csv`
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ts2.audit.dossier import collect_executive_dossier
from ts2.cli import main as cli_main
from ts2.config import DataPaths
from ts2.data.ashare import sha256_file
from ts2.desk.portal import build_experiment_dashboard
from ts2.intraday.exec_stress import apply_wick_expansion
from ts2.intraday.trend import simulate_4h_trend_micro


def _synth_4h_and_1d_bars(n: int = 160) -> tuple[pd.DataFrame, pd.DataFrame]:
    t0 = 1_700_000_000
    step = 14400
    close_times = np.array([t0 + (i + 1) * step for i in range(n)], dtype=np.int64)
    # Build clear breakout up -> rally -> sharp drop to trigger Chandelier trailing stop
    px = np.full(n, 100.0, dtype=float)
    for i in range(1, n):
        if 65 <= i <= 95:
            px[i] = px[i - 1] * 1.015
        elif 96 <= i <= 125:
            px[i] = px[i - 1] * 0.985
        else:
            px[i] = px[i - 1] + (0.05 if i % 2 == 0 else -0.05)

    opens = np.r_[px[0], px[:-1]]
    closes = px
    highs = np.maximum(opens, closes) * 1.005
    lows = np.minimum(opens, closes) * 0.995
    base_df = pd.DataFrame(
        {
            "open_time": close_times - step,
            "close_time": close_times,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": np.full(n, 1000.0),
            "atr": np.full(n, 1.5),
            "ema20": pd.Series(closes).ewm(span=20, adjust=False).mean().to_numpy(dtype=float),
            "funding": np.zeros(n),
        }
    )
    high_df = pd.DataFrame(
        {
            "close_time": close_times[::2],
            "close": closes[::2],
            "ema20": np.full(len(close_times[::2]), 90.0),  # keep high-tf bullish
        }
    )
    return base_df, high_df


def test_apply_wick_expansion_preserves_ohlc_invariants() -> None:
    b_df, _ = _synth_4h_and_1d_bars(60)
    same = apply_wick_expansion(b_df, 1.0)
    pd.testing.assert_frame_equal(same, b_df)

    exp = apply_wick_expansion(b_df, 1.5)
    np.testing.assert_allclose(exp["open"], b_df["open"])
    np.testing.assert_allclose(exp["close"], b_df["close"])
    np.testing.assert_allclose(exp["atr"], b_df["atr"])
    body_hi = np.maximum(b_df["open"], b_df["close"])
    body_lo = np.minimum(b_df["open"], b_df["close"])
    assert (exp["high"] >= body_hi).all()
    assert (exp["low"] <= body_lo).all()
    assert (exp["low"] > 0.0).all()
    np.testing.assert_allclose(exp["high"] - body_hi, (b_df["high"] - body_hi) * 1.5)


def test_trend_default_params_backward_compatible() -> None:
    b_df, h_df = _synth_4h_and_1d_bars(140)
    l1, t1 = simulate_4h_trend_micro(b_df, h_df, micro_gated=False)
    l2, t2 = simulate_4h_trend_micro(b_df, h_df, micro_gated=False, extra_stop_slip_bps=0.0, entry_delay_bars=0)
    pd.testing.assert_frame_equal(l1, l2)
    pd.testing.assert_frame_equal(t1, t2)


def test_extra_stop_slip_strictly_reduces_stop_exit_pnl() -> None:
    b_df, h_df = _synth_4h_and_1d_bars(140)
    l0, t0 = simulate_4h_trend_micro(b_df, h_df, micro_gated=False, extra_stop_slip_bps=0.0)
    l50, t50 = simulate_4h_trend_micro(b_df, h_df, micro_gated=False, extra_stop_slip_bps=50.0)
    assert not t0.empty and (t0["exit_reason"] == "chandelier_trail_stop").any()
    assert float(l50["equity"].iloc[-1]) < float(l0["equity"].iloc[-1])
    s0 = float(t0.loc[t0["exit_reason"] == "chandelier_trail_stop", "net_r"].iloc[0])
    s50 = float(t50.loc[t50["exit_reason"] == "chandelier_trail_stop", "net_r"].iloc[0])
    assert s50 < s0


def test_entry_delay_shifts_entry_time_by_one_bar() -> None:
    b_df, h_df = _synth_4h_and_1d_bars(140)
    _, t0 = simulate_4h_trend_micro(b_df, h_df, micro_gated=False, entry_delay_bars=0)
    _, t1 = simulate_4h_trend_micro(b_df, h_df, micro_gated=False, entry_delay_bars=1)
    assert not t0.empty and not t1.empty
    # Every delayed trade must enter at least 2 bars (2 * 14400s) after signal_time
    assert (t1["entry_time"] - t1["signal_time"] >= 2 * 14400).all()
    assert int(t1["entry_time"].iloc[0]) == int(t0["entry_time"].iloc[0]) + 14400


def test_dossier_indexes_real_track_b_and_v216_tracks(tmp_path: Path) -> None:
    exp_root = tmp_path / "experiments"
    for idx_i, (ver, trk, fname, rows) in enumerate(
        [
            ("ts2_intraday_robustness_v23", "intraday_4h_plateau_and_multi_crypto_robustness_2_3", "plateau_grid_summary.csv", [{"strategy": "MULTI/4h/vol_adaptive_core/cost_1x", "sharpe_ann": 1.75}]),
            ("ts2_intraday_15m_maker_v26", "intraday_15m_va_maker_reversal_2_6", "maker_15m_summary.csv", [{"symbol": "ETHUSDT", "net_return": 0.036}]),
            ("ts2_intraday_ts_momentum_v27", "intraday_1h_rolling_ts_momentum_and_tripillar_2_7", "ts_momentum_summary.csv", [{"symbol": "BTCUSDT"}]),
            ("ts2_intraday_exec_stress_v216", "intraday_exec_stress_2_16", "exec_stress_scenarios.csv", [{"symbol": "MULTI", "scenario": "combined_exec_swan", "net_return": 0.042, "sharpe_retention_vs_base": 0.55}]),
        ]
    ):
        ed = exp_root / f"exp{idx_i:029d}"
        ed.mkdir(parents=True)
        (ed / "protocol.json").write_text(json.dumps({"version": ver, "track": trk, "created_utc": "2026-12-27T04:40:00Z"}), encoding="utf8")
        pd.DataFrame(rows).to_csv(ed / fname, index=False)
        hashes = {fn: sha256_file(ed / fn) for fn in ("protocol.json", fname)}
        (ed / "complete.json").write_text(json.dumps(hashes), encoding="utf8")

    dos = collect_executive_dossier(paths=DataPaths(experiments_root=exp_root, paper_root=tmp_path / "paper"))
    mods = [r["module"] for r in list(dos["track_b_audit"])]
    assert any("参数高原" in m for m in mods)
    assert any("被动 Maker" in m for m in mods)
    assert any("1H 滚动时序动量" in m for m in mods)
    assert any("执行退化与插针滑点" in m for m in mods)


def test_v216_cli_and_portal_registration(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        cli_main(["intraday-exec-stress", "--help"])
    assert exc.value.code == 0

    ed = tmp_path / "exp_v216"
    ed.mkdir()
    (ed / "protocol.json").write_text(json.dumps({"version": "ts2_intraday_exec_stress_v216", "created_utc": "2026-12-27T04:40:00Z"}), encoding="utf8")
    pd.DataFrame([{"symbol": "MULTI", "scenario": "base_1x", "net_return": 0.0967, "sharpe_ann": 1.75}]).to_csv(ed / "exec_stress_scenarios.csv", index=False)
    dash = build_experiment_dashboard(ed)
    html = dash.read_text(encoding="utf8")
    assert "极端执行退化/插针滑点压力矩阵" in html
    assert "http://" not in html and "https://" not in html
