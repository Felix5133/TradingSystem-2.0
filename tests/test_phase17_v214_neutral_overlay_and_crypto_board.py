"""Phase 17 (v2.14) offline synthetic contract tests:
- A-share market-neutral 6-policy causal risk overlay (zero lookahead)
- Baseline exact identity, one-way switch friction & lagged CH-3 RF cash accrual
- Track B 15m/1h/4h multi-timeframe confluence scoring & zero-external-link HTML board
- CLI --help & portal rendering integration
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ts2.cli import main as cli_main
from ts2.config import DataPaths
from ts2.desk.crypto_board import (
    compute_mtf_confluence,
    render_crypto_board_html,
    render_crypto_board_markdown,
)
from ts2.desk.portal import build_experiment_dashboard, build_research_portal
from ts2.equities.neutral_risk_overlay import (
    OVERLAY_POLICIES,
    compute_causal_overlay_exposures,
    compute_lagged_daily_rf,
    replay_neutral_overlay,
)


def _synth_series(n: int = 240, seed: int = 2026) -> tuple[pd.Series, pd.Series, pd.Series, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-02", periods=n)
    nr = pd.Series(rng.normal(0.0002, 0.0055, n), index=idx)
    lr = pd.Series(rng.normal(0.0005, 0.012, n), index=idx)
    hr = lr * 0.75 + pd.Series(rng.normal(0.0, 0.008, n), index=idx)
    months = pd.date_range("2023-12-31", "2025-02-28", freq="ME")
    ch3 = pd.DataFrame({"rf_mon": np.full(len(months), 0.0021)}, index=months)
    return nr, lr, hr, ch3


def test_neutral_overlay_zero_lookahead() -> None:
    nr, lr, hr, _ = _synth_series(240, seed=7)
    exp_base = compute_causal_overlay_exposures(nr, lr, hr)

    t_pos = 150
    nr_mod = nr.copy()
    lr_mod = lr.copy()
    hr_mod = hr.copy()
    nr_mod.iloc[t_pos:] = -0.15
    lr_mod.iloc[t_pos:] = 0.12
    hr_mod.iloc[t_pos:] = -0.12
    exp_mod = compute_causal_overlay_exposures(nr_mod, lr_mod, hr_mod)

    for pol in OVERLAY_POLICIES:
        pd.testing.assert_series_equal(exp_base[pol].iloc[: t_pos + 1], exp_mod[pol].iloc[: t_pos + 1])


def test_neutral_overlay_baseline_identity_and_switch_cost() -> None:
    nr, lr, hr, ch3 = _synth_series(200, seed=19)
    # Introduce a drawdown to force frequent switching in resid_dd_throttle
    nr.iloc[70:90] = -0.004
    nr.iloc[90:120] = 0.003
    rf_d = compute_lagged_daily_rf(nr.index, ch3)
    exps = compute_causal_overlay_exposures(nr, lr, hr)

    led_base = replay_neutral_overlay(nr, exps["baseline_unmanaged"], rf_d, switch_cost_bps=15.0)
    expected_eq = 20_000_000.0 * (1.0 + nr).cumprod()
    assert np.allclose(led_base["equity"].to_numpy(dtype=float), expected_eq.to_numpy(dtype=float), rtol=1e-12, atol=1e-6)
    assert float(led_base["turnover"].sum()) == 0.0

    led_low = replay_neutral_overlay(nr, exps["resid_dd_throttle"], rf_d, switch_cost_bps=0.0)
    led_high = replay_neutral_overlay(nr, exps["resid_dd_throttle"], rf_d, switch_cost_bps=50.0)
    assert float(led_high["turnover"].sum()) > 0.0
    assert float(led_high["equity"].iloc[-1]) < float(led_low["equity"].iloc[-1])


def test_neutral_overlay_cash_accrues_lagged_rf() -> None:
    idx = pd.bdate_range("2025-01-02", periods=30)
    nr = pd.Series(0.0, index=idx)
    exp = pd.Series(0.5, index=idx)
    # Dec 2024 known RF = 0.0021; Jan 2025 & Feb 2025 tampered huge to verify strict lag
    ch3 = pd.DataFrame(
        {"rf_mon": [0.0021, 0.09, 0.20]},
        index=pd.to_datetime(["2024-12-31", "2025-01-31", "2025-02-28"]),
    )
    rf_d = compute_lagged_daily_rf(idx, ch3)
    expected_jan_day = (1.0 + 0.0021) ** (1.0 / 21.0) - 1.0
    jan_mask = idx.month == 1
    assert np.allclose(rf_d[jan_mask], expected_jan_day, atol=1e-12)

    led = replay_neutral_overlay(nr, exp, rf_d, switch_cost_bps=0.0)
    assert np.allclose(led["returns"].to_numpy(dtype=float)[jan_mask], 0.5 * expected_jan_day, atol=1e-12)
    assert float(led["equity"].iloc[-1]) > 20_000_000.0


def test_mtf_confluence_scoring_rules() -> None:
    c_trend = compute_mtf_confluence(
        {
            "15m": {"orderflow_single_vote": {"flow_vote": 0.4}, "price_action": {"cycle": "上涨通道"}},
            "1h": {"orderflow_single_vote": {"flow_vote": 0.5}, "price_action": {"cycle": "突破上涨"}},
            "4h": {"orderflow_single_vote": {"flow_vote": 0.6}, "price_action": {"cycle": "上涨趋势"}},
        },
        {"carry_state": "FLAT_DEFENSIVE", "donchian20_low": 90000.0, "donchian20_high": 95000.0},
    )
    assert c_trend["actionable_regime"] == "TREND_LONG_ALIGNED"
    assert float(c_trend["confluence_score"]) > 0.4

    c_maker = compute_mtf_confluence(
        {
            "15m": {"orderflow_single_vote": {"flow_vote": -0.1}, "price_action": {"cycle": "震荡区间"}, "volume_profile": {"location": "above_vah", "event": "reject_above"}},
            "4h": {"orderflow_single_vote": {"flow_vote": 0.05}, "price_action": {"cycle": "震荡区间"}},
        },
        {"carry_state": "FLAT_DEFENSIVE"},
    )
    assert c_maker["actionable_regime"] == "MAKER_RANGE_REVERSAL_WATCH"

    c_carry = compute_mtf_confluence(
        {
            "15m": {"orderflow_single_vote": {"flow_vote": 0.0}, "price_action": {"cycle": "震荡区间"}, "volume_profile": {"location": "inside_va", "event": "none"}},
            "4h": {"orderflow_single_vote": {"flow_vote": 0.0}, "price_action": {"cycle": "震荡区间"}},
        },
        {"carry_state": "ACTIVE_CARRY_ENTRY"},
    )
    assert c_carry["actionable_regime"] == "CARRY_YIELD_ACTIVE"

    c_neutral = compute_mtf_confluence(
        {"4h": {"orderflow_single_vote": {"flow_vote": 0.0}, "price_action": {"cycle": "震荡区间"}}},
        {"carry_state": "FLAT_DEFENSIVE"},
    )
    assert c_neutral["actionable_regime"] == "NEUTRAL_OBSERVE"


def test_crypto_board_markdown_and_zero_external_html() -> None:
    board = {
        "board_tag": "2025-01",
        "generated_utc": "2026-12-27 04:20:00 UTC",
        "mode": "OFFLINE_READONLY_SIGNAL_BOARD",
        "deployable": False,
        "holdout_promoted": False,
        "symbols": {
            "BTCUSDT": {
                "confluence": {
                    "confluence_score": 0.31,
                    "aligned_tfs": ["1h", "4h"],
                    "actionable_regime": "TREND_LONG_ALIGNED",
                    "carry_state": "ACTIVE_CARRY_ENTRY",
                    "donchian20_low": 92000.0,
                    "donchian20_high": 98000.0,
                    "chandelier_stop_dist": 3100.0,
                    "funding_fast9_ann": 0.11,
                    "funding_slow21_ann": 0.08,
                    "summary_cn": "跨周期偏多共振",
                },
                "timeframes": {
                    "4h": {
                        "as_of_close_time": 1738368000,
                        "price_action": {"cycle": "上涨通道"},
                        "volume_profile": {"frozen_val": 93000.0, "poc": 95000.0, "frozen_vah": 96500.0, "location": "above_vah", "event": "accept_above"},
                        "orderflow_single_vote": {"flow_vote": 0.45, "direction": "bullish"},
                        "cvd_divergence": None,
                    }
                },
            }
        },
    }
    md = render_crypto_board_markdown(board)
    html = render_crypto_board_html(board)
    assert "TREND_LONG_ALIGNED" in md and "BTCUSDT" in md and "OFFLINE_READONLY_SIGNAL_BOARD" in md
    assert "TREND_LONG_ALIGNED" in html and "OFFLINE_READONLY_SIGNAL_BOARD" in html
    assert "http://" not in html and "https://" not in html


def test_v214_cli_help_and_portal_integration(tmp_path: Path) -> None:
    for cmd in ("neutral-overlay-audit", "crypto-signal-board"):
        with pytest.raises(SystemExit) as exc:
            cli_main([cmd, "--help"])
        assert exc.value.code == 0

    exp_dir = tmp_path / "experiments" / "exp_v214"
    exp_dir.mkdir(parents=True)
    (exp_dir / "protocol.json").write_text(
        json.dumps({"version": "ts2_neutral_overlay_v214", "created_utc": "2026-12-27T04:20:00Z"}),
        encoding="utf8",
    )
    pd.DataFrame(
        [{"base_sleeve": "neutral/equal_rf_cash", "policy": "resid_dd_throttle", "window": "2026_01_09", "n_days": 181, "net_return": -0.02, "annual_return": -0.03, "annual_vol": 0.05, "sharpe": -0.5, "sortino": -0.6, "max_drawdown": -0.04, "calmar": -0.7, "mean_exposure": 0.6, "annual_switch_turnover": 1.2, "total_switch_cost_bps": 12.0, "sharpe_retention_vs_base": 0.8, "dd_reduction_bps_vs_base": 350.0}]
    ).to_csv(exp_dir / "neutral_overlay_summary.csv", index=False)

    dash = build_experiment_dashboard(exp_dir)
    assert "A 股中性线 6 套严格因果风控叠层消融" in dash.read_text(encoding="utf8")

    cb_dir = tmp_path / "paper_desk" / "crypto_board"
    cb_dir.mkdir(parents=True)
    (cb_dir / "latest_board.html").write_text("<html></html>", encoding="utf8")
    (cb_dir / "latest_board.json").write_text(
        json.dumps({"board_tag": "latest", "symbols": {"BTCUSDT": {"confluence": {"actionable_regime": "NEUTRAL_OBSERVE", "confluence_score": 0.12}}}}),
        encoding="utf8",
    )
    paths = DataPaths(experiments_root=tmp_path / "experiments", paper_root=tmp_path / "paper_desk")
    portal_p = build_research_portal(paths=paths)
    p_html = portal_p.read_text(encoding="utf8")
    assert "赛道 B 15m/1h/4h 多周期只读微结构信号看板" in p_html
    assert "../paper_desk/crypto_board/latest_board.html" in p_html
    assert "http://" not in p_html and "https://" not in p_html
