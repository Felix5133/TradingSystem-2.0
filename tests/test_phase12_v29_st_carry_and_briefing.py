"""Offline synthetic unit tests for TS2 v2.9: ST blindspots, delisting writeoff stress, 8H carry stress, paper exec_hint, and briefing upgrade."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ts2.desk.briefing import build_briefing_markdown
from ts2.desk.paper import init_paper_book, load_paper_book, plan_rebalance_from_sample
from ts2.equities.st_delist_audit import (
    apply_delist_haircut_stress,
    build_union_st_mask,
    select_annual_worst_shock_events,
)
from ts2.intraday.carry import simulate_funding_carry
from ts2.intraday.carry_stress import simulate_funding_carry_stressed


def _make_synthetic_panel() -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=10)
    codes = ["000001", "000002", "600000"]
    idx = pd.MultiIndex.from_product([dates, codes], names=["date", "code"])
    df = pd.DataFrame(
        {
            "open": 10.0,
            "close": 10.0,
            "pre_close": 10.0,
            "amount": 5e7,
            "factor": 1.0,
            "st": False,
            "tradable": True,
            "delisted": False,
        },
        index=idx,
    )
    # Panel natively marks 000001 ST on first 2 days
    df.loc[(dates[:2], "000001"), "st"] = True
    # 000002 drops -10% on day 4 (used in shock selection test)
    df.loc[(dates[4], "000002"), "close"] = 9.0
    # 600000 halted on day 7
    df.loc[(dates[7], "600000"), "tradable"] = False
    return df


def test_union_st_mask_detects_cross_source_blindspots() -> None:
    panel = _make_synthetic_panel()
    dates = panel.index.unique("date").sort_values()

    qlib_st = pd.DataFrame(
        {
            "code": ["000001", "000002"],
            "start": [dates[0], dates[2]],
            "end": [dates[1], dates[4]],
        }
    )
    baostock_st = pd.DataFrame(
        {
            "date": [dates[3], dates[4], dates[5]],
            "code": ["000002", "600000", "600000"],
            "is_st": [True, True, True],
        }
    )

    union_st, cross_df, blind_df = build_union_st_mask(panel, qlib_st, baostock_st)
    assert len(union_st) == len(panel)
    # 000001: 2 native rows; 000002: 3 missed Qlib rows; 600000: 2 missed Baostock rows -> 7 union rows
    assert int(union_st.sum()) == 7
    u_row = cross_df[cross_df["source"] == "union_all_3"].iloc[0]
    assert int(u_row["panel_missed_obs_rows"]) == 5
    assert int(u_row["panel_missed_unique_codes"]) == 2
    assert list(blind_df["code"]) == ["000002", "600000"]
    assert int(blind_df.set_index("code").loc["000002", "missed_trading_days"]) == 3
    assert int(blind_df.set_index("code").loc["600000", "missed_trading_days"]) == 2


def test_delist_haircut_stress_monotonic_and_zero_invariant() -> None:
    panel = _make_synthetic_panel()
    dates = panel.index.unique("date").sort_values()
    holdings = {d: {"000001": 0.5, "000002": 0.5} for d in dates}
    # Add an unheld stock event to confirm zero impact when weight is 0
    events = select_annual_worst_shock_events(panel, holdings, max_events_per_year=1)
    assert len(events) == 1
    assert events[0]["code"] == "000001"  # native ST triggers held_st priority
    events_with_unheld = events + [
        {"year": 2024, "date": str(dates[5].date()), "code": "600000", "weight_at_shock": 0.0, "reason": "unheld"}
    ]

    base_r = pd.Series(0.002, index=dates, dtype=float)
    base_r.iloc[0] = 0.0

    led0, meta0 = apply_delist_haircut_stress(base_r, holdings, events_with_unheld, haircut_fraction=0.0, initial_capital=1_000_000.0)
    assert np.allclose(led0["returns"].to_numpy(), base_r.to_numpy())
    assert meta0["triggered_events"] == 1.0
    assert meta0["total_haircut_drag"] == 0.0

    finals = []
    for h in (0.50, 0.80, 1.00):
        led_h, meta_h = apply_delist_haircut_stress(base_r, holdings, events_with_unheld, haircut_fraction=h, initial_capital=1_000_000.0)
        assert meta_h["triggered_events"] == 1.0
        finals.append(float(led_h["equity"].iloc[-1]))
    assert finals[0] > finals[1] > finals[2]


def test_carry_stress_causality_cooldown_basis_and_adl() -> None:
    n = 120
    close_times = 1_700_000_000 + np.arange(n, dtype=np.int64) * 14400
    fundings = np.full(n, 0.0002, dtype=float)
    # Insert a negative funding regime mid-sample
    fundings[55:80] = -0.0003
    opens = np.full(n, 100.0, dtype=float)
    highs = np.full(n, 101.0, dtype=float)
    closes = np.full(n, 100.5, dtype=float)
    # Insert a 4H short-squeeze jump while active
    highs[35] = 109.0
    closes[35] = 107.0

    bdf = pd.DataFrame(
        {
            "close_time": close_times,
            "funding": fundings,
            "open": opens,
            "high": highs,
            "close": closes,
        }
    )

    # 1) Exact parity with legacy simulate_funding_carry under default stress knobs
    led_ref, trd_ref = simulate_funding_carry(bdf)
    led_def, trd_def, st_def = simulate_funding_carry_stressed(bdf)
    assert np.allclose(led_def["equity"].to_numpy(), led_ref["equity"].to_numpy())
    assert len(trd_def) == len(trd_ref)
    assert (trd_def["signal_time"] < trd_def["entry_time"]).all()
    assert st_def["adl_events"] == 0.0

    # 2) Extra basis slippage reduces final equity
    led_slip, _, _ = simulate_funding_carry_stressed(bdf, extra_basis_slip_bps=25.0)
    assert float(led_slip["equity"].iloc[-1]) < float(led_def["equity"].iloc[-1])

    # 3) Negative funding shock reduces final equity
    led_neg, _, _ = simulate_funding_carry_stressed(bdf, negative_funding_shock_mult=3.0)
    assert float(led_neg["equity"].iloc[-1]) < float(led_def["equity"].iloc[-1])

    # 4) ADL squeeze forces liquidation & applies cooldown
    led_adl, trd_adl, st_adl = simulate_funding_carry_stressed(
        bdf, adl_haircut_bps=50.0, adl_trigger_4h_ret=0.06, cooldown_settlements=3
    )
    assert st_adl["adl_events"] >= 1.0
    assert "adl_squeeze_liquidation" in set(trd_adl["exit_reason"])
    assert float(led_adl["equity"].iloc[-1]) < float(led_def["equity"].iloc[-1])


def test_paper_plan_exec_hint_non_invasive(tmp_path) -> None:
    book_dir = tmp_path / "book"
    init_paper_book(book_dir, preset="ts2_sm_hedged_im", capital=1_000_000.0)
    book = load_paper_book(book_dir)
    book["positions"] = {"000099": {"shares": 5000, "cost_price": 10.0, "industry": "金融", "band": "20-50"}}

    sig_dt = pd.Timestamp("2025-01-27")
    rows = []
    for i in range(80):
        band = "20-50" if i < 40 else "50-100"
        code = f"{i + 1:06d}"
        rows.append(
            {
                "date": sig_dt,
                "code": code,
                "band": band,
                "industry": f"IND_{i % 4}",
                "close": 10.0,
                "adv": 2e7,
                "vol": 0.02,
                "ivol_clean": 0.02,
                "max_gap_20d": 0.01,
                "ts2_small_def3": 1.0 - (i % 40) * 0.02,
                "ts2_ortho_mid": 1.0 - (i % 40) * 0.02,
            }
        )
    # Add existing holding to force a SELL order with high adv_share (> 0.5%)
    rows.append(
        {
            "date": sig_dt,
            "code": "000099",
            "band": "20-50",
            "industry": "金融",
            "close": 10.0,
            "adv": 5_000_000.0,  # 50000 / 5e6 = 0.01 > 0.005 -> VWAP_FULL_DAY
            "vol": 0.02,
            "ivol_clean": 0.02,
            "max_gap_20d": 0.01,
            "ts2_small_def3": -5.0,
            "ts2_ortho_mid": -5.0,
        }
    )
    sample = pd.DataFrame(rows)
    orders_df, summary = plan_rebalance_from_sample(book, sample, sig_dt)
    assert not orders_df.empty
    assert "exec_hint" in orders_df.columns
    sell_row = orders_df[orders_df["code"] == "000099"].iloc[0]
    assert sell_row["side"] == "SELL"
    assert sell_row["exec_hint"] == "VWAP_FULL_DAY"
    buy_hints = set(orders_df[orders_df["side"] == "BUY"]["exec_hint"])
    assert buy_hints.issubset({"OPEN_AUCTION_OR_FIRST_30M", "OPEN_PLUS_TWAP_30M"})
    assert summary["sell_orders"] >= 1 and summary["buy_orders"] >= 1


def test_briefing_markdown_renders_production_gate_and_badges() -> None:
    report = {
        "ashare_as_of_date": "2026-09-30",
        "generated_utc": "2026-12-27 00:00:00 UTC",
        "deployable": False,
        "holdout_promoted": False,
        "track_a_equities": {
            "indices": [
                {
                    "code": "000300",
                    "name": "沪深300",
                    "close": 4000.0,
                    "ma60": 3900.0,
                    "trend_regime": "ABOVE_MA60_BULL",
                    "vol20_ann": 0.16,
                    "ret60": 0.05,
                }
            ],
            "csi1000_minus_csi300_60d": 0.02,
            "style_regime_note": "温和",
            "paper_book_snapshot": None,
        },
        "track_b_crypto": [
            {
                "symbol": "BTCUSDT",
                "close": 90000.0,
                "pa_cycle": "bull_trend",
                "frozen_val": 88000.0,
                "poc": 89000.0,
                "frozen_vah": 91000.0,
                "va_location": "inside_va",
                "flow_vote": 0.15,
                "flow_dir": "bull",
                "cvd_divergence": None,
                "donchian20_low": 85000.0,
                "donchian20_high": 92000.0,
                "funding_fast9_ann": 0.11,
                "funding_slow21_ann": 0.08,
                "carry_state": "ACTIVE_CARRY_ENTRY",
            }
        ],
        "cross_asset_risk_gate": {
            "gate_version": "production_gate_v28",
            "experiment_id": "746b5d7550a44ba0924e2f500c873bb1",
            "as_of_date": "2025-04-30",
            "hrp_invested": 0.92,
            "boot_cvar99_daily": 0.0045,
            "boot_prob_loss_1y": 0.02,
            "boot_prob_dd_gt_5pct": 0.0,
            "sharpe_retention_2x": 0.708,
            "hrp_top_weights": [("eq_neutral_equal_rf", 0.31), ("crypto_multi_vol_adaptive", 0.24)],
        },
        "audit_badges": [
            {
                "label": "A 股 ST 盲区与退市核销压力审计 (v2.9)",
                "experiment_id": "1234567890abcdef",
                "summary": "三源并集捕获漏标盲区 `17` 只",
            }
        ],
    }
    md = build_briefing_markdown(report)
    assert "production_gate_v28" in md
    assert "2,000 次环形区块自助尾部风控" in md
    assert "99% 日 CVaR `0.45%`" in md
    assert "系统稳健性与压力审计最新徽章" in md
    assert "A 股 ST 盲区与退市核销压力审计 (v2.9)" in md
