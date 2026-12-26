"""Phase 11 (v2.8) offline synthetic tests: CSRC sector mapping, direct `r3_filings` TTM causality,
circular block-bootstrap tail-risk ordering/determinism, weekend crypto compounding, and fixed-budget RiskGuard."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ts2.equities import build_r3_direct_filings_ttm, map_csrc_code_to_group
from ts2.risk import (
    align_24x7_crypto_to_trading_sessions,
    compute_circular_block_bootstrap_tail_risk,
    replay_fixed_budget_guarded_portfolio,
)


def test_csrc_mapping_and_r3_direct_filings_ttm_causality() -> None:
    assert map_csrc_code_to_group("J66货币金融服务") == "金融"
    assert map_csrc_code_to_group("C39计算机、通信和其他电子设备制造业") == "CSRC_电子通信"
    assert map_csrc_code_to_group("C27医药制造业") == "CSRC_医药制造"
    assert map_csrc_code_to_group("I65软件和信息技术服务业") == "CSRC_信息技术软件"
    assert map_csrc_code_to_group("C19皮革、毛皮、羽毛及其制品和制鞋业") == "CSRC_轻工其他制造"
    assert map_csrc_code_to_group("R87广播、电视、电影和录音制作业") == "CSRC_综合社会服务"
    assert map_csrc_code_to_group(None) is None
    assert map_csrc_code_to_group(float("nan")) is None
    assert map_csrc_code_to_group("   ") is None

    raw = pd.DataFrame(
        [
            # 2022Q1 (direct cash & book present)
            dict(
                code="000001",
                report_date="2022-03-31",
                available_date="2022-04-20",
                profit=10.0,
                cash=15.0,
                book=100.0,
                ocfps=0.10,
                bps=1.0,
                report_shares=10.0,
            ),
            # 2022FY (missing direct cash & book -> falls back to ocfps*shares / bps*shares)
            dict(
                code="000001",
                report_date="2022-12-31",
                available_date="2023-03-25",
                profit=50.0,
                cash=np.nan,
                book=np.nan,
                ocfps=6.0,
                bps=12.0,
                report_shares=10.0,
            ),
            # 2023Q1 (direct cash & book present -> TTM profit = 12+50-10 = 52; TTM cash = 18+60-15 = 63)
            dict(
                code="000001",
                report_date="2023-03-31",
                available_date="2023-04-22",
                profit=12.0,
                cash=18.0,
                book=130.0,
                ocfps=0.50,
                bps=9.0,
                report_shares=10.0,
            ),
        ]
    )

    ttm1 = build_r3_direct_filings_ttm(raw)
    assert list(ttm1.columns) == ["code", "period_end", "available_date", "q_profit", "q_cash", "q_book", "q_roe"]

    q1_23 = ttm1.loc[ttm1["period_end"] == pd.Timestamp("2023-03-31")].iloc[0]
    assert pytest.approx(float(q1_23["q_profit"])) == 52.0
    assert pytest.approx(float(q1_23["q_cash"])) == 63.0
    assert pytest.approx(float(q1_23["q_book"])) == 130.0
    assert pytest.approx(float(q1_23["q_roe"])) == 52.0 / 130.0
    # Statutory disclosure floor enforced: 2023Q1 >= 2024-04-30 and 2022FY >= 2024-05-01 -> max = 2024-05-01
    assert pd.Timestamp(q1_23["available_date"]) == pd.Timestamp("2024-05-01")

    # Mutating future 2024 filing must not alter 2023Q1 row
    tamp = pd.concat(
        [
            raw,
            pd.DataFrame(
                [
                    dict(
                        code="000001",
                        report_date="2024-03-31",
                        available_date="2024-04-28",
                        profit=999.0,
                        cash=999.0,
                        book=9999.0,
                        ocfps=99.0,
                        bps=99.0,
                        report_shares=10.0,
                    )
                ]
            ),
        ],
        ignore_index=True,
    )
    ttm2 = build_r3_direct_filings_ttm(tamp)
    pd.testing.assert_frame_equal(
        ttm1.reset_index(drop=True),
        ttm2.loc[ttm2["period_end"] <= pd.Timestamp("2023-03-31")].reset_index(drop=True),
    )


def test_circular_block_bootstrap_tail_risk_determinism_and_ordering() -> None:
    rng = np.random.default_rng(2828)
    good_r = rng.normal(0.0008, 0.004, size=300)
    bad_r = rng.normal(-0.0006, 0.018, size=300)

    g1 = compute_circular_block_bootstrap_tail_risk(good_r, n_boot=500, seed=777)
    g2 = compute_circular_block_bootstrap_tail_risk(good_r, n_boot=500, seed=777)
    assert g1 == g2

    b = compute_circular_block_bootstrap_tail_risk(bad_r, n_boot=500, seed=777)
    for doc in (g1, b):
        assert doc["daily_cvar99_loss"] >= doc["daily_var99_loss"] - 1e-12
        assert doc["daily_var99_loss"] >= doc["daily_var95_loss"] - 1e-12
        assert doc["daily_var95_loss"] >= 0.0
        assert doc["boot_worst01_max_dd"] <= doc["boot_worst05_max_dd"] + 1e-12
        assert doc["boot_worst05_max_dd"] <= doc["boot_median_max_dd"] + 1e-12
        assert doc["boot_median_max_dd"] <= 0.0
        assert doc["prob_dd_exceed_10pct"] <= doc["prob_dd_exceed_5pct"] + 1e-12

    assert g1["omega_ratio_0"] > b["omega_ratio_0"]
    assert g1["ulcer_index"] < b["ulcer_index"]
    assert g1["prob_annual_loss"] < b["prob_annual_loss"]


def test_fixed_budget_guarded_portfolio_and_weekend_alignment() -> None:
    trading_dates = pd.DatetimeIndex(["2025-01-03", "2025-01-06", "2025-01-07"])
    crypto_r = pd.Series(
        [0.01, 0.02, -0.01, 0.03, 0.005],
        index=pd.DatetimeIndex(["2025-01-03", "2025-01-04", "2025-01-05", "2025-01-06", "2025-01-07"]),
    )
    aligned = align_24x7_crypto_to_trading_sessions(crypto_r, trading_dates)
    expected_mon = (1.0 + 0.02) * (1.0 - 0.01) * (1.0 + 0.03) - 1.0
    assert pytest.approx(float(aligned.loc["2025-01-03"]), rel=1e-12) == 0.01
    assert pytest.approx(float(aligned.loc["2025-01-06"]), rel=1e-12) == expected_mon
    assert pytest.approx(float(aligned.loc["2025-01-07"]), rel=1e-12) == 0.005

    dates = pd.bdate_range("2024-01-02", periods=110)
    sleeves = pd.DataFrame(
        {
            "s_a": np.full(110, 0.0008),
            "s_b": np.full(110, 0.0005),
        },
        index=dates,
    )
    # Inject a severe crash shock to trigger RiskGuard drawdown hard halt
    sleeves.iloc[70:85] = -0.025
    led, w_df = replay_fixed_budget_guarded_portfolio(
        sleeves,
        {"s_a": 0.60, "s_b": 0.40},
        lookback=60,
        rebalance_every=20,
        max_sleeve_weight=0.60,
        max_drawdown_stop=0.10,
        capital=1_000_000.0,
    )
    np.testing.assert_allclose(
        led["equity"].to_numpy(),
        1_000_000.0 * (1.0 + led["returns"]).cumprod().to_numpy(),
        rtol=1e-9,
    )
    assert (led["cash"] >= -1e-9).all()
    assert "drawdown" in "|".join(led["guard_reasons"].tolist())
    assert float(w_df.iloc[-1].sum()) == 0.0
