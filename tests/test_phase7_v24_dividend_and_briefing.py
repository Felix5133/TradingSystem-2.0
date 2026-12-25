"""Phase 7 (v2.4) tests: PIT TTM dividend yield causality, OLS-orthogonalized payout VIF < 1.5,
and zero-external-link cross-track briefing workstation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ts2.audit.stats import compute_vif_table
from ts2.cli import main as cli_main
from ts2.config import DataPaths
from ts2.desk import build_briefing_markdown, generate_cross_track_briefing
from ts2.equities import attach_orthogonal_dividend_scores, compute_pit_ttm_dividend_yield
from ts2.equities.factors import attach_orthogonal_scores


def test_pit_ttm_dividend_yield_zero_lookahead_and_ortho_vif_below_1_5() -> None:
    sig_dt = pd.Timestamp("2025-06-30")
    sample = pd.DataFrame(
        [
            dict(date=sig_dt, code="000001", close=10.0),
            dict(date=sig_dt, code="000002", close=20.0),
            dict(date=sig_dt, code="000003", close=15.0),
        ]
    )
    dividends = pd.DataFrame(
        [
            # Valid: announced & ex-date strictly before sig_dt and within 365 days -> 0.5 / 10.0 = 5.0%
            dict(
                code="000001",
                ex_date=pd.Timestamp("2025-05-20"),
                available_date=pd.Timestamp("2025-05-10"),
                div_per_share=0.50,
            ),
            # Stale (>365 days before sig_dt) -> must NOT count in TTM!
            dict(
                code="000001",
                ex_date=pd.Timestamp("2024-06-01"),
                available_date=pd.Timestamp("2024-05-15"),
                div_per_share=0.80,
            ),
            # Same-day announcement (`available_date == sig_dt`) -> strictly blocked (`available_date < sig_dt`)!
            dict(
                code="000002",
                ex_date=pd.Timestamp("2025-06-30"),
                available_date=pd.Timestamp("2025-06-30"),
                div_per_share=1.00,
            ),
            # Announced earlier, but ex_date is in the future (`2025-07-05 > sig_dt`) -> not yet ex-dividend!
            dict(
                code="000003",
                ex_date=pd.Timestamp("2025-07-05"),
                available_date=pd.Timestamp("2025-06-25"),
                div_per_share=1.50,
            ),
        ]
    )
    y1 = compute_pit_ttm_dividend_yield(sample, dividends)
    assert pytest.approx(float(y1.iloc[0])) == 0.05
    assert float(y1.iloc[1]) == 0.0
    assert float(y1.iloc[2]) == 0.0

    # Tamper future dividend records after sig_dt -> output must remain bit-for-bit identical
    tamp = pd.concat(
        [
            dividends,
            pd.DataFrame(
                [
                    dict(
                        code="000001",
                        ex_date=pd.Timestamp("2025-08-10"),
                        available_date=pd.Timestamp("2025-08-01"),
                        div_per_share=99.0,
                    )
                ]
            ),
        ],
        ignore_index=True,
    )
    y2 = compute_pit_ttm_dividend_yield(sample, tamp)
    pd.testing.assert_series_equal(y1, y2)

    # Verify OLS orthogonalization keeps max VIF strictly < 1.5 even when raw dividend yield is collinear with E/P & ROE
    rng = np.random.default_rng(123)
    div_rng = np.random.default_rng(909)
    rows = []
    div_rows = []
    industries = ["医药", "电子", "化工", "金融", "汽车机械", "电力设备"]
    for dt in pd.date_range("2025-01-31", periods=4, freq="ME"):
        n = 180
        true_vol = np.exp(rng.normal(-3.5, 0.4, size=n))
        park_vol = -(true_vol * np.exp(rng.normal(0.0, 0.15, size=n)))
        upper_shad = -(0.6 * true_vol + np.abs(rng.normal(0.0, 0.008, size=n)))
        mv = rng.uniform(100e8, 200e8, size=n)
        q_book = mv * rng.uniform(0.2, 0.9, size=n)
        q_prof = q_book * rng.normal(0.10, 0.05, size=n)
        q_cash = q_prof + q_book * rng.normal(0.01, 0.03, size=n)
        for i in range(n):
            code = f"{i + 1:06d}"
            px = 20.0
            rows.append(
                dict(
                    date=dt,
                    band="100-200",
                    code=code,
                    close=px,
                    industry=industries[i % len(industries)],
                    ivol_clean=true_vol[i],
                    raw_parkinson=park_vol[i],
                    raw_upper_shadow=upper_shad[i],
                    raw_roe_stability=-abs(rng.normal(0.02, 0.01)),
                    raw_overnight_rev=rng.normal(0.0, 0.03),
                    raw_turn_cv=-rng.uniform(0.1, 0.8),
                    q_profit=q_prof[i],
                    q_cash=q_cash[i],
                    q_book=q_book[i],
                    mv=mv[i],
                )
            )
            if dt == pd.Timestamp("2025-01-31"):
                ep_i = q_prof[i] / mv[i]
                dps_i = max(0.0, px * (0.60 * ep_i + div_rng.normal(0.01, 0.001)))
                if dps_i > 0:
                    div_rows.append(
                        dict(
                            code=code,
                            ex_date=pd.Timestamp("2024-12-15"),
                            available_date=pd.Timestamp("2024-12-01"),
                            div_per_share=float(dps_i),
                        )
                    )

    base_scored = attach_orthogonal_scores(pd.DataFrame(rows))
    div_scored = attach_orthogonal_dividend_scores(base_scored, pd.DataFrame(div_rows))
    vif = compute_vif_table(
        div_scored,
        {
            "raw_collinear": [
                "f_lowvol_blend",
                "f_upper_shadow_ortho",
                "f_quality_clean",
                "f_value_ep",
                "f_roe_stability",
                "f_div_yield_raw",
            ],
            "ortho_mid_div": [
                "f_lowvol_blend",
                "f_upper_shadow_ortho",
                "f_quality_clean",
                "f_value_ep",
                "f_roe_stability",
                "f_div_payout_ortho",
            ],
            "ortho_large_div": [
                "f_lowvol_blend",
                "f_upper_shadow_ortho",
                "f_quality_clean",
                "f_value_blend",
                "f_roe_stability",
                "f_div_payout_ortho",
            ],
        },
    )
    assert vif.loc[vif["recipe"] == "raw_collinear", "vif"].max() > 1.5
    assert vif.loc[vif["recipe"] == "ortho_mid_div", "vif"].max() < 1.5
    assert vif.loc[vif["recipe"] == "ortho_large_div", "vif"].max() < 1.5
    assert float(vif.loc[(vif["recipe"] == "ortho_large_div") & (vif["factor"] == "f_div_payout_ortho"), "vif"].iloc[0]) < 1.05


def test_build_briefing_markdown_and_real_cli_briefing(tmp_path: Path) -> None:
    sample_rep = dict(
        generated_utc="2026-12-26 00:00:00 UTC",
        deployable=False,
        holdout_promoted=False,
        ashare_as_of_date="2026-09-30",
        track_a_equities=dict(
            indices=[
                dict(
                    code="000852",
                    name="中证1000(IM)",
                    close=7298.82,
                    ma60=7450.0,
                    trend_regime="BELOW_MA60_DEFENSIVE",
                    vol20_ann=0.24,
                    ret60=-0.035,
                )
            ],
            csi1000_minus_csi300_60d=-0.042,
            style_regime_note="大小盘 60 日走势相对均衡",
            paper_book_snapshot=dict(
                preset="ts2_all4_dual_hedged_ic_im",
                mark_date="2026-09-30",
                total_equity=20_198_227.71,
                cum_return=0.009911,
                drawdown=0.0,
                stock_positions=123,
                futures_short_notional=2_946_796.0,
                margin_utilization=0.1041,
            ),
        ),
        track_b_crypto=[
            dict(
                symbol="BTCUSDT",
                close=94750.0,
                pa_cycle="震荡区间",
                frozen_val=93920.0,
                poc=94740.0,
                frozen_vah=95240.0,
                va_location="inside_va",
                flow_vote=0.322,
                flow_dir="bullish",
                cvd_divergence=None,
                donchian20_low=92700.0,
                donchian20_high=95578.8,
                funding_fast9_ann=0.108,
                funding_slow21_ann=0.095,
                carry_state="ACTIVE_CARRY_ENTRY",
            )
        ],
        cross_asset_risk_gate=dict(
            experiment_id="bf813ea065474b63be75cc3d38ab9865",
            as_of_date="2025-04-30",
            hrp_invested=0.71,
            hrp_top_weights=[("crypto/ETHUSDT_carry_8h", 0.25), ("hedged/all4_dual_ic_im", 0.18)],
        ),
    )
    md = build_briefing_markdown(sample_rep)
    assert "TS2 双赛道时点因果联合研究与风控简报" in md
    assert "ACTIVE_CARRY_ENTRY" in md
    assert "http://" not in md and "https://" not in md

    if DataPaths().ashare_root.exists() and DataPaths().crypto_raw_root.exists():
        jp, mp, rep = generate_cross_track_briefing(
            as_of_equity_date="2026-09-30",
            output_dir=tmp_path / "briefings",
        )
        assert jp.exists() and mp.exists()
        assert rep["deployable"] is False
        assert len(rep["track_b_crypto"]) == 2
        assert cli_main(["briefing", "--date", "2026-09-30"]) == 0
