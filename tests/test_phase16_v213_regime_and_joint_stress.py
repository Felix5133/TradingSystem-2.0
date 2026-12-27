"""Phase 16 (v2.13) offline synthetic contract tests:
- A-share causal macro/style/volatility regime classification (zero lookahead)
- Frozen main-sample CH-3 style decoupling additive identity (including <12m 2026 window)
- Read-only numpy buffer compatibility for factor_regime_ic (pandas 3.0+ safety)
- Deterministic correlation->1 stress monotonicity & RiskGuard crisis protection delta
- Zero-external-link dashboard & briefing badge rendering for v2.13 artifacts
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ts2.desk.briefing import build_briefing_markdown
from ts2.desk.portal import build_experiment_dashboard
from ts2.equities.regime_diagnostics import (
    classify_daily_causal_regimes,
    compute_ch3_style_decoupling,
    compute_factor_regime_ic,
)
from ts2.risk.joint_stress import (
    build_corr_stress_matrices,
    compute_mean_cross_track_corr,
    evaluate_joint_stress_suite,
)


def _synth_indices(n_days: int = 320, seed: int = 42) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-01-02", periods=n_days)
    r300 = rng.normal(0.0003, 0.012, n_days)
    r1000 = r300 + rng.normal(0.0001, 0.008, n_days)
    c300 = 3800.0 * np.cumprod(1.0 + r300)
    c1000 = 6000.0 * np.cumprod(1.0 + r1000)
    return {
        "000300": pd.DataFrame({"close": c300}, index=idx),
        "000852": pd.DataFrame({"close": c1000}, index=idx),
    }


def test_causal_regime_zero_lookahead() -> None:
    base_idx = _synth_indices(320, seed=7)
    r_base = classify_daily_causal_regimes(base_idx)

    # Corrupt day t and all subsequent closes wildly; day t label must remain strictly unchanged
    t_pos = 210
    mod_idx = {k: v.copy() for k, v in base_idx.items()}
    mod_idx["000300"].iloc[t_pos:, 0] = mod_idx["000300"].iloc[t_pos:, 0] * 3.5
    mod_idx["000852"].iloc[t_pos:, 0] = mod_idx["000852"].iloc[t_pos:, 0] * 0.25
    r_mod = classify_daily_causal_regimes(mod_idx)

    for col in ("trend_regime", "style_regime", "vol_regime", "lag_hs300_ret60", "lag_style_spread60", "lag_vol20_ann"):
        assert r_base[col].iloc[t_pos] == r_mod[col].iloc[t_pos] or (
            pd.isna(r_base[col].iloc[t_pos]) and pd.isna(r_mod[col].iloc[t_pos])
        )
    pd.testing.assert_frame_equal(
        r_base.iloc[: t_pos + 1][["trend_regime", "style_regime", "vol_regime"]],
        r_mod.iloc[: t_pos + 1][["trend_regime", "style_regime", "vol_regime"]],
    )


def test_ch3_style_decoupling_identity() -> None:
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2024-01-02", "2026-09-30")
    months = pd.date_range("2024-01-31", "2026-09-30", freq="ME")
    ch3 = pd.DataFrame(
        {
            "rf_mon": np.full(len(months), 0.0015),
            "mktrf": rng.normal(0.005, 0.04, len(months)),
            "SMB": rng.normal(0.002, 0.03, len(months)),
            "VMG": rng.normal(0.001, 0.025, len(months)),
        },
        index=months,
    )
    strat_df = pd.DataFrame(
        {
            "neutral/equal_rf_cash": rng.normal(0.0004, 0.005, len(dates)),
            "combo/all4_long": rng.normal(0.0006, 0.011, len(dates)),
        },
        index=dates,
    )
    dec = compute_ch3_style_decoupling(strat_df, ch3)
    assert set(dec["window"].unique()) == {"2020_2025", "2026_01_09", "2020_2026"}
    sub_2026 = dec[dec["window"] == "2026_01_09"]
    assert not sub_2026.empty
    assert (sub_2026["n_months"] == 9).all()

    lhs = dec["mkt_contrib_m"] + dec["smb_contrib_m"] + dec["vmg_contrib_m"] + dec["residual_alpha_m"]
    assert np.allclose(lhs.to_numpy(dtype=float), dec["actual_excess_mean_m"].to_numpy(dtype=float), atol=1e-12)


def test_factor_regime_ic_readonly_safe() -> None:
    rng = np.random.default_rng(99)
    sig_dates = pd.bdate_range("2025-01-31", periods=6, freq="BME")
    codes = [f"{i:06d}" for i in range(1, 61)]
    rows = []
    fwd_rows = []
    for dt in sig_dates:
        x_raw = rng.normal(0.0, 1.0, len(codes))
        y_raw = 0.25 * x_raw + rng.normal(0.0, 0.8, len(codes))
        for c, xv, yv in zip(codes, x_raw, y_raw):
            rows.append({"date": dt, "code": c, "ts2_ortho_mid": xv, "f_value_ep": -0.3 * xv})
            fwd_rows.append({"date": dt, "code": c, "fwd_ret": yv})

    scored = pd.DataFrame(rows)
    fwd_1m = pd.DataFrame(fwd_rows)
    # Mark underlying backing arrays read-only to emulate pandas 3.0+ CoW buffers
    for df in (scored, fwd_1m):
        for col in df.select_dtypes(include=[np.number]).columns:
            arr = df[col].to_numpy(copy=True)
            arr.setflags(write=False)
            df[col] = pd.Series(arr, index=df.index, copy=False)

    idx_df = _synth_indices(400, seed=11)
    # Extend dates to cover sig_dates
    full_dates = pd.bdate_range("2024-06-03", "2025-08-31")
    idx_map = {
        "000300": pd.DataFrame({"close": 3500.0 * np.cumprod(1.0 + rng.normal(0.0, 0.01, len(full_dates)))}, index=full_dates),
        "000852": pd.DataFrame({"close": 5800.0 * np.cumprod(1.0 + rng.normal(0.0, 0.012, len(full_dates)))}, index=full_dates),
    }
    regimes = classify_daily_causal_regimes(idx_map)
    ch3_dates = pd.date_range("2025-01-31", "2025-09-30", freq="ME")
    ch3 = pd.DataFrame(
        {
            "rf_mon": 0.001,
            "mktrf": rng.normal(0.0, 0.03, len(ch3_dates)),
            "SMB": np.where(np.arange(len(ch3_dates)) % 2 == 0, 0.02, -0.02),
            "VMG": np.where(np.arange(len(ch3_dates)) % 2 == 0, -0.01, 0.015),
        },
        index=ch3_dates,
    )
    res = compute_factor_regime_ic(scored, fwd_1m, regimes, ch3, factors=("ts2_ortho_mid", "f_value_ep"))
    assert not res.empty
    assert set(res["factor"].unique()) == {"ts2_ortho_mid", "f_value_ep"}
    assert res["mean_ic_1m"].notna().all()


def test_corr_stress_monotonic_and_deterministic() -> None:
    rng = np.random.default_rng(2026)
    dates = pd.bdate_range("2024-01-02", periods=220)
    base = pd.DataFrame(
        {
            "eq_neutral_equal_rf": rng.normal(0.0003, 0.006, len(dates)),
            "eq_neutral_downvol_rf": rng.normal(0.00025, 0.005, len(dates)),
            "eq_asym_overlay": rng.normal(0.0004, 0.012, len(dates)),
            "crypto_multi_vol_adaptive": rng.normal(0.0005, 0.015, len(dates)),
            "crypto_btc_trend_micro": rng.normal(0.0004, 0.020, len(dates)),
        },
        index=dates,
    )
    s1 = build_corr_stress_matrices(base)
    s2 = build_corr_stress_matrices(base)
    for k in s1:
        pd.testing.assert_frame_equal(s1[k], s2[k])

    c_base = compute_mean_cross_track_corr(s1["baseline_empirical"])
    c_05 = compute_mean_cross_track_corr(s1["corr_shock_05"])
    c_08 = compute_mean_cross_track_corr(s1["corr_shock_08"])
    assert c_base < c_05 < c_08


def test_risk_guard_protects_under_corr_and_tail_crisis() -> None:
    rng = np.random.default_rng(55)
    dates = pd.bdate_range("2024-01-02", periods=260)
    base = pd.DataFrame(
        {
            "eq_neutral_equal_rf": rng.normal(0.0002, 0.012, len(dates)),
            "eq_neutral_downvol_rf": rng.normal(0.0002, 0.011, len(dates)),
            "eq_asym_overlay": rng.normal(0.0003, 0.018, len(dates)),
            "crypto_multi_vol_adaptive": rng.normal(0.0004, 0.022, len(dates)),
        },
        index=dates,
    )
    stress_df, delta_df, daily_df = evaluate_joint_stress_suite(base, methods=("hrp", "inst_market_neutral_core"), lookback=60)
    assert not stress_df.empty and not delta_df.empty and not daily_df.empty
    row_vol = delta_df[(delta_df["scenario"] == "vol_spike_2x_corr_07") & (delta_df["method"] == "hrp")].iloc[0]
    assert float(row_vol["dd_reduction_bps"]) > 0.0
    assert float(row_vol["guarded_cvar99"]) <= float(row_vol["raw_cvar99"]) + 1e-12
    assert int(row_vol["vol_or_tail_guard_days"]) > 0


def test_v213_portal_and_briefing_rendering(tmp_path: Path) -> None:
    exp_dir = tmp_path / "exp_v213"
    exp_dir.mkdir()
    (exp_dir / "protocol.json").write_text(
        json.dumps({"version": "ts2_regime_diagnostics_v213", "created_utc": "2026-12-27T04:00:00Z"}),
        encoding="utf8",
    )
    pd.DataFrame(
        [{"window": "2026_01_09", "regime_axis": "trend_regime", "regime_label": "bull", "strategy": "neutral/equal_rf_cash", "n_days": 50, "cum_return": 0.01, "ann_return": 0.05, "ann_vol": 0.04, "sharpe_ann": 1.2, "daily_win_rate": 0.55, "excess_vs_hs300_ann": 0.02}]
    ).to_csv(exp_dir / "strategy_regime_matrix.csv", index=False)
    pd.DataFrame(
        [{"scenario": "vol_spike_2x_corr_07", "method": "hrp", "mean_cross_track_corr": 0.72, "raw_max_dd": -0.18, "guarded_max_dd": -0.09, "dd_reduction_bps": 900.0, "raw_cvar99": 0.04, "guarded_cvar99": 0.02}]
    ).to_csv(exp_dir / "guard_protection_delta.csv", index=False)

    dash = build_experiment_dashboard(exp_dir)
    html = dash.read_text(encoding="utf8")
    assert "A 股因果宏观/风格/波动率状态机条件绩效矩阵" in html
    assert "RiskGuard 硬风控网关在极端相关性危机下的回撤与 CVaR 削减增益" in html
    assert "http://" not in html and "https://" not in html

    md = build_briefing_markdown(
        {
            "ashare_as_of_date": "2026-09-30",
            "generated_utc": "2026-12-27 04:00:00 UTC",
            "deployable": False,
            "holdout_promoted": False,
            "track_a_equities": {"indices": [], "csi1000_minus_csi300_60d": 0.02, "style_regime_note": "温和"},
            "track_b_crypto": [],
            "audit_badges": [
                {"label": "A 股因果状态机与 2026 CH-3 风格脱钩归因 (v2.13)", "experiment_id": "12345678abcd", "summary": "残差年化 +1.23%"},
                {"label": "跨赛道相关性归 1 与同步尾部压力审计 (v2.13)", "experiment_id": "87654321dcba", "summary": "回撤削减 +900bps"},
            ],
        }
    )
    assert "v2.13" in md and "12345678" in md and "87654321" in md
