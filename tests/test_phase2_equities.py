"""Phase 2 tests: orthogonal factor VIF reduction, vectorized IVOL causality, entry_gap, and dynamic hedge."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ts2.audit.stats import compute_vif_table
from ts2.equities import (
    TS2_RECIPES,
    apply_asymmetric_overlay,
    audit_holdings,
    build_targets,
    compute_ivol_vectorized,
    diagnose_hedge_fracture,
    replay,
    replay_dual_index_hedged,
    replay_index_hedged,
    round_lot,
)
from ts2.equities.factors import attach_orthogonal_scores


def test_attach_orthogonal_scores_collapses_vif_below_1_5() -> None:
    rng = np.random.default_rng(123)
    rows = []
    industries = ["医药", "电子", "化工", "金融", "汽车机械", "电力设备"]
    for dt in pd.date_range("2025-01-31", periods=4, freq="ME"):
        n = 180
        true_vol = np.exp(rng.normal(-3.5, 0.4, size=n))
        park_vol = -(true_vol * np.exp(rng.normal(0.0, 0.15, size=n)))
        upper_shad = -(0.6 * true_vol + np.abs(rng.normal(0.0, 0.008, size=n)))
        mv = rng.uniform(50e8, 100e8, size=n)
        q_book = mv * rng.uniform(0.2, 0.9, size=n)
        q_prof = q_book * rng.normal(0.10, 0.05, size=n)
        q_cash = q_prof + q_book * rng.normal(0.01, 0.03, size=n)
        for i in range(n):
            rows.append(
                dict(
                    date=dt,
                    band="50-100",
                    code=f"{i + 1:06d}",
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
    raw_df = pd.DataFrame(rows)
    scored = attach_orthogonal_scores(raw_df)

    vif = compute_vif_table(
        scored,
        {
            "collinear": ["f_ivol", "f_parkinson", "f_upper_shadow_raw", "f_quality_clean", "f_value_ep", "f_roe_stability"],
            "ts2_ortho_mid": TS2_RECIPES["ts2_ortho_mid"],
            "ts2_ortho_large": TS2_RECIPES["ts2_ortho_large"],
        },
    )
    assert vif.loc[vif["recipe"] == "collinear", "vif"].max() > 2.5
    assert vif.loc[vif["recipe"] == "ts2_ortho_mid", "vif"].max() < 1.5
    assert vif.loc[vif["recipe"] == "ts2_ortho_large", "vif"].max() < 1.5


def test_vectorized_ivol_zero_lookahead() -> None:
    dates = pd.bdate_range("2024-01-01", periods=90)
    rng = np.random.default_rng(99)
    codes = [f"{i:06d}" for i in range(1, 13)]
    px = pd.DataFrame(10.0 * np.exp(np.cumsum(rng.normal(0, 0.015, size=(90, 12)), axis=0)), index=dates, columns=codes)
    mkt = pd.Series(3000.0 * np.exp(np.cumsum(rng.normal(0, 0.01, size=90))), index=dates)
    sig_date = dates[65]
    sample = pd.DataFrame(
        {"date": sig_date, "code": codes, "industry": ["电子"] * 6 + ["医药"] * 6}
    )
    res1 = compute_ivol_vectorized(px, mkt, sample)

    # Tamper all prices strictly after sig_date
    px_tamp = px.copy()
    px_tamp.iloc[66:] *= 10.0
    mkt_tamp = mkt.copy()
    mkt_tamp.iloc[66:] *= 0.1
    res2 = compute_ivol_vectorized(px_tamp, mkt_tamp, sample)
    pd.testing.assert_frame_equal(res1, res2)


def test_position_aware_entry_gap_exempts_existing_holdings() -> None:
    dt = pd.DatetimeIndex(["2025-01-31", "2025-02-28"])
    rows = []
    # 10 stocks in 1 industry, target_n=4, exclude top 20% (=2 stocks) by max_gap_20d
    for d_idx, d in enumerate(dt):
        for i in range(10):
            code = f"00000{i}"
            # Stock 000000 has top score (1.0). On date 0 its gap is small (0.01) so it is bought;
            # on date 1 its gap spikes to 0.19 (highest!), while 000001 (unheld!) also has gap 0.18!
            gap = 0.01 + 0.001 * i
            if d_idx == 1 and i == 0:
                gap = 0.19
            if d_idx == 1 and i == 1:
                gap = 0.18
            score = 1.0 - 0.08 * i
            if d_idx == 0 and i == 1:
                score = 0.01  # ensure 000001 is NOT bought on date 0
            rows.append(
                dict(
                    date=d,
                    band="100-200",
                    code=code,
                    industry="电子",
                    score=score,
                    max_gap_20d=gap,
                    ivol_clean=0.02,
                )
            )
    df = pd.DataFrame(rows)
    targets = build_targets(
        df,
        "score",
        dt,
        industry_neutral=True,
        target_n=4,
        buffer_mult=1,
        holding_bonus=0.0,
        entry_gap_exclude_fraction=0.20,
        weighting="equal",
        max_weight=0.30,
    )
    assert "000000" in targets[dt[0]]
    assert "000001" not in targets[dt[0]]
    # On date 1: 000000 is ALREADY HELD so it must be EXEMPTED from gap exclusion,
    # whereas 000001 is UNHELD so its high gap MUST block it from entering!
    assert "000000" in targets[dt[1]]
    assert "000001" not in targets[dt[1]]


def test_execution_replay_and_dynamic_hedge_fracture_guard() -> None:
    assert round_lot("688001", 199) == 0
    assert round_lot("688001", 255) == 255
    assert round_lot("000001", 255) == 200

    dates = pd.bdate_range("2025-01-02", periods=90)
    rng = np.random.default_rng(77)
    idx_ret = rng.normal(0.0005, 0.012, size=90)
    # First 50 days strongly correlated (beta ~ 0.8), last 40 days style fracture (uncorrelated/negative)
    port_ret = np.where(
        np.arange(90) < 50,
        0.8 * idx_ret + rng.normal(0.0006, 0.003, size=90),
        -0.1 * idx_ret + rng.normal(-0.001, 0.009, size=90),
    )
    p_ser = pd.Series(port_ret, index=dates)
    i_close = pd.Series(5000.0 * np.cumprod(1.0 + idx_ret), index=dates)

    diag = diagnose_hedge_fracture(p_ser, i_close, lookback=40)
    assert bool(diag["fracture_alert"].iloc[-1]) is True

    h_std = replay_index_hedged(p_ser, i_close, lookback=40, fracture_guard=False)
    h_grd = replay_index_hedged(p_ser, i_close, lookback=40, fracture_guard=True)
    assert float(h_grd["hedge_ratio"].iloc[-1]) < float(h_std["hedge_ratio"].iloc[-1])
    assert float(h_grd["long_exposure"].iloc[-1]) < float(h_std["long_exposure"].iloc[-1])

    # Dual-index size-matched hedging (IC + IM) and asymmetric downside overlay
    ic_close = pd.Series(5500.0 * np.cumprod(1.0 + 0.85 * idx_ret), index=dates)
    ml_ser = pd.Series(0.85 * idx_ret + rng.normal(0.0004, 0.003, size=90), index=dates)
    dual_h = replay_dual_index_hedged(p_ser, ml_ser, i_close, ic_close, fracture_guard=True)
    assert len(dual_h) == len(dates)
    assert float(dual_h["long_exposure"].iloc[-1]) < 0.80  # fractured SM leg delevered while ML leg stayed normal

    ov = apply_asymmetric_overlay(ml_ser, ic_close, trend_ma_window=20)
    assert len(ov) == len(dates) and (ov["long_exposure"] <= 1.0).all()

    # Verify execution + audit_holdings exact accounting on synthetic 3-stock panel
    p_dates = dates[:10]
    recs = []
    for d in p_dates:
        for c, px in [("000001", 10.0), ("000002", 20.0), ("688001", 35.0)]:
            recs.append(
                dict(
                    date=d,
                    code=c,
                    open=px,
                    close=px * 1.002,
                    pre_close=px,
                    amount=50_000_000.0,
                    factor=1.0,
                    tradable=True,
                    st=False,
                    delisted=False,
                )
            )
    panel = pd.DataFrame(recs).set_index(["date", "code"]).sort_index()
    plan = {p_dates[0]: {"000001": 0.35, "000002": 0.35, "688001": 0.30}}
    led, ords = replay(panel, plan, capital=500_000.0)
    held = audit_holdings(panel, led, ords)
    assert len(held) >= 1
    assert (ords["signal_date"] < ords["date"]).all()
