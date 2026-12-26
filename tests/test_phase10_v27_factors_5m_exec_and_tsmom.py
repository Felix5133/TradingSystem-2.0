"""Phase 10 (v2.7) tests: PIT net share-buyback causality & OLS-orthogonalized VIF < 1.5,
A-share 5m intraday execution schedule sign symmetry & participation caps,
and 1H rolling-quantile TS-momentum zero-lookahead invariance."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ts2.audit.stats import compute_vif_table
from ts2.data import attach_bar_indicators
from ts2.equities import (
    V27_EXPANSION_RECIPES,
    attach_v27_expansion_scores,
    audit_cross_sectional_rank_ic,
    compute_pit_net_buyback_yield,
    evaluate_5m_execution_algorithms_on_bars,
)
from ts2.equities.factors import attach_orthogonal_scores
from ts2.intraday import simulate_1h_rolling_ts_momentum


def test_pit_net_buyback_zero_lookahead_vif_and_rank_ic_audit() -> None:
    sig_dt = pd.Timestamp("2025-06-30")
    sample = pd.DataFrame(
        [
            dict(date=sig_dt, code="000001"),
            dict(date=sig_dt, code="000002"),
            dict(date=sig_dt, code="000003"),
        ]
    )
    share_history = pd.DataFrame(
        [
            # 000001: 100M -> 90M visible strictly before sig_dt -> -ln(90/100) > 0 (net buyback)
            dict(code="000001", available_date="2024-05-15", end_date="2024-03-31", shares=100_000_000.0),
            dict(code="000001", available_date="2025-05-15", end_date="2025-03-31", shares=90_000_000.0),
            # 000002: same-day announcement (`available_date == sig_dt`) -> strictly invisible!
            dict(code="000002", available_date="2024-05-10", end_date="2024-03-31", shares=100_000_000.0),
            dict(code="000002", available_date="2025-06-30", end_date="2025-06-30", shares=50_000_000.0),
            # 000003: dilution 100M -> 125M -> -ln(1.25) < 0
            dict(code="000003", available_date="2024-04-20", end_date="2024-03-31", shares=100_000_000.0),
            dict(code="000003", available_date="2025-04-25", end_date="2025-03-31", shares=125_000_000.0),
        ]
    )

    y1 = compute_pit_net_buyback_yield(sample, share_history)
    assert pytest.approx(float(y1.iloc[0]), rel=1e-9) == -np.log(0.90)
    assert float(y1.iloc[1]) == 0.0  # sh_now == sh_lag == 100M because 2025-06-30 is blocked
    assert pytest.approx(float(y1.iloc[2]), rel=1e-9) == -np.log(1.25)

    # Future record mutation invariance
    tamp = pd.concat(
        [
            share_history,
            pd.DataFrame(
                [dict(code="000001", available_date="2025-07-10", end_date="2025-06-30", shares=10_000_000.0)]
            ),
        ],
        ignore_index=True,
    )
    pd.testing.assert_series_equal(y1, compute_pit_net_buyback_yield(sample, tamp))

    # Verify OLS orthogonalization keeps max VIF < 1.5 across all 3 v2.7 recipes even under synthetic collinearity
    rng = np.random.default_rng(2727)
    b_dates = pd.bdate_range("2024-09-02", "2025-05-30")
    sig_dates = pd.DatetimeIndex(["2025-01-31", "2025-02-28", "2025-03-31", "2025-04-30"])
    n_stocks = 180
    codes = [f"{i + 1:06d}" for i in range(n_stocks)]
    industries = ["医药", "电子", "化工", "机械", "电力设备", "食品饮料"]

    # Build daily OHLCVA matrices (`volume` in lots = 100 shares to also test automatic 100x unit calibration!)
    cl_mat = np.zeros((len(b_dates), n_stocks), dtype=float)
    cl_mat[0] = rng.uniform(12.0, 45.0, size=n_stocks)
    alpha_drift = rng.normal(0.0, 0.0015, size=n_stocks)
    for t in range(1, len(b_dates)):
        cl_mat[t] = cl_mat[t - 1] * (1.0 + alpha_drift + rng.normal(0.0, 0.015, size=n_stocks))
    vol_lots = rng.uniform(20_000.0, 90_000.0, size=(len(b_dates), n_stocks))
    vwap_px = cl_mat * (1.0 + 0.4 * alpha_drift + rng.normal(0.0, 0.004, size=(len(b_dates), n_stocks)))
    amt_cny = vol_lots * 100.0 * vwap_px

    cl_df = pd.DataFrame(cl_mat, index=b_dates, columns=codes)
    vo_df = pd.DataFrame(vol_lots, index=b_dates, columns=codes)  # in lots (100 shares) -> triggers 0.01 scale
    am_df = pd.DataFrame(amt_cny, index=b_dates, columns=codes)
    ohlcv_complete = {"close": cl_df, "volume": vo_df, "amount": am_df}
    ohlca_matrices = {"amount": am_df}

    rows = []
    sh_rows = []
    for i, c in enumerate(codes):
        sh_rows.append(dict(code=c, available_date="2023-12-15", end_date="2023-09-30", shares=100_000_000.0))
        # Collinear with positive drift / quality
        shrink = np.exp(-15.0 * alpha_drift[i] + rng.normal(0.0, 0.008))
        sh_rows.append(dict(code=c, available_date="2024-12-15", end_date="2024-09-30", shares=100_000_000.0 * shrink))

    for dt in sig_dates:
        true_vol = np.exp(rng.normal(-3.6, 0.35, size=n_stocks))
        park_vol = -(true_vol * np.exp(rng.normal(0.0, 0.15, size=n_stocks)))
        upper_shad = -(0.5 * true_vol + np.abs(rng.normal(0.0, 0.008, size=n_stocks)))
        mv = rng.uniform(100e8, 200e8, size=n_stocks)
        q_book = mv * rng.uniform(0.25, 0.85, size=n_stocks)
        q_prof = q_book * (0.10 + 18.0 * alpha_drift + rng.normal(0.0, 0.04, size=n_stocks))
        q_cash = q_prof + q_book * rng.normal(0.01, 0.03, size=n_stocks)
        for i, c in enumerate(codes):
            rows.append(
                dict(
                    date=dt,
                    band="100-200",
                    code=c,
                    close=float(cl_df.loc[dt, c]),
                    industry=industries[i % len(industries)],
                    ivol_clean=true_vol[i],
                    raw_parkinson=park_vol[i],
                    raw_upper_shadow=upper_shad[i],
                    raw_roe_stability=-abs(rng.normal(0.02, 0.01)),
                    raw_overnight_rev=rng.normal(0.0, 0.02) - 0.5 * true_vol[i],
                    raw_turn_cv=-rng.uniform(0.1, 0.8),
                    q_profit=q_prof[i],
                    q_cash=q_cash[i],
                    q_book=q_book[i],
                    mv=mv[i],
                )
            )

    base_scored = attach_orthogonal_scores(pd.DataFrame(rows))
    exp_scored = attach_v27_expansion_scores(
        base_scored,
        pd.DataFrame(sh_rows),
        ohlcv_complete,
        ohlca_matrices,
    )
    vif_df = compute_vif_table(exp_scored, V27_EXPANSION_RECIPES)
    assert not vif_df.empty
    assert float(vif_df["vif"].max()) < 1.5

    ic_df = audit_cross_sectional_rank_ic(
        exp_scored,
        cl_df,
        ["f_no_dilution_raw", "f_no_dilution_ortho", "ts2_ortho_buyback_mid"],
    )
    assert len(ic_df) == 3
    assert float(ic_df.loc[ic_df["factor"] == "f_no_dilution_raw", "mean_ic"].iloc[0]) > 0.15


def test_5m_execution_algorithms_sign_symmetry_and_participation_caps() -> None:
    n = 48
    # Monotonically rising intraday prices from 10.00 at open to ~10.47 at close
    opens = 10.00 + 0.01 * np.arange(n)
    closes = opens + 0.008
    highs = closes + 0.01
    lows = opens - 0.005
    volumes = np.full(n, 20_000.0)  # 20,000 shares per 5m bar -> 5% cap = 1,000 shares/bar
    vwaps = 0.5 * (opens + closes)
    amounts = volumes * vwaps
    bars = pd.DataFrame(
        {
            "time": [f"2026-01-05 {9 + (35 + 5 * k) // 60:02d}:{(35 + 5 * k) % 60:02d}:00" for k in range(n)],
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
            "amount": amounts,
        }
    )

    buy_recs = {r["algo"]: r for r in evaluate_5m_execution_algorithms_on_bars(bars, order_side="buy", order_shares=3_000)}
    sell_recs = {r["algo"]: r for r in evaluate_5m_execution_algorithms_on_bars(bars, order_side="sell", order_shares=3_000)}
    assert set(buy_recs) == {"open_benchmark", "twap_first_30m", "vwap_full_day", "twap_last_30m"}

    # Exact opposite-sign edge_vs_open_bps between BUY and SELL on identical intraday trajectory
    for algo in buy_recs:
        assert buy_recs[algo]["fill_ratio"] == 1.0
        assert sell_recs[algo]["fill_ratio"] == 1.0
        assert pytest.approx(float(buy_recs[algo]["edge_vs_open_bps"]), abs=1e-10) == -float(
            sell_recs[algo]["edge_vs_open_bps"]
        )

    # On a rising day, buying later is worse than open (< 0 bps), while selling later beats open (> 0 bps)
    assert float(buy_recs["open_benchmark"]["edge_vs_open_bps"]) == 0.0
    assert float(buy_recs["twap_first_30m"]["edge_vs_open_bps"]) < 0.0
    assert float(buy_recs["twap_last_30m"]["edge_vs_open_bps"]) < float(buy_recs["vwap_full_day"]["edge_vs_open_bps"])
    assert float(sell_recs["twap_last_30m"]["edge_vs_open_bps"]) > float(sell_recs["vwap_full_day"]["edge_vs_open_bps"])

    # Oversized order (10,000 shares) hits 5% * 20,000 * 6 = 6,000 share cap in twap_first_30m -> fill_ratio == 0.60
    capped = {r["algo"]: r for r in evaluate_5m_execution_algorithms_on_bars(bars, order_side="buy", order_shares=10_000)}
    assert capped["twap_first_30m"]["filled_shares"] == 6_000
    assert pytest.approx(float(capped["twap_first_30m"]["fill_ratio"])) == 0.60
    assert capped["vwap_full_day"]["filled_shares"] == 10_000

    # Unit mismatch check: if volume were accidentally in 100-share lots without scaling, amount/volume = 100x price -> ValueError
    bad_bars = bars.copy()
    bad_bars["volume"] = bad_bars["volume"] / 100.0
    with pytest.raises(ValueError, match="implied bar_vwap"):
        evaluate_5m_execution_algorithms_on_bars(bad_bars, order_side="buy", order_shares=1_000)


def test_1h_rolling_ts_momentum_zero_lookahead_and_accounting() -> None:
    rng = np.random.default_rng(1010)
    t0 = 1_704_067_200  # 2024-01-01 UTC
    n = 620
    times = t0 + np.arange(n) * 3600
    # Smooth trend wave to trigger rolling quantile entries & exits
    drift = np.sin(np.arange(n) * (2.0 * np.pi / 180.0)) * 0.004
    rets = drift + rng.normal(0.0, 0.006, size=n)
    closes = 40_000.0 * np.cumprod(1.0 + rets)
    vols = rng.uniform(200.0, 800.0, size=n)
    raw_1h = pd.DataFrame(
        {
            "time": times,
            "open": np.concatenate([[closes[0]], closes[:-1]]),
            "high": closes * 1.005,
            "low": closes * 0.995,
            "close": closes,
            "volume": vols,
            "taker_buy_volume": vols * np.where(drift > 0, 0.58, 0.42),
            "trade_count": rng.integers(500, 2000, size=n),
            "funding": np.where(np.arange(n) % 8 == 0, 0.0001, 0.0),
        }
    )
    b1h = attach_bar_indicators(raw_1h, "1h")

    led, trd = simulate_1h_rolling_ts_momentum(b1h, mode="blend_micro", train_window_bars=240, cost_mult=1.0)
    np.testing.assert_allclose(
        led["equity"].to_numpy(),
        10_000.0 * (1.0 + led["returns"]).cumprod().to_numpy(),
        rtol=1e-9,
    )
    assert len(trd) >= 1
    assert (trd["signal_time"] < trd["entry_time"]).all()
    assert (trd["entry_time"] <= trd["exit_time"]).all()

    # Future price tampering at bar >= 480 must have zero effect on ledger bars < 480
    tamp = raw_1h.copy()
    tamp.loc[480:, ["open", "high", "low", "close"]] *= 5.0
    b1h_tamp = attach_bar_indicators(tamp, "1h")
    led_tamp, _ = simulate_1h_rolling_ts_momentum(b1h_tamp, mode="blend_micro", train_window_bars=240, cost_mult=1.0)
    pd.testing.assert_frame_equal(led.iloc[:478], led_tamp.iloc[:478])
