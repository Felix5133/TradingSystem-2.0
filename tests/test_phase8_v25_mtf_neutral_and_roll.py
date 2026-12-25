"""Phase 8 (v2.5) tests: 4H-Signal + 1H-Micro Maker/Hybrid execution causality,
after-tax residual-downvol dynamic band weights & CH-3 free-cash yield, and multi-period paper walkforward."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ts2.config import ALL_BANDS
from ts2.data import attach_bar_indicators, resample_bars_causally
from ts2.desk import simulate_paper_walkforward_frames
from ts2.equities import (
    apply_free_margin_cash_yield,
    compute_causal_band_residual_weights,
)
from ts2.intraday import simulate_4h_signal_1h_micro_exec


def test_mtf_4h_signal_1h_micro_exec_zero_lookahead_and_entry_causality() -> None:
    rng = np.random.default_rng(1515)
    t0 = 1_704_067_200  # 2024-01-01 00:00:00 UTC
    n_1h = 900  # ~37.5 days -> 225 4H bars, 37 1D bars
    times_1h = t0 + np.arange(n_1h) * 3600
    # Create gentle oscillation followed by clear breakout trends
    drift = np.where((np.arange(n_1h) >= 360) & (np.arange(n_1h) < 600), 0.28, -0.05)
    closes = 1000.0 + np.cumsum(drift + rng.normal(0.0, 1.8, size=n_1h))
    closes = np.maximum(closes, 100.0)
    vols = rng.uniform(200.0, 900.0, size=n_1h)
    taker_buy = vols * np.where(drift > 0, 0.64, 0.46)

    raw_1h = pd.DataFrame(
        {
            "time": times_1h,
            "open": closes - rng.uniform(-0.8, 0.8, size=n_1h),
            "high": closes + rng.uniform(1.0, 4.5, size=n_1h),
            "low": np.maximum(closes - rng.uniform(1.0, 4.5, size=n_1h), 10.0),
            "close": closes,
            "volume": vols,
            "taker_buy_volume": taker_buy,
            "trade_count": rng.integers(100, 800, size=n_1h),
            "funding": np.where(np.arange(n_1h) % 8 == 0, 0.0001, np.nan),
        }
    )
    b1h = attach_bar_indicators(raw_1h, "1h")
    b4h = resample_bars_causally(b1h, "4h")
    b1d = resample_bars_causally(b1h, "1d")

    led1, trd1 = simulate_4h_signal_1h_micro_exec(b1h, b4h, b1d, cost_mult=1.0)
    assert len(led1) == len(b1h)
    compounded = 10_000.0 * (1.0 + led1["returns"]).cumprod()
    np.testing.assert_allclose(led1["equity"].to_numpy(), compounded.to_numpy(), rtol=1e-9)
    if len(trd1) > 0:
        assert (trd1["signal_time"] < trd1["entry_time"]).all()

    # Tamper all 1H bars strictly after bar 650 -> ledger up to bar 650 must remain bit-for-bit identical!
    raw_tamp = raw_1h.copy()
    raw_tamp.loc[651:, ["open", "high", "low", "close"]] *= 3.0
    b1h_t = attach_bar_indicators(raw_tamp, "1h")
    b4h_t = resample_bars_causally(b1h_t, "4h")
    b1d_t = resample_bars_causally(b1h_t, "1d")
    led2, _ = simulate_4h_signal_1h_micro_exec(b1h_t, b4h_t, b1d_t, cost_mult=1.0)
    pd.testing.assert_frame_equal(led1.iloc[:640], led2.iloc[:640])


def test_causal_band_residual_weights_and_lagged_ch3_free_cash_yield() -> None:
    rng = np.random.default_rng(2525)
    dates = pd.bdate_range("2024-01-02", periods=130)
    im_r = pd.Series(rng.normal(0.0002, 0.012, size=130), index=dates)
    ic_r = pd.Series(rng.normal(0.0002, 0.010, size=130), index=dates)

    # Make 20-50 suffer large negative idiosyncratic crashes while 100-200 has tiny residual downside
    band_df = pd.DataFrame(
        {
            "20-50": 0.9 * im_r + rng.normal(-0.001, 0.022, size=130),
            "50-100": 0.9 * im_r + rng.normal(0.0, 0.010, size=130),
            "100-200": 0.9 * ic_r + rng.normal(0.0004, 0.003, size=130),
            "200-500": 0.85 * ic_r + rng.normal(0.0002, 0.006, size=130),
        },
        index=dates,
    )
    w1 = compute_causal_band_residual_weights(band_df, im_r, ic_r, lookback=60)
    np.testing.assert_allclose(w1.sum(axis=1).to_numpy(), 1.0, atol=1e-12)
    assert float(w1["100-200"].iloc[-1]) > float(w1["20-50"].iloc[-1])

    # Tamper future returns from index 105 onward -> weights at index 105 and earlier must not change!
    band_tamp = band_df.copy()
    band_tamp.iloc[105:] = -0.30
    w2 = compute_causal_band_residual_weights(band_tamp, im_r, ic_r, lookback=60)
    pd.testing.assert_frame_equal(w1.iloc[:106], w2.iloc[:106])

    # Lagged CH-3 monthly rf_mon yield test
    led = pd.DataFrame(
        {
            "equity": np.full(len(dates), 10_000_000.0),
            "returns": np.zeros(len(dates)),
            "drawdown": np.zeros(len(dates)),
            "cash": np.full(len(dates), 2_000_000.0),
            "turnover": np.zeros(len(dates)),
            "costs": np.zeros(len(dates)),
            "margin_utilization": np.full(len(dates), 0.50),  # 50% of 20% cash = 10% free cash
        },
        index=dates,
    )
    ch3 = pd.DataFrame(
        {"rf_mon": [0.0015] * 12},
        index=pd.date_range("2023-10-31", periods=12, freq="ME"),
    )
    enh1, st1 = apply_free_margin_cash_yield(led, ch3)
    assert st1["cash_yield_boost_bps"] > 10.0
    np.testing.assert_allclose(
        enh1["equity"].to_numpy(),
        10_000_000.0 * (1.0 + enh1["returns"]).cumprod().to_numpy(),
        rtol=1e-11,
    )


def test_simulate_paper_walkforward_frames_continuous_settlement(tmp_path: Path) -> None:
    rng = np.random.default_rng(3535)
    cal = pd.bdate_range("2026-07-28", periods=28)
    sig_dates = pd.DatetimeIndex([cal[3], cal[22]])
    industries = ["医药", "电子", "化工", "机械", "电力设备"]

    codes = []
    panel_rows = []
    for band in ALL_BANDS:
        pref = {"20-50": "00", "50-100": "30", "100-200": "60", "200-500": "601"}[band]
        for i in range(36):
            code = f"{pref}{i + 1:04d}"[-6:]
            if band == "200-500":
                code = f"603{i + 1:03d}"
            if code not in codes:
                codes.append(code)
            for dt in sig_dates:
                panel_rows.append(
                    dict(
                        date=dt,
                        code=code,
                        band=band,
                        industry=industries[i % len(industries)],
                        close=20.0,
                        adv=90_000_000.0,
                        ivol_clean=0.02,
                        max_gap_20d=0.01 + 0.001 * (i % 8),
                        ts2_small_def3=float(rng.uniform(0.1, 0.99)),
                        ts2_ortho_mid=float(rng.uniform(0.1, 0.99)),
                        ts2_ortho_large=float(rng.uniform(0.1, 0.99)),
                    )
                )
    scored = pd.DataFrame(panel_rows)
    close_mat = pd.DataFrame(
        20.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.008, size=(len(cal), len(codes))), axis=0)),
        index=cal,
        columns=codes,
    )
    # Match signal-day scored close to close_mat
    for dt in sig_dates:
        scored.loc[scored["date"] == dt, "close"] = [
            float(close_mat.loc[dt, c]) for c in scored.loc[scored["date"] == dt, "code"]
        ]
    idx_df = pd.DataFrame(
        {
            "000852": 6000.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, size=len(cal)))),
            "000905": 5800.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.009, size=len(cal)))),
        },
        index=cal,
    )
    fut_plans = {
        dt: [
            dict(
                contract="IM(中证1000)",
                index_code="000852",
                index_close=float(idx_df.loc[dt, "000852"]),
                multiplier_cny=200.0,
                recommended_integer_short_lots=4,
            ),
            dict(
                contract="IC(中证500)",
                index_code="000905",
                index_close=float(idx_df.loc[dt, "000905"]),
                multiplier_cny=200.0,
                recommended_integer_short_lots=4,
            ),
        ]
        for dt in sig_dates
    }

    book_dir = tmp_path / "wf_book"
    nav_df, reb_df, summ = simulate_paper_walkforward_frames(
        book_dir,
        cal,
        scored,
        close_mat,
        idx_df,
        capital=20_000_000.0,
        signal_dates=sig_dates,
        futures_plans_by_date=fut_plans,
    )
    assert len(nav_df) == len(cal)
    assert len(reb_df) == 2
    assert summ["rebalance_count"] == 2
    md_txt = (book_dir / "roll_report.md").read_text(encoding="utf8")
    assert "http://" not in md_txt and "https://" not in md_txt
