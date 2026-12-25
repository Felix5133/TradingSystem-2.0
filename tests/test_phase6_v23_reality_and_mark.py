"""Phase 6 (v2.3) tests: FIFO dividend withholding tax, discrete 200-CNY/pt IC/IM & ETF short hedging,
cross-symbol vol-adaptive zero-lookahead blend, paper-mark joint valuation, and underwater SVG dashboard."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ts2.cli import main as cli_main
from ts2.config import DataPaths
from ts2.data.store import CausalStore
from ts2.desk import (
    build_experiment_dashboard,
    compute_paper_mark_snapshot,
    init_paper_book,
    load_paper_book,
    mark_paper_book,
    run_paper_plan,
)
from ts2.equities import (
    audit_fifo_dividend_withholding_tax,
    dividend_tax_rate_for_holding_days,
    replay_discrete_futures_hedged,
    replay_etf_short_hedged,
)
from ts2.intraday import blend_cross_symbol_vol_adaptive


def test_fifo_differentiated_dividend_tax_schedule_and_ex_date_causality() -> None:
    assert dividend_tax_rate_for_holding_days(15) == 0.20
    assert dividend_tax_rate_for_holding_days(30) == 0.20
    assert dividend_tax_rate_for_holding_days(31) == 0.10
    assert dividend_tax_rate_for_holding_days(365) == 0.10
    assert dividend_tax_rate_for_holding_days(366) == 0.0

    # Build a 400-day synthetic calendar to test <=30d (20%), 60d (10%), >365d (0%), and same-day ex_date non-eligibility
    dates = pd.date_range("2024-01-01", periods=400, freq="D")
    panel_rows = []
    for d in dates:
        for c in ("000001", "000002", "000003", "000004"):
            panel_rows.append(dict(date=d, code=c, factor=1.0))
    panel = pd.DataFrame(panel_rows).set_index(["date", "code"]).sort_index()

    ledger = pd.DataFrame(
        {
            "equity": np.full(len(dates), 1_000_000.0),
            "returns": np.zeros(len(dates)),
            "drawdown": np.zeros(len(dates)),
            "cash": np.full(len(dates), 500_000.0),
            "turnover": np.zeros(len(dates)),
            "costs": np.zeros(len(dates)),
        },
        index=dates,
    )

    # 000001: bought Day 2, ex_date Day 10 (1.0 CNY/sh), sold Day 20 (18 days <= 30) -> 1000 sh * 1.0 * 20% = 200 CNY tax
    # 000002: bought Day 2, ex_date Day 10 (1.0 CNY/sh), sold Day 80 (78 days in 31..365) -> 1000 sh * 1.0 * 10% = 100 CNY tax
    # 000003: bought Day 2, ex_date Day 10 (1.0 CNY/sh), sold Day 380 (378 days > 365) -> 0 CNY tax (exempt!)
    # 000004: bought ON ex_date Day 10 open -> NOT held prior close -> 0 dividend & 0 tax when sold Day 25!
    orders = pd.DataFrame(
        [
            dict(date=dates[2], code="000001", side="buy", quantity=1000),
            dict(date=dates[20], code="000001", side="sell", quantity=1000),
            dict(date=dates[2], code="000002", side="buy", quantity=1000),
            dict(date=dates[80], code="000002", side="sell", quantity=1000),
            dict(date=dates[2], code="000003", side="buy", quantity=1000),
            dict(date=dates[380], code="000003", side="sell", quantity=1000),
            dict(date=dates[10], code="000004", side="buy", quantity=1000),
            dict(date=dates[25], code="000004", side="sell", quantity=1000),
        ]
    )
    dividends = pd.DataFrame(
        [
            dict(code="000001", ex_date=dates[10], div_per_share=1.0),
            dict(code="000002", ex_date=dates[10], div_per_share=1.0),
            dict(code="000003", ex_date=dates[10], div_per_share=1.0),
            dict(code="000004", ex_date=dates[10], div_per_share=5.0),
        ]
    )

    after_led, rep = audit_fifo_dividend_withholding_tax(panel, ledger, orders, dividends)
    assert pytest.approx(rep["gross_dividends_cny"]) == 3000.0
    assert pytest.approx(rep["tax_20pct_bucket_cny"]) == 200.0
    assert pytest.approx(rep["tax_10pct_bucket_cny"]) == 100.0
    assert pytest.approx(rep["exempt_gt1yr_div_cny"]) == 1000.0
    assert pytest.approx(rep["realized_tax_cny"]) == 300.0

    compounded = (1.0 + after_led["returns"]).cumprod() * 1_000_000.0
    np.testing.assert_allclose(after_led["equity"].to_numpy(), compounded.to_numpy(), rtol=1e-10)


def test_discrete_integer_lot_futures_margin_cap_and_etf_short_hedge() -> None:
    rng = np.random.default_rng(606)
    dates = pd.bdate_range("2024-01-02", periods=160)
    idx_ret = rng.normal(0.0002, 0.013, size=160)
    long_ret = pd.Series(0.95 * idx_ret + rng.normal(0.0006, 0.003, size=160), index=dates)
    idx_close = pd.Series(6000.0 * np.cumprod(1.0 + idx_ret), index=dates)  # 1 lot = 6000 * 200 = 1.2M CNY

    # Small 1.0M CNY account: reserve cash = 200k * 0.90 = 180k, 1 lot 15% margin = 180k -> heavily quantized / margin-gated
    led_small, st_small = replay_discrete_futures_hedged(long_ret, idx_close, capital=1_000_000.0)
    # Large 30.0M CNY account: ~20 lots -> rounding error collapses dramatically
    led_large, st_large = replay_discrete_futures_hedged(long_ret, idx_close, capital=30_000_000.0)

    assert st_large["rmse_exposure_gap"] < st_small["rmse_exposure_gap"] * 0.25
    assert st_large["peak_margin_utilization"] <= 0.95
    assert (led_small["cash"] >= 0.0).all() and (led_large["cash"] >= 0.0).all()

    # 100-unit ETF short hedge (~250 CNY/lot) achieves near-zero lot rounding error even on 2.0M CNY
    etf_df = pd.DataFrame(
        {
            "raw_close": 2.5 * np.cumprod(1.0 + idx_ret),
            "hfq_close": 2.5 * np.cumprod(1.0 + idx_ret + 0.00005),
        },
        index=dates,
    )
    led_etf, st_etf = replay_etf_short_hedged(long_ret, etf_df, capital=2_000_000.0, annual_borrow_fee=0.0835)
    assert st_etf["rmse_exposure_gap"] < 0.04
    assert st_etf["rmse_exposure_gap"] < st_small["rmse_exposure_gap"] * 0.25
    np.testing.assert_allclose(
        led_etf["equity"].to_numpy(),
        2_000_000.0 * (1.0 + led_etf["returns"]).cumprod().to_numpy(),
        rtol=1e-9,
    )


def test_cross_symbol_vol_adaptive_blend_zero_lookahead() -> None:
    rng = np.random.default_rng(707)
    n = 220
    times = 1_704_067_200 + np.arange(n) * 14400

    def _mk_led(mu: float, sd: float) -> pd.DataFrame:
        r = rng.normal(mu, sd, size=n)
        r[0] = 0.0
        eq = 10_000.0 * np.cumprod(1.0 + r)
        return pd.DataFrame({"time": times, "equity": eq, "returns": r, "costs": np.full(n, 0.5)})

    bt = _mk_led(0.0008, 0.009)
    et = _mk_led(0.0009, 0.016)
    bc = _mk_led(0.0003, 0.0005)
    ec = _mk_led(0.00035, 0.0006)
    bars_b = pd.DataFrame({"time": times, "funding": np.where(np.arange(n) % 2 == 0, 0.00015, np.nan)})
    bars_e = pd.DataFrame({"time": times, "funding": np.where(np.arange(n) % 2 == 0, 0.00018, np.nan)})

    out1 = blend_cross_symbol_vol_adaptive(bt, et, bc, ec, bars_b, bars_e)

    # Corrupt future returns and funding after bar 150 -> history up to bar 150 MUST be bit-for-bit identical!
    et2 = et.copy()
    et2.loc[151:, "returns"] = -0.25
    bars_b2 = bars_b.copy()
    bars_b2.loc[151:, "funding"] = -0.05
    out2 = blend_cross_symbol_vol_adaptive(bt, et2, bc, ec, bars_b2, bars_e)
    pd.testing.assert_frame_equal(out1.iloc[:151], out2.iloc[:151])


def test_paper_mark_snapshot_and_underwater_drawdown_dashboard(tmp_path: Path) -> None:
    book = dict(
        preset="ts2_all4_dual_hedged_ic_im",
        initial_capital=10_000_000.0,
        peak_equity=10_000_000.0,
        cash=2_000_000.0,
        positions={
            "000001": {"shares": 400_000, "cost_price": 10.0},
            "600001": {"shares": 200_000, "cost_price": 20.0},
        },
        futures_shorts=[
            {
                "contract": "IM(中证1000)",
                "index_code": "000852",
                "short_lots": 3,
                "entry_index_close": 5000.0,
                "multiplier_cny": 200.0,
                "annual_basis_cost": 0.06,
                "opened_date": "2026-08-31",
            },
            {
                "contract": "IC(中证500)",
                "index_code": "000905",
                "short_lots": 3,
                "entry_index_close": 5000.0,
                "multiplier_cny": 200.0,
                "annual_basis_cost": 0.045,
                "opened_date": "2026-08-31",
            },
        ],
    )
    # Stocks fall 5% (-400k), while hedged indices fall 6% (+360k futures gain before 30d basis drag)
    snap = compute_paper_mark_snapshot(
        book,
        stock_closes={"000001": 9.50, "600001": 19.00},
        index_closes={"000852": 4700.0, "000905": 4700.0},
        mark_date=pd.Timestamp("2026-09-30"),
    )
    assert snap["stock_unrealized_pnl"] == -400_000.0
    assert snap["futures_net_pnl"] > 330_000.0  # +360k price gain minus ~25.9k 30-day basis accrual
    assert snap["drawdown"] > -0.01  # Hedge absorbed >80% of market drop!
    assert snap["risk_alerts"] == []

    # Verify build_experiment_dashboard renders both equity SVG and underwater drawdown SVG with zero external links
    exp_dir = tmp_path / "exp_svg"
    exp_dir.mkdir()
    (exp_dir / "protocol.json").write_text(json.dumps({"version": "v2.3_svg_test", "created_utc": "2026-12-25"}), encoding="utf8")
    pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=10, freq="D"),
            "strategy": "s1",
            "equity": [100, 102, 101, 99, 100, 103, 102, 104, 103, 105],
            "returns": [0.0, 0.02, -0.0098, -0.0198, 0.0101, 0.03, -0.0097, 0.0196, -0.0096, 0.0194],
            "drawdown": [0.0, 0.0, -0.0098, -0.0294, -0.0196, 0.0, -0.0097, 0.0, -0.0096, 0.0],
        }
    ).to_parquet(exp_dir / "daily.parquet", index=False)
    dash = build_experiment_dashboard(exp_dir)
    html = dash.read_text(encoding="utf8")
    assert html.count("<svg ") == 2
    assert "MaxDD" in html
    assert "http://" not in html and "https://" not in html


@pytest.mark.skipif(
    not DataPaths().ashare_root.exists(),
    reason="requires local read-only upstream A-share archive",
)
def test_real_etf_dividend_loaders_and_paper_mark_e2e(tmp_path: Path) -> None:
    store = CausalStore()
    etfs = store.load_etfs()
    divs = store.load_dividends()
    assert set(etfs.keys()) == {"510300", "510500", "512100"}
    assert len(divs) > 25_000

    book_dir = tmp_path / "dual_20m_book"
    init_paper_book(book_dir, preset="ts2_all4_dual_hedged_ic_im", capital=20_000_000.0)
    run_paper_plan(book_dir, signal_date_str="2026-08-31", apply_fills=True)
    book_after_fill = load_paper_book(book_dir)
    assert len(book_after_fill["futures_shorts"]) == 2

    nav_csv, md_p, snap = mark_paper_book(book_dir, mark_date_str="2026-09-30")
    assert nav_csv.exists() and md_p.exists()
    assert snap["mark_date"] == "2026-09-30"
    assert len(snap["futures_legs"]) == 2
    assert cli_main(["paper-mark", str(book_dir), "--date", "2026-09-30"]) == 0
