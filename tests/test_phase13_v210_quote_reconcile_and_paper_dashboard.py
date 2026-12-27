"""Offline synthetic unit tests for TS2 v2.10: monthly-boundary quote reconciliation, RF cash paper-roll, and paper dashboard."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ts2.desk.walkforward import build_paper_book_dashboard, simulate_paper_walkforward_frames
from ts2.equities.quote_reconcile import (
    build_boundary_substituted_panel,
    reconcile_panel_vs_boundary,
)


def _make_reconcile_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.DatetimeIndex(["2024-01-02", "2024-01-31", "2024-02-01"])
    codes = ["000001", "000002", "600000"]
    idx = pd.MultiIndex.from_product([dates, codes], names=["date", "code"])
    panel = pd.DataFrame(
        {
            "open": 10.0,
            "close": 10.0,
            "pre_close": 10.0,
            "amount": 10_000_000.0,  # CNY
            "factor": 1.0,
            "st": False,
            "tradable": True,
            "delisted": False,
        },
        index=idx,
    )
    # Mark 600000 halted on 2024-01-31
    panel.loc[(pd.Timestamp("2024-01-31"), "600000"), "tradable"] = False

    boundary = pd.DataFrame(
        [
            {"date": dates[0], "code": "000001", "open": 10.0, "close": 10.0, "amount_cny": 10_000_000.0},
            {"date": dates[0], "code": "000002", "open": 10.2, "close": 10.0, "amount_cny": 10_000_000.0},  # +200 bps outlier
            {"date": dates[1], "code": "000001", "open": 10.0, "close": 10.0, "amount_cny": 10_000_000.0},
            {"date": dates[1], "code": "600000", "open": 12.0, "close": 12.0, "amount_cny": 10_000_000.0},  # halted in panel
        ]
    )
    return panel, boundary


def test_reconcile_panel_vs_boundary_detects_exact_and_outliers() -> None:
    panel, boundary = _make_reconcile_inputs()
    date_sum, outliers, stats = reconcile_panel_vs_boundary(panel, boundary, tol_bps=50.0)

    assert stats["boundary_dates_matched"] == 2
    assert stats["total_stock_days_matched"] == 3  # 600000 halted row excluded
    assert stats["outlier_stock_days"] == 1
    assert outliers.iloc[0]["code"] == "000002"
    assert abs(float(outliers.iloc[0]["open_diff_bps"]) - 200.0) < 1e-6
    assert abs(float(stats["median_amount_ratio"]) - 1.0) < 1e-9

    roles = dict(zip(date_sum["date"], date_sum["boundary_role"]))
    assert roles["2024-01-02"] == "month_start_exec"
    assert roles["2024-01-31"] == "month_end_signal"


def test_build_boundary_substituted_panel_replaces_only_matched_tradable() -> None:
    panel, boundary = _make_reconcile_inputs()
    sub, replaced = build_boundary_substituted_panel(panel, boundary)

    assert replaced == 3
    # Matched tradable outlier updated
    assert float(sub.loc[(pd.Timestamp("2024-01-02"), "000002"), "open"]) == 10.2
    # Halted stock untouched
    assert float(sub.loc[(pd.Timestamp("2024-01-31"), "600000"), "open"]) == 10.0
    # Unmatched date untouched
    assert float(sub.loc[(pd.Timestamp("2024-02-01"), "000001"), "close"]) == 10.0


def test_walkforward_accrue_rf_cash_increases_ending_equity_causally(tmp_path) -> None:
    cal = pd.bdate_range("2025-01-02", periods=10)
    close_mat = pd.DataFrame(index=cal, columns=[], dtype=float)
    idx_df = pd.DataFrame({"000300": 4000.0, "000905": 6000.0, "000852": 6500.0}, index=cal)
    empty_scored = pd.DataFrame(columns=["date", "code", "band", "industry", "close", "adv"])

    rf_ser = pd.Series(
        [0.002, 0.50],  # 2025-01 uses 2024-12 (0.002); 2025-01 rate (0.50) must NOT leak into Jan
        index=pd.DatetimeIndex(["2024-12-31", "2025-01-31"]),
    )

    _, _, summ_no = simulate_paper_walkforward_frames(
        tmp_path / "no_rf",
        cal,
        empty_scored,
        close_mat,
        idx_df,
        preset="ts2_sm_hedged_im",
        capital=1_000_000.0,
        signal_dates=pd.DatetimeIndex([]),
        rf_monthly_series=None,
        overwrite=True,
    )
    _, _, summ_rf = simulate_paper_walkforward_frames(
        tmp_path / "with_rf",
        cal,
        empty_scored,
        close_mat,
        idx_df,
        preset="ts2_sm_hedged_im",
        capital=1_000_000.0,
        signal_dates=pd.DatetimeIndex([]),
        rf_monthly_series=rf_ser,
        overwrite=True,
    )

    assert summ_no["accrue_rf_cash"] is False
    assert summ_rf["accrue_rf_cash"] is True
    assert float(summ_rf["ending_equity"]) > float(summ_no["ending_equity"])
    # 9 accrual days * ~0.002/21 * 1,000,000 ~= ~857 CNY (nowhere near 0.50 leak!)
    assert 500.0 < float(summ_rf["total_rf_interest_cny"]) < 1_500.0


def test_build_paper_book_dashboard_generates_zero_external_link_html(tmp_path) -> None:
    cal = pd.bdate_range("2025-02-03", periods=5)
    close_mat = pd.DataFrame(index=cal, columns=[], dtype=float)
    idx_df = pd.DataFrame({"000300": 4000.0, "000905": 6000.0, "000852": 6500.0}, index=cal)
    empty_scored = pd.DataFrame(columns=["date", "code", "band", "industry", "close", "adv"])

    bdir = tmp_path / "paper_dash"
    simulate_paper_walkforward_frames(
        bdir,
        cal,
        empty_scored,
        close_mat,
        idx_df,
        preset="ts2_all4_dual_hedged_ic_im",
        capital=2_000_000.0,
        signal_dates=pd.DatetimeIndex([]),
        overwrite=True,
    )
    html_p = build_paper_book_dashboard(bdir)
    assert html_p.exists()
    text = html_p.read_text(encoding="utf8")
    assert "<svg" in text
    assert "http://" not in text and "https://" not in text
    assert "ts2_all4_dual_hedged_ic_im" in text


def test_cli_v210_subcommands_registered() -> None:
    import argparse
    from pathlib import Path
    import ts2.cli as cli_mod

    assert callable(cli_mod.run_quote_reconcile_audit_study)
    assert callable(cli_mod.build_paper_book_dashboard)
    assert callable(cli_mod.verify_gap_archive_manifest)
    # Smoke-check SystemExit on --help works cleanly for new subcommands
    for argv in (
        ["quote-reconcile-audit", "--help"],
        ["paper-report", "--help"],
        ["paper-roll", "--help"],
    ):
        try:
            cli_mod.main(argv)
        except SystemExit as exc:
            assert exc.code == 0
    assert Path(cli_mod.__file__).exists()
    assert isinstance(argparse.ArgumentParser(), argparse.ArgumentParser)
