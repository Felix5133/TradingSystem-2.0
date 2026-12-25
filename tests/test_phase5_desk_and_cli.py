"""Phase 5 tests: Paper desk multi-rebalance accounting, intraday diagnostic card, HTML portal, and CLI."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from ts2.cli import main as cli_main
from ts2.config import DataPaths
from ts2.desk import (
    apply_simulated_fills,
    build_research_portal,
    init_paper_book,
    load_paper_book,
    plan_rebalance_from_sample,
    preview_intraday_signal,
)


def test_offline_paper_book_lot_rebalance_and_stateful_inheritance(tmp_path: Path) -> None:
    book_dir = tmp_path / "paper_sm"
    init_paper_book(book_dir, preset="ts2_sm_hedged_im", capital=1_000_000.0)
    book = load_paper_book(book_dir)
    assert book["cash"] == 1_000_000.0

    # Synthetic scored cross-section for 20-50 and 50-100 bands on two consecutive month-ends
    rng = np.random.default_rng(505)
    industries = ["医药", "电子", "化工", "机械", "电力设备"]
    for d_str in ("2026-07-31", "2026-08-31"):
        dt = pd.Timestamp(d_str)
        rows = []
        for band, sc_col in [("20-50", "ts2_small_def3"), ("50-100", "ts2_ortho_mid")]:
            for i in range(45):
                code = f"{'00' if band == '20-50' else '30'}{i + 1:04d}"
                rows.append(
                    dict(
                        date=dt,
                        code=code,
                        band=band,
                        industry=industries[i % len(industries)],
                        close=float(round(12.0 + 0.3 * i, 2)),
                        adv=80_000_000.0,
                        ivol_clean=0.02,
                        max_gap_20d=0.01 + 0.001 * (i % 10),
                        ts2_small_def3=float(rng.uniform(0.1, 0.99)),
                        ts2_ortho_mid=float(rng.uniform(0.1, 0.99)),
                    )
                )
        sample_dt = pd.DataFrame(rows)
        book_now = load_paper_book(book_dir)
        orders_df, summary = plan_rebalance_from_sample(book_now, sample_dt, dt)
        assert summary["equity_alloc"] == 0.80
        assert summary["margin_reserve_cash"] >= 180_000.0
        assert summary["capacity_warnings"] == 0
        # Verify sells strictly precede buys
        priorities = orders_df["priority"].to_numpy()
        assert np.all(priorities[:-1] <= priorities[1:])
        apply_simulated_fills(book_dir, orders_df, dt)

    final_book = load_paper_book(book_dir)
    assert final_book["rebalance_count"] == 2
    assert final_book["cash"] >= 180_000.0
    assert len(final_book["positions"]) >= 50


@pytest.mark.skipif(
    not DataPaths().crypto_raw_root.exists(),
    reason="requires local read-only upstream crypto archive",
)
def test_intraday_signal_preview_and_cli_portal(tmp_path: Path) -> None:
    card = preview_intraday_signal("BTCUSDT", "15m", months=("2025-01",))
    assert card["symbol"] == "BTCUSDT"
    assert card["price_action"]["available"] is True
    assert card["volume_profile"]["available"] is True
    assert card["orderflow_single_vote"]["available"] is True

    paths = DataPaths(experiments_root=tmp_path / "experiments")
    portal_path = build_research_portal(paths=paths)
    assert portal_path.exists()
    html = portal_path.read_text(encoding="utf8")
    assert "交易系统 2.0" in html
    assert "http://" not in html and "https://" not in html  # strictly zero external links!

    rc = cli_main(["intraday-preview", "--symbol", "ETHUSDT", "--interval", "15m", "--months", "2025-01"])
    assert rc == 0
    rc_4h = cli_main(["intraday-preview", "--symbol", "BTCUSDT", "--interval", "4h"])
    assert rc_4h == 0


@pytest.mark.skipif(
    not DataPaths().ashare_root.exists() or not DataPaths().crypto_raw_root.exists(),
    reason="requires local read-only upstream archives",
)
def test_cli_paper_plan_real_single_date_rebalance(tmp_path: Path) -> None:
    from ts2.cli import run_system_doctor
    from ts2.desk.paper import run_paper_plan

    book_dir = tmp_path / "real_dual_book"
    assert cli_main(["paper-init", str(book_dir), "--preset", "ts2_all4_dual_hedged_ic_im", "--capital", "5000000"]) == 0
    _, md_p, summ = run_paper_plan(book_dir, signal_date_str="2026-08-31", apply_fills=True)
    book = load_paper_book(book_dir)
    assert book["rebalance_count"] == 1
    assert book["last_signal_date"] == "2026-08-31"
    assert len(book["positions"]) >= 100
    hedge_legs = summ["futures_hedge_plan"]
    assert len(hedge_legs) == 2  # IM (000852) + IC (000905)
    assert "股指期货空头对冲时点因果核算" in md_p.read_text(encoding="utf8")

    doc = run_system_doctor(DataPaths(experiments_root=tmp_path / "empty_exps", paper_root=tmp_path))
    assert doc["status"] == "healthy"
    assert doc["binance_raw_zips_verified"] >= 68
