"""Offline synthetic unit tests for TS2 v2.12: cross-track joint paper book, 3-type portal & turnover frontier."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ts2.config import DataPaths
from ts2.desk.joint_paper import simulate_joint_paper_book
from ts2.desk.portal import build_research_portal, discover_paper_books
from ts2.equities.turnover_frontier import summarize_frontier_curve


def _make_synthetic_sleeves(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(20260212)
    dates = pd.bdate_range("2024-01-02", periods=n)
    cols = [
        "eq_neutral_equal_rf",
        "eq_neutral_downvol_rf",
        "eq_asym_overlay",
        "crypto_multi_vol_adaptive",
        "crypto_btc_trend_micro",
        "crypto_eth_trend_micro",
        "crypto_eth_carry_8h",
    ]
    data = rng.normal(0.0004, 0.004, size=(n, len(cols)))
    data[:, -1] = rng.normal(0.0003, 0.0006, size=n)  # low-vol carry sleeve
    return pd.DataFrame(data, index=dates, columns=cols)


def test_joint_paper_book_persists_state_weights_and_zero_link_dashboard(tmp_path) -> None:
    sleeves = _make_synthetic_sleeves(120)
    bdir = tmp_path / "joint_hrp"
    nav_df, reb_df, summ = simulate_joint_paper_book(
        bdir, sleeves, method="hrp", initial_capital=20_000_000.0, cost_mult=1.0, lookback=40, rebalance_every=20
    )
    assert len(nav_df) == 120
    assert not reb_df.empty
    assert summ["method"] == "hrp"
    assert summ["mode"] == "OFFLINE_PAPER_ONLY"
    for fname in ("joint_book.json", "joint_ledger.jsonl", "nav_history.csv", "rebalance_weights.csv", "joint_roll_report.md", "joint_dashboard.html"):
        assert (bdir / fname).exists()
    html = (bdir / "joint_dashboard.html").read_text(encoding="utf8")
    assert "<svg" in html
    assert "http://" not in html and "https://" not in html


def test_joint_paper_book_supports_institutional_fixed_budget_and_cost_monotonicity(tmp_path) -> None:
    sleeves = _make_synthetic_sleeves(120)
    _, _, s1 = simulate_joint_paper_book(
        tmp_path / "inst_1x", sleeves, method="inst_balanced_all_weather", initial_capital=10_000_000.0, cost_mult=1.0, lookback=40
    )
    _, _, s2 = simulate_joint_paper_book(
        tmp_path / "inst_2x", sleeves, method="inst_balanced_all_weather", initial_capital=10_000_000.0, cost_mult=2.0, lookback=40
    )
    assert float(s1["ending_equity"]) >= float(s2["ending_equity"])
    assert s1["rebalance_count"] >= 1


def test_portal_discovers_all_three_paper_book_types(tmp_path) -> None:
    exp_root = tmp_path / "experiments"
    paper_root = tmp_path / "paper_desk"
    for sub in ("ashare_a", "crypto_b", "joint_ab"):
        (paper_root / sub).mkdir(parents=True)

    (paper_root / "ashare_a" / "paper_book.json").write_text(
        json.dumps({"mode": "OFFLINE_PAPER_ONLY", "preset": "ts2_all4_dual_hedged_ic_im", "cash": 1000.0, "last_mark_date": "2026-09-30"}),
        encoding="utf8",
    )
    (paper_root / "ashare_a" / "paper_dashboard.html").write_text("<html></html>", encoding="utf8")

    (paper_root / "crypto_b" / "crypto_book.json").write_text(
        json.dumps({"mode": "OFFLINE_PAPER_ONLY", "strategy": "MULTI/4h/vol_adaptive_core", "end_utc": "2025-04-30 00:00:00 UTC", "ending_equity": 109000.0, "cum_return": 0.09, "max_drawdown": -0.02}),
        encoding="utf8",
    )
    (paper_root / "crypto_b" / "crypto_dashboard.html").write_text("<html></html>", encoding="utf8")

    (paper_root / "joint_ab" / "joint_book.json").write_text(
        json.dumps({"mode": "OFFLINE_PAPER_ONLY", "method": "hrp", "end_date": "2025-04-30", "ending_equity": 20800000.0, "cum_return": 0.04, "max_drawdown": -0.01}),
        encoding="utf8",
    )
    (paper_root / "joint_ab" / "joint_dashboard.html").write_text("<html></html>", encoding="utf8")

    books = discover_paper_books(paper_root)
    assert len(books) == 3
    assert {b["track_label"] for b in books} == {"赛道 A (A 股)", "赛道 B (加密 4H)", "跨赛道联合 (A+B)"}

    portal_p = build_research_portal(DataPaths(experiments_root=exp_root, paper_root=paper_root))
    html = portal_p.read_text(encoding="utf8")
    assert "赛道 A + 赛道 B + 跨赛道联合" in html
    assert "../paper_desk/joint_ab/joint_dashboard.html" in html


def test_turnover_frontier_summary_helper_computes_metrics() -> None:
    dates = pd.bdate_range("2020-01-02", periods=242)
    r = np.full(242, 0.0005, dtype=float)
    r[10] = -0.01
    led = pd.DataFrame(
        {
            "returns": r,
            "turnover": np.full(242, 0.02),
            "costs": np.full(242, 100.0),
        },
        index=dates,
    )
    st = summarize_frontier_curve(led, window_start="2020-01-01", window_end="2025-12-31")
    assert st["annual"] > 0.10
    assert st["max_drawdown"] <= -0.01
    assert abs(st["turnover_year"] - 242 * 0.02) < 1e-6
    assert abs(st["total_costs_cny"] - 24200.0) < 1e-6


def test_cli_v212_subcommands_registered() -> None:
    import ts2.cli as cli_mod

    for argv in (["turnover-frontier", "--help"], ["joint-paper-roll", "--help"]):
        try:
            cli_mod.main(argv)
        except SystemExit as exc:
            assert exc.code == 0
