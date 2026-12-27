"""Offline synthetic unit tests for TS2 v2.11: multi-horizon factor decay, Track B crypto paper desk & unified portal."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ts2.config import DataPaths
from ts2.desk.crypto_paper import simulate_crypto_paper_roll_frames
from ts2.desk.portal import build_research_portal, discover_paper_books
from ts2.equities.factor_decay import (
    compute_factor_decay_and_yearly_ic,
    compute_forward_horizon_returns,
)


def _make_synthetic_factor_and_prices() -> tuple[pd.DataFrame, pd.DataFrame, pd.DatetimeIndex]:
    rng = np.random.default_rng(20260211)
    sig_dates = pd.date_range("2023-01-31", periods=16, freq="ME")
    codes = [f"{i + 1:06d}" for i in range(60)]

    # Build cumulative adjusted prices driven partially by a positive causal factor
    price_rows = np.ones((len(sig_dates), len(codes)), dtype=float) * 10.0
    scored_rows = []
    for k in range(len(sig_dates)):
        fac = rng.normal(0.0, 1.0, size=len(codes))
        if k > 0:
            # Returns on month k correlate positively with factor from month k-1
            prev_fac = np.array([scored_rows[(k - 1) * len(codes) + j]["ts2_ortho_mid"] for j in range(len(codes))])
            ret = 0.015 * prev_fac + rng.normal(0.0, 0.03, size=len(codes))
            price_rows[k] = price_rows[k - 1] * (1.0 + ret)
        for j, c in enumerate(codes):
            scored_rows.append(
                {
                    "date": sig_dates[k],
                    "code": c,
                    "band": "50-100",
                    "ts2_ortho_mid": float(fac[j]),
                    "f_lowvol_blend": float(fac[j] * 0.8 + rng.normal(0.0, 0.3)),
                }
            )
    warmup_adj = pd.DataFrame(price_rows, index=sig_dates, columns=codes)
    scored = pd.DataFrame(scored_rows)
    return scored, warmup_adj, sig_dates


def _make_synthetic_crypto_bars(n: int = 120) -> tuple[pd.DataFrame, pd.DataFrame]:
    t0 = 1_704_067_200
    close_times = t0 + np.arange(n, dtype=np.int64) * 14400
    px = 40_000.0 + np.cumsum(np.sin(np.arange(n) / 6.0) * 180.0 + 40.0)
    b4h = pd.DataFrame(
        {
            "open_time": close_times - 14400,
            "close_time": close_times,
            "open": px - 50.0,
            "high": px + 180.0,
            "low": px - 180.0,
            "close": px,
            "volume": 1000.0,
            "taker_buy_volume": 550.0,
            "trade_count": 2000.0,
            "atr": 350.0,
            "funding": np.full(n, 0.00015),
        }
    )
    h_times = close_times[5::6]
    h_px = px[5::6]
    h1d = pd.DataFrame(
        {
            "open_time": h_times - 86400,
            "close_time": h_times,
            "open": h_px - 100.0,
            "high": h_px + 400.0,
            "low": h_px - 400.0,
            "close": h_px,
            "volume": 6000.0,
            "taker_buy_volume": 3300.0,
            "trade_count": 12000.0,
            "atr": 900.0,
            "funding": np.full(len(h_times), 0.00015),
        }
    )
    return b4h, h1d


def test_forward_horizon_returns_strictly_causal_and_truncated() -> None:
    _, warmup_adj, sig_dates = _make_synthetic_factor_and_prices()
    fwd = compute_forward_horizon_returns(warmup_adj, sig_dates, horizons=(1, 2, 3))
    assert set(fwd.keys()) == {1, 2, 3}
    # 16 dates -> 15 obs for 1m, 14 for 2m, 13 for 3m
    assert fwd[1]["date"].nunique() == 15
    assert fwd[2]["date"].nunique() == 14
    assert fwd[3]["date"].nunique() == 13
    # Spot check exact return value
    d0, d1 = sig_dates[0], sig_dates[1]
    expected = float(warmup_adj.loc[d1, "000001"] / warmup_adj.loc[d0, "000001"] - 1.0)
    got = float(fwd[1][(fwd[1]["date"] == d0) & (fwd[1]["code"] == "000001")]["fwd_ret"].iloc[0])
    assert abs(got - expected) < 1e-12


def test_factor_decay_and_yearly_ic_detects_positive_signal() -> None:
    scored, warmup_adj, sig_dates = _make_synthetic_factor_and_prices()
    fwd = compute_forward_horizon_returns(warmup_adj, sig_dates, horizons=(1, 2, 3))
    decay_df, yearly_df, ls_df = compute_factor_decay_and_yearly_ic(
        scored, fwd, factors=("ts2_ortho_mid", "f_lowvol_blend")
    )
    sub_1m = decay_df[(decay_df["factor"] == "ts2_ortho_mid") & (decay_df["horizon_months"] == 1) & (decay_df["window"] == "2020_2025")]
    assert float(sub_1m.iloc[0]["mean_ic"]) > 0.15
    assert float(sub_1m.iloc[0]["hac_t"]) > 2.0
    assert set(yearly_df["year"].unique()) == {2023, 2024}
    assert "ls_1m/ts2_ortho_mid" in set(ls_df["strategy"].unique())


def test_crypto_paper_roll_creates_book_ledger_and_zero_link_dashboard(tmp_path) -> None:
    b4, b1 = _make_synthetic_crypto_bars(120)
    e4, e1 = _make_synthetic_crypto_bars(120)
    bdir = tmp_path / "crypto_book"
    nav_df, _, summ = simulate_crypto_paper_roll_frames(
        bdir, b4, b1, e4, e1, initial_capital=100_000.0, cost_mult=1.0, overwrite=True
    )
    assert len(nav_df) == 120
    assert summ["strategy"] == "MULTI/4h/vol_adaptive_core"
    assert summ["mode"] == "OFFLINE_PAPER_ONLY"
    for fname in ("crypto_book.json", "crypto_ledger.jsonl", "nav_history.csv", "trades.csv", "crypto_roll_report.md", "crypto_dashboard.html"):
        assert (bdir / fname).exists()
    html = (bdir / "crypto_dashboard.html").read_text(encoding="utf8")
    assert "<svg" in html
    assert "http://" not in html and "https://" not in html


def test_portal_discovers_both_track_a_and_track_b_paper_books(tmp_path) -> None:
    exp_root = tmp_path / "experiments"
    paper_root = tmp_path / "paper_desk"
    a_dir = paper_root / "ashare_test"
    b_dir = paper_root / "crypto_test"
    a_dir.mkdir(parents=True)
    b_dir.mkdir(parents=True)

    (a_dir / "paper_book.json").write_text(
        json.dumps({"mode": "OFFLINE_PAPER_ONLY", "preset": "ts2_all4_dual_hedged_ic_im", "cash": 500000.0, "last_mark_date": "2026-09-30"}),
        encoding="utf8",
    )
    (a_dir / "nav_history.csv").write_text("mark_date,total_equity,cum_return,drawdown\n2026-09-30,18000000,-0.10,-0.12\n", encoding="utf8")
    (a_dir / "paper_dashboard.html").write_text("<html></html>", encoding="utf8")

    (b_dir / "crypto_book.json").write_text(
        json.dumps({"mode": "OFFLINE_PAPER_ONLY", "strategy": "MULTI/4h/vol_adaptive_core", "end_utc": "2025-04-30 00:00:00 UTC", "ending_equity": 111000.0, "cum_return": 0.11, "max_drawdown": -0.05}),
        encoding="utf8",
    )
    (b_dir / "crypto_dashboard.html").write_text("<html></html>", encoding="utf8")

    books = discover_paper_books(paper_root)
    assert len(books) == 2
    labels = {b["track_label"] for b in books}
    assert labels == {"赛道 A (A 股)", "赛道 B (加密 4H)"}

    portal_p = build_research_portal(DataPaths(experiments_root=exp_root, paper_root=paper_root))
    html = portal_p.read_text(encoding="utf8")
    assert "本地离线模拟盘账本总览（赛道 A + 赛道 B）" in html
    assert "ashare_test" in html and "crypto_test" in html
    assert "../paper_desk/ashare_test/paper_dashboard.html" in html
    assert "../paper_desk/crypto_test/crypto_dashboard.html" in html


def test_cli_v211_subcommands_registered() -> None:
    import ts2.cli as cli_mod

    for argv in (["factor-decay-audit", "--help"], ["crypto-paper-roll", "--help"]):
        try:
            cli_mod.main(argv)
        except SystemExit as exc:
            assert exc.code == 0
