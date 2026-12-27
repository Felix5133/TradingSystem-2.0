"""Phase 18 (v2.15) offline synthetic contract tests:
- Effective N, HHI, and sector weight sum invariants
- Single-stock PnL attribution identity, ex-Top-5 retention & zero lookahead past end_date
- Executive due-diligence dossier collection, empty-dir safety & zero-external-link HTML
- Portal integration & CLI --help registration
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ts2.audit.dossier import collect_executive_dossier, export_executive_dossier
from ts2.cli import main as cli_main
from ts2.config import ALL_BANDS, DataPaths
from ts2.data.ashare import sha256_file
from ts2.desk.portal import build_experiment_dashboard, build_research_portal
from ts2.equities.sector_concentration_audit import (
    compute_portfolio_concentration_metrics,
    compute_stock_pnl_attribution,
)


def test_concentration_metrics_effective_n_and_hhi() -> None:
    dt = pd.Timestamp("2024-01-31")
    codes = [f"{i:06d}" for i in range(1, 21)]
    # 5 equal-weight stocks per band => 20 unique equal-weight stocks total
    plan_by_band = {}
    scored_rows = []
    for b_idx, band in enumerate(ALL_BANDS):
        sub_codes = codes[b_idx * 5 : (b_idx + 1) * 5]
        plan_by_band[band] = {dt: {c: 0.20 for c in sub_codes}}
        for c in sub_codes:
            scored_rows.append({"date": dt, "code": c, "industry": f"sec_{b_idx}"})
    scored = pd.DataFrame(scored_rows)

    monthly_df, sec_df = compute_portfolio_concentration_metrics(plan_by_band, scored)
    assert len(monthly_df) == 1
    row = monthly_df.iloc[0]
    assert int(row["n_holdings"]) == 20
    assert abs(float(row["effective_n"]) - 20.0) < 1e-9
    assert abs(float(row["hhi"]) - 0.05) < 1e-9
    assert abs(float(sec_df["mean_weight"].sum()) - 1.0) < 1e-9


def test_stock_pnl_attribution_zero_lookahead_and_ex_top5() -> None:
    sig_dates = pd.DatetimeIndex(["2025-11-28", "2025-12-31", "2026-01-30"])
    codes = [f"{i:06d}" for i in range(1, 9)]
    w_map = {c: 1.0 / len(codes) for c in codes}
    plan_by_band = {band: {sig_dates[0]: w_map, sig_dates[1]: w_map} for band in ALL_BANDS}

    prices = pd.DataFrame(
        {
            c: [10.0, 10.0 * (1.0 + 0.02 * (idx + 1)), 999.0]  # 2026-01-30 tampered huge
            for idx, c in enumerate(codes)
        },
        index=sig_dates,
    )
    top_df, summ = compute_stock_pnl_attribution(plan_by_band, prices, sig_dates, end_date="2025-12-31")
    expected_total = sum((1.0 / 8.0) * 0.02 * (idx + 1) for idx in range(8))
    assert abs(float(summ["total_sum_contrib"]) - expected_total) < 1e-12
    assert 0.0 < float(summ["ex_top5_contrib_retention"]) < 1.0
    assert (top_df["role"] == "top_contributor").sum() == 8
    assert (top_df["role"] == "top_detractor").sum() == 8


def test_dossier_collect_and_zero_external_html(tmp_path: Path) -> None:
    exp_root = tmp_path / "experiments"
    paper_root = tmp_path / "paper_desk"
    exp_dir = exp_root / "abcdef1234567890abcdef1234567890"
    exp_dir.mkdir(parents=True)
    proto = {
        "version": "ts2_sector_concentration_v215",
        "track": "equities_sector_concentration_2_15",
        "created_utc": "2026-12-27T04:30:00Z",
    }
    (exp_dir / "protocol.json").write_text(json.dumps(proto), encoding="utf8")
    pd.DataFrame([{"mean_effective_n": 95.4, "ex_top5_contrib_retention": 0.88}]).to_csv(
        exp_dir / "concentration_summary.csv", index=False
    )
    pd.DataFrame(
        [
            {"portfolio_line": "neutral_dual_20m", "excluded_sector": "电子", "sharpe_retention_vs_base": 0.94}
        ]
    ).to_csv(exp_dir / "loso_sector_impact.csv", index=False)
    hashes = {
        fn: sha256_file(exp_dir / fn)
        for fn in ("protocol.json", "concentration_summary.csv", "loso_sector_impact.csv")
    }
    (exp_dir / "complete.json").write_text(json.dumps(hashes), encoding="utf8")

    paths = DataPaths(experiments_root=exp_root, paper_root=paper_root)
    jp, mp, hp, dos = export_executive_dossier(
        paths=paths,
        doctor_report={"status": "healthy"},
    )
    assert jp.exists() and mp.exists() and hp.exists()
    assert dos["sealed_experiments"] == 1
    assert dos["doctor_status"] == "healthy"
    assert len(list(dos["track_a_audit"])) == 1
    html = hp.read_text(encoding="utf8")
    assert "机构级一页式尽调白皮书" in html
    assert "DEPLOYABLE=False" in html
    assert "Sealed Holdout" in html
    assert "http://" not in html and "https://" not in html


def test_dossier_handles_empty_experiments_gracefully(tmp_path: Path) -> None:
    paths = DataPaths(experiments_root=tmp_path / "empty_exp", paper_root=tmp_path / "empty_paper")
    dos = collect_executive_dossier(paths=paths)
    assert dos["sealed_experiments"] == 0
    assert dos["track_a_audit"] == []
    assert dos["track_b_audit"] == []
    assert dos["cross_track_risk_audit"] == []
    assert len(list(dos["disclosures"])) >= 4


def test_v215_portal_links_dossier_and_loso_tables(tmp_path: Path) -> None:
    exp_root = tmp_path / "experiments"
    paper_root = tmp_path / "paper_desk"
    exp_dir = exp_root / "exp_v215"
    exp_dir.mkdir(parents=True)
    (exp_dir / "protocol.json").write_text(
        json.dumps({"version": "ts2_sector_concentration_v215", "created_utc": "2026-12-27T04:30:00Z"}),
        encoding="utf8",
    )
    pd.DataFrame([{"portfolio_line": "all4_long", "excluded_sector": "电子", "annual_2020_2025": 0.16}]).to_csv(
        exp_dir / "loso_sector_impact.csv", index=False
    )
    dash = build_experiment_dashboard(exp_dir)
    assert "Leave-One-Sector-Out" in dash.read_text(encoding="utf8")

    dos_dir = paper_root / "dossier"
    dos_dir.mkdir(parents=True)
    (dos_dir / "ts2_executive_dossier.html").write_text("<html></html>", encoding="utf8")
    (dos_dir / "ts2_executive_dossier.json").write_text(
        json.dumps({"doctor_status": "healthy", "sealed_experiments": 66, "replica_matched_groups": 30, "paired_groups": 30}),
        encoding="utf8",
    )
    paths = DataPaths(experiments_root=exp_root, paper_root=paper_root)
    portal_p = build_research_portal(paths=paths)
    p_html = portal_p.read_text(encoding="utf8")
    assert "打开一页式尽调白皮书" in p_html
    assert "../paper_desk/dossier/ts2_executive_dossier.html" in p_html
    assert "http://" not in p_html and "https://" not in p_html


def test_v215_cli_help_registration() -> None:
    for cmd in ("sector-concentration-audit", "export-dossier"):
        with pytest.raises(SystemExit) as exc:
            cli_main([cmd, "--help"])
        assert exc.value.code == 0
