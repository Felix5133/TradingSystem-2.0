"""Offline synthetic tests for TS2 v2.26: Track A VIF/corr stability, Track B 24/7 seasonality & status-summary fix."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from ts2.audit.config_lock import build_canonical_config_snapshot
from ts2.audit.dossier import collect_executive_dossier
from ts2.audit.registry import ExperimentRun, save_json
from ts2.audit.status_summary import collect_system_status_summary
from ts2.config import DataPaths
from ts2.equities.factor_correlation_stability import (
    compute_pairwise_factor_corr_stability,
    compute_slice_vif,
    compute_yearly_factor_coverage,
    compute_yearly_vif_drift,
)
from ts2.intraday.funding_seasonality_audit import (
    compute_entry_session_trade_quality,
    compute_utc_4h_slot_breakdown,
    compute_weekday_weekend_breakdown,
)


def test_slice_vif_orthogonal_vs_collinear() -> None:
    rng = np.random.default_rng(1)
    x1 = rng.normal(0.0, 1.0, 200)
    x2 = rng.normal(0.0, 1.0, 200)
    x3 = rng.normal(0.0, 1.0, 200)
    df_orth = pd.DataFrame({"a": x1, "b": x2, "c": x3})
    v_orth = compute_slice_vif(df_orth, ["a", "b", "c"])
    assert all(1.0 <= v < 1.2 for v in v_orth.values())

    df_col = pd.DataFrame({"a": x1, "b": x1 * 0.95 + rng.normal(0.0, 0.1, 200), "c": x3})
    v_col = compute_slice_vif(df_col, ["a", "b", "c"])
    assert v_col["a"] > 5.0 and v_col["b"] > 5.0
    assert v_col["c"] < 1.2


def test_yearly_vif_drift_and_pairwise_corr_stability() -> None:
    rng = np.random.default_rng(9)
    rows = []
    dates = [pd.Timestamp("2025-06-30"), pd.Timestamp("2025-12-31"), pd.Timestamp("2026-03-31")]
    for dt in dates:
        for band in ("20-50", "50-100"):
            n = 40
            f1 = rng.normal(0.0, 1.0, n)
            f2 = (0.8 * f1 + rng.normal(0.0, 0.3, n)) if dt.year == 2026 else rng.normal(0.0, 1.0, n)
            f3 = rng.normal(0.0, 1.0, n)
            for i in range(n):
                rows.append(dict(date=dt, band=band, f_a=f1[i], f_b=f2[i], f_c=f3[i]))
    scored = pd.DataFrame(rows)
    yr_df, sum_df = compute_yearly_vif_drift(scored, recipes={"rec1": ["f_a", "f_b", "f_c"]})
    assert not yr_df.empty and not sum_df.empty
    assert int(sum_df.iloc[0]["breach_1p5_months"]) >= 1

    pair_df = compute_pairwise_factor_corr_stability(scored, factor_cols=["f_a", "f_b", "f_c"])
    ab = pair_df[pair_df["pair"] == "f_a__vs__f_b"].iloc[0]
    assert float(ab["corr_drift_2026_vs_hist"]) > 0.4

    cov_df = compute_yearly_factor_coverage(scored, factor_cols=["f_a", "f_b", "f_c"])
    assert (cov_df["min_coverage_rate"] == 1.0).all()


def test_utc_4h_slot_and_weekend_breakdown_exact() -> None:
    # 14 days = 84 4H bars starting Monday 2024-01-01 00:00 UTC
    times = pd.date_range("2024-01-01 00:00:00", periods=84, freq="4h", tz="UTC")
    rets = []
    for ts in times:
        if ts.hour == 16:
            rets.append(0.0020)
        elif ts.dayofweek in (5, 6):
            rets.append(0.0010)
        else:
            rets.append(0.0)
    df = pd.DataFrame(
        {
            "time": (times.astype("int64") // 10**9).to_numpy(),
            "returns": rets,
            "strategy": "TEST/4h",
        }
    )
    slot_df = compute_utc_4h_slot_breakdown(df, strategies=["TEST/4h"])
    assert len(slot_df) == 6
    s16 = slot_df[slot_df["utc_hour"] == 16].iloc[0]
    assert np.isclose(float(s16["mean_ret_bps"]), 20.0, atol=1e-9)

    wk_df, we_df = compute_weekday_weekend_breakdown(df, strategies=["TEST/4h"])
    assert len(wk_df) == 7
    row_we = we_df.iloc[0]
    assert int(row_we["weekend_bars"]) == 24
    assert float(row_we["weekend_vs_weekday_bps_diff"]) > 0.0


def test_entry_session_trade_quality_splits() -> None:
    d_asia = int(pd.Timestamp("2024-02-01 02:00:00", tz="UTC").timestamp())
    d_eur = int(pd.Timestamp("2024-02-01 10:00:00", tz="UTC").timestamp())
    d_us = int(pd.Timestamp("2024-02-01 18:00:00", tz="UTC").timestamp())
    tdf = pd.DataFrame(
        [
            dict(strategy="BTCUSDT/4h/micro_d20_c3p2/cost_1x", entry_time=d_asia, exit_time=d_asia + 7200, net_r=2.0),
            dict(strategy="BTCUSDT/4h/micro_d20_c3p2/cost_1x", entry_time=d_eur, exit_time=d_eur + 3600, net_r=-1.0),
            dict(strategy="ETHUSDT/4h/micro_d20_c3p2/cost_1x", entry_time=d_us, exit_time=d_us + 10800, net_r=3.0),
            dict(strategy="ETHUSDT/4h/micro_d20_c3p2/cost_1x", entry_time=d_asia, exit_time=d_asia + 3600, net_r=-0.5),
        ]
    )
    out = compute_entry_session_trade_quality(tdf)
    comb = out[out["strategy"] == "MULTI/4h/micro_d20_c3p2_combined/cost_1x"]
    assert int(comb["n_trades"].sum()) == 4
    assert np.isclose(float(comb["total_net_r"].sum()), 3.5, atol=1e-9)
    us_row = comb[comb["session"] == "US_16_24"].iloc[0]
    assert np.isclose(float(us_row["win_rate"]), 1.0, atol=1e-9)


def test_status_summary_parses_real_ops_run_tag_and_reconcile_items(tmp_path: Path) -> None:
    paths = DataPaths(experiments_root=tmp_path / "experiments", paper_root=tmp_path / "paper_desk")
    ops_dir = paths.paper_root / "ops"
    bundles_dir = paths.paper_root / "bundles"
    ops_dir.mkdir(parents=True, exist_ok=True)
    bundles_dir.mkdir(parents=True, exist_ok=True)
    paths.experiments_root.mkdir(parents=True, exist_ok=True)

    with ExperimentRun("ts2_dummy_v226", {"track": "dummy"}, paths=paths) as r:
        save_json(r.dir / "tests.json", {"ok": True})

    (ops_dir / "config_lock_snapshot.json").write_text(json.dumps(build_canonical_config_snapshot()), encoding="utf8")
    (ops_dir / "global_audit_report.json").write_text(
        json.dumps({"all_passed": True, "total_experiments": 1, "failed_experiments": 0, "paired_groups": 0, "replica_matched_groups": 0}),
        encoding="utf8",
    )
    (ops_dir / "latest_ops.json").write_text(json.dumps({"overall_status": "HEALTHY_COMPLETE", "run_tag": "20260930"}), encoding="utf8")
    (ops_dir / "latest_paper_reconcile.json").write_text(
        json.dumps(
            {
                "books_reconciled": 3,
                "items": [
                    {"book_name": "a", "verdict": "EXACT_MATCH"},
                    {"book_name": "b", "verdict": "EXACT_MATCH"},
                    {"book_name": "c", "verdict": "WITHIN_TOLERANCE"},
                ],
            }
        ),
        encoding="utf8",
    )
    (ops_dir / "latest_ingest_readiness.json").write_text(json.dumps({"overall_verdict": "BASELINE_ONLY"}), encoding="utf8")
    (bundles_dir / "latest_bundle_manifest.json").write_text(
        json.dumps({"bundle_tag": "v226_test", "deployable": False, "file_count": 3, "sealed_experiments_count": 1}),
        encoding="utf8",
    )

    _, _, rep = collect_system_status_summary(paths=paths)
    assert rep["overall_status"] == "ALL_GREEN"
    assert rep["key_metrics"]["latest_ops_date"] == "20260930"
    chk = {c["name"]: c["detail"] for c in rep["checks"]}
    assert "3 本模拟盘对账正常" in chk["paper_reconcile"]


def test_cli_v226_subcommands_help_and_dossier_integration(tmp_path: Path) -> None:
    for cmd in ("factor-corr-audit", "intraday-seasonality-audit"):
        proc = subprocess.run([sys.executable, "-m", "ts2.cli", cmd, "--help"], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"{cmd} --help failed: {proc.stderr}"

    paths = DataPaths(experiments_root=tmp_path / "experiments", paper_root=tmp_path / "paper_desk")
    paths.experiments_root.mkdir(parents=True, exist_ok=True)
    paths.paper_root.mkdir(parents=True, exist_ok=True)
    with ExperimentRun("ts2_factor_corr_audit_v226", {"track": "equities_factor_corr_stability_2_26"}, paths=paths) as r1:
        save_json(r1.dir / "tests.json", {"overall_peak_vif": 1.42, "total_breach_1p5_recipe_band_months": 0, "min_factor_coverage_rate": 0.99})
    with ExperimentRun("ts2_intraday_seasonality_v226", {"track": "intraday_seasonality_2_26"}, paths=paths) as r2:
        save_json(r2.dir / "tests.json", {"multi_best_utc_4h_slot": 16, "multi_weekend_share_of_return": 0.18, "combined_best_entry_session": "US_16_24"})

    dos = collect_executive_dossier(paths=paths)
    assert any("v2.26" in row["module"] for row in dos["track_a_audit"])
    assert any("v2.26" in row["module"] for row in dos["track_b_audit"])


def test_seasonality_and_factor_corr_deterministic() -> None:
    rng = np.random.default_rng(33)
    scored = pd.DataFrame(
        {
            "date": [pd.Timestamp("2024-01-31")] * 30,
            "band": ["20-50"] * 30,
            "f_a": rng.normal(0.0, 1.0, 30),
            "f_b": rng.normal(0.0, 1.0, 30),
        }
    )
    y1, s1 = compute_yearly_vif_drift(scored, recipes={"r": ["f_a", "f_b"]})
    y2, s2 = compute_yearly_vif_drift(scored, recipes={"r": ["f_a", "f_b"]})
    pd.testing.assert_frame_equal(y1, y2)
    pd.testing.assert_frame_equal(s1, s2)
