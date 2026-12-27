"""Offline synthetic tests for TS2 v2.25: cross-track rebalance friction audit & status-summary dashboard."""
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
from ts2.risk.rebalance_friction_audit import (
    CrossTrackRebalScenario,
    replay_cross_track_rebalance_policy,
)


def _synth_cross_track_matrix(n: int = 240, seed: int = 19) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-02", periods=n)
    return pd.DataFrame(
        {
            "eq_neutral_equal_rf": rng.normal(0.0005, 0.004, n),
            "eq_neutral_downvol_rf": rng.normal(0.0006, 0.0035, n),
            "eq_asym_overlay": rng.normal(0.0004, 0.008, n),
            "crypto_multi_vol_adaptive": rng.normal(0.0008, 0.011, n),
            "crypto_btc_trend_micro": rng.normal(0.0009, 0.016, n),
            "crypto_eth_trend_micro": rng.normal(0.0007, 0.017, n),
            "crypto_eth_carry_8h": rng.normal(0.0003, 0.002, n),
        },
        index=idx,
    )


def _populate_healthy_workspace(tmp_path: Path) -> DataPaths:
    paths = DataPaths(
        experiments_root=tmp_path / "experiments",
        paper_root=tmp_path / "paper_desk",
    )
    ops_dir = paths.paper_root / "ops"
    bundles_dir = paths.paper_root / "bundles"
    ops_dir.mkdir(parents=True, exist_ok=True)
    bundles_dir.mkdir(parents=True, exist_ok=True)
    paths.experiments_root.mkdir(parents=True, exist_ok=True)

    with ExperimentRun("ts2_dummy_v225", {"track": "dummy"}, paths=paths) as r:
        save_json(r.dir / "tests.json", {"ok": True})

    snap = build_canonical_config_snapshot()
    (ops_dir / "config_lock_snapshot.json").write_text(json.dumps(snap, indent=2), encoding="utf8")
    (ops_dir / "global_audit_report.json").write_text(
        json.dumps(
            {
                "all_passed": True,
                "total_experiments": 1,
                "failed_experiments": 0,
                "paired_groups": 0,
                "replica_matched_groups": 0,
            }
        ),
        encoding="utf8",
    )
    (ops_dir / "latest_ops.json").write_text(
        json.dumps({"overall_status": "HEALTHY_COMPLETE", "as_of_equity_date": "2026-09-30"}),
        encoding="utf8",
    )
    (ops_dir / "latest_paper_reconcile.json").write_text(
        json.dumps({"books": [{"book_name": "demo", "verdict": "EXACT_MATCH"}]}),
        encoding="utf8",
    )
    (ops_dir / "latest_ingest_readiness.json").write_text(
        json.dumps({"overall_verdict": "NO_NEW_CANDIDATE_DATA"}),
        encoding="utf8",
    )
    (bundles_dir / "latest_bundle_manifest.json").write_text(
        json.dumps(
            {
                "bundle_tag": "test_v225",
                "deployable": False,
                "file_count": 5,
                "sealed_experiments_count": 1,
            }
        ),
        encoding="utf8",
    )
    return paths


def test_rebal_drift_band_reduces_cross_track_transfers() -> None:
    mat = _synth_cross_track_matrix()
    sc_base = CrossTrackRebalScenario("monthly_21d_base", rebalance_every=21)
    sc_band = CrossTrackRebalScenario("drift_band_10pct", rebalance_every=5, drift_band=0.10)
    sc_bh = CrossTrackRebalScenario("buy_and_hold", rebalance_every=0)

    led_b, m_b = replay_cross_track_rebalance_policy(mat, method="hrp", scenario=sc_base)
    led_d, m_d = replay_cross_track_rebalance_policy(mat, method="hrp", scenario=sc_band)
    led_h, m_h = replay_cross_track_rebalance_policy(mat, method="hrp", scenario=sc_bh)

    assert int(m_d["cross_transfer_count"]) <= int(m_b["cross_transfer_count"])
    assert int(m_h["cross_transfer_count"]) < int(m_b["cross_transfer_count"])
    for led in (led_b, led_d, led_h):
        assert (led["cash"] >= -1e-12).all()
        assert np.isfinite(led["returns"].to_numpy(dtype=float)).all()


def test_cross_transfer_fee_and_settlement_delay_drag() -> None:
    mat = _synth_cross_track_matrix()
    sc_base = CrossTrackRebalScenario("base", rebalance_every=21, cross_transfer_fee_bps=5.0, settlement_delay_days=0)
    sc_cost = CrossTrackRebalScenario("cost50", rebalance_every=21, cross_transfer_fee_bps=50.0, settlement_delay_days=0)
    sc_del = CrossTrackRebalScenario("delay3", rebalance_every=21, cross_transfer_fee_bps=25.0, settlement_delay_days=3)

    _, m_base = replay_cross_track_rebalance_policy(mat, method="hrp", scenario=sc_base)
    _, m_cost = replay_cross_track_rebalance_policy(mat, method="hrp", scenario=sc_cost)
    _, m_del = replay_cross_track_rebalance_policy(mat, method="hrp", scenario=sc_del)

    assert float(m_base["mean_in_transit_cash_pct"]) == 0.0
    assert float(m_cost["total_fee_bps"]) > float(m_base["total_fee_bps"])
    assert float(m_del["mean_in_transit_cash_pct"]) > 0.0


def test_rebal_policy_deterministic_replay() -> None:
    mat = _synth_cross_track_matrix(n=180, seed=42)
    sc = CrossTrackRebalScenario("delay3", rebalance_every=21, cross_transfer_fee_bps=25.0, settlement_delay_days=3)
    l1, m1 = replay_cross_track_rebalance_policy(mat, method="inverse_vol", scenario=sc)
    l2, m2 = replay_cross_track_rebalance_policy(mat, method="inverse_vol", scenario=sc)
    assert m1 == m2
    pd.testing.assert_frame_equal(l1, l2)


def test_status_summary_all_green_on_healthy_temp_workspace(tmp_path: Path) -> None:
    paths = _populate_healthy_workspace(tmp_path)
    jp, mp, rep = collect_system_status_summary(paths=paths)
    assert rep["overall_status"] == "ALL_GREEN"
    assert jp.exists() and mp.exists()
    loaded = json.loads(jp.read_text(encoding="utf8"))
    assert loaded["overall_status"] == "ALL_GREEN"


def test_status_summary_detects_config_drift_as_critical(tmp_path: Path) -> None:
    paths = _populate_healthy_workspace(tmp_path)
    lock_p = paths.paper_root / "ops" / "config_lock_snapshot.json"
    tampered = json.loads(lock_p.read_text(encoding="utf8"))
    tampered["payload"]["safety"]["deployable"] = True
    lock_p.write_text(json.dumps(tampered, indent=2), encoding="utf8")

    _, _, rep = collect_system_status_summary(paths=paths)
    assert rep["overall_status"] == "CRITICAL_BLOCK"
    chk = {c["name"]: c["status"] for c in rep["checks"]}
    assert chk["config_lock"] == "CRITICAL_BLOCK"
    # Must never overwrite baseline
    after = json.loads(lock_p.read_text(encoding="utf8"))
    assert after["payload"]["safety"]["deployable"] is True


def test_status_summary_detects_stale_audit_as_attention(tmp_path: Path) -> None:
    paths = _populate_healthy_workspace(tmp_path)
    with ExperimentRun("ts2_new_unindexed", {"track": "extra"}, paths=paths) as r:
        save_json(r.dir / "tests.json", {"ok": True})

    _, _, rep = collect_system_status_summary(paths=paths)
    assert rep["overall_status"] == "ATTENTION_NEEDED"
    chk = {c["name"]: c["status"] for c in rep["checks"]}
    assert chk["global_experiment_audit"] == "WARN"


def test_cli_v225_subcommands_help_and_dossier_integration(tmp_path: Path) -> None:
    for cmd in ("joint-rebal-audit", "status-summary"):
        proc = subprocess.run(
            [sys.executable, "-m", "ts2.cli", cmd, "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{cmd} --help failed: {proc.stderr}"

    paths = _populate_healthy_workspace(tmp_path)
    with ExperimentRun("ts2_joint_rebal_audit_v225", {"track": "cross_track_rebal_friction_2_25"}, paths=paths) as r:
        save_json(
            r.dir / "tests.json",
            {
                "hrp_recommended_policy": "drift_band_10pct",
                "hrp_transfer_reduction": 4,
                "hrp_rec_sharpe_retention": 0.99,
                "hrp_delay_3d_25bps_retention": 0.92,
            },
        )
    dos = collect_executive_dossier(paths=paths)
    mods = [row["module"] for row in dos["cross_track_risk_audit"]]
    assert any("v2.25" in m for m in mods)
