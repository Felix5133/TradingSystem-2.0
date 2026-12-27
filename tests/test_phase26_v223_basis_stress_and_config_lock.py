"""Phase 26 (v2.23) offline synthetic contract tests:
- `replay_dual_discrete_futures_hedged` `margin_rate` backward compatibility & capping under high margin
- `solve_basis_threshold` exact linear interpolation & non-crossing `None`
- `build_canonical_config_snapshot` determinism & `diff_config_snapshots` field-level detection
- `run_config_lock_check` create -> intact -> drift without overwriting baseline
- Portal & dossier integration for `equities_basis_margin_stress_2_23`
- `export_audit_bundle` includes `config_lock_snapshot.json` & `latest_paper_reconcile.json`
- CLI `--help` & non-zero exit code on detected config drift
"""
from __future__ import annotations

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from ts2.audit.bundle_export import export_audit_bundle, verify_audit_bundle
from ts2.audit.config_lock import (
    build_canonical_config_snapshot,
    diff_config_snapshots,
    run_config_lock_check,
)
from ts2.audit.dossier import collect_executive_dossier
from ts2.cli import main as cli_main
from ts2.config import DataPaths
from ts2.data.ashare import sha256_file
from ts2.desk.portal import build_experiment_dashboard
from ts2.equities.basis_stress_audit import solve_basis_threshold
from ts2.equities.hedging_reality import replay_dual_discrete_futures_hedged


def test_dual_discrete_futures_margin_rate_backward_compatible_and_capping() -> None:
    idx = pd.bdate_range("2024-01-02", periods=100)
    rng = np.random.default_rng(11)
    im_r = rng.normal(0.0002, 0.01, size=100)
    ic_r = rng.normal(0.0002, 0.009, size=100)
    im_c = pd.Series(5500.0 * np.cumprod(1.0 + im_r), index=idx)
    ic_c = pd.Series(5200.0 * np.cumprod(1.0 + ic_r), index=idx)
    sm_r = pd.Series(im_r + 0.0004, index=idx)
    ml_r = pd.Series(ic_r + 0.0003, index=idx)

    l1, s1 = replay_dual_discrete_futures_hedged(sm_r, ml_r, im_c, ic_c, capital=20_000_000.0)
    l2, s2 = replay_dual_discrete_futures_hedged(sm_r, ml_r, im_c, ic_c, capital=20_000_000.0, margin_rate=0.15)
    pd.testing.assert_frame_equal(l1, l2)
    assert s1 == s2

    _, s_hi = replay_dual_discrete_futures_hedged(sm_r, ml_r, im_c, ic_c, capital=20_000_000.0, margin_rate=0.40)
    assert float(s_hi["mean_short_lots"]) <= float(s1["mean_short_lots"])
    assert int(s_hi["margin_capped_rebalances"]) >= int(s1["margin_capped_rebalances"])


def test_solve_basis_threshold_exact_linear_interpolation() -> None:
    pts = [(0.0, 0.10), (0.05, 0.05), (0.10, -0.05)]
    be = solve_basis_threshold(pts, 0.0)
    assert be is not None and abs(be - 0.075) < 1e-12
    assert solve_basis_threshold(pts, -0.20) is None
    assert solve_basis_threshold(pts, 0.50) is None


def test_config_lock_snapshot_determinism_and_diff_detection() -> None:
    s1 = build_canonical_config_snapshot()
    s2 = build_canonical_config_snapshot()
    assert s1["snapshot_sha256"] == s2["snapshot_sha256"]

    base = {"a": {"x": 1, "y": 2}, "b": 3}
    cur = {"a": {"x": 9, "z": 4}}
    diffs = diff_config_snapshots(base, cur)
    kinds = {(d["path"], d["kind"]) for d in diffs}
    assert ("a.x", "changed") in kinds
    assert ("a.y", "removed") in kinds
    assert ("a.z", "added") in kinds
    assert ("b", "removed") in kinds


def test_run_config_lock_check_creates_verifies_and_catches_drift(tmp_path: Path) -> None:
    ops = tmp_path / "ops"
    sp, mp, r1 = run_config_lock_check(output_dir=ops)
    assert r1["status"] == "SNAPSHOT_CREATED"
    assert sp.exists() and mp.exists()

    _, _, r2 = run_config_lock_check(output_dir=ops)
    assert r2["status"] == "LOCK_INTACT"

    # Tamper snapshot and verify DRIFT_DETECTED without overwriting
    doc = json.loads(sp.read_text(encoding="utf8"))
    doc["payload"]["risk_limits"]["max_drawdown_stop"] = 0.99
    tampered_text = json.dumps(doc, indent=2)
    sp.write_text(tampered_text, encoding="utf8")

    _, _, r3 = run_config_lock_check(output_dir=ops)
    assert r3["status"] == "DRIFT_DETECTED"
    assert int(r3["diff_count"]) >= 1
    assert sp.read_text(encoding="utf8") == tampered_text


def test_portal_and_dossier_integrate_v223_basis_stress(tmp_path: Path) -> None:
    exp_dir = tmp_path / "experiments" / "basis_v223_unit"
    exp_dir.mkdir(parents=True)
    (exp_dir / "protocol.json").write_text(
        json.dumps({"version": "ts2_basis_stress_v223", "track": "equities_basis_margin_stress_2_23", "created_utc": "2026-12-27T06:05:00Z"}),
        encoding="utf8",
    )
    bt = pd.DataFrame(
        [
            {
                "capital_cny": 20e6,
                "base_avg_basis": 0.0525,
                "base_sharpe_2020_2025": 0.99,
                "etf_anchor_sharpe_2020_2025": 0.40,
                "breakeven_avg_basis": 0.112,
                "etf_parity_avg_basis": 0.089,
                "margin_25pct_capped_rebalances": 12,
                "margin_25pct_sharpe_retention": 0.85,
            }
        ]
    )
    bt.to_csv(exp_dir / "basis_breakeven_thresholds.csv", index=False)
    (exp_dir / "complete.json").write_text(json.dumps({"basis_breakeven_thresholds.csv": sha256_file(exp_dir / "basis_breakeven_thresholds.csv")}), encoding="utf8")

    dos = collect_executive_dossier(paths=DataPaths(experiments_root=tmp_path / "experiments", paper_root=tmp_path / "paper"))
    assert any("v2.23" in r["module"] for r in dos["track_a_audit"])  # type: ignore[index]

    html = build_experiment_dashboard(exp_dir).read_text(encoding="utf8")
    assert "盈亏平衡" in html


def test_bundle_export_includes_config_lock_and_paper_reconcile(tmp_path: Path) -> None:
    ops = tmp_path / "paper_desk" / "ops"
    ops.mkdir(parents=True)
    (ops / "config_lock_snapshot.json").write_text("{}", encoding="utf8")
    (ops / "latest_paper_reconcile.json").write_text("{}", encoding="utf8")
    (tmp_path / "experiments").mkdir(parents=True)
    paths = DataPaths(experiments_root=tmp_path / "experiments", paper_root=tmp_path / "paper_desk")

    zp, _, _ = export_audit_bundle(output_dir=tmp_path / "bundles", paths=paths, bundle_tag="v223")
    with ZipFile(zp, "r") as zf:
        names = set(zf.namelist())
    assert "ops/config_lock_snapshot.json" in names
    assert "ops/latest_paper_reconcile.json" in names
    assert verify_audit_bundle(zp)["valid"] is True


def test_cli_v223_subcommands_help_and_drift_exit_code(tmp_path: Path) -> None:
    for cmd in ("basis-stress-audit", "check-config-lock"):
        with pytest.raises(SystemExit) as exc:
            cli_main([cmd, "--help"])
        assert exc.value.code == 0

    bad_base = tmp_path / "bad_base.json"
    doc = build_canonical_config_snapshot()
    doc["payload"]["safety"]["deployable"] = True  # type: ignore[index]
    bad_base.write_text(json.dumps(doc), encoding="utf8")
    rc = cli_main(["check-config-lock", "--baseline", str(bad_base), "--output-dir", str(tmp_path / "ops")])
    assert rc == 1
