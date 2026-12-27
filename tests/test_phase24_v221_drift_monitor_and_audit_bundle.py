"""Phase 24 (v2.21) offline synthetic contract tests:
- `compute_causal_cusum_drift` zero lookahead & downside regime decay alert detection
- `compute_rolling_cross_track_correlation` `DECORRELATED_OK` vs `CORR_WARN`
- `export_audit_bundle` & `verify_audit_bundle` clean roundtrip
- `verify_audit_bundle` rejection on tampered file, extra unlisted file & unsafe `deployable=True`
- Portal & dossier integration for `cross_track_drift_monitor_2_21`
- CLI `--help` & non-zero exit code on tampered bundle
"""
from __future__ import annotations

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from ts2.audit.bundle_export import export_audit_bundle, verify_audit_bundle
from ts2.audit.dossier import collect_executive_dossier
from ts2.cli import main as cli_main
from ts2.config import DataPaths
from ts2.data.ashare import sha256_file
from ts2.desk.portal import build_experiment_dashboard
from ts2.risk.drift_monitor import compute_causal_cusum_drift, compute_rolling_cross_track_correlation


def test_causal_cusum_drift_detects_regime_decay_without_lookahead() -> None:
    idx = pd.bdate_range("2025-01-02", periods=160)
    rng = np.random.default_rng(42)
    r = np.r_[rng.normal(0.002, 0.005, size=120), rng.normal(-0.008, 0.005, size=40)]
    s = pd.Series(r, index=idx)

    df1, summ1 = compute_causal_cusum_drift(s, warmup=60, allowance_k=0.25, watch_threshold=6.0, alert_threshold=10.0)
    assert summ1["end_status"] == "DRIFT_ALERT"
    assert int(summ1["alert_days"]) > 0

    # Strict zero look-ahead: altering last 20 observations must NOT affect rows [0:140]
    s_mod = s.copy()
    s_mod.iloc[140:] = 0.05
    df2, _ = compute_causal_cusum_drift(s_mod, warmup=60, allowance_k=0.25, watch_threshold=6.0, alert_threshold=10.0)
    pd.testing.assert_frame_equal(df1.iloc[:140], df2.iloc[:140])


def test_rolling_cross_track_correlation_warn_and_ok() -> None:
    idx = pd.bdate_range("2025-01-02", periods=120)
    rng = np.random.default_rng(7)
    a = pd.Series(rng.normal(0.0, 0.01, size=120), index=idx)
    b_low = pd.Series(rng.normal(0.0, 0.01, size=120), index=idx)
    b_high = pd.Series(a.to_numpy(dtype=float) * 0.9 + rng.normal(0.0, 0.002, size=120), index=idx)

    rep_ok = compute_rolling_cross_track_correlation(a, b_low, pair_name="low", window=60, warn_abs_corr=0.40)
    rep_warn = compute_rolling_cross_track_correlation(a, b_high, pair_name="high", window=60, warn_abs_corr=0.40)
    assert rep_ok["status"] == "DECORRELATED_OK"
    assert rep_warn["status"] == "CORR_WARN"
    assert float(rep_warn["end_corr"]) > 0.80


def _seed_mini_workspace(root: Path) -> DataPaths:
    exp_dir = root / "experiments" / "mini_sealed_1"
    exp_dir.mkdir(parents=True)
    (exp_dir / "protocol.json").write_text(json.dumps({"version": "v_test", "track": "t_test", "created_utc": "2026-12-27T05:00:00Z"}), encoding="utf8")
    (exp_dir / "dummy.txt").write_text("ok", encoding="utf8")
    (exp_dir / "complete.json").write_text(json.dumps({"dummy.txt": sha256_file(exp_dir / "dummy.txt")}), encoding="utf8")
    (root / "experiments" / "portal.html").write_text("<html>portal</html>", encoding="utf8")

    dos_dir = root / "paper_desk" / "dossier"
    dos_dir.mkdir(parents=True)
    (dos_dir / "ts2_executive_dossier.md").write_text("# Dossier\n", encoding="utf8")
    return DataPaths(experiments_root=root / "experiments", paper_root=root / "paper_desk")


def test_export_and_verify_audit_bundle_passes_on_clean_zip(tmp_path: Path) -> None:
    paths = _seed_mini_workspace(tmp_path)
    zp, mp, man = export_audit_bundle(output_dir=tmp_path / "bundles", paths=paths, bundle_tag="unit")
    assert zp.exists() and mp.exists()
    assert man["sealed_experiments_count"] == 1

    rep = verify_audit_bundle(zp)
    assert rep["valid"] is True
    assert rep["errors"] == []
    assert int(rep["files_verified"]) >= 3


def test_verify_audit_bundle_rejects_tampered_or_extra_file(tmp_path: Path) -> None:
    paths = _seed_mini_workspace(tmp_path)
    zp, _, _ = export_audit_bundle(output_dir=tmp_path / "bundles", paths=paths, bundle_tag="orig")

    # Inject unlisted extra file
    extra_zp = tmp_path / "bundles" / "extra.zip"
    with ZipFile(zp, "r") as zin, ZipFile(extra_zp, "w") as zout:
        for info in zin.infolist():
            zout.writestr(info, zin.read(info.filename))
        zout.writestr("sneaky/unlisted.txt", b"evil")
    rep_extra = verify_audit_bundle(extra_zp)
    assert rep_extra["valid"] is False
    assert any("unlisted extra file" in e for e in rep_extra["errors"])

    # Tamper bytes of a tracked file
    tamper_zp = tmp_path / "bundles" / "tamper.zip"
    with ZipFile(zp, "r") as zin, ZipFile(tamper_zp, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "portal/portal.html":
                data = b"<html>TAMPERED</html>"
            zout.writestr(info, data)
    rep_tamper = verify_audit_bundle(tamper_zp)
    assert rep_tamper["valid"] is False
    assert any("SHA256 mismatch" in e for e in rep_tamper["errors"])


def test_verify_audit_bundle_rejects_unsafe_deployable_flag(tmp_path: Path) -> None:
    bad_zp = tmp_path / "unsafe.zip"
    with ZipFile(bad_zp, "w") as zf:
        zf.writestr(
            "BUNDLE_MANIFEST.json",
            json.dumps({"deployable": True, "holdout_promoted": False, "sealed_experiments_count": 0, "files": {}}),
        )
    rep = verify_audit_bundle(bad_zp)
    assert rep["valid"] is False
    assert any("deployable" in e for e in rep["errors"])


def test_portal_and_dossier_integrate_v221_drift_monitor(tmp_path: Path) -> None:
    exp_dir = tmp_path / "experiments" / "drift_v221_unit"
    exp_dir.mkdir(parents=True)
    proto = {"version": "ts2_drift_monitor_v221", "track": "cross_track_drift_monitor_2_21", "created_utc": "2026-12-27T05:30:00Z"}
    (exp_dir / "protocol.json").write_text(json.dumps(proto), encoding="utf8")

    ds_df = pd.DataFrame([{"strategy": "s1", "end_status": "NORMAL", "end_cusum": 1.2, "max_cusum": 4.5}])
    cd_df = pd.DataFrame([{"pair_name": "eq_vs_crypto", "end_corr": -0.05, "status": "DECORRELATED_OK"}])
    ds_df.to_csv(exp_dir / "drift_summary.csv", index=False)
    cd_df.to_csv(exp_dir / "cross_track_corr_drift.csv", index=False)
    hashes = {
        "drift_summary.csv": sha256_file(exp_dir / "drift_summary.csv"),
        "cross_track_corr_drift.csv": sha256_file(exp_dir / "cross_track_corr_drift.csv"),
    }
    (exp_dir / "complete.json").write_text(json.dumps(hashes), encoding="utf8")

    dos = collect_executive_dossier(paths=DataPaths(experiments_root=tmp_path / "experiments", paper_root=tmp_path / "paper"))
    assert any("v2.21" in r["module"] for r in dos["cross_track_risk_audit"])  # type: ignore[index]

    dash_html = build_experiment_dashboard(exp_dir).read_text(encoding="utf8")
    assert "CUSUM 下行漂移监测汇总" in dash_html


def test_cli_v221_subcommands_help_and_verify_exit_code(tmp_path: Path) -> None:
    for cmd in ("drift-monitor", "export-audit-bundle", "verify-audit-bundle"):
        with pytest.raises(SystemExit) as exc:
            cli_main([cmd, "--help"])
        assert exc.value.code == 0

    bad_zp = tmp_path / "bad.zip"
    with ZipFile(bad_zp, "w") as zf:
        zf.writestr("nope.txt", b"x")
    rc = cli_main(["verify-audit-bundle", str(bad_zp)])
    assert rc == 1
