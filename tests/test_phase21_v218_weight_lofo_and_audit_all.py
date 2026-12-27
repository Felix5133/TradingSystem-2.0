"""Phase 21 (v2.18) offline synthetic contract tests:
- 17 deterministic band-weight variants (normalized sum==1, exact LOFO zeroing)
- Exact baseline custom score parity with `ts2_small_def3 / ts2_ortho_mid / ts2_ortho_large`
- `run_global_experiment_audit` passes valid replica pair & catches SHA256 tampering
- Portal rendering, dossier indexing & CLI --help registration
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ts2.audit.dossier import collect_executive_dossier
from ts2.audit.ledger_audit import run_global_experiment_audit
from ts2.cli import main as cli_main
from ts2.config import ALL_BANDS, DataPaths
from ts2.data.ashare import sha256_file
from ts2.desk.portal import build_experiment_dashboard
from ts2.equities.weight_perturbation_audit import (
    PILLAR_FACTORS,
    build_variant_weight_maps,
    score_panel_with_band_weights,
)


def _write_mini_sealed_exp(exp_dir: Path, created_utc: str, extra_val: float = 0.01) -> None:
    exp_dir.mkdir(parents=True, exist_ok=True)
    proto = {"version": "mini_test_v1", "track": "mini_track", "created_utc": created_utc}
    (exp_dir / "protocol.json").write_text(json.dumps(proto), encoding="utf8")
    daily = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
            "equity": [100.0, 100.0 * (1.0 + extra_val), 100.0 * (1.0 + extra_val) * 1.005],
            "returns": [0.0, extra_val, 0.005],
            "drawdown": [0.0, 0.0, 0.0],
            "cash": [100.0, 100.0 * (1.0 + extra_val), 100.0 * (1.0 + extra_val) * 1.005],
            "turnover": [0.0, 0.0, 0.0],
            "costs": [0.0, 0.0, 0.0],
            "strategy": ["mini/s1"] * 3,
        }
    )
    daily.to_parquet(exp_dir / "daily.parquet", index=False)
    # Match real ExperimentRun complete.json convention: exclude protocol.json from replica fingerprint
    hashes = {"daily.parquet": sha256_file(exp_dir / "daily.parquet")}
    (exp_dir / "complete.json").write_text(json.dumps(hashes), encoding="utf8")


def test_variant_weights_normalized_and_complete() -> None:
    variants = build_variant_weight_maps()
    assert len(variants) == 17  # 1 baseline + 1 equal + 5 LOFO + 10 +-20%
    for v_name, (cat, bw_map) in variants.items():
        assert set(bw_map.keys()) == set(ALL_BANDS)
        for band, wm in bw_map.items():
            assert all(w >= 0.0 for w in wm.values())
            assert abs(sum(wm.values()) - 1.0) < 1e-12
        if cat == "lofo":
            pillar = v_name.removeprefix("lofo_drop_")
            dropped = set(PILLAR_FACTORS[pillar])
            for band, wm in bw_map.items():
                for f_name in dropped:
                    if f_name in wm:
                        assert wm[f_name] == 0.0


def test_baseline_custom_score_matches_flagship_exact() -> None:
    rng = np.random.default_rng(12)
    rows = []
    for band in ALL_BANDS:
        for i in range(5):
            r = {
                "band": band,
                "f_ivol": rng.uniform(0, 1),
                "f_lowvol_blend": rng.uniform(0, 1),
                "f_upper_shadow_ortho": rng.uniform(0, 1),
                "f_quality_clean": rng.uniform(0, 1),
                "f_value_ep": rng.uniform(0, 1),
                "f_value_blend": rng.uniform(0, 1),
                "f_roe_stability": rng.uniform(0, 1),
            }
            if band == "20-50":
                r["expected"] = 0.45 * r["f_ivol"] + 0.25 * r["f_quality_clean"] + 0.30 * r["f_value_ep"]
            elif band in ("50-100", "100-200"):
                r["expected"] = (
                    0.35 * r["f_lowvol_blend"]
                    + 0.10 * r["f_upper_shadow_ortho"]
                    + 0.20 * r["f_quality_clean"]
                    + 0.20 * r["f_value_ep"]
                    + 0.15 * r["f_roe_stability"]
                )
            else:
                r["expected"] = (
                    0.30 * r["f_lowvol_blend"]
                    + 0.10 * r["f_upper_shadow_ortho"]
                    + 0.15 * r["f_quality_clean"]
                    + 0.30 * r["f_value_blend"]
                    + 0.15 * r["f_roe_stability"]
                )
            rows.append(r)
    df = pd.DataFrame(rows)
    base_map = build_variant_weight_maps()["baseline_flagship"][1]
    out = score_panel_with_band_weights(df, base_map, out_col="custom_score")
    assert np.allclose(out["custom_score"].to_numpy(dtype=float), out["expected"].to_numpy(dtype=float), atol=1e-12)


def test_global_experiment_audit_passes_valid_pair(tmp_path: Path) -> None:
    exp_root = tmp_path / "experiments"
    _write_mini_sealed_exp(exp_root / f"{'1' * 32}", "2026-12-27T05:00:00Z", 0.01)
    _write_mini_sealed_exp(exp_root / f"{'2' * 32}", "2026-12-27T05:01:00Z", 0.01)

    paths = DataPaths(experiments_root=exp_root, paper_root=tmp_path / "paper")
    jp, mp, rep = run_global_experiment_audit(paths=paths)
    assert rep["all_passed"] is True
    assert rep["total_experiments"] == 2
    assert rep["failed_experiments"] == 0
    assert rep["paired_groups"] == 1
    assert rep["replica_matched_groups"] == 1
    assert jp.exists() and mp.exists()
    assert "ALL_PASSED" in mp.read_text(encoding="utf8")


def test_global_experiment_audit_catches_tampering(tmp_path: Path) -> None:
    exp_root = tmp_path / "experiments"
    e1 = exp_root / f"{'3' * 32}"
    _write_mini_sealed_exp(e1, "2026-12-27T05:00:00Z", 0.01)
    # Tamper daily.parquet without updating complete.json SHA256
    (e1 / "daily.parquet").write_bytes(b"corrupted-parquet-bytes")

    paths = DataPaths(experiments_root=exp_root, paper_root=tmp_path / "paper")
    _, _, rep = run_global_experiment_audit(paths=paths)
    assert rep["all_passed"] is False
    assert rep["failed_experiments"] == 1


def test_v218_portal_and_dossier_registration(tmp_path: Path) -> None:
    exp_root = tmp_path / "experiments"
    ed = exp_root / f"{'b' * 32}"
    ed.mkdir(parents=True)
    (ed / "protocol.json").write_text(
        json.dumps({"version": "ts2_weight_perturbation_v218", "track": "equities_weight_perturbation_2_18", "created_utc": "2026-12-27T05:05:00Z"}),
        encoding="utf8",
    )
    pd.DataFrame([{"portfolio_line": "all4_long", "variant": "baseline_flagship", "sharpe_2020_2025": 0.919}]).to_csv(
        ed / "weight_perturbation_matrix.csv", index=False
    )
    pd.DataFrame([{"portfolio_line": "all4_long", "equal_weight_retention": 0.97, "min_retention": 0.95, "max_retention": 1.01}]).to_csv(
        ed / "perturbation_envelope_summary.csv", index=False
    )
    hashes = {fn: sha256_file(ed / fn) for fn in ("protocol.json", "weight_perturbation_matrix.csv", "perturbation_envelope_summary.csv")}
    (ed / "complete.json").write_text(json.dumps(hashes), encoding="utf8")

    dash = build_experiment_dashboard(ed)
    html = dash.read_text(encoding="utf8")
    assert "逐因子剔除" in html and "±20% 权重扰动" in html
    assert "http://" not in html and "https://" not in html

    dos = collect_executive_dossier(paths=DataPaths(experiments_root=exp_root, paper_root=tmp_path / "paper"))
    assert any("权重扰动" in r["module"] for r in list(dos["track_a_audit"]))


def test_v218_cli_help_registration() -> None:
    for cmd in ("weight-perturbation-audit", "audit-all"):
        with pytest.raises(SystemExit) as exc:
            cli_main([cmd, "--help"])
        assert exc.value.code == 0
