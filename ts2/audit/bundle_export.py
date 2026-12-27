"""Self-contained verifiable offline compliance audit bundle (`ts2.cli export-audit-bundle` / `verify-audit-bundle`).

Packages TS2's executive dossier, monthly calendar, global audit report, daily-ops log, ingest readiness check,
crypto signal board, latest cross-track briefing, research portal, and a SHA256 index of all sealed experiments
into a single immutable `.zip` archive with a full `BUNDLE_MANIFEST.json` SHA256 digest table.
"""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from ..config import DEPLOYABLE, HOLDOUT_PROMOTED, DataPaths
from ..data.ashare import sha256_file
from ..desk.portal import discover_audited_runs


def _collect_bundle_sources(paths: DataPaths) -> list[tuple[str, Path]]:
    """Collect existing read-only evidence files mapped to canonical archive paths."""
    candidates: list[tuple[str, Path]] = [
        ("dossier/ts2_executive_dossier.json", paths.paper_root / "dossier" / "ts2_executive_dossier.json"),
        ("dossier/ts2_executive_dossier.md", paths.paper_root / "dossier" / "ts2_executive_dossier.md"),
        ("dossier/ts2_executive_dossier.html", paths.paper_root / "dossier" / "ts2_executive_dossier.html"),
        ("ops/ts2_monthly_calendar.json", paths.paper_root / "ops" / "ts2_monthly_calendar.json"),
        ("ops/ts2_monthly_calendar.md", paths.paper_root / "ops" / "ts2_monthly_calendar.md"),
        ("ops/ts2_monthly_calendar.html", paths.paper_root / "ops" / "ts2_monthly_calendar.html"),
        ("ops/global_audit_report.json", paths.paper_root / "ops" / "global_audit_report.json"),
        ("ops/global_audit_report.md", paths.paper_root / "ops" / "global_audit_report.md"),
        ("ops/latest_ops.json", paths.paper_root / "ops" / "latest_ops.json"),
        ("ops/latest_ops.md", paths.paper_root / "ops" / "latest_ops.md"),
        ("ops/latest_ingest_readiness.json", paths.paper_root / "ops" / "latest_ingest_readiness.json"),
        ("ops/latest_ingest_readiness.md", paths.paper_root / "ops" / "latest_ingest_readiness.md"),
        ("ops/latest_paper_reconcile.json", paths.paper_root / "ops" / "latest_paper_reconcile.json"),
        ("ops/latest_paper_reconcile.md", paths.paper_root / "ops" / "latest_paper_reconcile.md"),
        ("ops/config_lock_snapshot.json", paths.paper_root / "ops" / "config_lock_snapshot.json"),
        ("ops/latest_config_lock.md", paths.paper_root / "ops" / "latest_config_lock.md"),
        ("ops/status_summary.json", paths.paper_root / "ops" / "status_summary.json"),
        ("ops/status_summary.md", paths.paper_root / "ops" / "status_summary.md"),
        ("crypto_board/latest_board.json", paths.paper_root / "crypto_board" / "latest_board.json"),
        ("crypto_board/latest_board.md", paths.paper_root / "crypto_board" / "latest_board.md"),
        ("crypto_board/latest_board.html", paths.paper_root / "crypto_board" / "latest_board.html"),
        ("portal/portal.html", paths.experiments_root / "portal.html"),
    ]

    brief_dir = paths.paper_root / "briefings"
    if brief_dir.exists():
        b_jsons = sorted(brief_dir.glob("briefing_*.json"))
        if b_jsons:
            latest_j = b_jsons[-1]
            candidates.append((f"briefings/{latest_j.name}", latest_j))
            latest_m = latest_j.with_suffix(".md")
            if latest_m.exists():
                candidates.append((f"briefings/{latest_m.name}", latest_m))

    return [(arc, p) for arc, p in candidates if p.exists() and p.is_file()]


def export_audit_bundle(
    *,
    output_dir: Path | None = None,
    paths: DataPaths | None = None,
    bundle_tag: str | None = None,
) -> tuple[Path, Path, dict[str, object]]:
    """Export a SHA256-sealed offline compliance audit bundle `.zip` and external manifest JSON."""
    if DEPLOYABLE is not False or HOLDOUT_PROMOTED is not False:
        raise ValueError("offline safety invariants violated")

    paths = paths or DataPaths()
    tag = bundle_tag or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_root = output_dir or (paths.paper_root / "bundles")
    out_root.mkdir(parents=True, exist_ok=True)

    sources = _collect_bundle_sources(paths)
    runs = discover_audited_runs(paths.experiments_root) if paths.experiments_root.exists() else []
    exp_index = [
        {
            "id": str(r["id"]),
            "version": str(r["version"]),
            "track": str(r["track"]),
            "created_utc": str(r["created_utc"]),
            "files": int(r["files"]),
            "complete_sha256": sha256_file(Path(str(r["path"])) / "complete.json"),
        }
        for r in runs
    ]
    exp_index_bytes = json.dumps(exp_index, indent=2, ensure_ascii=False).encode("utf8")

    files_meta: dict[str, dict[str, object]] = {}
    zip_path = out_root / f"ts2_audit_bundle_{tag}.zip"

    with ZipFile(zip_path, "w", compression=ZIP_DEFLATED) as zf:
        for arcname, src in sorted(sources, key=lambda x: x[0]):
            raw = src.read_bytes()
            files_meta[arcname] = {
                "sha256": sha256(raw).hexdigest(),
                "bytes": len(raw),
            }
            zf.writestr(arcname, raw)

        idx_arc = "index/sealed_experiments_index.json"
        files_meta[idx_arc] = {
            "sha256": sha256(exp_index_bytes).hexdigest(),
            "bytes": len(exp_index_bytes),
        }
        zf.writestr(idx_arc, exp_index_bytes)

        manifest: dict[str, object] = {
            "bundle_tag": tag,
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "deployable": DEPLOYABLE,
            "holdout_promoted": HOLDOUT_PROMOTED,
            "sealed_experiments_count": len(exp_index),
            "file_count": len(files_meta),
            "files": files_meta,
        }
        zf.writestr("BUNDLE_MANIFEST.json", json.dumps(manifest, indent=2, ensure_ascii=False).encode("utf8"))

    manifest_path = out_root / "latest_bundle_manifest.json"
    manifest_txt = json.dumps(manifest, indent=2, ensure_ascii=False)
    manifest_path.write_text(manifest_txt, encoding="utf8")
    return zip_path, manifest_path, manifest


def verify_audit_bundle(bundle_zip: Path) -> dict[str, object]:
    """Independently verify a compliance audit bundle `.zip` in memory without extracting to disk."""
    zp = Path(bundle_zip)
    errors: list[str] = []
    if not zp.exists() or not zp.is_file():
        return {
            "valid": False,
            "bundle": str(zp),
            "files_verified": 0,
            "sealed_experiments_count": 0,
            "errors": [f"bundle zip not found: {zp}"],
        }

    verified = 0
    sealed_cnt = 0
    try:
        with ZipFile(zp, "r") as zf:
            names = set(zf.namelist())
            if "BUNDLE_MANIFEST.json" not in names:
                return {
                    "valid": False,
                    "bundle": str(zp),
                    "files_verified": 0,
                    "sealed_experiments_count": 0,
                    "errors": ["missing BUNDLE_MANIFEST.json inside zip"],
                }
            manifest = json.loads(zf.read("BUNDLE_MANIFEST.json").decode("utf8"))
            if manifest.get("deployable") is not False:
                errors.append("safety violation: manifest.deployable is not False")
            if manifest.get("holdout_promoted") is not False:
                errors.append("safety violation: manifest.holdout_promoted is not False")

            sealed_cnt = int(manifest.get("sealed_experiments_count", 0))
            expected_files = dict(manifest.get("files") or {})
            actual_members = names - {"BUNDLE_MANIFEST.json"}

            missing = sorted(set(expected_files.keys()) - actual_members)
            extras = sorted(actual_members - set(expected_files.keys()))
            for m in missing:
                errors.append(f"missing file listed in manifest: {m}")
            for ex in extras:
                errors.append(f"unlisted extra file inside zip: {ex}")

            for arc, meta in sorted(expected_files.items()):
                if arc not in actual_members:
                    continue
                raw = zf.read(arc)
                digest = sha256(raw).hexdigest()
                exp_sha = str(meta.get("sha256", ""))
                exp_len = int(meta.get("bytes", -1))
                if digest != exp_sha:
                    errors.append(f"SHA256 mismatch for {arc}")
                elif len(raw) != exp_len:
                    errors.append(f"byte length mismatch for {arc} ({len(raw)} != {exp_len})")
                else:
                    verified += 1
    except Exception as exc:
        errors.append(f"failed to open or verify zip: {exc}")

    return {
        "valid": len(errors) == 0,
        "bundle": str(zp),
        "files_verified": verified,
        "sealed_experiments_count": sealed_cnt,
        "errors": errors,
    }


__all__ = [
    "export_audit_bundle",
    "verify_audit_bundle",
]
