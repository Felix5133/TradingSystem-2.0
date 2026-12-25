"""Immutable UUID experiment lifecycle manager (`protocol.json` -> outputs -> `complete.json`)."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

from ..config import DataPaths, PROJECT_ROOT
from ..data.ashare import sha256_file


def save_json(path: Path, payload: object) -> None:
    """Write deterministic UTF-8 sorted JSON."""
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf8")


def source_code_digests(package_root: Path | None = None) -> dict[str, str]:
    """Compute SHA256 digests of all Python modules inside `ts2/`."""
    pkg = package_root or (PROJECT_ROOT / "ts2")
    return {
        str(p.relative_to(pkg.parent)).replace("\\", "/"): sha256_file(p)
        for p in sorted(pkg.rglob("*.py"))
    }


class ExperimentRun:
    """Context manager creating an exclusive `experiments/<UUID>/` folder with SHA256 sealing."""

    def __init__(
        self,
        version: str,
        protocol: dict[str, object] | None = None,
        *,
        paths: DataPaths | None = None,
    ) -> None:
        self.version = version
        self.extra_protocol = dict(protocol or {})
        self.paths = paths or DataPaths()
        self.dir: Path = self.paths.experiments_root / uuid4().hex

    def __enter__(self) -> ExperimentRun:
        self.paths.experiments_root.mkdir(parents=True, exist_ok=True)
        self.dir.mkdir(exist_ok=False)
        payload = {
            "id": self.dir.name,
            "version": self.version,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "deployable": False,
            "holdout_promoted": False,
            "source_sha256": source_code_digests(),
            **self.extra_protocol,
        }
        save_json(self.dir / "protocol.json", payload)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if exc_type is not None:
            save_json(
                self.dir / "failed.json",
                {
                    "error": exc_type.__name__,
                    "message": str(exc_val),
                    "failed_utc": datetime.now(timezone.utc).isoformat(),
                },
            )
            return False

        digests = {
            p.name: sha256_file(p)
            for p in sorted(self.dir.iterdir())
            if p.is_file() and p.name not in ("protocol.json", "complete.json", "failed.json")
        }
        if not digests:
            save_json(self.dir / "failed.json", {"error": "EmptyExperimentError", "message": "no artifacts written"})
            raise RuntimeError(f"experiment {self.dir} exited without writing any artifacts")
        save_json(self.dir / "complete.json", digests)
        return False
