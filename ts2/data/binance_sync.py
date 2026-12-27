"""Read-only-safe Binance Vision incremental Sealed Holdout archive syncer (`ts2.cli sync-crypto-holdout`).

Safety invariants:
- Strictly refuses any month <= `SEEN_CRYPTO_END_MONTH` (`2025-04`) to prevent sample contamination.
- Strictly refuses writing into or inside read-only upstream `paths.crypto_raw_root`.
- Every downloaded archive is verified against its official `.CHECKSUM` SHA256 before atomic rename.
- Supports `--dry-run` (zero network, zero disk writes) and injectable `fetcher` for 100% offline tests.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from hashlib import sha256
from pathlib import Path
import re
from urllib.request import Request, urlopen

from ..config import PROJECT_ROOT, DataPaths
from .ingest_contract import SEEN_CRYPTO_END_MONTH, run_ingest_readiness_check

BINANCE_VISION_BASE = "https://data.binance.vision/data/futures/um/monthly"
DEFAULT_CRYPTO_HOLDOUT_STAGING = PROJECT_ROOT / "data_staging" / "crypto_holdout"

_MONTH_RE = re.compile(r"^20\d{2}-(0[1-9]|1[0-2])$")


def _default_fetcher(url: str, timeout_sec: int) -> bytes:
    req = Request(url, headers={"User-Agent": "TradingSystem-3.0-HoldoutSync/1.0"})
    with urlopen(req, timeout=timeout_sec) as resp:  # nosec B310 (public HTTPS archive only)
        return bytes(resp.read())


def _is_within_or_same(path: Path, root: Path) -> bool:
    p_res = path.resolve()
    r_res = root.resolve()
    if p_res == r_res:
        return True
    try:
        p_res.relative_to(r_res)
        return True
    except ValueError:
        pass
    try:
        r_res.relative_to(p_res)
        return True
    except ValueError:
        return False


def validate_holdout_months(
    months: Sequence[str],
    *,
    seen_end_month: str = SEEN_CRYPTO_END_MONTH,
) -> list[str]:
    """Validate format and enforce strict non-overlap (`month > seen_end_month`)."""
    if not months:
        raise ValueError("at least one holdout month (YYYY-MM) is required")
    cleaned: set[str] = set()
    for raw in months:
        m = str(raw).strip()
        if not _MONTH_RE.match(m):
            raise ValueError(f"invalid month format {raw!r}; expected YYYY-MM")
        if m <= seen_end_month:
            raise ValueError(
                f"month {m} overlaps already-viewed research window (<= {seen_end_month}); "
                "refusing to mix seen data into Sealed Holdout staging"
            )
        cleaned.add(m)
    return sorted(cleaned)


def build_binance_vision_plan(
    symbols: Sequence[str],
    months: Sequence[str],
    *,
    interval: str = "1h",
    include_funding: bool = True,
    target_dir: Path | None = None,
) -> list[dict[str, str]]:
    """Build deterministic list of official Binance Vision monthly archive downloads."""
    dest = target_dir or DEFAULT_CRYPTO_HOLDOUT_STAGING
    items: list[dict[str, str]] = []
    for sym in [str(s).upper() for s in symbols]:
        for month in months:
            k_name = f"{sym}-{interval}-{month}.zip"
            k_url = f"{BINANCE_VISION_BASE}/klines/{sym}/{interval}/{k_name}"
            items.append(
                {
                    "symbol": sym,
                    "kind": interval,
                    "month": month,
                    "filename": k_name,
                    "url": k_url,
                    "checksum_url": f"{k_url}.CHECKSUM",
                    "local_zip": str(dest / k_name),
                    "local_checksum": str(dest / f"{k_name}.CHECKSUM"),
                }
            )
            if include_funding:
                f_name = f"{sym}-fundingRate-{month}.zip"
                f_url = f"{BINANCE_VISION_BASE}/fundingRate/{sym}/{f_name}"
                items.append(
                    {
                        "symbol": sym,
                        "kind": "fundingRate",
                        "month": month,
                        "filename": f_name,
                        "url": f_url,
                        "checksum_url": f"{f_url}.CHECKSUM",
                        "local_zip": str(dest / f_name),
                        "local_checksum": str(dest / f_name) + ".CHECKSUM",
                    }
                )
    return items


def _parse_checksum_hex(raw_checksum: bytes, filename: str) -> str:
    txt = raw_checksum.decode("ascii", errors="replace").strip()
    if not txt:
        raise ValueError(f"empty checksum payload for {filename}")
    expected = txt.split()[0].lower()
    if not re.match(r"^[0-9a-f]{64}$", expected):
        raise ValueError(f"invalid SHA256 hex digest in checksum for {filename}: {expected!r}")
    return expected


def sync_binance_holdout_archives(
    *,
    symbols: Sequence[str] = ("BTCUSDT", "ETHUSDT"),
    months: Sequence[str],
    interval: str = "1h",
    include_funding: bool = True,
    target_dir: Path | None = None,
    paths: DataPaths | None = None,
    dry_run: bool = False,
    timeout_sec: int = 30,
    fetcher: Callable[[str, int], bytes] | None = None,
) -> dict[str, object]:
    """Safely download and SHA256-verify incremental Binance Vision monthly archives into staging."""
    paths = paths or DataPaths()
    dest = Path(target_dir) if target_dir is not None else DEFAULT_CRYPTO_HOLDOUT_STAGING

    # Guard against overwriting or nesting inside read-only upstream data root
    if _is_within_or_same(dest, paths.crypto_raw_root):
        raise ValueError(
            f"refusing to write into read-only upstream crypto_raw_root ({paths.crypto_raw_root}); "
            f"choose an isolated staging directory such as {DEFAULT_CRYPTO_HOLDOUT_STAGING}"
        )

    valid_months = validate_holdout_months(months)
    plan = build_binance_vision_plan(
        symbols,
        valid_months,
        interval=interval,
        include_funding=include_funding,
        target_dir=dest,
    )

    if dry_run:
        return {
            "dry_run": True,
            "target_dir": str(dest),
            "symbols": [str(s).upper() for s in symbols],
            "months": valid_months,
            "interval": interval,
            "include_funding": bool(include_funding),
            "planned_count": len(plan),
            "items": plan,
        }

    dest.mkdir(parents=True, exist_ok=True)
    fetch_fn = fetcher or _default_fetcher

    downloaded = 0
    skipped = 0
    results: list[dict[str, str]] = []

    for item in plan:
        zip_path = Path(item["local_zip"])
        chk_path = Path(item["local_checksum"])
        fname = item["filename"]

        if zip_path.exists() and chk_path.exists():
            expected = _parse_checksum_hex(chk_path.read_bytes(), fname)
            actual = sha256(zip_path.read_bytes()).hexdigest()
            if actual == expected:
                skipped += 1
                results.append({"filename": fname, "status": "skipped_verified", "sha256": actual})
                continue

        tmp_chk = chk_path.with_suffix(chk_path.suffix + ".part")
        tmp_zip = zip_path.with_suffix(zip_path.suffix + ".part")
        try:
            chk_bytes = fetch_fn(item["checksum_url"], timeout_sec)
            expected = _parse_checksum_hex(chk_bytes, fname)
            zip_bytes = fetch_fn(item["url"], timeout_sec)
            actual = sha256(zip_bytes).hexdigest()
            if actual != expected:
                raise ValueError(f"SHA256 mismatch for {fname}: expected {expected}, got {actual}")
            tmp_chk.write_bytes(chk_bytes)
            tmp_zip.write_bytes(zip_bytes)
            tmp_chk.replace(chk_path)
            tmp_zip.replace(zip_path)
            downloaded += 1
            results.append({"filename": fname, "status": "downloaded_verified", "sha256": actual})
        except Exception:
            if tmp_chk.exists():
                tmp_chk.unlink(missing_ok=True)
            if tmp_zip.exists():
                tmp_zip.unlink(missing_ok=True)
            raise

    _, _, readiness = run_ingest_readiness_check(
        asset_class="crypto",
        candidate_dir=dest,
        interval=interval,
        paths=paths,
    )

    return {
        "dry_run": False,
        "target_dir": str(dest),
        "symbols": [str(s).upper() for s in symbols],
        "months": valid_months,
        "interval": interval,
        "include_funding": bool(include_funding),
        "planned_count": len(plan),
        "downloaded_verified": downloaded,
        "skipped_verified": skipped,
        "ingest_readiness_verdict": readiness["overall_verdict"],
        "results": results,
    }
