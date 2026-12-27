"""Read-only future Sealed Holdout ingest readiness & anti-contamination contract (`ts2.cli check-ingest-readiness`).

Enforces strict separation between already-viewed research windows:
- A-share seen boundary: `2019-12-31 .. 2026-09-30` (next clean Sealed Holdout starts `2026-10-01`)
- Crypto seen boundary: `2024-01 .. 2025-04` (next clean Sealed Holdout starts `2025-05`)
- MT5 external archive: pending mount (`D:\\MT5_K线数据`)

Strictly read-only against all upstream and candidate directories. Never mutates source files or safety flags.
"""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from ..config import ASHARE_STUDY_END, ASHARE_STUDY_START, DEPLOYABLE, HOLDOUT_PROMOTED, DataPaths
from .ashare import sha256_file
from .intraday import attach_bar_indicators

SEEN_ASHARE_END_DATE: str = ASHARE_STUDY_END
SEEN_CRYPTO_END_MONTH: str = "2025-04"
SEEN_CRYPTO_END_UTC_TS: int = int(pd.Timestamp("2025-04-30 23:59:59", tz="UTC").timestamp())
NEXT_SEALED_ASHARE_START: str = "2026-10-01"
NEXT_SEALED_CRYPTO_START_MONTH: str = "2025-05"

_ASHARE_REQ_COLS = {"date", "code", "open", "high", "low", "close"}
_CRYPTO_ZIP_REQ_COLS = {"open_time", "open", "high", "low", "close", "volume"}
_CRYPTO_FUNDING_REQ_COLS = {"calc_time", "last_funding_rate"}
_CRYPTO_MONTH_RE = re.compile(r"(20\d{2}-\d{2})")


def inspect_seen_baseline(paths: DataPaths | None = None) -> dict[str, object]:
    """Inspect current read-only upstream dataset watermarks and mount status without modifying any file."""
    paths = paths or DataPaths()

    panel_pq = paths.panel_source / "history.parquet"
    ext_2026 = paths.extension_dir / "2026.parquet"
    ashare_info = {
        "seen_start": ASHARE_STUDY_START,
        "seen_end": SEEN_ASHARE_END_DATE,
        "next_sealed_start": NEXT_SEALED_ASHARE_START,
        "panel_history_exists": panel_pq.exists(),
        "extension_2026_exists": ext_2026.exists(),
    }

    btc_months: list[str] = []
    eth_months: list[str] = []
    if paths.crypto_raw_root.exists():
        btc_pat = re.compile(r"^BTCUSDT-1h-(20\d{2}-\d{2})\.zip$")
        eth_pat = re.compile(r"^ETHUSDT-1h-(20\d{2}-\d{2})\.zip$")
        btc_months = sorted(m.group(1) for p in paths.crypto_raw_root.glob("BTCUSDT-1h-*.zip") if (m := btc_pat.match(p.name)))
        eth_months = sorted(m.group(1) for p in paths.crypto_raw_root.glob("ETHUSDT-1h-*.zip") if (m := eth_pat.match(p.name)))

    crypto_info = {
        "seen_btc_months": f"{btc_months[0]} .. {btc_months[-1]}" if btc_months else "none",
        "seen_eth_months": f"{eth_months[0]} .. {eth_months[-1]}" if eth_months else "none",
        "btc_month_count": len(btc_months),
        "eth_month_count": len(eth_months),
        "seen_end_month": SEEN_CRYPTO_END_MONTH,
        "next_sealed_start_month": NEXT_SEALED_CRYPTO_START_MONTH,
    }

    mt5_files = sorted(paths.mt5_bar_root.glob("*.parquet")) if paths.mt5_bar_root.exists() else []
    mt5_info = {
        "bar_root": str(paths.mt5_bar_root),
        "mounted": paths.mt5_bar_root.exists(),
        "parquet_count": len(mt5_files),
    }

    return {
        "ashare": ashare_info,
        "crypto": crypto_info,
        "mt5": mt5_info,
    }


def _check_ohlcv_bounds(
    df: pd.DataFrame,
    *,
    require_vol_or_amt: bool = False,
) -> list[str]:
    errs: list[str] = []
    for col in ("open", "high", "low", "close"):
        vals = pd.to_numeric(df[col], errors="coerce")
        if vals.isna().any() or not np.isfinite(vals.to_numpy(dtype=float)).all():
            errs.append(f"non-finite or NaN values in column '{col}'")
            return errs
    o = df["open"].astype(float).to_numpy()
    h = df["high"].astype(float).to_numpy()
    lo = df["low"].astype(float).to_numpy()
    c = df["close"].astype(float).to_numpy()
    if (lo <= 0.0).any():
        errs.append("detected low <= 0")
    if (h < lo).any():
        errs.append("detected high < low")
    if (h < o).any() or (h < c).any():
        errs.append("detected high < open or high < close")
    if (lo > o).any() or (lo > c).any():
        errs.append("detected low > open or low > close")

    if require_vol_or_amt:
        has_v = "volume" in df.columns
        has_a = "amount" in df.columns
        if not has_v and not has_a:
            errs.append("missing both 'volume' and 'amount' columns")
        if has_v and (pd.to_numeric(df["volume"], errors="coerce").fillna(-1.0) < 0.0).any():
            errs.append("detected negative or invalid 'volume'")
        if has_a and (pd.to_numeric(df["amount"], errors="coerce").fillna(-1.0) < 0.0).any():
            errs.append("detected negative or invalid 'amount'")
    else:
        if "volume" in df.columns and (pd.to_numeric(df["volume"], errors="coerce").fillna(-1.0) < 0.0).any():
            errs.append("detected negative or invalid 'volume'")
    return errs


def _validate_ashare_dir(candidate_dir: Path, seen_ashare_end: str) -> dict[str, object]:
    files = sorted([p for p in candidate_dir.iterdir() if p.is_file() and p.suffix.lower() in (".parquet", ".csv")])
    if not files:
        return _empty_result("ashare", candidate_dir, "no .parquet or .csv files found")

    cutoff = pd.Timestamp(seen_ashare_end)
    errors: list[str] = []
    warnings: list[str] = []
    manifest: dict[str, str] = {}
    total_rows = 0
    overlap_rows = 0
    min_dt: pd.Timestamp | None = None
    max_dt: pd.Timestamp | None = None
    schema_failed = False

    for fp in files:
        manifest[fp.name] = sha256_file(fp)
        try:
            df = pd.read_parquet(fp) if fp.suffix.lower() == ".parquet" else pd.read_csv(fp)
        except Exception as exc:
            errors.append(f"{fp.name}: failed to read ({exc})")
            schema_failed = True
            continue

        missing = sorted(_ASHARE_REQ_COLS - set(df.columns))
        if missing:
            errors.append(f"{fp.name}: missing required columns {missing}")
            schema_failed = True
            continue

        if df.empty:
            warnings.append(f"{fp.name}: empty table (0 rows)")
            continue

        total_rows += len(df)
        dts = pd.to_datetime(df["date"], errors="coerce")
        if dts.isna().any():
            errors.append(f"{fp.name}: unparseable dates detected")
            schema_failed = True
            continue

        f_min = dts.min()
        f_max = dts.max()
        min_dt = f_min if min_dt is None else min(min_dt, f_min)
        max_dt = f_max if max_dt is None else max(max_dt, f_max)

        ov = int((dts <= cutoff).sum())
        if ov > 0:
            overlap_rows += ov
            errors.append(f"{fp.name}: {ov} rows overlap seen research window (<= {seen_ashare_end})")

        if df.duplicated(subset=["date", "code"]).any():
            errors.append(f"{fp.name}: duplicate (date, code) keys detected")
            schema_failed = True

        bound_errs = _check_ohlcv_bounds(df, require_vol_or_amt=True)
        for be in bound_errs:
            errors.append(f"{fp.name}: {be}")
            schema_failed = True

        # Advisory warning for extreme intraday range spikes (> 35%)
        lo_arr = pd.to_numeric(df["low"], errors="coerce").to_numpy(dtype=float)
        hi_arr = pd.to_numeric(df["high"], errors="coerce").to_numpy(dtype=float)
        if np.all(np.isfinite(lo_arr)) and np.all(lo_arr > 0):
            n_spike = int((hi_arr / lo_arr - 1.0 > 0.35).sum())
            if n_spike > 0:
                warnings.append(f"{fp.name}: {n_spike} rows show intraday high/low swing > 35% (verify ex-right/limit rules)")

    overlap_detected = overlap_rows > 0
    if overlap_detected:
        verdict = "REJECTED_OVERLAP"
    elif schema_failed:
        verdict = "REJECTED_SCHEMA"
    elif total_rows == 0:
        verdict = "REJECTED_EMPTY"
    else:
        verdict = "READY_FOR_SEALED_HOLDOUT"

    return {
        "asset_class": "ashare",
        "candidate_dir": str(candidate_dir),
        "verdict": verdict,
        "file_count": len(files),
        "total_rows": total_rows,
        "min_timestamp": str(min_dt.date()) if min_dt is not None else "",
        "max_timestamp": str(max_dt.date()) if max_dt is not None else "",
        "overlap_detected": overlap_detected,
        "overlap_rows": overlap_rows,
        "errors": errors,
        "warnings": warnings,
        "file_manifest": manifest,
    }


def _validate_crypto_dir(candidate_dir: Path, seen_crypto_end_month: str) -> dict[str, object]:
    zips = sorted([p for p in candidate_dir.iterdir() if p.is_file() and p.suffix.lower() == ".zip"])
    flat_files = sorted([p for p in candidate_dir.iterdir() if p.is_file() and p.suffix.lower() in (".parquet", ".csv")])
    if not zips and not flat_files:
        return _empty_result("crypto", candidate_dir, "no .zip, .parquet, or .csv files found")

    cutoff_ts = int(
        (pd.Timestamp(seen_crypto_end_month + "-01", tz="UTC") + pd.offsets.MonthEnd(1) + pd.Timedelta(hours=23, minutes=59, seconds=59)).timestamp()
    )
    errors: list[str] = []
    warnings: list[str] = []
    manifest: dict[str, str] = {}
    total_rows = 0
    kline_rows = 0
    min_ts: int | None = None
    max_ts: int | None = None
    checksum_failed = False
    schema_failed = False
    overlap_detected = False
    overlap_rows = 0

    for zp in zips:
        raw_bytes = zp.read_bytes()
        digest = sha256(raw_bytes).hexdigest()
        manifest[zp.name] = digest

        chk_p = candidate_dir / f"{zp.name}.CHECKSUM"
        if not chk_p.exists():
            errors.append(f"{zp.name}: missing companion .CHECKSUM file")
            checksum_failed = True
            continue
        expected = chk_p.read_text(encoding="ascii").strip().split()[0]
        if digest != expected:
            errors.append(f"{zp.name}: SHA256 mismatch against {chk_p.name}")
            checksum_failed = True
            continue

        m = _CRYPTO_MONTH_RE.search(zp.name)
        if m and m.group(1) <= seen_crypto_end_month:
            overlap_detected = True
            errors.append(f"{zp.name}: filename month {m.group(1)} <= seen boundary {seen_crypto_end_month}")

        try:
            df = pd.read_csv(BytesIO(raw_bytes), compression="zip")
        except Exception as exc:
            errors.append(f"{zp.name}: failed to decompress CSV ({exc})")
            schema_failed = True
            continue

        is_funding = ("-fundingrate-" in zp.name.lower()) or (
            _CRYPTO_FUNDING_REQ_COLS.issubset(df.columns) and "open_time" not in df.columns
        )
        if is_funding:
            missing_f = sorted(_CRYPTO_FUNDING_REQ_COLS - set(df.columns))
            if missing_f:
                errors.append(f"{zp.name}: missing required fundingRate columns {missing_f}")
                schema_failed = True
                continue
            if df.empty:
                warnings.append(f"{zp.name}: empty fundingRate CSV inside zip")
                continue

            ct_raw = pd.to_numeric(df["calc_time"], errors="coerce")
            if ct_raw.isna().any():
                errors.append(f"{zp.name}: invalid calc_time values")
                schema_failed = True
                continue
            ct_arr = ct_raw.to_numpy(dtype=np.int64)
            ts_sec = np.where(ct_arr > 10**11, ct_arr // 1000, ct_arr)
            if np.any(np.diff(ts_sec) <= 0):
                errors.append(f"{zp.name}: calc_time is not strictly increasing")
                schema_failed = True

            ov = int(np.sum(ts_sec <= cutoff_ts))
            if ov > 0:
                overlap_detected = True
                overlap_rows += ov
                errors.append(f"{zp.name}: {ov} funding rows overlap seen boundary ({seen_crypto_end_month})")

            rate_vals = pd.to_numeric(df["last_funding_rate"], errors="coerce")
            if rate_vals.isna().any() or not np.isfinite(rate_vals.to_numpy(dtype=float)).all():
                errors.append(f"{zp.name}: non-finite or NaN values in column 'last_funding_rate'")
                schema_failed = True

            f_min, f_max = int(ts_sec.min()), int(ts_sec.max())
            min_ts = f_min if min_ts is None else min(min_ts, f_min)
            max_ts = f_max if max_ts is None else max(max_ts, f_max)
            total_rows += len(df)
            continue

        missing = sorted(_CRYPTO_ZIP_REQ_COLS - set(df.columns))
        if missing:
            errors.append(f"{zp.name}: missing required columns {missing}")
            schema_failed = True
            continue

        if df.empty:
            warnings.append(f"{zp.name}: empty CSV inside zip")
            continue

        ot_raw = pd.to_numeric(df["open_time"], errors="coerce")
        if ot_raw.isna().any():
            errors.append(f"{zp.name}: invalid open_time values")
            schema_failed = True
            continue
        ot_arr = ot_raw.to_numpy(dtype=np.int64)
        ts_sec = np.where(ot_arr > 10**11, ot_arr // 1000, ot_arr)
        if np.any(np.diff(ts_sec) <= 0):
            errors.append(f"{zp.name}: open_time is not strictly increasing")
            schema_failed = True

        ov = int(np.sum(ts_sec <= cutoff_ts))
        if ov > 0:
            overlap_detected = True
            overlap_rows += ov
            errors.append(f"{zp.name}: {ov} bars overlap seen boundary ({seen_crypto_end_month})")

        f_min, f_max = int(ts_sec.min()), int(ts_sec.max())
        min_ts = f_min if min_ts is None else min(min_ts, f_min)
        max_ts = f_max if max_ts is None else max(max_ts, f_max)
        total_rows += len(df)
        kline_rows += len(df)

        for be in _check_ohlcv_bounds(df, require_vol_or_amt=False):
            errors.append(f"{zp.name}: {be}")
            schema_failed = True

    if not zips:
        for fp in flat_files:
            manifest[fp.name] = sha256_file(fp)
            try:
                df = pd.read_parquet(fp) if fp.suffix.lower() == ".parquet" else pd.read_csv(fp)
            except Exception as exc:
                errors.append(f"{fp.name}: failed to read ({exc})")
                schema_failed = True
                continue
            t_col = "time" if "time" in df.columns else ("open_time" if "open_time" in df.columns else "")
            if not t_col or not {"open", "high", "low", "close", "volume"}.issubset(df.columns):
                errors.append(f"{fp.name}: missing time/open_time or OHLCV columns")
                schema_failed = True
                continue
            t_raw = pd.to_numeric(df[t_col], errors="coerce")
            if t_raw.isna().any():
                errors.append(f"{fp.name}: invalid {t_col} values")
                schema_failed = True
                continue
            t_arr = t_raw.to_numpy(dtype=np.int64)
            ts_sec = np.where(t_arr > 10**11, t_arr // 1000, t_arr)
            if np.any(np.diff(ts_sec) <= 0):
                errors.append(f"{fp.name}: {t_col} is not strictly increasing")
                schema_failed = True
            ov = int(np.sum(ts_sec <= cutoff_ts))
            if ov > 0:
                overlap_detected = True
                overlap_rows += ov
                errors.append(f"{fp.name}: {ov} bars overlap seen boundary ({seen_crypto_end_month})")
            f_min, f_max = int(ts_sec.min()), int(ts_sec.max())
            min_ts = f_min if min_ts is None else min(min_ts, f_min)
            max_ts = f_max if max_ts is None else max(max_ts, f_max)
            total_rows += len(df)
            kline_rows += len(df)
            for be in _check_ohlcv_bounds(df, require_vol_or_amt=False):
                errors.append(f"{fp.name}: {be}")
                schema_failed = True

    if total_rows > 0 and kline_rows == 0:
        errors.append("no kline OHLCV rows found (only fundingRate archives present)")
        schema_failed = True

    if checksum_failed:
        verdict = "REJECTED_CHECKSUM"
    elif overlap_detected:
        verdict = "REJECTED_OVERLAP"
    elif schema_failed:
        verdict = "REJECTED_SCHEMA"
    elif total_rows == 0:
        verdict = "REJECTED_EMPTY"
    else:
        verdict = "READY_FOR_SEALED_HOLDOUT"

    return {
        "asset_class": "crypto",
        "candidate_dir": str(candidate_dir),
        "verdict": verdict,
        "file_count": len(zips) + (0 if zips else len(flat_files)),
        "total_rows": total_rows,
        "min_timestamp": str(pd.to_datetime(min_ts, unit="s", utc=True)) if min_ts is not None else "",
        "max_timestamp": str(pd.to_datetime(max_ts, unit="s", utc=True)) if max_ts is not None else "",
        "overlap_detected": overlap_detected,
        "overlap_rows": overlap_rows,
        "errors": errors,
        "warnings": warnings,
        "file_manifest": manifest,
    }


def _validate_mt5_dir(candidate_dir: Path, interval: str) -> dict[str, object]:
    files = sorted([p for p in candidate_dir.iterdir() if p.is_file() and p.suffix.lower() == ".parquet"])
    if not files:
        return _empty_result("mt5", candidate_dir, "no .parquet files found")

    errors: list[str] = []
    warnings: list[str] = []
    manifest: dict[str, str] = {}
    total_rows = 0
    min_ts: int | None = None
    max_ts: int | None = None
    schema_failed = False

    for fp in files:
        manifest[fp.name] = sha256_file(fp)
        try:
            raw = pd.read_parquet(fp)
            norm = attach_bar_indicators(raw, interval=interval)
        except Exception as exc:
            errors.append(f"{fp.name}: MT5 bar contract validation failed ({exc})")
            schema_failed = True
            continue
        if norm.empty:
            warnings.append(f"{fp.name}: empty parquet")
            continue
        t_arr = norm["time"].to_numpy(dtype=np.int64)
        f_min, f_max = int(t_arr.min()), int(t_arr.max())
        min_ts = f_min if min_ts is None else min(min_ts, f_min)
        max_ts = f_max if max_ts is None else max(max_ts, f_max)
        total_rows += len(norm)
        if len(t_arr) >= 2:
            diffs = np.diff(t_arr)
            med_step = int(np.median(diffs))
            gap_ratio = float(np.mean(diffs > med_step * 1.5))
            if gap_ratio > 0.25:
                warnings.append(f"{fp.name}: elevated session-gap ratio {gap_ratio:.1%}")

    if schema_failed:
        verdict = "REJECTED_SCHEMA"
    elif total_rows == 0:
        verdict = "REJECTED_EMPTY"
    else:
        verdict = "READY_FOR_SEALED_HOLDOUT"

    return {
        "asset_class": "mt5",
        "candidate_dir": str(candidate_dir),
        "verdict": verdict,
        "file_count": len(files),
        "total_rows": total_rows,
        "min_timestamp": str(pd.to_datetime(min_ts, unit="s", utc=True)) if min_ts is not None else "",
        "max_timestamp": str(pd.to_datetime(max_ts, unit="s", utc=True)) if max_ts is not None else "",
        "overlap_detected": False,
        "overlap_rows": 0,
        "errors": errors,
        "warnings": warnings,
        "file_manifest": manifest,
    }


def _empty_result(asset_class: str, candidate_dir: Path, reason: str) -> dict[str, object]:
    return {
        "asset_class": asset_class,
        "candidate_dir": str(candidate_dir),
        "verdict": "REJECTED_EMPTY",
        "file_count": 0,
        "total_rows": 0,
        "min_timestamp": "",
        "max_timestamp": "",
        "overlap_detected": False,
        "overlap_rows": 0,
        "errors": [reason],
        "warnings": [],
        "file_manifest": {},
    }


def validate_candidate_ingest(
    candidate_dir: Path,
    *,
    asset_class: str,
    interval: str = "1h",
    seen_ashare_end: str = SEEN_ASHARE_END_DATE,
    seen_crypto_end_month: str = SEEN_CRYPTO_END_MONTH,
) -> dict[str, object]:
    """Read-only contract validator for candidate Sealed Holdout archives (never mutates candidate files)."""
    ac = asset_class.lower().strip()
    if ac not in ("ashare", "crypto", "mt5"):
        raise ValueError(f"unsupported asset_class: {asset_class!r} (expected 'ashare', 'crypto', or 'mt5')")
    cand = Path(candidate_dir)
    if not cand.exists() or not cand.is_dir():
        return _empty_result(ac, cand, f"candidate directory does not exist: {cand}")

    if ac == "ashare":
        return _validate_ashare_dir(cand, seen_ashare_end)
    if ac == "crypto":
        return _validate_crypto_dir(cand, seen_crypto_end_month)
    return _validate_mt5_dir(cand, interval)


def _render_ingest_markdown(report: dict[str, object]) -> str:
    base = dict(report["baseline"])  # type: ignore[arg-type]
    a_inf = dict(base["ashare"])
    c_inf = dict(base["crypto"])
    m_inf = dict(base["mt5"])
    lines = [
        "# TS2 未来封存集（Sealed Holdout）只读数据准入与防重叠核验报告",
        "",
        f"> 生成时间：`{report['generated_utc']}` ｜ 总裁决：**`{report['overall_verdict']}`** ｜ "
        f"`deployable={report['deployable']}`，`holdout_promoted={report['holdout_promoted']}`",
        "",
        "## 1. 当前已查看研究样本水印（严禁重叠或重包装为 Sealed Holdout）",
        "",
        "| 资产类别 | 当前已查看范围 | 下一干净封存集起始 | 挂载 / 文件状态 |",
        "| --- | --- | :---: | --- |",
        f"| A 股日频面板 | `{a_inf['seen_start']} .. {a_inf['seen_end']}` | **`{a_inf['next_sealed_start']}`** | `history={a_inf['panel_history_exists']}`, `ext2026={a_inf['extension_2026_exists']}` |",
        f"| Binance 加密永续 | BTC `{c_inf['seen_btc_months']}` / ETH `{c_inf['seen_eth_months']}` | **`{c_inf['next_sealed_start_month']}`** | BTC `{c_inf['btc_month_count']}` 月, ETH `{c_inf['eth_month_count']}` 月 |",
        f"| 外部 MT5 归档 | `{m_inf['bar_root']}` | 首次挂载即可验证 | `mounted={m_inf['mounted']}`, parquet `{m_inf['parquet_count']}` 份 |",
        "",
    ]

    cand = report.get("candidate")
    if isinstance(cand, dict):
        lines.extend(
            [
                "## 2. 候选准入目录核验结果",
                "",
                f"- 资产类别：`{cand['asset_class']}` ｜ 目录：`{cand['candidate_dir']}`",
                f"- 裁决：**`{cand['verdict']}`** ｜ 文件数：`{cand['file_count']}` ｜ 总行数：`{cand['total_rows']}`",
                f"- 时间范围：`{cand['min_timestamp']} .. {cand['max_timestamp']}` ｜ 重叠样本：`{cand['overlap_detected']}`（`{cand.get('overlap_rows', 0)}` 行）",
                "",
            ]
        )
        errs = list(cand.get("errors") or [])
        warns = list(cand.get("warnings") or [])
        if errs:
            lines.append("### 错误（阻断准入）")
            for e in errs:
                lines.append(f"- {e}")
            lines.append("")
        if warns:
            lines.append("### 警告（人工复核）")
            for w in warns:
                lines.append(f"- {w}")
            lines.append("")
        man = dict(cand.get("file_manifest") or {})
        if man:
            lines.append("### 文件 SHA256 清单")
            lines.append("")
            lines.append("| 文件名 | SHA256 |")
            lines.append("| --- | --- |")
            for k, v in sorted(man.items()):
                lines.append(f"| `{k}` | `{v}` |")
            lines.append("")
    else:
        lines.extend(
            [
                "## 2. 候选准入目录核验结果",
                "",
                "_未指定 `--candidate-dir`，本次仅输出基线水印盘点（`BASELINE_ONLY`）。_",
                "",
            ]
        )

    lines.extend(
        [
            "## 3. 人工冻结签收流程（防止二次样本污染）",
            "",
            "1. 将新月份原始归档放置于独立只读目录，并生成 `.CHECKSUM` / SHA256 清单；",
            "2. 运行 `python -m ts2.cli check-ingest-readiness --asset-class <ashare|crypto|mt5> --candidate-dir <DIR>`；",
            "3. 仅当裁决为 **`READY_FOR_SEALED_HOLDOUT`** 时，方可登记一次性封存评估并写入独占 `experiments/<UUID>/`；",
            "4. 评估完成后即刻将该月份并入“已查看边界”，严禁针对结果反复调参。",
            "",
        ]
    )
    return "\n".join(lines)


def run_ingest_readiness_check(
    *,
    asset_class: str = "all",
    candidate_dir: Path | None = None,
    interval: str = "1h",
    output_dir: Path | None = None,
    paths: DataPaths | None = None,
) -> tuple[Path, Path, dict[str, object]]:
    """Run read-only ingest readiness check and persist JSON/Markdown reports under `paper_desk/ops/`."""
    if DEPLOYABLE is not False or HOLDOUT_PROMOTED is not False:
        raise ValueError("offline safety invariants violated")

    paths = paths or DataPaths()
    baseline = inspect_seen_baseline(paths)
    candidate_report: dict[str, object] | None = None
    if candidate_dir is not None:
        if asset_class.lower().strip() == "all":
            raise ValueError("must specify explicit --asset-class (ashare/crypto/mt5) when --candidate-dir is provided")
        candidate_report = validate_candidate_ingest(candidate_dir, asset_class=asset_class, interval=interval)
        overall_verdict = str(candidate_report["verdict"])
    else:
        overall_verdict = "BASELINE_ONLY"

    tag = datetime.now(timezone.utc).strftime("%Y%m%d")
    report: dict[str, object] = {
        "run_tag": tag,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "overall_verdict": overall_verdict,
        "deployable": DEPLOYABLE,
        "holdout_promoted": HOLDOUT_PROMOTED,
        "baseline": baseline,
        "candidate": candidate_report,
    }

    out_root = output_dir or (paths.paper_root / "ops")
    out_root.mkdir(parents=True, exist_ok=True)
    j_txt = json.dumps(report, indent=2, ensure_ascii=False)
    m_txt = _render_ingest_markdown(report)
    jp = out_root / f"ingest_readiness_{tag}.json"
    mp = out_root / f"ingest_readiness_{tag}.md"
    jp.write_text(j_txt, encoding="utf8")
    mp.write_text(m_txt, encoding="utf8")
    (out_root / "latest_ingest_readiness.json").write_text(j_txt, encoding="utf8")
    (out_root / "latest_ingest_readiness.md").write_text(m_txt, encoding="utf8")
    return jp, mp, report


__all__ = [
    "NEXT_SEALED_ASHARE_START",
    "NEXT_SEALED_CRYPTO_START_MONTH",
    "SEEN_ASHARE_END_DATE",
    "SEEN_CRYPTO_END_MONTH",
    "SEEN_CRYPTO_END_UTC_TS",
    "inspect_seen_baseline",
    "run_ingest_readiness_check",
    "validate_candidate_ingest",
]
