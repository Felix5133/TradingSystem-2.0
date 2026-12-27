"""Canonical strategy-config & safety-invariant drift lock (`ts2.cli check-config-lock`).

Captures a deterministic SHA256 snapshot of TS2's immutable safety flags, orthogonal factor recipes,
intraday friction constants, hard risk limits, and allocation methods. Fails with exit code 1 if any
locked parameter drifts unexpectedly relative to the baseline snapshot.
"""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

from ..config import (
    DEFAULT_INTRADAY_FEE_BPS,
    DEFAULT_INTRADAY_HALF_SPREAD_BPS,
    DEFAULT_INTRADAY_MAKER_FEE_BPS,
    DEFAULT_INTRADAY_SLIPPAGE_BPS,
    DEPLOYABLE,
    HEDGE_BETA_FRACTURE_WARN,
    HEDGE_CORR_FRACTURE_WARN,
    HOLDOUT_PROMOTED,
    MIN_TP1_ATR,
    RISK_CORR_CLUSTER_CAP,
    RISK_CORR_CLUSTER_THRESHOLD,
    RISK_DAILY_LOSS_LIMIT,
    RISK_MAX_DRAWDOWN_STOP,
    RISK_MAX_HOURLY_CVAR975,
    RISK_MAX_SLEEVE_WEIGHT,
    RISK_TARGET_ANNUAL_VOL,
    RR1_BOUNDS,
    DataPaths,
)
from ..equities.factors import TS2_RECIPES
from ..equities.study import BAND_FLAGSHIP_SCORE
from ..risk.allocator import ALLOCATION_METHODS


def build_canonical_config_snapshot() -> dict[str, object]:
    """Build deterministic canonical config payload and SHA256 digest."""
    payload: dict[str, object] = {
        "safety": {
            "deployable": DEPLOYABLE,
            "holdout_promoted": HOLDOUT_PROMOTED,
        },
        "equities_recipes": {k: list(v) for k, v in sorted(TS2_RECIPES.items())},
        "band_flagship_score": {k: str(v) for k, v in sorted(BAND_FLAGSHIP_SCORE.items())},
        "intraday_costs": {
            "fee_bps": float(DEFAULT_INTRADAY_FEE_BPS),
            "maker_fee_bps": float(DEFAULT_INTRADAY_MAKER_FEE_BPS),
            "half_spread_bps": float(DEFAULT_INTRADAY_HALF_SPREAD_BPS),
            "slippage_bps": float(DEFAULT_INTRADAY_SLIPPAGE_BPS),
            "min_tp1_atr": float(MIN_TP1_ATR),
            "rr1_bounds": [float(RR1_BOUNDS[0]), float(RR1_BOUNDS[1])],
        },
        "risk_limits": {
            "daily_loss_limit": float(RISK_DAILY_LOSS_LIMIT),
            "max_drawdown_stop": float(RISK_MAX_DRAWDOWN_STOP),
            "max_sleeve_weight": float(RISK_MAX_SLEEVE_WEIGHT),
            "corr_cluster_threshold": float(RISK_CORR_CLUSTER_THRESHOLD),
            "corr_cluster_cap": float(RISK_CORR_CLUSTER_CAP),
            "target_annual_vol": float(RISK_TARGET_ANNUAL_VOL),
            "max_hourly_cvar975": float(RISK_MAX_HOURLY_CVAR975),
            "hedge_corr_fracture_warn": float(HEDGE_CORR_FRACTURE_WARN),
            "hedge_beta_fracture_warn": float(HEDGE_BETA_FRACTURE_WARN),
        },
        "allocation_methods": list(ALLOCATION_METHODS),
    }
    canon_bytes = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf8")
    return {
        "snapshot_sha256": sha256(canon_bytes).hexdigest(),
        "payload": payload,
    }


def _flatten_dict(obj: dict[str, object], prefix: str = "") -> dict[str, object]:
    out: dict[str, object] = {}
    for k in sorted(obj.keys()):
        v = obj[k]
        full_k = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten_dict(v, full_k))
        else:
            out[full_k] = v
    return out


def diff_config_snapshots(
    expected_payload: dict[str, object],
    actual_payload: dict[str, object],
) -> list[dict[str, object]]:
    """Compute field-level diffs between two canonical config payloads."""
    exp_f = _flatten_dict(expected_payload)
    act_f = _flatten_dict(actual_payload)
    diffs: list[dict[str, object]] = []
    for k in sorted(set(exp_f.keys()) | set(act_f.keys())):
        if k not in act_f:
            diffs.append({"path": k, "kind": "removed", "expected": exp_f[k], "actual": None})
        elif k not in exp_f:
            diffs.append({"path": k, "kind": "added", "expected": None, "actual": act_f[k]})
        elif exp_f[k] != act_f[k]:
            diffs.append({"path": k, "kind": "changed", "expected": exp_f[k], "actual": act_f[k]})
    return diffs


def _render_lock_markdown(report: dict[str, object]) -> str:
    lines = [
        "# TS2 核心策略参数与风控常数防漂移锁报告",
        "",
        f"> 生成时间：`{report['generated_utc']}` ｜ 状态：**`{report['status']}`**",
        f"> 当前快照 SHA256：`{report['actual_sha256']}`",
        "",
    ]
    if report.get("expected_sha256"):
        lines.append(f"- 基线快照 SHA256：`{report['expected_sha256']}`")
    diffs = list(report.get("diffs") or [])
    if diffs:
        lines.extend(["", "## 检测到参数漂移（阻断）", "", "| 参数路径 | 类型 | 基线值 | 当前值 |", "| --- | :---: | --- | --- |"])
        for d in diffs:
            lines.append(f"| `{d['path']}` | `{d['kind']}` | `{d['expected']}` | `{d['actual']}` |")
    else:
        lines.extend(["", "所有受锁定安全红线、正交因子配方、交易摩擦与风控常数均与基线完全一致。"])
    lines.append("")
    return "\n".join(lines)


def run_config_lock_check(
    *,
    baseline_path: Path | None = None,
    output_dir: Path | None = None,
    paths: DataPaths | None = None,
) -> tuple[Path, Path, dict[str, object]]:
    """Verify current canonical config snapshot against baseline (creating baseline on first run)."""
    if DEPLOYABLE is not False or HOLDOUT_PROMOTED is not False:
        raise ValueError("offline safety invariants violated")

    paths = paths or DataPaths()
    out_root = output_dir or (paths.paper_root / "ops")
    out_root.mkdir(parents=True, exist_ok=True)
    snap_path = out_root / "config_lock_snapshot.json"
    md_path = out_root / "latest_config_lock.md"

    cur = build_canonical_config_snapshot()
    actual_sha = str(cur["snapshot_sha256"])
    actual_payload = dict(cur["payload"])  # type: ignore[arg-type]

    if baseline_path is not None:
        base_doc = json.loads(Path(baseline_path).read_text(encoding="utf8"))
        expected_sha = str(base_doc.get("snapshot_sha256", ""))
        expected_payload = dict(base_doc.get("payload") or {})
        diffs = diff_config_snapshots(expected_payload, actual_payload)
        status = "LOCK_INTACT" if not diffs else "DRIFT_DETECTED"
    elif snap_path.exists():
        base_doc = json.loads(snap_path.read_text(encoding="utf8"))
        expected_sha = str(base_doc.get("snapshot_sha256", ""))
        expected_payload = dict(base_doc.get("payload") or {})
        diffs = diff_config_snapshots(expected_payload, actual_payload)
        status = "LOCK_INTACT" if not diffs else "DRIFT_DETECTED"
    else:
        expected_sha = actual_sha
        diffs = []
        status = "SNAPSHOT_CREATED"

    report: dict[str, object] = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "status": status,
        "expected_sha256": expected_sha,
        "actual_sha256": actual_sha,
        "diff_count": len(diffs),
        "diffs": diffs,
    }

    # Never overwrite an existing baseline when drift is detected (preserve evidence)
    if status in ("SNAPSHOT_CREATED", "LOCK_INTACT"):
        snap_path.write_text(json.dumps(cur, indent=2, ensure_ascii=False), encoding="utf8")
    md_path.write_text(_render_lock_markdown(report), encoding="utf8")
    return snap_path, md_path, report


__all__ = [
    "build_canonical_config_snapshot",
    "diff_config_snapshots",
    "run_config_lock_check",
]
