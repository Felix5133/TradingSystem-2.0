"""Read-only unified system health & observability dashboard (`ts2.cli status-summary`)."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

from ..config import DEPLOYABLE, HOLDOUT_PROMOTED, DataPaths
from ..desk.portal import discover_audited_runs
from .config_lock import build_canonical_config_snapshot, diff_config_snapshots


def _read_json_safe(path: Path) -> dict[str, object] | None:
    if not path.exists():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _render_status_markdown(summary: dict[str, object]) -> str:
    lines = [
        "# TS2 全系统一键只读健康总览 (`status-summary`)",
        "",
        f"> 生成时间：`{summary['generated_utc']}` ｜ 总裁决：**`{summary['overall_status']}`**",
        f"> `deployable={summary['deployable']}` ｜ `holdout_promoted={summary['holdout_promoted']}`",
        "",
        "## 1. 核心检查项矩阵",
        "",
        "| 检查项 | 状态 | 关键摘要 |",
        "| --- | :---: | --- |",
    ]
    for chk in list(summary["checks"]):  # type: ignore[arg-type]
        lines.append(f"| `{chk['name']}` | **`{chk['status']}`** | {chk['detail']} |")

    km = dict(summary["key_metrics"])  # type: ignore[arg-type]
    lines.extend(
        [
            "",
            "## 2. 关键运行指标速览",
            "",
            f"- 现场封印实验数：`{km.get('live_sealed_experiments')}` 批（审计报告覆盖：`{km.get('audited_experiments')}` 批，配对一致：`{km.get('replica_matched_groups')}/{km.get('paired_groups')}` 组）",
            f"- 配置锁 SHA256：`{km.get('config_lock_sha256')}`",
            f"- 最新日终流水线：`{km.get('latest_ops_status')}`（日期 `{km.get('latest_ops_date')}`）",
            f"- 最新合规证据包：`{km.get('latest_bundle_tag')}`（文件数 `{km.get('latest_bundle_files')}`，索引实验 `{km.get('latest_bundle_experiments')}` 批）",
            "",
        ]
    )
    return "\n".join(lines)


def collect_system_status_summary(
    paths: DataPaths | None = None,
    *,
    output_dir: Path | None = None,
) -> tuple[Path, Path, dict[str, object]]:
    """Aggregate read-only health signals across safety flags, config lock, audits, ops, reconcile, ingest & bundles."""
    paths = paths or DataPaths()
    ops_dir = paths.paper_root / "ops"
    checks: list[dict[str, str]] = []

    # 1) Offline safety invariants
    if DEPLOYABLE is False and HOLDOUT_PROMOTED is False:
        checks.append(
            dict(name="safety_invariants", status="PASS", detail="DEPLOYABLE=False, HOLDOUT_PROMOTED=False")
        )
    else:
        checks.append(
            dict(
                name="safety_invariants",
                status="CRITICAL_BLOCK",
                detail=f"DEPLOYABLE={DEPLOYABLE}, HOLDOUT_PROMOTED={HOLDOUT_PROMOTED}",
            )
        )

    # 2) Canonical config lock (live comparison, never modifies baseline)
    live_snap = build_canonical_config_snapshot()
    live_sha = str(live_snap["snapshot_sha256"])
    lock_base = _read_json_safe(ops_dir / "config_lock_snapshot.json")
    if lock_base is None:
        checks.append(dict(name="config_lock", status="WARN", detail="未找到配置锁基线 config_lock_snapshot.json"))
    else:
        exp_payload = lock_base.get("payload")
        if not isinstance(exp_payload, dict):
            checks.append(dict(name="config_lock", status="CRITICAL_BLOCK", detail="配置锁基线格式异常"))
        else:
            diffs = diff_config_snapshots(exp_payload, dict(live_snap["payload"]))  # type: ignore[arg-type]
            if not diffs:
                checks.append(dict(name="config_lock", status="PASS", detail=f"LOCK_INTACT ({live_sha[:12]}...)"))
            else:
                checks.append(
                    dict(name="config_lock", status="CRITICAL_BLOCK", detail=f"检测到 {len(diffs)} 处参数漂移")
                )

    # 3) Global experiment audit vs live experiments directory
    live_runs = discover_audited_runs(paths.experiments_root) if paths.experiments_root.exists() else []
    live_count = len(live_runs)
    ga = _read_json_safe(ops_dir / "global_audit_report.json")
    audited_count = 0
    paired_groups = 0
    matched_groups = 0
    if ga is None:
        checks.append(dict(name="global_experiment_audit", status="WARN", detail="未找到 global_audit_report.json"))
    else:
        audited_count = int(ga.get("total_experiments", 0))
        failed_n = int(ga.get("failed_experiments", 0))
        paired_groups = int(ga.get("paired_groups", 0))
        matched_groups = int(ga.get("replica_matched_groups", 0))
        all_ok = bool(ga.get("all_passed", False))
        if not all_ok or failed_n > 0:
            checks.append(
                dict(
                    name="global_experiment_audit",
                    status="CRITICAL_BLOCK",
                    detail=f"审计未通过 (failed={failed_n}, total={audited_count})",
                )
            )
        elif audited_count < live_count:
            checks.append(
                dict(
                    name="global_experiment_audit",
                    status="WARN",
                    detail=f"发现未纳入审计报告的新实验 (live={live_count}, audited={audited_count})",
                )
            )
        else:
            checks.append(
                dict(
                    name="global_experiment_audit",
                    status="PASS",
                    detail=f"ALL_PASSED ({audited_count} 批, {matched_groups}/{paired_groups} 配对一致)",
                )
            )

    # 4) Latest daily-ops status
    ops_rep = _read_json_safe(ops_dir / "latest_ops.json")
    ops_status = str(ops_rep.get("overall_status", "missing")) if ops_rep else "missing"
    ops_date = str(ops_rep.get("as_of_equity_date") or ops_rep.get("run_tag") or "—") if ops_rep else "—"
    if ops_rep is not None and ops_status == "HEALTHY_COMPLETE":
        checks.append(dict(name="daily_ops", status="PASS", detail=f"HEALTHY_COMPLETE (date={ops_date})"))
    else:
        checks.append(dict(name="daily_ops", status="WARN", detail=f"status={ops_status}"))

    # 5) Paper vs research reconciler
    rec_rep = _read_json_safe(ops_dir / "latest_paper_reconcile.json")
    if rec_rep is None:
        checks.append(dict(name="paper_reconcile", status="WARN", detail="未找到 latest_paper_reconcile.json"))
    else:
        books = list(rec_rep.get("items") or rec_rep.get("books") or rec_rep.get("results") or [])
        bad = [
            str(b.get("book_name", "?"))
            for b in books
            if isinstance(b, dict) and str(b.get("verdict", b.get("status", ""))) not in ("EXACT_MATCH", "WITHIN_TOLERANCE", "OK")
        ]
        if bad:
            checks.append(dict(name="paper_reconcile", status="WARN", detail=f"存在待复核账本: {', '.join(bad)}"))
        else:
            checks.append(dict(name="paper_reconcile", status="PASS", detail=f"{len(books)} 本模拟盘对账正常"))

    # 6) Sealed holdout ingest readiness
    ing_rep = _read_json_safe(ops_dir / "latest_ingest_readiness.json")
    if ing_rep is None:
        checks.append(dict(name="ingest_readiness", status="WARN", detail="未找到 latest_ingest_readiness.json"))
    else:
        verdict = str(ing_rep.get("overall_verdict", "UNKNOWN"))
        if verdict.startswith("REJECTED_"):
            checks.append(dict(name="ingest_readiness", status="CRITICAL_BLOCK", detail=verdict))
        else:
            checks.append(dict(name="ingest_readiness", status="PASS", detail=verdict))

    # 7) Offline compliance audit bundle
    bundle_man = _read_json_safe(paths.paper_root / "bundles" / "latest_bundle_manifest.json")
    b_tag = str(bundle_man.get("bundle_tag", "—")) if bundle_man else "—"
    b_files = int(bundle_man.get("file_count", 0)) if bundle_man else 0
    b_exps = int(bundle_man.get("sealed_experiments_count", 0)) if bundle_man else 0
    if bundle_man is not None and bundle_man.get("deployable") is False and b_files > 0:
        checks.append(
            dict(name="audit_bundle", status="PASS", detail=f"tag={b_tag} ({b_files} 文件, {b_exps} 批索引)")
        )
    else:
        checks.append(dict(name="audit_bundle", status="WARN", detail="未找到有效的 latest_bundle_manifest.json"))

    statuses = {c["status"] for c in checks}
    if "CRITICAL_BLOCK" in statuses:
        overall = "CRITICAL_BLOCK"
    elif "WARN" in statuses:
        overall = "ATTENTION_NEEDED"
    else:
        overall = "ALL_GREEN"

    summary: dict[str, object] = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "deployable": DEPLOYABLE,
        "holdout_promoted": HOLDOUT_PROMOTED,
        "overall_status": overall,
        "checks": checks,
        "key_metrics": {
            "live_sealed_experiments": live_count,
            "audited_experiments": audited_count,
            "paired_groups": paired_groups,
            "replica_matched_groups": matched_groups,
            "config_lock_sha256": live_sha,
            "latest_ops_status": ops_status,
            "latest_ops_date": ops_date,
            "latest_bundle_tag": b_tag,
            "latest_bundle_files": b_files,
            "latest_bundle_experiments": b_exps,
        },
    }

    out_dir = output_dir or ops_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    jp = out_dir / "status_summary.json"
    mp = out_dir / "status_summary.md"
    jp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8")
    mp.write_text(_render_status_markdown(summary), encoding="utf8")
    return jp, mp, summary
