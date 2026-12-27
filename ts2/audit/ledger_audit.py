"""Global immutable experiment & replica-pair deep audit (`ts2.cli audit-all`).

Independently runs `verify_experiment` across every sealed directory under `experiments/`
and checks `--replica` byte-for-byte identity for every paired group.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

from ..config import DataPaths
from ..desk.portal import discover_audited_runs, pair_audited_runs
from .verify import verify_experiment


def _render_audit_markdown(report: dict[str, object]) -> str:
    lines = [
        "# TS2 全量不可变实验与双跑复现深度审计报告",
        "",
        f"> 生成时间：`{report['generated_utc']}` ｜ 总状态：**`{'ALL_PASSED' if report['all_passed'] else 'FAILURES_DETECTED'}`**",
        "",
        f"- 扫描已封印实验目录：`{report['total_experiments']}` 批（通过 **`{report['passed_experiments']}`**，失败 **`{report['failed_experiments']}`**）",
        f"- 独立校验文件总数：`{report['total_files_verified']}` 个｜策略路径：`{report['total_strategies_verified']}` 条｜账本行数：`{report['total_daily_rows_verified']}` 行",
        f"- 配对双跑组：`{report['paired_groups']}` 组（逐字节一致 **`{report['replica_matched_groups']}`** 组）｜单跑实验：`{report['unpaired_single_runs']}` 批",
        "",
    ]
    failures = list(report.get("failures") or [])
    if failures:
        lines.extend(["## 异常清单", "", "| 实验 ID | 类型 | 错误详情 |", "| --- | :---: | --- |"])
        for f in failures:
            lines.append(f"| `{f['id']}` | `{f['kind']}` | {f['error']} |")
        lines.append("")
    else:
        lines.append("全部已封印实验与配对双跑均通过 SHA256、零前视时序、净值恒等式及逐字节复现核验。")
        lines.append("")
    return "\n".join(lines)


def run_global_experiment_audit(
    paths: DataPaths | None = None,
    *,
    output_dir: Path | None = None,
) -> tuple[Path, Path, dict[str, object]]:
    """Verify every sealed experiment directory and every paired replica group."""
    paths = paths or DataPaths()
    runs = discover_audited_runs(paths.experiments_root) if paths.experiments_root.exists() else []
    paired = pair_audited_runs(runs)

    passed = 0
    failed = 0
    total_files = 0
    total_strats = 0
    total_rows = 0
    failures: list[dict[str, str]] = []

    for r in runs:
        exp_dir = Path(str(r["path"]))
        exp_id = str(r["id"])
        try:
            rep = verify_experiment(exp_dir)
            passed += 1
            total_files += int(rep.get("files_verified", 0))
            total_strats += int(rep.get("strategies_verified", 0))
            total_rows += int(rep.get("daily_rows_verified", 0))
        except Exception as exc:
            failed += 1
            failures.append({"id": exp_id, "kind": "single_verify", "error": str(exc)})

    paired_groups = 0
    matched_groups = 0
    unpaired_single = 0
    for pg in paired:
        rep_id = pg.get("replica_id")
        if not rep_id:
            unpaired_single += 1
            continue
        paired_groups += 1
        main_dir = paths.experiments_root / str(pg["id"])
        rep_dir = paths.experiments_root / str(rep_id)
        try:
            rep = verify_experiment(main_dir, replica_dir=rep_dir)
            if rep.get("replica_matched") is True:
                matched_groups += 1
            else:
                failures.append({"id": str(pg["id"]), "kind": "replica_mismatch", "error": f"replica {rep_id} mismatch"})
        except Exception as exc:
            failures.append({"id": str(pg["id"]), "kind": "replica_verify", "error": str(exc)})

    all_passed = (failed == 0) and (matched_groups == paired_groups)
    report: dict[str, object] = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "all_passed": all_passed,
        "total_experiments": len(runs),
        "passed_experiments": passed,
        "failed_experiments": failed,
        "total_files_verified": total_files,
        "total_strategies_verified": total_strats,
        "total_daily_rows_verified": total_rows,
        "paired_groups": paired_groups,
        "replica_matched_groups": matched_groups,
        "unpaired_single_runs": unpaired_single,
        "failures": failures,
    }

    out_root = output_dir or (paths.paper_root / "ops")
    out_root.mkdir(parents=True, exist_ok=True)
    json_p = out_root / "global_audit_report.json"
    md_p = out_root / "global_audit_report.md"
    json_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
    md_p.write_text(_render_audit_markdown(report), encoding="utf8")
    return json_p, md_p, report


__all__ = ["run_global_experiment_audit"]
