"""Unified read-only daily operations pipeline (`ts2.cli daily-ops`).

Runs the 5-step offline EOD workflow deterministically with full audit logging:
1. `doctor` (global read-only SHA256 & offline safety audit; aborts immediately if unhealthy)
2. `briefing` (cross-track causal Markdown & JSON briefing)
3. `crypto_signal_board` (Track B 15m/1h/4h read-only microstructure signal board)
4. `export_dossier` (institutional one-page due-diligence dossier, reusing step-1 doctor report)
5. `portal` (unified zero-external-link dark HTML research & operations portal)
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Callable

from ..audit.dossier import export_executive_dossier
from ..config import DEPLOYABLE, HOLDOUT_PROMOTED, DataPaths
from .briefing import generate_cross_track_briefing
from .crypto_board import generate_crypto_signal_board
from .portal import build_research_portal


def _render_ops_markdown(report: dict[str, object]) -> str:
    lines = [
        f"# TS2 一键只读日终运营流水线日志（`{report['run_tag']}`）",
        "",
        f"> 生成时间：`{report['generated_utc']}` ｜ 总状态：**`{report['overall_status']}`** ｜ "
        f"总耗时：`{float(report['total_elapsed_sec']):.2f}s` ｜ `deployable={report['deployable']}`，`holdout_promoted={report['holdout_promoted']}`",
        "",
        "| 步骤 | 状态 | 耗时 (s) | 摘要 |",
        "| --- | :---: | ---: | --- |",
    ]
    for st in list(report.get("steps") or []):
        lines.append(
            f"| `{st['step']}` | **`{st['status']}`** | {float(st['elapsed_sec']):.2f} | {st['summary']} |"
        )
    lines.append("")
    return "\n".join(lines)


def _persist_ops_report(out_root: Path, report: dict[str, object]) -> tuple[Path, Path]:
    out_root.mkdir(parents=True, exist_ok=True)
    tag = str(report["run_tag"])
    json_p = out_root / f"daily_ops_{tag}.json"
    md_p = out_root / f"daily_ops_{tag}.md"
    j_txt = json.dumps(report, indent=2, ensure_ascii=False)
    m_txt = _render_ops_markdown(report)
    json_p.write_text(j_txt, encoding="utf8")
    md_p.write_text(m_txt, encoding="utf8")
    (out_root / "latest_ops.json").write_text(j_txt, encoding="utf8")
    (out_root / "latest_ops.md").write_text(m_txt, encoding="utf8")
    return json_p, md_p


def run_daily_ops_pipeline(
    *,
    as_of_equity_date: str | None = None,
    crypto_symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT"),
    output_dir: Path | None = None,
    paths: DataPaths | None = None,
    doctor_fn: Callable[[], dict[str, object]] | None = None,
    briefing_fn: Callable[..., tuple[Path, Path, dict[str, object]]] | None = None,
    board_fn: Callable[..., tuple[Path, Path, Path, dict[str, object]]] | None = None,
    dossier_fn: Callable[..., tuple[Path, Path, Path, dict[str, object]]] | None = None,
    portal_fn: Callable[..., Path] | None = None,
) -> tuple[Path, Path, dict[str, object]]:
    """Execute the 5-step read-only daily operations pipeline and persist JSON/MD audit logs."""
    if DEPLOYABLE is not False or HOLDOUT_PROMOTED is not False:
        raise ValueError("offline safety invariants violated")

    paths = paths or DataPaths()
    out_root = output_dir or (paths.paper_root / "ops")
    run_tag = (as_of_equity_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")).replace("-", "")
    t_all = time.perf_counter()
    steps: list[dict[str, object]] = []

    def _finish(overall: str) -> tuple[Path, Path, dict[str, object]]:
        rep: dict[str, object] = {
            "run_tag": run_tag,
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "overall_status": overall,
            "total_elapsed_sec": round(time.perf_counter() - t_all, 3),
            "deployable": DEPLOYABLE,
            "holdout_promoted": HOLDOUT_PROMOTED,
            "steps": steps,
        }
        jp, mp = _persist_ops_report(out_root, rep)
        return jp, mp, rep

    # 1) Doctor integrity check (fail-fast gate)
    t0 = time.perf_counter()
    if doctor_fn is None:
        from ..cli import run_system_doctor

        doc_rep = run_system_doctor(paths)
    else:
        doc_rep = doctor_fn()
    doc_status = str(doc_rep.get("status", "unknown"))
    steps.append(
        dict(
            step="doctor",
            status="ok" if doc_status == "healthy" else "failed",
            elapsed_sec=round(time.perf_counter() - t0, 3),
            summary=f"status={doc_status}, sealed_experiments={doc_rep.get('sealed_experiments_verified', '-')}",
        )
    )
    if doc_status != "healthy":
        _finish("ABORTED_UNHEALTHY")
        raise RuntimeError(f"daily-ops aborted because doctor reported status={doc_status!r}")

    # 2) Cross-track briefing
    t0 = time.perf_counter()
    bf_call = briefing_fn or generate_cross_track_briefing
    b_jp, b_mp, b_rep = bf_call(as_of_equity_date=as_of_equity_date, crypto_symbols=crypto_symbols, paths=paths)
    steps.append(
        dict(
            step="briefing",
            status="ok",
            elapsed_sec=round(time.perf_counter() - t0, 3),
            summary=f"as_of={b_rep.get('ashare_as_of_date', '-')}, md={Path(b_mp).name}",
        )
    )

    # 3) Track B multi-timeframe signal board
    t0 = time.perf_counter()
    bd_call = board_fn or generate_crypto_signal_board
    _, _, bd_hp, bd_rep = bd_call(symbols=crypto_symbols, paths=paths)
    steps.append(
        dict(
            step="crypto_signal_board",
            status="ok",
            elapsed_sec=round(time.perf_counter() - t0, 3),
            summary=f"tag={bd_rep.get('board_tag', 'latest')}, html={Path(bd_hp).name}",
        )
    )

    # 4) Executive due-diligence dossier (reuse step-1 doctor report)
    t0 = time.perf_counter()
    ds_call = dossier_fn or export_executive_dossier
    _, _, ds_hp, ds_rep = ds_call(paths=paths, doctor_report=doc_rep)
    steps.append(
        dict(
            step="export_dossier",
            status="ok",
            elapsed_sec=round(time.perf_counter() - t0, 3),
            summary=f"sealed={ds_rep.get('sealed_experiments', '-')}, html={Path(ds_hp).name}",
        )
    )

    # 5) Unified offline HTML research & operations portal
    t0 = time.perf_counter()
    pt_call = portal_fn or build_research_portal
    pt_p = pt_call(paths=paths)
    steps.append(
        dict(
            step="portal",
            status="ok",
            elapsed_sec=round(time.perf_counter() - t0, 3),
            summary=f"portal={Path(pt_p).name}",
        )
    )

    return _finish("HEALTHY_COMPLETE")


__all__ = ["run_daily_ops_pipeline"]
