"""Append-only SHA256 hash-chained Forward Shadow Paper Book (`ts2.cli shadow-init/step/report`).

Every appended period locks its predecessor hash (`prev_entry_sha256`), monotonic date, config lock SHA256,
input data digest, and compounding equity identity. Retroactive edits or backdating immediately break chain
verification with exit code 1.
"""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from html import escape
import json
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.config_lock import build_canonical_config_snapshot
from ..config import DEPLOYABLE, HOLDOUT_PROMOTED
from .portal import _svg_drawdown_chart, _svg_equity_chart

GENESIS_HASH = "0" * 64


def _entry_digest(entry_without_hash: dict[str, object]) -> str:
    canon = json.dumps(entry_without_hash, sort_keys=True, ensure_ascii=False).encode("utf8")
    return sha256(canon).hexdigest()


def init_shadow_book(
    book_dir: Path,
    *,
    strategy_name: str,
    initial_capital: float = 1_000_000.0,
    cost_mult: float = 1.0,
    overwrite: bool = False,
) -> Path:
    """Initialize a new append-only forward shadow paper book bound to the current config lock."""
    if DEPLOYABLE is not False or HOLDOUT_PROMOTED is not False:
        raise ValueError("offline safety invariants violated")
    if initial_capital <= 0.0:
        raise ValueError("initial_capital must be positive")

    meta_p = book_dir / "shadow_meta.json"
    chain_p = book_dir / "shadow_chain.jsonl"
    if meta_p.exists() and not overwrite:
        raise FileExistsError(f"shadow book already exists at {book_dir}; pass overwrite=True to reset")

    book_dir.mkdir(parents=True, exist_ok=True)
    snap = build_canonical_config_snapshot()
    meta = {
        "mode": "FORWARD_SHADOW_ONLY",
        "deployable": DEPLOYABLE,
        "holdout_promoted": HOLDOUT_PROMOTED,
        "strategy_name": str(strategy_name),
        "initial_capital": float(initial_capital),
        "cost_mult": float(cost_mult),
        "config_lock_sha256": str(snap["snapshot_sha256"]),
        "genesis_hash": GENESIS_HASH,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }
    meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf8")
    chain_p.write_text("", encoding="utf8")
    return meta_p


def verify_shadow_chain(
    book_dir: Path,
    *,
    check_config_lock: bool = True,
) -> dict[str, object]:
    """Independently verify hash-chain continuity, monotonic dates, equity identity & config lock."""
    meta_p = book_dir / "shadow_meta.json"
    chain_p = book_dir / "shadow_chain.jsonl"
    errors: list[str] = []

    if not meta_p.exists() or not chain_p.exists():
        return dict(valid=False, entries=0, latest_date=None, latest_equity=0.0, latest_hash=GENESIS_HASH, errors=["missing shadow_meta.json or shadow_chain.jsonl"])

    meta = json.loads(meta_p.read_text(encoding="utf8"))
    if meta.get("mode") != "FORWARD_SHADOW_ONLY":
        errors.append(f"invalid mode: {meta.get('mode')!r}")

    if check_config_lock:
        live_sha = str(build_canonical_config_snapshot()["snapshot_sha256"])
        if str(meta.get("config_lock_sha256")) != live_sha:
            errors.append(f"config_lock_sha256 drift (meta={meta.get('config_lock_sha256')}, live={live_sha})")

    prev_hash = str(meta.get("genesis_hash", GENESIS_HASH))
    prev_eq = float(meta.get("initial_capital", 1.0))
    prev_peak = prev_eq
    prev_date: str | None = None
    expected_seq = 1

    raw_lines = [ln for ln in chain_p.read_text(encoding="utf8").splitlines() if ln.strip()]
    for line_no, raw in enumerate(raw_lines, start=1):
        try:
            entry = json.loads(raw)
        except Exception as exc:
            errors.append(f"line {line_no}: invalid JSON ({exc})")
            continue

        seq = int(entry.get("seq", -1))
        if seq != expected_seq:
            errors.append(f"line {line_no}: seq mismatch (expected {expected_seq}, got {seq})")
        expected_seq += 1

        dt_str = str(entry.get("as_of_date", ""))
        if prev_date is not None and dt_str <= prev_date:
            errors.append(f"line {line_no}: non-monotonic date ({dt_str} <= {prev_date})")
        prev_date = dt_str

        if str(entry.get("prev_entry_sha256")) != prev_hash:
            errors.append(f"line {line_no}: broken prev_entry_sha256 link")

        recorded_hash = str(entry.get("entry_sha256", ""))
        payload = {k: v for k, v in entry.items() if k != "entry_sha256"}
        recomputed = _entry_digest(payload)
        if recorded_hash != recomputed:
            errors.append(f"line {line_no}: entry_sha256 tamper detected")

        ret = float(entry.get("period_return", 0.0))
        eq = float(entry.get("equity", -1.0))
        exp_eq = prev_eq * (1.0 + ret)
        if abs(eq - exp_eq) > 1e-6 * max(1.0, abs(exp_eq)):
            errors.append(f"line {line_no}: equity identity mismatch (recorded={eq:.6f}, expected={exp_eq:.6f})")

        prev_eq = eq
        prev_peak = max(prev_peak, eq)
        prev_hash = recorded_hash

    return {
        "valid": len(errors) == 0,
        "entries": len(raw_lines),
        "latest_date": prev_date,
        "latest_equity": prev_eq,
        "latest_hash": prev_hash,
        "errors": errors,
    }


def append_shadow_step(
    book_dir: Path,
    *,
    as_of_date: str,
    period_return: float,
    weights: dict[str, float],
    data_sha256: str,
    turnover: float = 0.0,
    costs_bps: float = 0.0,
    note: str = "",
) -> dict[str, object]:
    """Append one immutable forward observation to `shadow_chain.jsonl` after verifying chain integrity."""
    vrep = verify_shadow_chain(book_dir, check_config_lock=True)
    if not vrep["valid"]:
        raise RuntimeError(f"shadow chain invalid; refusing to append: {vrep['errors']}")

    prev_date = vrep["latest_date"]
    if prev_date is not None and str(as_of_date) <= str(prev_date):
        raise ValueError(f"as_of_date {as_of_date!r} must be strictly greater than latest date {prev_date!r}")

    if not np.isfinite(period_return) or period_return <= -1.0:
        raise ValueError(f"invalid period_return: {period_return}")

    meta = json.loads((book_dir / "shadow_meta.json").read_text(encoding="utf8"))
    prev_eq = float(vrep["latest_equity"])
    chain_p = book_dir / "shadow_chain.jsonl"
    raw_lines = [ln for ln in chain_p.read_text(encoding="utf8").splitlines() if ln.strip()]
    prev_peak = float(meta["initial_capital"])
    for ln in raw_lines:
        prev_peak = max(prev_peak, float(json.loads(ln)["equity"]))

    eq = prev_eq * (1.0 + float(period_return))
    peak = max(prev_peak, eq)
    dd = eq / peak - 1.0

    payload: dict[str, object] = {
        "seq": int(vrep["entries"]) + 1,
        "prev_entry_sha256": str(vrep["latest_hash"]),
        "as_of_date": str(as_of_date),
        "recorded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "period_return": float(period_return),
        "equity": float(eq),
        "peak_equity": float(peak),
        "drawdown": float(dd),
        "weights": {str(k): float(v) for k, v in sorted(weights.items())},
        "turnover": float(turnover),
        "costs_bps": float(costs_bps),
        "data_sha256": str(data_sha256),
        "note": str(note),
    }
    entry = dict(payload)
    entry["entry_sha256"] = _entry_digest(payload)

    with chain_p.open("a", encoding="utf8") as fh:
        fh.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")
    return entry


def build_shadow_report(book_dir: Path) -> tuple[Path, Path, Path, dict[str, object]]:
    """Verify hash chain and export JSON, Markdown & zero-external-link dark HTML shadow dashboard."""
    vrep = verify_shadow_chain(book_dir, check_config_lock=True)
    meta = json.loads((book_dir / "shadow_meta.json").read_text(encoding="utf8")) if (book_dir / "shadow_meta.json").exists() else {}
    chain_p = book_dir / "shadow_chain.jsonl"
    rows = [json.loads(ln) for ln in chain_p.read_text(encoding="utf8").splitlines() if ln.strip()] if chain_p.exists() else []

    init_cap = float(meta.get("initial_capital", 1.0))
    if rows:
        rets = np.array([float(r["period_return"]) for r in rows], dtype=float)
        eqs = np.array([float(r["equity"]) / init_cap for r in rows], dtype=float)
        dds = np.array([float(r["drawdown"]) for r in rows], dtype=float)
        cum_ret = float(eqs[-1] - 1.0)
        n_obs = len(rets)
        n_yr = max(n_obs / 252.0, 1e-9)
        ann = float(eqs[-1] ** (1.0 / n_yr) - 1.0) if eqs[-1] > 0.0 else -1.0
        sd = float(np.std(rets, ddof=1)) if n_obs > 1 else 0.0
        sr = float(np.mean(rets) / sd * sqrt(252.0)) if sd > 1e-12 else 0.0
        max_dd = float(np.min(dds))
        win_rate = float(np.mean(rets > 0.0))
        tot_turn = float(sum(float(r.get("turnover", 0.0)) for r in rows))
        eq_ser = pd.Series(eqs, name=str(meta.get("strategy_name", "shadow")))
        dd_ser = pd.Series(dds, name=str(meta.get("strategy_name", "shadow")))
    else:
        cum_ret = ann = sr = max_dd = win_rate = tot_turn = 0.0
        n_obs = 0
        eq_ser = pd.Series(dtype=float)
        dd_ser = pd.Series(dtype=float)

    report: dict[str, object] = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "strategy_name": str(meta.get("strategy_name", "—")),
        "mode": str(meta.get("mode", "—")),
        "chain_valid": bool(vrep["valid"]),
        "chain_errors": list(vrep["errors"]),  # type: ignore[arg-type]
        "entries": n_obs,
        "latest_date": vrep["latest_date"],
        "latest_hash": vrep["latest_hash"],
        "initial_capital": init_cap,
        "latest_equity": float(vrep["latest_equity"]),
        "cum_return": cum_ret,
        "annual_return": ann,
        "sharpe": sr,
        "max_dd": max_dd,
        "win_rate": win_rate,
        "total_turnover": tot_turn,
    }

    jp = book_dir / "shadow_report.json"
    mp = book_dir / "shadow_report.md"
    hp = book_dir / "shadow_dashboard.html"
    jp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")

    md_lines = [
        f"# TS3 前向影子盘报告 · `{report['strategy_name']}`",
        "",
        f"> 生成时间：`{report['generated_utc']}` ｜ 哈希链校验：**`{'VALID' if report['chain_valid'] else 'TAMPERED'}`** ｜ 记录条数：`{n_obs}`",
        f"> 最新日期：`{report['latest_date']}` ｜ 链尾哈希：`{str(report['latest_hash'])[:16]}...`",
        "",
        f"- 累计收益：`{cum_ret * 100:+.2f}%` ｜ 最大回撤：`{max_dd * 100:.2f}%` ｜ 胜率：`{win_rate * 100:.1f}%` ｜ 累计换手：`{tot_turn:.3f}`",
        "",
    ]
    if report["chain_errors"]:
        md_lines.extend(["## 哈希链异常", *[f"- {e}" for e in list(report["chain_errors"])]])  # type: ignore[arg-type]
    mp.write_text("\n".join(md_lines), encoding="utf8")

    eq_svg = _svg_equity_chart({str(report["strategy_name"]): eq_ser}) if len(eq_ser) >= 2 else ""
    dd_svg = _svg_drawdown_chart({str(report["strategy_name"]): dd_ser}) if len(dd_ser) >= 2 else ""
    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8" />
<title>TS3 前向影子盘 · {escape(str(report['strategy_name']))}</title>
<style>
body{{margin:0;padding:24px;background:#0b1120;color:#e2e8f0;font:13.5px/1.6 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}}
.wrap{{max-width:1100px;margin:0 auto}}.panel{{background:#111827;border:1px solid #334155;border-radius:10px;padding:16px;margin-bottom:16px}}
code{{background:#1e293b;padding:2px 6px;border-radius:4px}}
</style></head><body><div class="wrap">
<h1>TS3 前向影子盘 · <code>{escape(str(report['strategy_name']))}</code></h1>
<div class="panel">哈希链状态：<b>{'VALID' if report['chain_valid'] else 'TAMPERED'}</b> ｜ 条数：{n_obs} ｜ 累计收益：{cum_ret * 100:+.2f}% ｜ 最大回撤：{max_dd * 100:.2f}% ｜ 链尾：<code>{escape(str(report['latest_hash'])[:16])}...</code></div>
<div class="panel">{eq_svg}{dd_svg}</div>
</div></body></html>"""
    hp.write_text(html, encoding="utf8")
    return jp, mp, hp, report
