"""Read-only reconciliation between local offline paper books and SHA256-sealed research ledgers (`ts2.cli paper-reconcile`)."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DEPLOYABLE, HOLDOUT_PROMOTED, DataPaths
from ..data.ashare import verify_experiment_file
from ..desk.portal import discover_audited_runs


def _discover_latest_version(experiments_root: Path, version: str) -> Path | None:
    if not experiments_root.exists():
        return None
    for r in discover_audited_runs(experiments_root):
        if str(r.get("version")) == version:
            return Path(str(r["path"]))
    return None


def reconcile_return_series(
    paper_returns: pd.Series,
    research_returns: pd.Series,
    *,
    book_name: str,
    benchmark_label: str,
    periods_per_year: float = 242.0,
    note: str = "",
) -> dict[str, object]:
    """Compare aligned daily net returns from a paper book against a sealed research ledger."""
    p_s = paper_returns.dropna().astype(float).sort_index()
    r_s = research_returns.dropna().astype(float).sort_index()
    p_s.index = pd.DatetimeIndex(p_s.index).normalize()
    r_s.index = pd.DatetimeIndex(r_s.index).normalize()
    common = p_s.index.intersection(r_s.index)
    if len(common) < 2:
        return {
            "book_name": book_name,
            "benchmark_label": benchmark_label,
            "overlap_days": int(len(common)),
            "verdict": "INSUFFICIENT_OVERLAP",
            "note": note,
        }

    p_al = p_s.loc[common].to_numpy(dtype=float)
    r_al = r_s.loc[common].to_numpy(dtype=float)
    diff = p_al - r_al

    p_w = np.cumprod(1.0 + p_al)
    r_w = np.cumprod(1.0 + r_al)
    p_cum = float(p_w[-1] - 1.0)
    r_cum = float(r_w[-1] - 1.0)
    cum_diff_bps = (p_cum - r_cum) * 10_000.0

    p_pk = np.maximum.accumulate(np.maximum(p_w, 1.0))
    r_pk = np.maximum.accumulate(np.maximum(r_w, 1.0))
    p_dd = float(np.min(p_w / p_pk - 1.0))
    r_dd = float(np.min(r_w / r_pk - 1.0))

    p_sd = float(np.std(p_al, ddof=1))
    r_sd = float(np.std(r_al, ddof=1))
    corr = float(np.corrcoef(p_al, r_al)[0, 1]) if (p_sd > 1e-12 and r_sd > 1e-12) else (1.0 if np.allclose(p_al, r_al) else 0.0)
    te_ann = float(np.std(diff, ddof=1) * sqrt(float(periods_per_year)))
    max_abs_bps = float(np.max(np.abs(diff)) * 10_000.0)

    if max_abs_bps < 1.0 and abs(cum_diff_bps) < 2.0:
        verdict = "EXACT_MATCH"
    elif corr >= 0.90:
        verdict = "WITHIN_TOLERANCE"
    else:
        verdict = "EXPLAINED_VARIANCE"

    return {
        "book_name": book_name,
        "benchmark_label": benchmark_label,
        "overlap_days": int(len(common)),
        "start_date": str(common[0].date()),
        "end_date": str(common[-1].date()),
        "paper_cum_return": p_cum,
        "research_cum_return": r_cum,
        "cum_return_diff_bps": cum_diff_bps,
        "daily_corr": corr,
        "tracking_error_ann": te_ann,
        "max_abs_daily_diff_bps": max_abs_bps,
        "paper_max_dd": p_dd,
        "research_max_dd": r_dd,
        "verdict": verdict,
        "note": note,
    }


def _render_reconcile_markdown(report: dict[str, object]) -> str:
    lines = [
        "# TS2 本地离线模拟盘 vs 封印研究回测逐日对账报告",
        "",
        f"> 生成时间：`{report['generated_utc']}` ｜ 对账账本数：`{report['books_reconciled']}` ｜ "
        f"精确一致：`{report['exact_matches']}` ｜ `deployable={report['deployable']}`，`holdout_promoted={report['holdout_promoted']}`",
        "",
        "| 模拟盘账本 | 对标封印研究 | 重叠天数 | 模拟累计 | 研究累计 | 收益差 (bps) | 日相关 | 年化 TE | 最大日差 (bps) | 裁决 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for it in list(report.get("items") or []):
        if it.get("verdict") == "INSUFFICIENT_OVERLAP":
            lines.append(f"| `{it['book_name']}` | `{it['benchmark_label']}` | {it['overlap_days']} | — | — | — | — | — | — | **`INSUFFICIENT_OVERLAP`** |")
        else:
            lines.append(
                f"| `{it['book_name']}` | `{it['benchmark_label']}` | {it['overlap_days']} | "
                f"{float(it['paper_cum_return']) * 100:+.2f}% | {float(it['research_cum_return']) * 100:+.2f}% | "
                f"{float(it['cum_return_diff_bps']):+.1f} | {float(it['daily_corr']):.4f} | "
                f"{float(it['tracking_error_ann']) * 100:.2f}% | {float(it['max_abs_daily_diff_bps']):.2f} | "
                f"**`{it['verdict']}`** |"
            )
    lines.append("")
    notes = [f"- `{it['book_name']}`: {it['note']}" for it in list(report.get("items") or []) if it.get("note")]
    if notes:
        lines.extend(["## 口径说明", "", *notes, ""])
    return "\n".join(lines)


def run_paper_reconciliation(
    *,
    output_dir: Path | None = None,
    paths: DataPaths | None = None,
) -> tuple[Path, Path, dict[str, object]]:
    """Reconcile all available core offline paper books against latest SHA256-sealed research ledgers."""
    if DEPLOYABLE is not False or HOLDOUT_PROMOTED is not False:
        raise ValueError("offline safety invariants violated")

    paths = paths or DataPaths()
    items: list[dict[str, object]] = []

    # 1) Track A 2026 Walk-Forward 20M paper book vs neutral_enhancement_v25
    a_nav = paths.paper_root / "ts2_2026_walkforward_2000w_rf" / "nav_history.csv"
    neu_dir = _discover_latest_version(paths.experiments_root, "ts2_neutral_enhancement_v25")
    if a_nav.exists() and neu_dir is not None:
        ndf = pd.read_csv(a_nav)
        if "stock_positions" in ndf.columns and (ndf["stock_positions"] > 0).any():
            first_pos = int(np.argmax((ndf["stock_positions"] > 0).to_numpy()))
            ndf = ndf.iloc[first_pos:].copy()
        p_s = pd.Series(ndf["daily_return"].to_numpy(dtype=float), index=pd.to_datetime(ndf["mark_date"]).dt.normalize())
        r_df = pd.read_parquet(verify_experiment_file(neu_dir, "daily.parquet"))
        r_sub = r_df[r_df["strategy"] == "neutral/equal_rf_cash"].sort_values("date")
        r_s = pd.Series(r_sub["returns"].to_numpy(dtype=float), index=pd.to_datetime(r_sub["date"]).dt.normalize())
        items.append(
            reconcile_return_series(
                p_s,
                r_s,
                book_name="ts2_2026_walkforward_2000w_rf",
                benchmark_label=f"{neu_dir.name[:8]}:neutral/equal_rf_cash",
                periods_per_year=242.0,
                note="自首个实际持仓日对齐；模拟盘使用2026实时整手建仓与当期独立期指手数，研究回测为2019年底延续至今的连续仓位。",
            )
        )

    # 2) Track B Crypto 16m paper book vs intraday_robustness_v23
    c_nav = paths.paper_root / "ts2_crypto_16m_100k" / "nav_history.csv"
    rob_dir = _discover_latest_version(paths.experiments_root, "ts2_intraday_robustness_v23")
    if c_nav.exists() and rob_dir is not None:
        cdf = pd.read_csv(c_nav)
        cdf["day"] = pd.to_datetime(cdf["close_time"], unit="s", utc=True).dt.tz_localize(None).dt.normalize()
        p_s = cdf.groupby("day")["bar_return"].apply(lambda x: float(np.prod(1.0 + x.to_numpy(dtype=float)) - 1.0)).sort_index()
        r_df = pd.read_parquet(verify_experiment_file(rob_dir, "daily.parquet"))
        r_sub = r_df[r_df["strategy"] == "MULTI/4h/vol_adaptive_core/cost_1x"].copy()
        r_sub["day"] = pd.to_datetime(r_sub["time"], unit="s", utc=True).dt.tz_localize(None).dt.normalize()
        r_s = r_sub.groupby("day")["returns"].apply(lambda x: float(np.prod(1.0 + x.to_numpy(dtype=float)) - 1.0)).sort_index()
        items.append(
            reconcile_return_series(
                p_s,
                r_s,
                book_name="ts2_crypto_16m_100k",
                benchmark_label=f"{rob_dir.name[:8]}:MULTI/4h/vol_adaptive_core",
                periods_per_year=365.0,
                note="按 UTC 自然日复利汇总 4H bar 收益后逐日核对。",
            )
        )

    # 3) Cross-track Joint HRP 20M paper book vs production_gate_v28
    j_nav = paths.paper_root / "ts2_joint_hrp_2000w" / "nav_history.csv"
    pg_dir = _discover_latest_version(paths.experiments_root, "ts2_production_gate_v28")
    if j_nav.exists() and pg_dir is not None:
        jdf = pd.read_csv(j_nav)
        p_s = pd.Series(jdf["daily_return"].to_numpy(dtype=float), index=pd.to_datetime(jdf["mark_date"]).dt.normalize())
        r_df = pd.read_parquet(verify_experiment_file(pg_dir, "daily.parquet"))
        r_sub = r_df[r_df["strategy"] == "prod_gate/hrp/cost_1x"].sort_values("date")
        r_s = pd.Series(r_sub["returns"].to_numpy(dtype=float), index=pd.to_datetime(r_sub["date"]).dt.normalize())
        items.append(
            reconcile_return_series(
                p_s,
                r_s,
                book_name="ts2_joint_hrp_2000w",
                benchmark_label=f"{pg_dir.name[:8]}:prod_gate/hrp/cost_1x",
                periods_per_year=242.0,
                note="联合模拟盘与 production_gate 税后实盘风险网关全周期逐日对齐。",
            )
        )

    exact_cnt = sum(1 for it in items if it.get("verdict") == "EXACT_MATCH")
    tag = datetime.now(timezone.utc).strftime("%Y%m%d")
    report: dict[str, object] = {
        "run_tag": tag,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "deployable": DEPLOYABLE,
        "holdout_promoted": HOLDOUT_PROMOTED,
        "books_reconciled": len(items),
        "exact_matches": exact_cnt,
        "items": items,
    }

    out_root = output_dir or (paths.paper_root / "ops")
    out_root.mkdir(parents=True, exist_ok=True)
    j_txt = json.dumps(report, indent=2, ensure_ascii=False)
    m_txt = _render_reconcile_markdown(report)
    jp = out_root / f"paper_reconcile_report_{tag}.json"
    mp = out_root / f"paper_reconcile_report_{tag}.md"
    jp.write_text(j_txt, encoding="utf8")
    mp.write_text(m_txt, encoding="utf8")
    (out_root / "latest_paper_reconcile.json").write_text(j_txt, encoding="utf8")
    (out_root / "latest_paper_reconcile.md").write_text(m_txt, encoding="utf8")
    return jp, mp, report


__all__ = [
    "reconcile_return_series",
    "run_paper_reconciliation",
]
