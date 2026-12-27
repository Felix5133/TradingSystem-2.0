"""Flagship monthly return heatmap calendar & underwater recovery diagnostics (`ts2.cli calendar-report`).

Aggregates SHA256-verified daily ledgers across TS2's 4 flagship sleeves (Track A Long, Track A Neutral 20M,
Track B Crypto Core, Cross-Track HRP 1x) into a zero-external-link dark HTML calendar, Markdown, and JSON report.
"""
from __future__ import annotations

from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DEPLOYABLE, HOLDOUT_PROMOTED, DataPaths
from ..data.ashare import verify_experiment_file
from ..desk.portal import discover_audited_runs

_MONTH_COLS: tuple[str, ...] = tuple(f"M{m:02d}" for m in range(1, 13))


def build_monthly_return_calendar(daily_returns: pd.Series) -> tuple[pd.DataFrame, dict[str, object]]:
    """Build a year-by-month compounded return calendar table and underwater recovery diagnostics."""
    if not isinstance(daily_returns.index, pd.DatetimeIndex):
        raise TypeError("daily_returns must have a DatetimeIndex")
    s = daily_returns.dropna().astype(float).sort_index()
    if s.empty:
        raise ValueError("daily_returns cannot be empty")

    # Compute underwater episode durations strictly in trading sessions
    wealth = np.cumprod(1.0 + s.to_numpy(dtype=float))
    peak = wealth[0]
    cur_uw = 0
    max_uw = 0
    recovered_durations: list[int] = []
    max_dd = 0.0

    for w in wealth:
        if w >= peak - 1e-15:
            if cur_uw > 0:
                recovered_durations.append(cur_uw)
            peak = max(peak, w)
            cur_uw = 0
        else:
            cur_uw += 1
            max_uw = max(max_uw, cur_uw)
            dd = w / peak - 1.0
            if dd < max_dd:
                max_dd = float(dd)

    avg_rec = float(np.mean(recovered_durations)) if recovered_durations else 0.0

    # Monthly compounding
    ym = pd.DataFrame({"ret": s.to_numpy(dtype=float)}, index=s.index)
    ym["year"] = ym.index.year
    ym["month"] = ym.index.month

    monthly_s = ym.groupby(["year", "month"])["ret"].apply(lambda x: float(np.prod(1.0 + x.to_numpy(dtype=float)) - 1.0))
    years = sorted(ym["year"].unique().tolist())

    rows: list[dict[str, object]] = []
    for y in years:
        row: dict[str, object] = {"year": int(y)}
        y_rets = ym.loc[ym["year"] == y, "ret"].to_numpy(dtype=float)
        y_w = np.cumprod(1.0 + y_rets)
        y_pk = np.maximum.accumulate(np.maximum(y_w, 1.0))
        y_dd = float(np.min(y_w / y_pk - 1.0))
        wins = 0
        tot_m = 0
        for m in range(1, 13):
            col = f"M{m:02d}"
            if (y, m) in monthly_s.index:
                val = float(monthly_s.loc[(y, m)])
                row[col] = val
                tot_m += 1
                if val > 0.0:
                    wins += 1
            else:
                row[col] = np.nan
        row["YTD"] = float(np.prod(1.0 + y_rets) - 1.0)
        row["MaxDD"] = y_dd
        row["WinMonths"] = wins
        row["TotalMonths"] = tot_m
        rows.append(row)

    cal_df = pd.DataFrame(rows, columns=["year", *_MONTH_COLS, "YTD", "MaxDD", "WinMonths", "TotalMonths"])

    best_idx = monthly_s.idxmax()
    worst_idx = monthly_s.idxmin()
    stats: dict[str, object] = {
        "start_date": str(s.index[0].date()),
        "end_date": str(s.index[-1].date()),
        "total_days": int(len(s)),
        "total_months": int(len(monthly_s)),
        "monthly_win_rate": float((monthly_s > 0.0).mean()),
        "max_drawdown": float(max_dd),
        "max_underwater_days": int(max_uw),
        "current_underwater_days": int(cur_uw),
        "recovered_episodes": int(len(recovered_durations)),
        "avg_recovery_days": round(avg_rec, 1),
        "best_month": f"{int(best_idx[0])}-{int(best_idx[1]):02d}: {float(monthly_s.loc[best_idx]) * 100:+.2f}%",
        "worst_month": f"{int(worst_idx[0])}-{int(worst_idx[1]):02d}: {float(monthly_s.loc[worst_idx]) * 100:+.2f}%",
    }
    return cal_df, stats


def _find_latest_run(runs: list[dict[str, object]], *, tracks: tuple[str, ...], versions: tuple[str, ...] = ()) -> dict[str, object] | None:
    for r in runs:
        if str(r.get("track", "")) in tracks or (versions and str(r.get("version", "")) in versions):
            return r
    return None


def _load_daily_series(exp_dir: Path, strategy: str, *, is_unix_time: bool = False, skip_warmup: int = 0) -> pd.Series | None:
    if not (exp_dir / "daily.parquet").exists():
        return None
    df = pd.read_parquet(verify_experiment_file(exp_dir, "daily.parquet"))
    sub = df[df["strategy"] == strategy].copy()
    if sub.empty:
        return None
    if is_unix_time:
        sub["day"] = pd.to_datetime(sub["time"], unit="s", utc=True).dt.tz_localize(None).dt.normalize()
        s = sub.groupby("day")["returns"].apply(lambda x: float(np.prod(1.0 + x.to_numpy(dtype=float)) - 1.0)).sort_index()
    else:
        sub["day"] = pd.to_datetime(sub["date"]).dt.normalize()
        sub = sub.sort_values("day")
        s = pd.Series(sub["returns"].to_numpy(dtype=float), index=pd.DatetimeIndex(sub["day"]))
    if skip_warmup > 0 and len(s) > skip_warmup + 5:
        s = s.iloc[skip_warmup:]
    return s


def _cell_heat_style(val: float | None) -> str:
    if val is None or not np.isfinite(val):
        return "color:#64748b"
    mag = min(abs(val) / 0.08, 1.0)
    alpha = 0.14 + 0.56 * mag
    if val >= 0.0:
        return f"background:rgba(16,185,129,{alpha:.2f});color:#ecfdf5"
    return f"background:rgba(244,63,94,{alpha:.2f});color:#fff1f2"


def _fmt_pct_or_dash(val: object) -> str:
    try:
        x = float(val)  # type: ignore[arg-type]
        if np.isfinite(x):
            return f"{x * 100:+.2f}%"
    except (TypeError, ValueError):
        pass
    return "—"


def _render_calendar_markdown(payload: dict[str, object]) -> str:
    lines = [
        "# 交易系统 2.0（TS2）四大旗舰月度收益热力日历与水下恢复诊断",
        "",
        f"> 生成时间：`{payload['generated_utc']}` ｜ `deployable={payload['deployable']}`，`holdout_promoted={payload['holdout_promoted']}`",
        "",
        "## 1. 水下恢复周期与月度胜率汇总",
        "",
        "| 旗舰策略 | 实验 ID | 区间 | 月数 | 月胜率 | 最大回撤 | 最长水下 (日) | 平均恢复 (日) | 当前水下 (日) | 最佳月 | 最差月 |",
        "| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    entries = list(payload.get("entries") or [])
    for e in entries:
        st = dict(e["stats"])
        lines.append(
            f"| {e['label']} | `{e['experiment_id']}` | `{st['start_date']}..{st['end_date']}` | "
            f"{st['total_months']} | {float(st['monthly_win_rate']) * 100:.1f}% | {float(st['max_drawdown']) * 100:.2f}% | "
            f"{st['max_underwater_days']} | {float(st['avg_recovery_days']):.1f} | {st['current_underwater_days']} | "
            f"{st['best_month']} | {st['worst_month']} |"
        )
    lines.append("")

    for e in entries:
        lines.append(f"## {e['label']}")
        lines.append("")
        hdr = "| 年份 | " + " | ".join(f"{m:02d}" for m in range(1, 13)) + " | YTD | MaxDD |"
        sep = "| :---: | " + " | ".join("---:" for _ in range(12)) + " | ---: | ---: |"
        lines.append(hdr)
        lines.append(sep)
        for r in list(e["calendar_rows"]):
            cells = [_fmt_pct_or_dash(r.get(c)) for c in _MONTH_COLS]
            lines.append(
                f"| **{int(r['year'])}** | " + " | ".join(cells) +
                f" | **{_fmt_pct_or_dash(r.get('YTD'))}** | {float(r['MaxDD']) * 100:.2f}% |"
            )
        lines.append("")
    return "\n".join(lines)


def _render_calendar_html(payload: dict[str, object]) -> str:
    entries = list(payload.get("entries") or [])
    sum_rows = []
    for e in entries:
        st = dict(e["stats"])
        sum_rows.append(
            f"<tr><td>{escape(str(e['label']))}</td><td><code>{escape(str(e['experiment_id']))}</code></td>"
            f"<td>{escape(str(st['start_date']))}..{escape(str(st['end_date']))}</td>"
            f"<td>{st['total_months']}</td><td>{float(st['monthly_win_rate']) * 100:.1f}%</td>"
            f"<td>{float(st['max_drawdown']) * 100:.2f}%</td><td>{st['max_underwater_days']}</td>"
            f"<td>{float(st['avg_recovery_days']):.1f}</td><td>{st['current_underwater_days']}</td>"
            f"<td>{escape(str(st['best_month']))}</td><td>{escape(str(st['worst_month']))}</td></tr>"
        )

    cal_blocks = []
    m_hdr = "".join(f"<th>{m:02d}</th>" for m in range(1, 13))
    for e in entries:
        body_rows = []
        for r in list(e["calendar_rows"]):
            tds = []
            for c in _MONTH_COLS:
                v = r.get(c)
                vf = float(v) if (v is not None and pd.notna(v)) else None
                tds.append(f"<td style='{_cell_heat_style(vf)}'>{_fmt_pct_or_dash(vf)}</td>")
            ytd_v = float(r["YTD"]) if pd.notna(r["YTD"]) else None
            dd_s = f"{float(r['MaxDD']) * 100:.2f}%"
            body_rows.append(
                f"<tr><td><strong>{int(r['year'])}</strong></td>{''.join(tds)}"
                f"<td style='{_cell_heat_style(ytd_v)};font-weight:700'>{_fmt_pct_or_dash(ytd_v)}</td>"
                f"<td>{dd_s}</td></tr>"
            )
        cal_blocks.append(
            f"<div class='panel'><h2>{escape(str(e['label']))}</h2>"
            f"<table><thead><tr><th>年份</th>{m_hdr}<th>YTD</th><th>MaxDD</th></tr></thead>"
            f"<tbody>{''.join(body_rows)}</tbody></table></div>"
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8" />
<title>TS2 · 四大旗舰月度收益热力日历与水下恢复诊断</title>
<style>
:root{{--bg:#0b1120;--panel:#111827;--border:#334155;--text:#e2e8f0;--muted:#94a3b8;--accent:#38bdf8}}
body{{margin:0;padding:24px;background:var(--bg);color:var(--text);font:13px/1.6 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}}
.wrap{{max-width:1360px;margin:0 auto}}h1{{margin:0 0 6px;font-size:23px}}h2{{margin:0 0 10px;font-size:15.5px;color:var(--accent)}}
.sub{{color:var(--muted);font-size:12.5px;margin-bottom:18px}}
.panel{{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:15px;margin-bottom:16px;overflow-x:auto}}
table{{border-collapse:collapse;width:100%;font-size:12.5px;white-space:nowrap}}
th,td{{border:1px solid #1e293b;padding:7px 8px;text-align:right}}
th{{background:#0f172a;color:#cbd5e1;text-align:center}}td:first-child{{text-align:left}}
code{{background:#1e293b;padding:2px 6px;border-radius:4px}}
</style></head><body><div class="wrap">
<h1>交易系统 2.0（TS2）· 四大旗舰月度收益热力日历与水下恢复诊断</h1>
<div class="sub">生成时间：{escape(str(payload['generated_utc']))} ｜ 离线只读审计（<code>deployable=False</code>，<code>holdout_promoted=False</code>，零外链）</div>
<div class="panel"><h2>1. 水下恢复周期与月度胜率汇总</h2>
<table><thead><tr><th>旗舰策略</th><th>实验 ID</th><th>区间</th><th>月数</th><th>月胜率</th><th>最大回撤</th><th>最长水下(日)</th><th>平均恢复(日)</th><th>当前水下(日)</th><th>最佳月</th><th>最差月</th></tr></thead>
<tbody>{''.join(sum_rows)}</tbody></table></div>
{''.join(cal_blocks)}
</div></body></html>"""


def export_monthly_calendar_report(
    *,
    output_dir: Path | None = None,
    paths: DataPaths | None = None,
) -> tuple[Path, Path, Path, dict[str, object]]:
    """Export JSON, Markdown, and zero-external-link dark HTML monthly return heatmap calendar."""
    if DEPLOYABLE is not False or HOLDOUT_PROMOTED is not False:
        raise ValueError("offline safety invariants violated")

    paths = paths or DataPaths()
    runs = discover_audited_runs(paths.experiments_root) if paths.experiments_root.exists() else []

    specs = [
        (
            "track_a_long",
            "赛道 A · 四档正交多因子纯多头 (all4_long)",
            ("equities_2_0",),
            ("ts2_equities_v20",),
            "combo/all4_long",
            False,
            0,
        ),
        (
            "track_a_neutral_20m",
            "赛道 A · 2000万税后离散 IC+IM 中性 (equal_rf_cash)",
            ("equities_neutral_enhancement_2_5", "equities_neutral_enhance_2_5"),
            ("ts2_neutral_enhancement_v25", "ts2_neutral_enhance_v25"),
            "neutral/equal_rf_cash",
            False,
            0,
        ),
        (
            "track_b_crypto_core",
            "赛道 B · BTC+ETH 4H 趋势套利核心 (vol_adaptive_core 1x)",
            ("intraday_4h_plateau_and_multi_crypto_robustness_2_3",),
            ("ts2_intraday_robustness_v23",),
            "MULTI/4h/vol_adaptive_core/cost_1x",
            True,
            0,
        ),
        (
            "cross_track_hrp_1x",
            "跨赛道 · 税后实盘风险网关 (prod_gate/hrp/cost_1x)",
            ("cross_track_post_tax_production_risk_gate_2_8",),
            ("ts2_production_gate_v28",),
            "prod_gate/hrp/cost_1x",
            False,
            60,
        ),
    ]

    entries: list[dict[str, object]] = []
    for key, label, trks, vers, strat, is_unix, skip_w in specs:
        r = _find_latest_run(runs, tracks=trks, versions=vers)
        if r is None:
            continue
        ser = _load_daily_series(Path(str(r["path"])), strat, is_unix_time=is_unix, skip_warmup=skip_w)
        if ser is None or ser.empty:
            continue
        cal_df, stats = build_monthly_return_calendar(ser)
        cal_records = [
            {k: (None if (isinstance(v, float) and not np.isfinite(v)) else v) for k, v in rec.items()}
            for rec in cal_df.to_dict(orient="records")
        ]
        entries.append(
            dict(
                key=key,
                label=label,
                experiment_id=str(r["id"])[:8],
                strategy=strat,
                stats=stats,
                calendar_rows=cal_records,
            )
        )

    payload: dict[str, object] = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "deployable": DEPLOYABLE,
        "holdout_promoted": HOLDOUT_PROMOTED,
        "strategies_included": len(entries),
        "entries": entries,
    }

    out_root = output_dir or (paths.paper_root / "ops")
    out_root.mkdir(parents=True, exist_ok=True)
    jp = out_root / "ts2_monthly_calendar.json"
    mp = out_root / "ts2_monthly_calendar.md"
    hp = out_root / "ts2_monthly_calendar.html"
    jp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf8")
    mp.write_text(_render_calendar_markdown(payload), encoding="utf8")
    hp.write_text(_render_calendar_html(payload), encoding="utf8")
    return jp, mp, hp, payload


__all__ = [
    "build_monthly_return_calendar",
    "export_monthly_calendar_report",
]
