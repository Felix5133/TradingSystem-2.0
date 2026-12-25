"""Zero-external-link dark HTML dashboards & unified research portal for TS2."""
from __future__ import annotations

from datetime import datetime, timezone
from html import escape
import json
import math
from pathlib import Path

import pandas as pd

from ..config import DataPaths


def _fmt_pct(val: object) -> str:
    try:
        x = float(val)  # type: ignore[arg-type]
        return f"{x * 100:+.2f}%" if math.isfinite(x) else "—"
    except (TypeError, ValueError):
        return "—"


def _fmt_num(val: object, digits: int = 3) -> str:
    try:
        x = float(val)  # type: ignore[arg-type]
        return f"{x:.{digits}f}" if math.isfinite(x) else "—"
    except (TypeError, ValueError):
        return "—"


def _svg_equity_chart(series_map: dict[str, pd.Series], width: int = 920, height: int = 280) -> str:
    """Render zero-dependency inline SVG equity curves."""
    palette = ["#38bdf8", "#34d399", "#f59e0b", "#a78bfa", "#f472b6", "#fb7185"]
    valid = {k: s.dropna() for k, s in series_map.items() if len(s.dropna()) >= 2}
    if not valid:
        return ""

    all_vals = [float(v) for s in valid.values() for v in s.to_numpy()]
    y_min, y_max = min(all_vals), max(all_vals)
    if math.isclose(y_min, y_max):
        y_max = y_min + 0.01
    pad_l, pad_r, pad_t, pad_b = 54, 24, 20, 32
    w_plot = width - pad_l - pad_r
    h_plot = height - pad_t - pad_b

    paths_svg = []
    legend_svg = []
    for idx, (name, ser) in enumerate(valid.items()):
        color = palette[idx % len(palette)]
        vals = ser.to_numpy(dtype=float)
        # Downsample to <= 300 points for crisp lightweight SVG
        step = max(1, len(vals) // 300)
        pts_v = vals[::step]
        if pts_v[-1] != vals[-1]:
            pts_v = list(pts_v) + [vals[-1]]
        n = len(pts_v)
        coords = []
        for j, v in enumerate(pts_v):
            x = pad_l + (j / max(n - 1, 1)) * w_plot
            y = pad_t + (1.0 - (v - y_min) / (y_max - y_min)) * h_plot
            coords.append(f"{x:.1f},{y:.1f}")
        paths_svg.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{" ".join(coords)}" />'
        )
        lx = pad_l + (idx % 3) * 290
        ly = height - 8 if idx >= 3 else 14
        legend_svg.append(
            f'<text x="{lx}" y="{ly}" fill="{color}" font-size="11.5" font-weight="600">● {escape(name)} ({pts_v[-1]:.3f})</text>'
        )

    return (
        f'<svg viewBox="0 0 {width} {height}" style="width:100%;max-width:{width}px;background:#0f172a;border:1px solid #334155;border-radius:8px">'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + h_plot}" stroke="#334155" />'
        f'<line x1="{pad_l}" y1="{pad_t + h_plot}" x2="{pad_l + w_plot}" y2="{pad_t + h_plot}" stroke="#334155" />'
        f'<text x="6" y="{pad_t + 10}" fill="#94a3b8" font-size="11">{y_max:.2f}</text>'
        f'<text x="6" y="{pad_t + h_plot}" fill="#94a3b8" font-size="11">{y_min:.2f}</text>'
        + "".join(paths_svg)
        + "".join(legend_svg)
        + "</svg>"
    )


def _svg_drawdown_chart(dd_map: dict[str, pd.Series], width: int = 920, height: int = 210) -> str:
    """Render zero-dependency inline SVG underwater drawdown curves (<= 0%)."""
    palette = ["#38bdf8", "#34d399", "#f59e0b", "#a78bfa", "#f472b6", "#fb7185"]
    valid = {k: s.dropna().clip(upper=0.0) for k, s in dd_map.items() if len(s.dropna()) >= 2}
    if not valid:
        return ""

    min_dd = min(float(s.min()) for s in valid.values())
    y_min = min(min_dd * 1.05, -0.01)
    y_max = 0.0
    pad_l, pad_r, pad_t, pad_b = 58, 24, 18, 30
    w_plot = width - pad_l - pad_r
    h_plot = height - pad_t - pad_b

    paths_svg = []
    legend_svg = []
    for idx, (name, ser) in enumerate(valid.items()):
        color = palette[idx % len(palette)]
        vals = ser.to_numpy(dtype=float)
        worst = float(vals.min())
        step = max(1, len(vals) // 300)
        pts_v = vals[::step]
        if pts_v[-1] != vals[-1]:
            pts_v = list(pts_v) + [vals[-1]]
        n = len(pts_v)
        coords = []
        for j, v in enumerate(pts_v):
            x = pad_l + (j / max(n - 1, 1)) * w_plot
            y = pad_t + (1.0 - (v - y_min) / (y_max - y_min)) * h_plot
            coords.append(f"{x:.1f},{y:.1f}")
        paths_svg.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="1.8" points="{" ".join(coords)}" />'
        )
        lx = pad_l + (idx % 3) * 290
        ly = height - 8 if idx >= 3 else 13
        legend_svg.append(
            f'<text x="{lx}" y="{ly}" fill="{color}" font-size="11" font-weight="600">● {escape(name)} (MaxDD {worst * 100:.2f}%)</text>'
        )

    return (
        f'<svg viewBox="0 0 {width} {height}" style="width:100%;max-width:{width}px;background:#0f172a;border:1px solid #334155;border-radius:8px">'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l + w_plot}" y2="{pad_t}" stroke="#475569" stroke-dasharray="4 3" />'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + h_plot}" stroke="#334155" />'
        f'<line x1="{pad_l}" y1="{pad_t + h_plot}" x2="{pad_l + w_plot}" y2="{pad_t + h_plot}" stroke="#334155" />'
        f'<text x="6" y="{pad_t + 10}" fill="#94a3b8" font-size="11">0.0%</text>'
        f'<text x="6" y="{pad_t + h_plot}" fill="#fb7185" font-size="11">{y_min * 100:.1f}%</text>'
        + "".join(paths_svg)
        + "".join(legend_svg)
        + "</svg>"
    )


def _df_to_html_table(df: pd.DataFrame, max_rows: int = 40) -> str:
    if df.empty:
        return "<p>无数据</p>"
    sub = df.head(max_rows)
    head = "".join(f"<th>{escape(str(c))}</th>" for c in sub.columns)
    rows = []
    for _, r in sub.iterrows():
        cells = []
        for col in sub.columns:
            val = r[col]
            if isinstance(val, float):
                if any(k in col for k in ("annual", "net", "drawdown", "return", "win_rate", "tp1_hit_rate")):
                    txt = _fmt_pct(val)
                else:
                    txt = _fmt_num(val, 3)
            else:
                txt = escape(str(val))
            cells.append(f"<td>{txt}</td>")
        rows.append(f"<tr>{''.join(cells)}</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def build_experiment_dashboard(exp_dir: Path) -> Path:
    """Build an offline dark HTML dashboard inside `exp_dir/dashboard.html`."""
    proto = json.loads((exp_dir / "protocol.json").read_text(encoding="utf8"))
    ver = str(proto.get("version", "ts2"))

    chart_svg = ""
    dd_svg = ""
    daily_p = exp_dir / "daily.parquet"
    if daily_p.exists():
        daily = pd.read_parquet(daily_p)
        tcol = "date" if "date" in daily.columns else "time"
        curves: dict[str, pd.Series] = {}
        dd_curves: dict[str, pd.Series] = {}
        for strat, grp in list(daily.groupby("strategy", sort=False))[:6]:
            g = grp.sort_values(tcol)
            eq = g["equity"] / float(g["equity"].iloc[0])
            curves[str(strat)] = eq.reset_index(drop=True)
            if "drawdown" in g.columns:
                dd_curves[str(strat)] = g["drawdown"].astype(float).reset_index(drop=True)
            else:
                dd_curves[str(strat)] = (eq / eq.cummax() - 1.0).reset_index(drop=True)
        chart_svg = _svg_equity_chart(curves)
        dd_svg = _svg_drawdown_chart(dd_curves)

    sections_html = []
    if chart_svg:
        dd_block = f'<div style="margin-top:12px">{dd_svg}</div>' if dd_svg else ""
        sections_html.append(f'<div class="panel"><h2>1. 归一化净值与水下回撤曲线（前 6 条核心路径）</h2>{chart_svg}{dd_block}</div>')

    for idx_s, (fname, title) in enumerate(
        [
            ("summary.csv", "策略阶段业绩汇总"),
            ("ablation_summary.csv", "日内微观结构与价格行为定量消融汇总 (1x vs 2x 摩擦)"),
            ("mtf_execution_summary.csv", "跨周期 4H 趋势信号 + 1H 原生微观回踩 Maker 混合执行消融 (1x vs 2x 摩擦)"),
            ("plateau_grid_summary.csv", "4H 微观门控趋势二维参数高原网格与多币自适应核心 (1x vs 2x 摩擦)"),
            ("regime_breakdown.csv", "16 个月三阶段行情状态子样本分解 (2024H1 / 2024H2 / 2025Q1-04)"),
            ("vif_audit.csv", "横截面正交去共线 VIF 审计表 (目标 VIF < 1.5)"),
            ("ch3_attribution.csv", "中国三因子 (CH-3) Newey-West HAC 阿尔法归因"),
            ("dividend_tax_audit.csv", "A 股 FIFO 差别化股息红利税 (20%/10%/0%) 真实损耗审计"),
            ("hedging_reality_summary.csv", "200万–4000万 200 元/点离散整手 IC/IM 期指 vs 宽基 ETF 融券对冲对比"),
            ("neutral_summary.csv", "税后离散整手跨市值带残差下行波动率动态中性配置与自由现金增强对比"),
            ("multiple_testing_audit.csv", "多重假设检验与过拟合概率审计 (HAC / BY-FDR / DSR / CSCV PBO)"),
            ("capacity_summary.csv", "A 股多市值带真实整手与 1% ADV 流动性排队容量压力测试"),
            ("gate_summary.csv", "跨赛道收缩协方差配置与硬风控网关对比"),
        ],
        start=2,
    ):
        fp = exp_dir / fname
        if fp.exists():
            df = pd.read_csv(fp)
            if fname == "summary.csv" and "phase" in df.columns:
                df = df[df["phase"].isin(["history", "new"])]
            sections_html.append(f'<div class="panel"><h2>{idx_s}. {escape(title)}</h2>{_df_to_html_table(df)}</div>')

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8" />
<title>TS2 实验看板 · {escape(ver)} ({escape(exp_dir.name[:8])})</title>
<style>
:root{{--bg:#0b1120;--panel:#111827;--border:#334155;--text:#e2e8f0;--muted:#94a3b8;--accent:#38bdf8}}
body{{margin:0;padding:24px;background:var(--bg);color:var(--text);font:13.5px/1.6 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}}
.wrap{{max-width:1280px;margin:0 auto}}h1{{margin:0 0 6px;font-size:22px}}h2{{margin:0 0 12px;font-size:16px;color:var(--accent)}}
.sub{{color:var(--muted);font-size:12.5px;margin-bottom:18px}}
.panel{{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:16px;margin-bottom:18px;overflow-x:auto}}
table{{border-collapse:collapse;width:100%;font-size:12.5px;white-space:nowrap}}
th,td{{border-bottom:1px solid var(--border);padding:7px 10px;text-align:right}}
th{{background:#0f172a;color:#cbd5e1}}td:first-child,th:first-child,td:nth-child(2),th:nth-child(2){{text-align:left}}
code{{background:#1e293b;padding:2px 6px;border-radius:4px}}
</style></head><body><div class="wrap">
<h1>交易系统 2.0 · 独立实验看板 <code>{escape(ver)}</code></h1>
<div class="sub">实验 UUID：<code>{escape(exp_dir.name)}</code> ｜ 创建时间：{escape(str(proto.get('created_utc', '')))} ｜ 离线只读研究模式（deployable=False）</div>
{''.join(sections_html)}
</div></body></html>"""
    out = exp_dir / "dashboard.html"
    out.write_text(html, encoding="utf8")
    return out


def discover_audited_runs(experiments_root: Path) -> list[dict[str, object]]:
    """Scan `experiments_root` for sealed runs containing `protocol.json` and `complete.json`."""
    runs: list[dict[str, object]] = []
    if not experiments_root.exists():
        return runs
    for child in experiments_root.iterdir():
        if not child.is_dir():
            continue
        proto_p, comp_p = child / "protocol.json", child / "complete.json"
        if not proto_p.exists() or not comp_p.exists() or (child / "failed.json").exists():
            continue
        try:
            proto = json.loads(proto_p.read_text(encoding="utf8"))
            comp = json.loads(comp_p.read_text(encoding="utf8"))
        except Exception:
            continue
        runs.append(
            dict(
                id=child.name,
                path=child,
                version=str(proto.get("version", "unknown")),
                track=str(proto.get("track", "general")),
                created_utc=str(proto.get("created_utc", "")),
                files=len(comp),
                has_dashboard=(child / "dashboard.html").exists(),
            )
        )
    runs.sort(key=lambda r: str(r["created_utc"]), reverse=True)
    return runs


def build_research_portal(paths: DataPaths | None = None, output_path: Path | None = None) -> Path:
    """Generate unified zero-dependency dark HTML portal (`experiments/portal.html`)."""
    paths = paths or DataPaths()
    runs = discover_audited_runs(paths.experiments_root)
    target = output_path or (paths.experiments_root / "portal.html")
    target.parent.mkdir(parents=True, exist_ok=True)

    row_parts = []
    for r in runs:
        rid = escape(str(r["id"]))
        dash_cell = f'<a href="{rid}/dashboard.html">打开看板</a>' if r["has_dashboard"] else "—"
        row_parts.append(
            f"<tr><td><code>{escape(str(r['version']))}</code></td>"
            f"<td>{escape(str(r['track']))}</td>"
            f"<td><code>{rid}</code></td>"
            f"<td>{escape(str(r['created_utc'])[:19].replace('T', ' '))} UTC</td>"
            f"<td>{r['files']}</td>"
            f"<td>{dash_cell}</td></tr>"
        )
    run_rows = "".join(row_parts)

    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8" />
<title>交易系统 2.0 · 双线统一离线研究门户</title>
<style>
:root{{--bg:#0b1120;--panel:#111827;--border:#334155;--text:#e2e8f0;--muted:#94a3b8;--accent:#38bdf8}}
body{{margin:0;padding:24px;background:var(--bg);color:var(--text);font:13.5px/1.6 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}}
.wrap{{max-width:1280px;margin:0 auto}}h1{{margin:0 0 6px;font-size:24px}}h2{{margin:0 0 12px;font-size:17px;color:var(--accent)}}
.sub{{color:var(--muted);font-size:12.5px;margin-bottom:18px}}
.panel{{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:16px;margin-bottom:18px;overflow-x:auto}}
table{{border-collapse:collapse;width:100%;font-size:13px;white-space:nowrap}}
th,td{{border-bottom:1px solid var(--border);padding:8px 10px;text-align:right}}
th{{background:#0f172a;color:#cbd5e1}}td:first-child,th:first-child,td:nth-child(2),th:nth-child(2),td:nth-child(3),th:nth-child(3){{text-align:left}}
a{{color:var(--accent);text-decoration:none;font-weight:600}}a:hover{{text-decoration:underline}}
code{{background:#1e293b;padding:2px 6px;border-radius:4px;font-size:12px}}
pre{{background:#0f172a;border:1px solid var(--border);border-radius:8px;padding:12px;font-size:12.5px;color:#cbd5e1}}
</style></head><body><div class="wrap">
<h1>交易系统 2.0 · 双线统一离线研究与审计门户</h1>
<div class="sub">生成时间：{now_str} ｜ 已通过 complete.json 封印实验批数：{len(runs)} ｜ 严格只读上游快照，零交易密钥，零外链</div>
<div class="panel"><h2>1. 已审计实验批次总览（A 股正交多因子 + 日内微观结构消融 + 组合风控网关）</h2>
<table><thead><tr><th>实验版本</th><th>赛道</th><th>实验 UUID</th><th>创建时间</th><th>校验文件数</th><th>交互看板</th></tr></thead>
<tbody>{run_rows or '<tr><td colspan="6">暂无已审计实验</td></tr>'}</tbody></table></div>
<div class="panel"><h2>2. 标准 CLI 命令速查</h2>
<pre>python -m pytest -v
python -m ts2.cli doctor
python -m ts2.cli equities-study
python -m ts2.cli capacity-stress
python -m ts2.cli hedge-reality
python -m ts2.cli intraday-ablate --symbols BTCUSDT ETHUSDT --interval 4h --include-carry --include-trend
python -m ts2.cli intraday-robustness
python -m ts2.cli portfolio-gate --equities-exp experiments/&lt;EQ_UUID&gt; --intraday-exp experiments/&lt;IN_UUID&gt;
python -m ts2.cli verify experiments/&lt;RUN1&gt; --replica experiments/&lt;RUN2&gt;
python -m ts2.cli paper-init paper_desk/dual_ic_im --preset ts2_all4_dual_hedged_ic_im --capital 10000000
python -m ts2.cli paper-plan paper_desk/dual_ic_im --date 2026-08-31 --apply-fills
python -m ts2.cli paper-mark paper_desk/dual_ic_im --date 2026-09-30</pre></div>
</div></body></html>"""
    target.write_text(html, encoding="utf8")
    return target
