"""Cross-track unified offline joint paper-trading book & dark HTML dashboard (`ts2.cli joint-paper-roll`).

Strictly offline (`DEPLOYABLE=False`, `HOLDOUT_PROMOTED=False`, zero private keys, zero network calls).
Combines audited Track A post-tax A-share sleeves and weekend-compounded Track B crypto sleeves via
`ts2.risk.production_gate` allocators + `RiskGuard`, persisting:
- `joint_book.json`
- `joint_ledger.jsonl`
- `nav_history.csv`
- `rebalance_weights.csv`
- `joint_roll_report.md`
- `joint_dashboard.html`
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

from ..config import DEPLOYABLE, HOLDOUT_PROMOTED, DataPaths
from ..risk.guard import replay_guarded_portfolio
from ..risk.production_gate import (
    INSTITUTIONAL_BUDGET_METHODS,
    PRODUCTION_GATE_METHODS,
    _discover_latest_run_by_version,
    build_production_sleeve_matrices,
    replay_fixed_budget_guarded_portfolio,
)


def _append_joint_audit(book_dir: Path, record: dict[str, object]) -> None:
    entry = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), **record)
    with (book_dir / "joint_ledger.jsonl").open("a", encoding="utf8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def build_joint_paper_dashboard(book_dir: Path) -> Path:
    """Render zero-external-link dark HTML operations dashboard (`joint_dashboard.html`)."""
    from .portal import _df_to_html_table, _fmt_num, _fmt_pct, _svg_drawdown_chart, _svg_equity_chart

    book_dir = Path(book_dir)
    book_p = book_dir / "joint_book.json"
    nav_p = book_dir / "nav_history.csv"
    if not book_p.exists() or not nav_p.exists():
        raise FileNotFoundError(f"missing joint_book.json or nav_history.csv in {book_dir}")
    book = json.loads(book_p.read_text(encoding="utf8"))
    nav_df = pd.read_csv(nav_p)
    if nav_df.empty:
        raise ValueError(f"empty nav_history.csv in {book_dir}")

    norm_eq = (nav_df["total_equity"].astype(float) / max(float(book["initial_capital"]), 1e-9)).reset_index(drop=True)
    dd_ser = nav_df["drawdown"].astype(float).reset_index(drop=True)
    label = f"joint/{book['method']}"
    eq_svg = _svg_equity_chart({label: norm_eq})
    dd_svg = _svg_drawdown_chart({label: dd_ser})

    w_rows = [
        dict(sleeve=str(k), target_weight=float(v), weight_pct=f"{float(v) * 100:.2f}%")
        for k, v in sorted(dict(book.get("latest_weights") or {}).items(), key=lambda kv: (-float(kv[1]), str(kv[0])))
    ]
    w_df = pd.DataFrame(w_rows)

    reb_html = ""
    reb_p = book_dir / "rebalance_weights.csv"
    if reb_p.exists():
        rdf = pd.read_csv(reb_p)
        if not rdf.empty:
            reb_html = f'<div class="panel"><h2>3. 历次跨赛道再平衡权重与换手明细</h2>{_df_to_html_table(rdf.tail(20).reset_index(drop=True), max_rows=20)}</div>'

    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    cash_protect = max(0.0, 1.0 - float(book.get("mean_invested", 0.0)))

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8" />
<title>TS2 跨赛道联合模拟盘看板 · {escape(label)}</title>
<style>
:root{{--bg:#0b1120;--panel:#111827;--border:#334155;--text:#e2e8f0;--muted:#94a3b8;--accent:#38bdf8;--ok:#34d399}}
body{{margin:0;padding:24px;background:var(--bg);color:var(--text);font:13.5px/1.6 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}}
.wrap{{max-width:1280px;margin:0 auto}}h1{{margin:0 0 6px;font-size:22px}}h2{{margin:0 0 12px;font-size:16px;color:var(--accent)}}
.sub{{color:var(--muted);font-size:12.5px;margin-bottom:16px}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px;margin-bottom:16px}}
.card{{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:14px 16px}}
.card-k{{color:var(--muted);font-size:12px;font-weight:600}}.card-v{{color:var(--ok);font-size:22px;font-weight:700;margin:4px 0}}
.card-d{{color:#cbd5e1;font-size:12px}}
.panel{{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:16px;margin-bottom:16px;overflow-x:auto}}
table{{border-collapse:collapse;width:100%;font-size:12.5px;white-space:nowrap}}
th,td{{border-bottom:1px solid var(--border);padding:7px 10px;text-align:right}}
th{{background:#0f172a;color:#cbd5e1}}td:first-child,th:first-child{{text-align:left}}
code{{background:#1e293b;padding:2px 6px;border-radius:4px}}
</style></head><body><div class="wrap">
<h1>交易系统 2.0 · 跨赛道联合离线模拟盘看板 <code>{escape(label)}</code></h1>
<div class="sub">区间：{escape(str(book['start_date']))} 至 {escape(str(book['end_date']))}（共 {book['trading_days']} 交易日）｜ 摩擦档位：{float(book['cost_mult']):.1f}x ｜ 生成时间：{now_str} ｜ 模式：OFFLINE_PAPER_ONLY（deployable=False，零外链）</div>
<div class="cards">
<div class="card"><div class="card-k">期末总权益 / 累计净收益</div><div class="card-v">{float(book['ending_equity']):,.0f} 元</div><div class="card-d">初始本金 {float(book['initial_capital']):,.0f} 元 ｜ 累计 {_fmt_pct(book['cum_return'])}</div></div>
<div class="card"><div class="card-k">活跃期年化夏普 / 最大回撤</div><div class="card-v">{_fmt_num(book['sharpe_ann'], 3)}</div><div class="card-d">年化收益 {_fmt_pct(book['annual_return'])} ｜ 最大回撤 {_fmt_pct(book['max_drawdown'])}</div></div>
<div class="card"><div class="card-k">平均投入仓位 / 现金保护留存</div><div class="card-v">{float(book['mean_invested']) * 100:.1f}%</div><div class="card-d">平均现金保护 {cash_protect * 100:.1f}% ｜ 累计换手 {_fmt_num(book['total_turnover'], 2)}</div></div>
<div class="card"><div class="card-k">再平衡次数 / 硬风控触发天数</div><div class="card-v">{book['rebalance_count']} 次</div><div class="card-d">RiskGuard 缩放/熔断天数：{book['guard_trigger_days']} 天</div></div>
</div>
<div class="panel"><h2>1. 归一化净值曲线与水下回撤曲线</h2>{eq_svg}<div style="margin-top:12px">{dd_svg}</div></div>
<div class="panel"><h2>2. 最新跨赛道各袖套目标权重分布</h2>{_df_to_html_table(w_df, max_rows=20)}</div>
{reb_html}
</div></body></html>"""
    out = book_dir / "joint_dashboard.html"
    out.write_text(html, encoding="utf8")
    return out


def simulate_joint_paper_book(
    book_dir: Path,
    sleeve_returns: pd.DataFrame,
    *,
    method: str = "hrp",
    initial_capital: float = 20_000_000.0,
    cost_mult: float = 1.0,
    lookback: int = 60,
    rebalance_every: int = 20,
    overwrite: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Run stateful cross-track unified offline paper book via `RiskGuard` and persist full audit bundle."""
    if DEPLOYABLE is not False or HOLDOUT_PROMOTED is not False:
        raise ValueError("offline safety invariants violated")
    if method not in PRODUCTION_GATE_METHODS:
        raise ValueError(f"unknown production gate method: {method}")
    if initial_capital <= 0.0:
        raise ValueError("initial_capital must be positive")
    if sleeve_returns.empty:
        raise ValueError("sleeve_returns must not be empty")

    book_dir = Path(book_dir)
    book_dir.mkdir(parents=True, exist_ok=True)
    book_p = book_dir / "joint_book.json"
    if book_p.exists() and not overwrite:
        raise FileExistsError(f"joint paper book already exists: {book_p}")

    eff_lookback = min(int(lookback), max(10, len(sleeve_returns) // 3))
    tfee_bps = 2.0 * float(cost_mult)

    if method in INSTITUTIONAL_BUDGET_METHODS:
        led, w_df = replay_fixed_budget_guarded_portfolio(
            sleeve_returns,
            INSTITUTIONAL_BUDGET_METHODS[method],
            capital=float(initial_capital),
            lookback=eff_lookback,
            rebalance_every=int(rebalance_every),
            periods_per_year=242.0,
            max_sleeve_weight=0.45,
            max_drawdown_stop=0.15,
            transfer_fee_bps=tfee_bps,
        )
    else:
        led, w_df = replay_guarded_portfolio(
            sleeve_returns,
            method=method,
            capital=float(initial_capital),
            lookback=eff_lookback,
            rebalance_every=int(rebalance_every),
            periods_per_year=242.0,
            max_sleeve_weight=0.35,
            max_drawdown_stop=0.15,
            transfer_fee_bps=tfee_bps,
        )

    dates_str = [str(pd.Timestamp(d).date()) for d in led.index]
    inv_w = w_df.sum(axis=1).to_numpy(dtype=float)
    guard_col = led["guard_reasons"].fillna("").astype(str) if "guard_reasons" in led.columns else pd.Series("", index=led.index)

    nav_df = pd.DataFrame(
        {
            "mark_date": dates_str,
            "total_equity": np.round(led["equity"].to_numpy(dtype=float), 2),
            "daily_return": np.round(led["returns"].to_numpy(dtype=float), 8),
            "cum_return": np.round(led["equity"].to_numpy(dtype=float) / float(initial_capital) - 1.0, 6),
            "drawdown": np.round(led["drawdown"].to_numpy(dtype=float), 6),
            "cash": np.round(led["cash"].to_numpy(dtype=float), 2),
            "invested_weight": np.round(inv_w, 6),
            "turnover": np.round(led["turnover"].to_numpy(dtype=float), 6),
            "costs": np.round(led["costs"].to_numpy(dtype=float), 2),
            "guard_reasons": guard_col.to_numpy(dtype=object),
        }
    )

    rebal_mask = led["turnover"].to_numpy(dtype=float) > 1e-6
    rebal_rows: list[dict[str, object]] = []
    for pos in np.flatnonzero(rebal_mask):
        row: dict[str, object] = dict(
            date=dates_str[pos],
            turnover=round(float(led["turnover"].iloc[pos]), 5),
            invested_weight=round(float(inv_w[pos]), 5),
            cost_cny=round(float(led["costs"].iloc[pos]), 2),
        )
        for col in sorted(w_df.columns):
            row[str(col)] = round(float(w_df[col].iloc[pos]), 5)
        rebal_rows.append(row)
    rebal_df = pd.DataFrame(rebal_rows)

    active_slice = led.iloc[eff_lookback:] if len(led) > eff_lookback + 5 else led
    r_act = active_slice["returns"].astype(float)
    wealth = (1.0 + r_act).cumprod()
    n_years = len(r_act) / 242.0
    cum_ret_act = float(wealth.iloc[-1] - 1.0)
    ann_ret = float(wealth.iloc[-1] ** (1.0 / n_years) - 1.0) if n_years >= 1.0 else cum_ret_act
    sd = float(r_act.std(ddof=1)) if len(r_act) > 1 else 0.0
    sr_ann = float(r_act.mean() / sd * sqrt(242.0)) if sd > 1e-12 else 0.0
    max_dd = float((wealth / wealth.cummax().clip(lower=1.0) - 1.0).min())
    mean_inv = float(w_df.iloc[eff_lookback:].sum(axis=1).mean()) if len(w_df) > eff_lookback else float(inv_w.mean())

    latest_w = {str(k): round(float(w_df[k].iloc[-1]), 6) for k in sorted(w_df.columns)}
    summary_dict: dict[str, object] = dict(
        version="ts2-joint-paper-v1",
        mode="OFFLINE_PAPER_ONLY",
        track="cross_track_joint_paper",
        method=method,
        cost_mult=float(cost_mult),
        initial_capital=round(float(initial_capital), 2),
        ending_equity=round(float(led["equity"].iloc[-1]), 2),
        peak_equity=round(float(led["equity"].max()), 2),
        cum_return=round(cum_ret_act, 6),
        annual_return=round(ann_ret, 6),
        sharpe_ann=round(sr_ann, 4),
        max_drawdown=round(max_dd, 6),
        mean_invested=round(mean_inv, 4),
        total_turnover=round(float(led["turnover"].sum()), 4),
        guard_trigger_days=int((guard_col != "").sum()),
        rebalance_count=int(len(rebal_df)),
        trading_days=int(len(nav_df)),
        lookback_warmup=int(eff_lookback),
        start_date=dates_str[0],
        end_date=dates_str[-1],
        latest_weights=latest_w,
    )

    nav_csv = book_dir / "nav_history.csv"
    reb_csv = book_dir / "rebalance_weights.csv"
    report_md = book_dir / "joint_roll_report.md"

    book_p.write_text(json.dumps(summary_dict, indent=2, ensure_ascii=False), encoding="utf8")
    nav_df.to_csv(nav_csv, index=False, encoding="utf-8-sig")
    rebal_df.to_csv(reb_csv, index=False, encoding="utf-8-sig")

    md_lines = [
        f"# TS2 跨赛道统一联合离线模拟盘报告（`joint/{method}`）",
        "",
        f"> 区间：`{dates_str[0]}` 至 `{dates_str[-1]}`（共 `{len(nav_df)}` 交易日，预热 `{eff_lookback}` 日）｜ 运行模式：`OFFLINE_PAPER_ONLY`（`deployable={DEPLOYABLE}`，`holdout_promoted={HOLDOUT_PROMOTED}`）",
        "",
        f"- **资金与净值**：初始 `{float(initial_capital):,.2f}` 元 → 期末 **`{float(summary_dict['ending_equity']):,.2f}` 元**（活跃期累计 **`{cum_ret_act * 100:+.2f}%`**，年化 **`{ann_ret * 100:+.2f}%`**）",
        f"- **风险调整收益**：活跃期夏普 **`{sr_ann:.3f}`** ｜ 最大水下回撤 **`{max_dd * 100:.2f}%`**",
        f"- **配置与风控**：摩擦档位 `{float(cost_mult):.1f}x` ｜ 平均总仓位 `{mean_inv * 100:.1f}%` ｜ 再平衡 `{len(rebal_df)}` 次 ｜ 硬风控触发 `{summary_dict['guard_trigger_days']}` 天",
        "",
        "| 袖套名称 | 最新目标权重 |",
        "| --- | ---: |",
    ]
    for s_name, w_val in sorted(latest_w.items(), key=lambda kv: (-kv[1], kv[0])):
        md_lines.append(f"| `{s_name}` | `{w_val * 100:.2f}%` |")
    report_md.write_text("\n".join(md_lines) + "\n", encoding="utf8")

    dash_p = build_joint_paper_dashboard(book_dir)
    _append_joint_audit(
        book_dir,
        dict(
            event="joint_paper_roll_complete",
            method=method,
            ending_equity=summary_dict["ending_equity"],
            rebalance_count=summary_dict["rebalance_count"],
            nav_csv_sha256=sha256(nav_csv.read_bytes()).hexdigest(),
            rebal_csv_sha256=sha256(reb_csv.read_bytes()).hexdigest(),
            dashboard_html_sha256=sha256(dash_p.read_bytes()).hexdigest(),
        ),
    )
    return nav_df, rebal_df, summary_dict


def roll_joint_paper_book(
    book_dir: Path,
    *,
    method: str = "hrp",
    capital: float = 20_000_000.0,
    cost_mult: float = 1.0,
    neutral_exp_dir: Path | None = None,
    equities_exp_dir: Path | None = None,
    robustness_exp_dir: Path | None = None,
    overwrite: bool = True,
    paths: DataPaths | None = None,
) -> tuple[Path, Path, dict[str, object]]:
    """Build audited cross-track sleeve matrices from sealed runs and roll the unified joint paper book."""
    paths = paths or DataPaths()
    eff_neu = neutral_exp_dir or _discover_latest_run_by_version(paths.experiments_root, "ts2_neutral_enhancement_v25")
    eff_eq = equities_exp_dir or _discover_latest_run_by_version(paths.experiments_root, "ts2_equities_flagship_v20")
    eff_rob = robustness_exp_dir or _discover_latest_run_by_version(paths.experiments_root, "ts2_intraday_robustness_v23")

    mat_1x, mat_2x = build_production_sleeve_matrices(eff_neu, eff_eq, eff_rob)
    sleeve_df = mat_2x if float(cost_mult) >= 2.0 else mat_1x

    _, _, summary_dict = simulate_joint_paper_book(
        book_dir,
        sleeve_df,
        method=method,
        initial_capital=capital,
        cost_mult=cost_mult,
        overwrite=overwrite,
    )
    book_dir = Path(book_dir)
    return book_dir / "nav_history.csv", book_dir / "joint_roll_report.md", summary_dict


__all__ = [
    "build_joint_paper_dashboard",
    "roll_joint_paper_book",
    "simulate_joint_paper_book",
]
