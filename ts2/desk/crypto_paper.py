"""Stateful offline Track B crypto paper-trading book & zero-external-link dashboard (`ts2.cli crypto-paper-roll`).

Strictly offline (`DEPLOYABLE=False`, `HOLDOUT_PROMOTED=False`, zero private keys, zero network calls).
Replays the validated `MULTI/4h/vol_adaptive_core` ensemble (BTC+ETH 4H micro-gated Donchian trend + 8H funding carry)
on read-only SHA256-verified Binance USD-M archives and persists:
- `crypto_book.json`
- `crypto_ledger.jsonl`
- `nav_history.csv`
- `trades.csv`
- `crypto_roll_report.md`
- `crypto_dashboard.html`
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

from ..config import DEPLOYABLE, HOLDOUT_PROMOTED, DataPaths, INTRADAY_TF_SECONDS
from ..data.store import CausalStore
from ..intraday.carry import simulate_funding_carry
from ..intraday.robustness import blend_cross_symbol_vol_adaptive
from ..intraday.trend import simulate_4h_trend_micro


def _append_crypto_audit(book_dir: Path, record: dict[str, object]) -> None:
    entry = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), **record)
    with (book_dir / "crypto_ledger.jsonl").open("a", encoding="utf8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _summarize_sleeve(ledger: pd.DataFrame, trades: pd.DataFrame, bars_per_year: float) -> dict[str, object]:
    r = ledger["returns"].astype(float).to_numpy()
    wealth = np.cumprod(1.0 + r)
    net_ret = float(wealth[-1] - 1.0) if len(wealth) > 0 else 0.0
    sd = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
    sr = float(np.mean(r) / sd * sqrt(bars_per_year)) if sd > 1e-12 else 0.0
    pk = np.maximum.accumulate(np.maximum(wealth, 1.0)) if len(wealth) > 0 else np.array([1.0])
    dd = float(np.min(wealth / pk - 1.0)) if len(wealth) > 0 else 0.0
    win_rate = float((trades["net_r"] > 0).mean()) if (not trades.empty and "net_r" in trades.columns) else 0.0
    return dict(
        net_return=round(net_ret, 6),
        sharpe_ann=round(sr, 4),
        max_drawdown=round(dd, 6),
        trades=int(len(trades)),
        win_rate=round(win_rate, 4),
    )


def build_crypto_paper_dashboard(book_dir: Path) -> Path:
    """Render zero-external-link dark HTML dashboard (`crypto_dashboard.html`) for a Track B crypto paper book."""
    from .portal import _df_to_html_table, _fmt_num, _fmt_pct, _svg_drawdown_chart, _svg_equity_chart

    book_dir = Path(book_dir)
    book_p = book_dir / "crypto_book.json"
    nav_p = book_dir / "nav_history.csv"
    if not book_p.exists() or not nav_p.exists():
        raise FileNotFoundError(f"missing crypto_book.json or nav_history.csv in {book_dir}")
    book = json.loads(book_p.read_text(encoding="utf8"))
    nav_df = pd.read_csv(nav_p)
    if nav_df.empty:
        raise ValueError(f"empty nav_history.csv in {book_dir}")

    norm_eq = (nav_df["total_equity"].astype(float) / max(float(book["initial_capital"]), 1e-9)).reset_index(drop=True)
    dd_ser = nav_df["drawdown"].astype(float).reset_index(drop=True)
    eq_svg = _svg_equity_chart({str(book["strategy"]): norm_eq})
    dd_svg = _svg_drawdown_chart({str(book["strategy"]): dd_ser})

    sleeve_rows = []
    for s_name, s_doc in sorted(dict(book.get("sleeve_summary") or {}).items()):
        sleeve_rows.append(
            dict(
                sleeve=s_name,
                net_return=float(s_doc["net_return"]),
                sharpe_ann=float(s_doc["sharpe_ann"]),
                max_drawdown=float(s_doc["max_drawdown"]),
                trades=int(s_doc["trades"]),
                win_rate=float(s_doc["win_rate"]),
            )
        )
    sleeve_df = pd.DataFrame(sleeve_rows)

    trades_html = ""
    trades_p = book_dir / "trades.csv"
    if trades_p.exists():
        t_df = pd.read_csv(trades_p)
        if not t_df.empty:
            keep_cols = [c for c in ["symbol", "sleeve", "side", "entry_time", "exit_time", "exit_reason", "net_r", "costs"] if c in t_df.columns]
            trades_html = f'<div class="panel"><h2>3. 最近 30 笔成交记录明细</h2>{_df_to_html_table(t_df[keep_cols].tail(30).reset_index(drop=True), max_rows=30)}</div>'

    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    alert_bars = int((nav_df["alerts"].astype("object").fillna("").astype(str) != "").sum()) if "alerts" in nav_df.columns else 0

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8" />
<title>TS2 赛道 B 加密模拟盘看板 · {escape(str(book['strategy']))}</title>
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
th{{background:#0f172a;color:#cbd5e1}}td:first-child,th:first-child,td:nth-child(2),th:nth-child(2){{text-align:left}}
code{{background:#1e293b;padding:2px 6px;border-radius:4px}}
</style></head><body><div class="wrap">
<h1>交易系统 2.0 · 赛道 B 离线加密模拟盘看板 <code>{escape(str(book['strategy']))}</code></h1>
<div class="sub">区间：{escape(str(book['start_utc']))} 至 {escape(str(book['end_utc']))}（共 {book['bars_count']} 根 4H K 线）｜ 生成时间：{now_str} ｜ 模式：OFFLINE_PAPER_ONLY（deployable=False，零私钥，零外链）</div>
<div class="cards">
<div class="card"><div class="card-k">期末总权益 / 累计净收益</div><div class="card-v">{float(book['ending_equity']):,.2f} USDT</div><div class="card-d">初始本金 {float(book['initial_capital']):,.2f} USDT ｜ 累计 {_fmt_pct(book['cum_return'])}</div></div>
<div class="card"><div class="card-k">年化夏普 / 最大水下回撤</div><div class="card-v">{_fmt_num(book['sharpe_ann'], 3)}</div><div class="card-d">最大回撤 {_fmt_pct(book['max_drawdown'])} ｜ 峰值权益 {float(book['peak_equity']):,.2f} USDT</div></div>
<div class="card"><div class="card-k">摩擦档位 / 子腿总交易笔数</div><div class="card-v">{float(book['cost_mult']):.1f}x</div><div class="card-d">总成交笔数 {book['trade_count']} 笔（BTC+ETH 趋势与 8H 套利）</div></div>
<div class="card"><div class="card-k">风控回撤告警棒数 (&lt;=-10%)</div><div class="card-v">{alert_bars}</div><div class="card-d">严格因果滞后 15 日反波动率配置与费率状态机</div></div>
</div>
<div class="panel"><h2>1. 归一化净值曲线与水下回撤曲线</h2>{eq_svg}<div style="margin-top:12px">{dd_svg}</div></div>
<div class="panel"><h2>2. 四子腿分项业绩对比</h2>{_df_to_html_table(sleeve_df, max_rows=10)}</div>
{trades_html}
</div></body></html>"""
    out = book_dir / "crypto_dashboard.html"
    out.write_text(html, encoding="utf8")
    return out


def simulate_crypto_paper_roll_frames(
    book_dir: Path,
    btc_bars: pd.DataFrame,
    btc_high: pd.DataFrame,
    eth_bars: pd.DataFrame,
    eth_high: pd.DataFrame,
    *,
    initial_capital: float = 100_000.0,
    cost_mult: float = 1.0,
    overwrite: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Run stateful offline Track B `MULTI/4h/vol_adaptive_core` replay and persist book/ledger/dashboard."""
    if DEPLOYABLE is not False or HOLDOUT_PROMOTED is not False:
        raise ValueError("offline safety invariants violated")
    if initial_capital <= 0.0:
        raise ValueError("initial_capital must be positive")

    book_dir = Path(book_dir)
    book_dir.mkdir(parents=True, exist_ok=True)
    book_p = book_dir / "crypto_book.json"
    if book_p.exists() and not overwrite:
        raise FileExistsError(f"crypto paper book already exists: {book_p}")

    bars_per_year = (365.0 * 86400.0) / INTRADAY_TF_SECONDS["4h"]

    # Align BTC and ETH 4H grids on common close_time
    common_ts = sorted(set(btc_bars["close_time"].astype(np.int64)) & set(eth_bars["close_time"].astype(np.int64)))
    if len(common_ts) < 10:
        raise ValueError(f"insufficient aligned 4H bars across BTC and ETH: {len(common_ts)}")
    b_sub = btc_bars[btc_bars["close_time"].astype(np.int64).isin(common_ts)].sort_values("close_time").reset_index(drop=True)
    e_sub = eth_bars[eth_bars["close_time"].astype(np.int64).isin(common_ts)].sort_values("close_time").reset_index(drop=True)

    b_tr_led, b_tr_trd = simulate_4h_trend_micro(
        b_sub, btc_high, micro_gated=True, base_interval="4h", donchian_entry=20, chandelier_atr_mult=3.2, cost_mult=cost_mult
    )
    e_tr_led, e_tr_trd = simulate_4h_trend_micro(
        e_sub, eth_high, micro_gated=True, base_interval="4h", donchian_entry=20, chandelier_atr_mult=3.2, cost_mult=cost_mult
    )
    b_ca_led, b_ca_trd = simulate_funding_carry(b_sub, cost_mult=cost_mult)
    e_ca_led, e_ca_trd = simulate_funding_carry(e_sub, cost_mult=cost_mult)

    multi_led = blend_cross_symbol_vol_adaptive(
        b_tr_led,
        e_tr_led,
        b_ca_led,
        e_ca_led,
        b_sub,
        e_sub,
        initial_capital=float(initial_capital),
    )

    t_arr = multi_led["time"].to_numpy(dtype=np.int64)
    ts_iso = pd.to_datetime(t_arr, unit="s", utc=True).strftime("%Y-%m-%d %H:%M:%S UTC")
    eq_arr = multi_led["equity"].to_numpy(dtype=float)
    dd_arr = multi_led["drawdown"].to_numpy(dtype=float)
    alerts = np.where(dd_arr <= -0.10, "DRAWDOWN_ALERT(<=-10%)", "")

    nav_df = pd.DataFrame(
        {
            "close_time": t_arr,
            "timestamp_utc": ts_iso,
            "total_equity": np.round(eq_arr, 4),
            "bar_return": np.round(multi_led["returns"].to_numpy(dtype=float), 8),
            "cum_return": np.round(eq_arr / float(initial_capital) - 1.0, 6),
            "drawdown": np.round(dd_arr, 6),
            "costs": np.round(multi_led["costs"].to_numpy(dtype=float), 4),
            "alerts": alerts,
        }
    )

    trade_parts: list[pd.DataFrame] = []
    for sym, slv, tdf in (
        ("BTCUSDT", "trend_4h_micro", b_tr_trd),
        ("ETHUSDT", "trend_4h_micro", e_tr_trd),
        ("BTCUSDT", "funding_carry_8h", b_ca_trd),
        ("ETHUSDT", "funding_carry_8h", e_ca_trd),
    ):
        if not tdf.empty:
            trade_parts.append(tdf.assign(symbol=sym, sleeve=slv))
    if trade_parts:
        trades_df = pd.concat(trade_parts, ignore_index=True).sort_values(["entry_time", "symbol", "sleeve"]).reset_index(drop=True)
    else:
        trades_df = pd.DataFrame(columns=["symbol", "sleeve", "side", "entry_time", "exit_time", "exit_reason", "net_r", "costs"])

    sleeve_summary = {
        "BTCUSDT/trend_4h_micro": _summarize_sleeve(b_tr_led, b_tr_trd, bars_per_year),
        "ETHUSDT/trend_4h_micro": _summarize_sleeve(e_tr_led, e_tr_trd, bars_per_year),
        "BTCUSDT/funding_carry_8h": _summarize_sleeve(b_ca_led, b_ca_trd, bars_per_year),
        "ETHUSDT/funding_carry_8h": _summarize_sleeve(e_ca_led, e_ca_trd, bars_per_year),
    }

    multi_stats = _summarize_sleeve(multi_led, trades_df, bars_per_year)
    summary_dict: dict[str, object] = dict(
        version="ts2-crypto-paper-v1",
        mode="OFFLINE_PAPER_ONLY",
        track="intraday_crypto_4h",
        strategy="MULTI/4h/vol_adaptive_core",
        cost_mult=float(cost_mult),
        initial_capital=round(float(initial_capital), 2),
        ending_equity=round(float(eq_arr[-1]), 2),
        peak_equity=round(float(np.max(eq_arr)), 2),
        cum_return=float(multi_stats["net_return"]),
        sharpe_ann=float(multi_stats["sharpe_ann"]),
        max_drawdown=float(multi_stats["max_drawdown"]),
        bars_count=int(len(nav_df)),
        trade_count=int(len(trades_df)),
        start_utc=str(ts_iso[0]),
        end_utc=str(ts_iso[-1]),
        sleeve_summary=sleeve_summary,
    )

    nav_csv = book_dir / "nav_history.csv"
    trades_csv = book_dir / "trades.csv"
    report_md = book_dir / "crypto_roll_report.md"

    book_p.write_text(json.dumps(summary_dict, indent=2, ensure_ascii=False), encoding="utf8")
    nav_df.to_csv(nav_csv, index=False, encoding="utf-8-sig")
    trades_df.to_csv(trades_csv, index=False, encoding="utf-8-sig")

    md_lines = [
        f"# TS2 赛道 B 离线加密模拟盘滚动对账报告（`{summary_dict['strategy']}`）",
        "",
        f"> 回放区间：`{summary_dict['start_utc']}` 至 `{summary_dict['end_utc']}` ｜ 运行模式：`OFFLINE_PAPER_ONLY`（`deployable={DEPLOYABLE}`，`holdout_promoted={HOLDOUT_PROMOTED}`）",
        "",
        f"- **资金与净值**：初始 `{float(summary_dict['initial_capital']):,.2f}` USDT → 期末 **`{float(summary_dict['ending_equity']):,.2f}` USDT**（累计 **`{float(summary_dict['cum_return']) * 100:+.2f}%`**）",
        f"- **风险调整收益**：年化夏普 **`{float(summary_dict['sharpe_ann']):.3f}`** ｜ 最大水下回撤 **`{float(summary_dict['max_drawdown']) * 100:.2f}%`**",
        f"- **执行与摩擦**：`{float(cost_mult):.1f}x` 摩擦档位 ｜ 子腿成交总笔数 `{summary_dict['trade_count']}` 笔 ｜ 4H K 线 `{summary_dict['bars_count']}` 根",
        "",
        "| 子腿 | 净收益 | 年化夏普 | 最大回撤 | 交易笔数 | 胜率 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s_name, sd in sorted(sleeve_summary.items()):
        md_lines.append(
            f"| `{s_name}` | `{float(sd['net_return']) * 100:+.2f}%` | `{float(sd['sharpe_ann']):.3f}` | "
            f"`{float(sd['max_drawdown']) * 100:.2f}%` | `{int(sd['trades'])}` | `{float(sd['win_rate']) * 100:.1f}%` |"
        )
    report_md.write_text("\n".join(md_lines) + "\n", encoding="utf8")

    dash_p = build_crypto_paper_dashboard(book_dir)
    _append_crypto_audit(
        book_dir,
        dict(
            event="crypto_paper_roll_complete",
            strategy=summary_dict["strategy"],
            ending_equity=summary_dict["ending_equity"],
            bars_count=summary_dict["bars_count"],
            trade_count=summary_dict["trade_count"],
            nav_csv_sha256=sha256(nav_csv.read_bytes()).hexdigest(),
            trades_csv_sha256=sha256(trades_csv.read_bytes()).hexdigest(),
            dashboard_html_sha256=sha256(dash_p.read_bytes()).hexdigest(),
        ),
    )
    return nav_df, trades_df, summary_dict


def roll_crypto_paper_book(
    book_dir: Path,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    capital: float = 100_000.0,
    cost_mult: float = 1.0,
    overwrite: bool = True,
    paths: DataPaths | None = None,
) -> tuple[Path, Path, dict[str, object]]:
    """Load read-only archived Binance 4H/1D bars and roll the offline Track B crypto paper book."""
    store = CausalStore(paths)
    btc_4h = store.load_bars("BTCUSDT", "4h", months=None)
    btc_1d = store.load_bars("BTCUSDT", "1d", months=None)
    eth_4h = store.load_bars("ETHUSDT", "4h", months=None)
    eth_1d = store.load_bars("ETHUSDT", "1d", months=None)

    if start_date:
        t0 = int(pd.Timestamp(start_date, tz="UTC").timestamp())
        btc_4h = btc_4h[btc_4h["close_time"] >= t0].reset_index(drop=True)
        eth_4h = eth_4h[eth_4h["close_time"] >= t0].reset_index(drop=True)
    if end_date:
        t1 = int((pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=1)).timestamp())
        btc_4h = btc_4h[btc_4h["close_time"] < t1].reset_index(drop=True)
        eth_4h = eth_4h[eth_4h["close_time"] < t1].reset_index(drop=True)

    _, _, summary_dict = simulate_crypto_paper_roll_frames(
        book_dir,
        btc_4h,
        btc_1d,
        eth_4h,
        eth_1d,
        initial_capital=capital,
        cost_mult=cost_mult,
        overwrite=overwrite,
    )
    book_dir = Path(book_dir)
    return book_dir / "nav_history.csv", book_dir / "crypto_roll_report.md", summary_dict


__all__ = [
    "build_crypto_paper_dashboard",
    "roll_crypto_paper_book",
    "simulate_crypto_paper_roll_frames",
]
