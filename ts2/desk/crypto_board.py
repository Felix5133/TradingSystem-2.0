"""Track B multi-timeframe (15m/1h/4h) read-only microstructure signal board (`ts2.cli crypto-signal-board`).

Strictly offline & read-only (`DEPLOYABLE=False`, `HOLDOUT_PROMOTED=False`, zero private keys, zero network calls).
Combines causal `preview_intraday_signal` cards across `15m`, `1h`, and `4h` with 4H Donchian channels and
8H funding-rate carry state into Markdown, JSON, and zero-external-link dark HTML operations boards.
"""
from __future__ import annotations

from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path

import pandas as pd

from ..config import DEPLOYABLE, HOLDOUT_PROMOTED, DataPaths
from ..data.store import CausalStore
from .paper import preview_intraday_signal

DEFAULT_BOARD_SYMBOLS: tuple[str, ...] = ("BTCUSDT", "ETHUSDT")
DEFAULT_BOARD_INTERVALS: tuple[str, ...] = ("15m", "1h", "4h")

_TF_WEIGHTS: dict[str, float] = {"15m": 0.20, "1h": 0.30, "4h": 0.50}


def compute_mtf_confluence(
    symbol_cards: dict[str, dict[str, object]],
    carry_info: dict[str, object],
) -> dict[str, object]:
    """Deterministically fuse 15m/1h/4h PA+microstructure cards with 4H Donchian & 8H carry state."""
    w_sum = 0.0
    score_sum = 0.0
    aligned_tfs: list[str] = []

    for tf in ("15m", "1h", "4h"):
        card = symbol_cards.get(tf)
        if not isinstance(card, dict):
            continue
        ov = dict(card.get("orderflow_single_vote") or {})
        fv = float(ov.get("flow_vote") or 0.0)
        w = _TF_WEIGHTS.get(tf, 0.25)
        w_sum += w
        score_sum += w * fv

    confluence_score = float(score_sum / w_sum) if w_sum > 1e-12 else 0.0
    target_sign = 1 if confluence_score > 0.05 else (-1 if confluence_score < -0.05 else 0)
    for tf in ("15m", "1h", "4h"):
        card = symbol_cards.get(tf)
        if not isinstance(card, dict):
            continue
        fv = float(dict(card.get("orderflow_single_vote") or {}).get("flow_vote") or 0.0)
        if target_sign > 0 and fv > 0.05:
            aligned_tfs.append(tf)
        elif target_sign < 0 and fv < -0.05:
            aligned_tfs.append(tf)

    card_4h = symbol_cards.get("4h") if isinstance(symbol_cards.get("4h"), dict) else {}
    pa_4h = dict(card_4h.get("price_action") or {})
    cycle_4h = str(pa_4h.get("cycle", ""))
    is_trend_4h = any(k in cycle_4h for k in ("突破", "趋势", "通道", "trend", "breakout", "channel"))

    card_15m = symbol_cards.get("15m") if isinstance(symbol_cards.get("15m"), dict) else {}
    pa_15m = dict(card_15m.get("price_action") or {})
    vp_15m = dict(card_15m.get("volume_profile") or {})
    cycle_15m = str(pa_15m.get("cycle", ""))
    loc_15m = str(vp_15m.get("location", ""))
    ev_15m = str(vp_15m.get("event", ""))
    is_range_15m = any(k in cycle_15m for k in ("震荡", "区间", "range", "trading"))
    edge_watch_15m = (loc_15m in ("above_vah", "below_val")) or ("reject" in ev_15m.lower())

    carry_state = str(carry_info.get("carry_state", "FLAT_DEFENSIVE"))

    if is_trend_4h and confluence_score >= 0.25:
        actionable = "TREND_LONG_ALIGNED"
        summary_cn = f"4H 处于 `{cycle_4h}` 且跨周期订单流偏多共振 ({confluence_score:+.3f})，关注趋势多头延续"
    elif is_trend_4h and confluence_score <= -0.25:
        actionable = "TREND_SHORT_ALIGNED"
        summary_cn = f"4H 处于 `{cycle_4h}` 且跨周期订单流偏空共振 ({confluence_score:+.3f})，关注趋势空头延续"
    elif is_range_15m and edge_watch_15m:
        actionable = "MAKER_RANGE_REVERSAL_WATCH"
        summary_cn = f"15m 处于 `{cycle_15m}` 且触及冻结价值区边缘 (`{loc_15m}/{ev_15m}`)，关注被动 Maker 限价回归机会"
    elif carry_state == "ACTIVE_CARRY_ENTRY":
        actionable = "CARRY_YIELD_ACTIVE"
        summary_cn = "8H 资金费率快/慢年化同时达标，套利腿处于可观察活跃期"
    else:
        actionable = "NEUTRAL_OBSERVE"
        summary_cn = "跨周期结构与订单流未形成显著共振，保持只读观望"

    return {
        "confluence_score": round(confluence_score, 4),
        "aligned_tfs": aligned_tfs,
        "actionable_regime": actionable,
        "carry_state": carry_state,
        "donchian20_low": carry_info.get("donchian20_low"),
        "donchian20_high": carry_info.get("donchian20_high"),
        "chandelier_stop_dist": carry_info.get("chandelier_stop_dist"),
        "funding_fast9_ann": carry_info.get("funding_fast9_ann"),
        "funding_slow21_ann": carry_info.get("funding_slow21_ann"),
        "summary_cn": summary_cn,
    }


def render_crypto_board_markdown(board: dict[str, object]) -> str:
    """Render structured Markdown report for Track B multi-timeframe signal board."""
    lines = [
        f"# TS2 赛道 B `15m/1h/4h` 多周期只读微结构信号看板（`{board['board_tag']}`）",
        "",
        f"> 生成时间：`{board['generated_utc']}` ｜ 运行模式：`OFFLINE_READONLY_SIGNAL_BOARD`（`deployable={board['deployable']}`，`holdout_promoted={board['holdout_promoted']}`，零私钥/零下单）",
        "",
        "## 1. 品种跨周期共振总览",
        "",
        "| 品种 | 综合共振分 | 同向周期 | 综合只读状态 | 4H 唐奇安20 `[Low, High]` | 3.2×ATR 吊灯止损距 | 8H 费率快/慢年化 | 套利状态 |",
        "| --- | ---: | :---: | :---: | :---: | ---: | ---: | :---: |",
    ]
    symbols_data: dict[str, dict[str, object]] = board["symbols"]  # type: ignore[assignment]
    for sym, sdoc in symbols_data.items():
        cf = dict(sdoc["confluence"])  # type: ignore[arg-type]
        tfs_str = ",".join(cf.get("aligned_tfs") or []) or "none"
        d_lo = cf.get("donchian20_low")
        d_hi = cf.get("donchian20_high")
        ch_d = cf.get("chandelier_stop_dist")
        ff = float(cf.get("funding_fast9_ann") or 0.0)
        fs = float(cf.get("funding_slow21_ann") or 0.0)
        lines.append(
            f"| `{sym}` | `{float(cf['confluence_score']):+.4f}` | `{tfs_str}` | **`{cf['actionable_regime']}`** | "
            f"`[{d_lo}, {d_hi}]` | `{ch_d}` | `{ff * 100:+.2f}%` / `{fs * 100:+.2f}%` | `{cf['carry_state']}` |"
        )

    lines.extend(["", "## 2. 多周期价格行为、冻结价值区与单票订单流明细", ""])
    lines.append("| 品种 | 周期 | 闭合时间 (UTC) | Al Brooks 周期 | 冻结价值区 `[VAL, POC, VAH]` | 位置/事件 | `flow_vote` | CVD 背离 |")
    lines.append("| --- | :---: | :---: | :---: | :---: | :---: | ---: | :---: |")
    for sym, sdoc in symbols_data.items():
        tfs: dict[str, dict[str, object]] = sdoc["timeframes"]  # type: ignore[assignment]
        for tf, card in tfs.items():
            pa = dict(card.get("price_action") or {})
            vp = dict(card.get("volume_profile") or {})
            ov = dict(card.get("orderflow_single_vote") or {})
            ts_int = int(card.get("as_of_close_time") or 0)
            ts_str = datetime.fromtimestamp(ts_int, tz=timezone.utc).strftime("%Y-%m-%d %H:%M") if ts_int > 0 else "—"
            lines.append(
                f"| `{sym}` | `{tf}` | `{ts_str}` | {pa.get('cycle', '—')} | "
                f"`[{vp.get('frozen_val')}, {vp.get('poc')}, {vp.get('frozen_vah')}]` | "
                f"`{vp.get('location', '—')}` / `{vp.get('event', 'none')}` | "
                f"`{float(ov.get('flow_vote') or 0.0):+.4f}` | `{card.get('cvd_divergence') or 'none'}` |"
            )

    lines.extend(["", "## 3. 只读结论摘要", ""])
    for sym, sdoc in symbols_data.items():
        cf = dict(sdoc["confluence"])  # type: ignore[arg-type]
        lines.append(f"- **`{sym}`**（`{cf['actionable_regime']}`）：{cf['summary_cn']}")
    lines.append("")
    return "\n".join(lines)


def render_crypto_board_html(board: dict[str, object]) -> str:
    """Render zero-external-link dark HTML multi-timeframe signal board."""
    symbols_data: dict[str, dict[str, object]] = board["symbols"]  # type: ignore[assignment]
    top_cards = []
    grid_cards = []
    for sym, sdoc in symbols_data.items():
        cf = dict(sdoc["confluence"])  # type: ignore[arg-type]
        tfs_str = ", ".join(cf.get("aligned_tfs") or []) or "无明显同向"
        ff = float(cf.get("funding_fast9_ann") or 0.0)
        fs = float(cf.get("funding_slow21_ann") or 0.0)
        top_cards.append(
            f'<div class="card">'
            f'<div class="card-k">{escape(sym)} · 跨周期共振</div>'
            f'<div class="card-v">{escape(str(cf["actionable_regime"]))}</div>'
            f'<div class="card-s">共振分 <code>{float(cf["confluence_score"]):+.4f}</code> ｜ 同向周期：<code>{escape(tfs_str)}</code></div>'
            f'<div class="card-d">{escape(str(cf["summary_cn"]))}</div>'
            f'<div class="card-d" style="margin-top:6px">4H 唐奇安20：<code>[{escape(str(cf.get("donchian20_low")))}, {escape(str(cf.get("donchian20_high")))}]</code> ｜ '
            f'吊灯距：<code>{escape(str(cf.get("chandelier_stop_dist")))}</code> ｜ '
            f'8H 费率：<code>{ff * 100:+.2f}% / {fs * 100:+.2f}%</code> ({escape(str(cf.get("carry_state")))})</div>'
            f'</div>'
        )
        tfs: dict[str, dict[str, object]] = sdoc["timeframes"]  # type: ignore[assignment]
        for tf, card in tfs.items():
            pa = dict(card.get("price_action") or {})
            vp = dict(card.get("volume_profile") or {})
            ov = dict(card.get("orderflow_single_vote") or {})
            ts_int = int(card.get("as_of_close_time") or 0)
            ts_str = datetime.fromtimestamp(ts_int, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC") if ts_int > 0 else "—"
            fv = float(ov.get("flow_vote") or 0.0)
            grid_cards.append(
                f'<div class="cell">'
                f'<div class="cell-h"><span><code>{escape(sym)}</code> · <code>{escape(tf)}</code></span><span class="muted">{escape(ts_str)}</span></div>'
                f'<div class="kv"><span>周期结构</span><strong>{escape(str(pa.get("cycle", "—")))}</strong></div>'
                f'<div class="kv"><span>冻结价值区</span><code>[{escape(str(vp.get("frozen_val")))}, {escape(str(vp.get("poc")))}, {escape(str(vp.get("frozen_vah")))}]</code></div>'
                f'<div class="kv"><span>位置 / 事件</span><code>{escape(str(vp.get("location", "—")))} / {escape(str(vp.get("event", "none")))}</code></div>'
                f'<div class="kv"><span>订单流单票</span><code class="{"ok" if fv > 0.05 else ("warn" if fv < -0.05 else "")}">{fv:+.4f} ({escape(str(ov.get("direction", "neutral")))})</code></div>'
                f'<div class="kv"><span>CVD 背离</span><code>{escape(str(card.get("cvd_divergence") or "none"))}</code></div>'
                f'</div>'
            )

    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8" />
<title>TS2 赛道 B 多周期微结构信号看板 · {escape(str(board['board_tag']))}</title>
<style>
:root{{--bg:#0b1120;--panel:#111827;--border:#334155;--text:#e2e8f0;--muted:#94a3b8;--accent:#38bdf8;--ok:#34d399;--warn:#fb7185}}
body{{margin:0;padding:24px;background:var(--bg);color:var(--text);font:13.5px/1.6 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}}
.wrap{{max-width:1320px;margin:0 auto}}h1{{margin:0 0 6px;font-size:22px}}h2{{margin:0 0 12px;font-size:16px;color:var(--accent)}}
.sub{{color:var(--muted);font-size:12.5px;margin-bottom:16px}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:14px;margin-bottom:18px}}
.card{{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:15px 16px}}
.card-k{{color:var(--muted);font-size:12px;font-weight:600}}.card-v{{color:var(--ok);font-size:20px;font-weight:700;margin:4px 0}}
.card-s{{margin-bottom:6px;font-size:13px}}.card-d{{color:#cbd5e1;font-size:12.5px}}
.panel{{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:16px;margin-bottom:18px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px}}
.cell{{background:#0f172a;border:1px solid var(--border);border-radius:8px;padding:12px 14px}}
.cell-h{{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #1e293b;padding-bottom:6px;margin-bottom:8px;font-size:12.5px}}
.kv{{display:flex;justify-content:space-between;align-items:center;font-size:12.5px;padding:2px 0}}
.ok{{color:var(--ok);font-weight:600}}.warn{{color:var(--warn);font-weight:600}}.muted{{color:var(--muted);font-size:11.5px}}
code{{background:#1e293b;padding:2px 6px;border-radius:4px;font-size:12px}}
</style></head><body><div class="wrap">
<h1>交易系统 2.0 · 赛道 B <code>15m / 1h / 4h</code> 多周期只读微结构信号看板</h1>
<div class="sub">快照标签：<code>{escape(str(board['board_tag']))}</code> ｜ 生成时间：{escape(str(board['generated_utc']))} ｜ 模式：<code>OFFLINE_READONLY_SIGNAL_BOARD</code>（<code>deployable=False</code>，<code>holdout_promoted=False</code>，零私钥/零外链）</div>
<div class="cards">{''.join(top_cards)}</div>
<div class="panel"><h2>多周期价格行为、冻结价值区与订单流诊断宫格</h2><div class="grid">{''.join(grid_cards)}</div></div>
</div></body></html>"""


def generate_crypto_signal_board(
    *,
    symbols: tuple[str, ...] = DEFAULT_BOARD_SYMBOLS,
    intervals: tuple[str, ...] = DEFAULT_BOARD_INTERVALS,
    months: tuple[str, ...] | None = None,
    as_of_close_time: int | None = None,
    output_dir: Path | None = None,
    paths: DataPaths | None = None,
) -> tuple[Path, Path, Path, dict[str, object]]:
    """Generate offline Track B multi-timeframe signal board artifacts (JSON, MD, dark HTML)."""
    if DEPLOYABLE is not False or HOLDOUT_PROMOTED is not False:
        raise ValueError("offline safety invariants violated")

    store = CausalStore(paths)
    symbols_out: dict[str, dict[str, object]] = {}
    for sym in symbols:
        tf_cards: dict[str, dict[str, object]] = {}
        for tf in intervals:
            eff_months = months if months is not None else (("2025-01",) if tf == "15m" else None)
            card = preview_intraday_signal(
                sym,
                tf,
                months=eff_months,
                as_of_close_time=as_of_close_time,
                paths=store.paths,
            )
            tf_cards[tf] = card

        bars_4h = store.load_bars(sym, "4h", months=months)
        if as_of_close_time is not None:
            bars_4h = bars_4h[bars_4h["close_time"] <= int(as_of_close_time)]
        if bars_4h.empty:
            raise ValueError(f"no 4h bars available for {sym}")
        last_4h = bars_4h.iloc[-1]
        d20_hi = float(bars_4h["high"].iloc[-21:-1].max()) if len(bars_4h) >= 21 else float(bars_4h["high"].max())
        d20_lo = float(bars_4h["low"].iloc[-21:-1].min()) if len(bars_4h) >= 21 else float(bars_4h["low"].min())
        atr_4h = float(last_4h["atr"]) if "atr" in bars_4h.columns else 0.0

        f_ser = bars_4h["funding"].dropna() if "funding" in bars_4h.columns else pd.Series(dtype=float)
        f_fast9 = float(f_ser.tail(9).mean()) * 3.0 * 365.0 if len(f_ser) >= 9 else 0.0
        f_slow21 = float(f_ser.tail(21).mean()) * 3.0 * 365.0 if len(f_ser) >= 21 else 0.0
        carry_state = (
            "ACTIVE_CARRY_ENTRY"
            if (f_fast9 >= 0.098 and f_slow21 >= 0.065)
            else ("FLAT_DEFENSIVE" if (f_fast9 <= 0.022 or f_slow21 <= 0.033) else "HOLD_EXISTING_OR_WAIT")
        )
        carry_info = {
            "donchian20_low": round(d20_lo, 2),
            "donchian20_high": round(d20_hi, 2),
            "chandelier_stop_dist": round(3.2 * atr_4h, 2),
            "funding_fast9_ann": round(f_fast9, 4),
            "funding_slow21_ann": round(f_slow21, 4),
            "carry_state": carry_state,
        }
        symbols_out[sym] = {
            "timeframes": tf_cards,
            "carry_info": carry_info,
            "confluence": compute_mtf_confluence(tf_cards, carry_info),
        }

    tag = "_".join(months) if months else "latest"
    if as_of_close_time is not None:
        tag = f"{tag}_{int(as_of_close_time)}"
    board: dict[str, object] = {
        "board_tag": tag,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "mode": "OFFLINE_READONLY_SIGNAL_BOARD",
        "deployable": DEPLOYABLE,
        "holdout_promoted": HOLDOUT_PROMOTED,
        "symbols": symbols_out,
    }

    out_root = output_dir or (store.paths.paper_root / "crypto_board")
    out_root.mkdir(parents=True, exist_ok=True)
    json_p = out_root / f"crypto_signal_board_{tag}.json"
    md_p = out_root / f"crypto_signal_board_{tag}.md"
    html_p = out_root / f"crypto_signal_board_{tag}.html"

    json_txt = json.dumps(board, indent=2, ensure_ascii=False)
    md_txt = render_crypto_board_markdown(board)
    html_txt = render_crypto_board_html(board)

    json_p.write_text(json_txt, encoding="utf8")
    md_p.write_text(md_txt, encoding="utf8")
    html_p.write_text(html_txt, encoding="utf8")
    (out_root / "latest_board.json").write_text(json_txt, encoding="utf8")
    (out_root / "latest_board.html").write_text(html_txt, encoding="utf8")
    return json_p, md_p, html_p, board


__all__ = [
    "DEFAULT_BOARD_INTERVALS",
    "DEFAULT_BOARD_SYMBOLS",
    "compute_mtf_confluence",
    "generate_crypto_signal_board",
    "render_crypto_board_html",
    "render_crypto_board_markdown",
]
