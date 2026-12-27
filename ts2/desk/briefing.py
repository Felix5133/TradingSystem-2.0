"""Unified offline cross-track point-in-time research & risk briefing workstation (`ts2.cli briefing`)."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DEPLOYABLE, HOLDOUT_PROMOTED, DataPaths
from ..data.ashare import verify_experiment_file
from ..data.store import CausalStore
from .paper import compute_paper_mark_snapshot, load_paper_book, preview_intraday_signal
from .portal import discover_audited_runs


def build_briefing_markdown(report: dict[str, object]) -> str:
    """Render a zero-external-link structured Markdown cross-track causal briefing."""
    lines = [
        f"# TS2 双赛道时点因果联合研究与风控简报（A 股截至 `{report['ashare_as_of_date']}`）",
        "",
        f"> 生成时间：`{report['generated_utc']}` ｜ 运行模式：`OFFLINE_RESEARCH_AND_PAPER_ONLY`（`deployable={report['deployable']}`，`holdout_promoted={report['holdout_promoted']}`）",
        "",
        "## 1. 赛道 A（A 股指数状态、大小盘风格价差与模拟盘盯市）",
        "",
        "| 指数 / 宽基对标 | 收盘点位 | 60日均线 | 趋势状态 | 20日年化波动 | 60日涨跌幅 |",
        "| --- | ---: | ---: | :---: | ---: | ---: |",
    ]
    eq_sec: dict[str, object] = report["track_a_equities"]  # type: ignore[assignment]
    for row in eq_sec["indices"]:  # type: ignore[union-attr]
        lines.append(
            f"| `{row['code']}` ({row['name']}) | {row['close']:.2f} | {row['ma60']:.2f} | `{row['trend_regime']}` | "
            f"{row['vol20_ann'] * 100:.2f}% | {row['ret60'] * 100:+.2f}% |"
        )
    spread = float(eq_sec["csi1000_minus_csi300_60d"])  # type: ignore[arg-type]
    lines.extend(
        [
            "",
            f"- **大小盘 60 日相对强弱（中证1000 - 沪深300）**：`{spread * 100:+.2f}%`（`{eq_sec['style_regime_note']}`）",
        ]
    )

    p_snap = eq_sec.get("paper_book_snapshot")
    if isinstance(p_snap, dict):
        lines.append(
            f"- **关联本地模拟盘（`{p_snap['preset']}`，盯市日 `{p_snap['mark_date']}`）**：总权益 **`{p_snap['total_equity']:,.2f}` 元** "
            f"（累计 `{p_snap['cum_return'] * 100:+.2f}%`，水下回撤 `{p_snap['drawdown'] * 100:.2f}%`，"
            f"股票 `{p_snap['stock_positions']}` 只，期指空头名义 `{p_snap['futures_short_notional']:,.0f}` 元，"
            f"15% 保证金占用率 `{p_snap['margin_utilization'] * 100:.1f}%`）"
        )

    lines.extend(
        [
            "",
            "## 2. 赛道 B（加密 4H/1D 价格行为、冻结价值区、单票订单流与 8H 费率套利）",
            "",
            "| 品种 | 最新收盘 | Al Brooks 周期 | 冻结价值区 `[VAL, POC, VAH]` | 单票订单流 `flow_vote` | CVD 背离 | 4H 唐奇安20 `[Low, High]` | 8H 费率快/慢年化 | 套利状态 |",
            "| --- | ---: | :---: | :---: | ---: | :---: | :---: | ---: | :---: |",
        ]
    )
    for crow in report["track_b_crypto"]:  # type: ignore[union-attr]
        lines.append(
            f"| `{crow['symbol']}` | {crow['close']:.2f} | {crow['pa_cycle']} | "
            f"`[{crow['frozen_val']}, {crow['poc']}, {crow['frozen_vah']}]` ({crow['va_location']}) | "
            f"`{crow['flow_vote']:+.3f}` ({crow['flow_dir']}) | `{crow['cvd_divergence'] or 'none'}` | "
            f"`[{crow['donchian20_low']:.1f}, {crow['donchian20_high']:.1f}]` | "
            f"`{crow['funding_fast9_ann'] * 100:+.2f}%` / `{crow['funding_slow21_ann'] * 100:+.2f}%` | `{crow['carry_state']}` |"
        )

    gate_sec = report.get("cross_asset_risk_gate")
    if isinstance(gate_sec, dict):
        gate_ver = str(gate_sec.get("gate_version", "portfolio_gate_v20"))
        lines.extend(
            [
                "",
                f"## 3. 跨赛道风控网关因果配置权重（`{gate_ver}`，实验 `{gate_sec['experiment_id']}`，截至 `{gate_sec['as_of_date']}`）",
                "",
                f"- **HRP（层次风险平价）总投入仓位**：`{gate_sec['hrp_invested'] * 100:.1f}%`（现金保护留存 `{(1.0 - gate_sec['hrp_invested']) * 100:.1f}%`）",
            ]
        )
        if gate_sec.get("boot_cvar99_daily") is not None:
            lines.append(
                f"- **2,000 次环形区块自助尾部风控**：99% 日 CVaR `{float(gate_sec['boot_cvar99_daily']) * 100:.2f}%`｜"
                f"1 年亏损概率 `{float(gate_sec['boot_prob_loss_1y']) * 100:.2f}%`｜"
                f"`>5%` 回撤概率 `{float(gate_sec['boot_prob_dd_gt_5pct']) * 100:.2f}%`｜"
                f"2x 联合摩擦夏普留存 `{float(gate_sec['sharpe_retention_2x']) * 100:.1f}%`"
            )
        for s_name, w_val in gate_sec["hrp_top_weights"]:
            lines.append(f"  - `{s_name}`：`{w_val * 100:.2f}%`")

    badges = report.get("audit_badges")
    if isinstance(badges, list) and badges:
        lines.extend(["", "## 4. 系统稳健性与压力审计最新徽章", ""])
        for b in badges:
            lines.append(f"- **{b['label']}**（`{b['experiment_id'][:8]}`）：{b['summary']}")

    lines.append("")
    return "\n".join(lines)


def generate_cross_track_briefing(
    *,
    as_of_equity_date: str | None = None,
    crypto_symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT"),
    paper_book_dir: Path | None = None,
    gate_exp_dir: Path | None = None,
    output_dir: Path | None = None,
    paths: DataPaths | None = None,
) -> tuple[Path, Path, dict[str, object]]:
    """Generate a strictly causal offline cross-track Markdown & JSON briefing from read-only archives."""
    if DEPLOYABLE is not False or HOLDOUT_PROMOTED is not False:
        raise ValueError("offline safety invariants violated")

    store = CausalStore(paths)
    ds = store.load_ashare()
    target_eq_dt = pd.Timestamp(as_of_equity_date) if as_of_equity_date else ds.calendar[-1]
    if target_eq_dt not in ds.calendar:
        raise ValueError(f"equity briefing date {target_eq_dt.date()} not in archived trading calendar")

    # 1) Track A index & style radar
    idx_names = {"000300": "沪深300", "000905": "中证500(IC)", "000852": "中证1000(IM)"}
    idx_rows = []
    ret60_map: dict[str, float] = {}
    for code, name in idx_names.items():
        ser = ds.indices[code]["close"].loc[:target_eq_dt]
        cur_px = float(ser.iloc[-1])
        ma60 = float(ser.tail(60).mean())
        rets = ser.pct_change(fill_method=None).dropna()
        vol20 = float(rets.tail(20).std(ddof=1) * sqrt(252.0)) if len(rets) >= 20 else 0.0
        r60 = float(cur_px / float(ser.iloc[-61]) - 1.0) if len(ser) >= 61 else 0.0
        ret60_map[code] = r60
        idx_rows.append(
            dict(
                code=code,
                name=name,
                close=round(cur_px, 2),
                ma60=round(ma60, 2),
                trend_regime="ABOVE_MA60_BULL" if cur_px >= ma60 else "BELOW_MA60_DEFENSIVE",
                vol20_ann=round(vol20, 4),
                ret60=round(r60, 4),
            )
        )

    spread_60 = ret60_map["000852"] - ret60_map["000300"]
    if abs(spread_60) >= 0.08:
        style_note = "大小盘 60 日剪刀差显著 (>8%)，建议严守市值匹配双指数 IC+IM 对冲与断裂降敞口门控"
    else:
        style_note = "大小盘 60 日走势相对均衡，基差脱钩风险温和"

    # Optional paper book snapshot
    eff_book_dir = paper_book_dir
    if eff_book_dir is None and store.paths.paper_root.exists():
        candidates = sorted(
            store.paths.paper_root.glob("*/paper_book.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            eff_book_dir = candidates[0].parent

    paper_snap = None
    if eff_book_dir is not None and (eff_book_dir / "paper_book.json").exists():
        bdoc = load_paper_book(eff_book_dir)
        last_sig = bdoc.get("last_signal_date")
        if not last_sig or target_eq_dt >= pd.Timestamp(str(last_sig)):
            day_p = ds.panel.loc[target_eq_dt]
            s_closes = day_p[day_p["tradable"].astype(bool)]["close"].astype(float).to_dict()
            i_closes = {c: float(idf["close"].loc[:target_eq_dt].iloc[-1]) for c, idf in ds.indices.items()}
            paper_snap = compute_paper_mark_snapshot(bdoc, s_closes, i_closes, target_eq_dt)

    # 2) Track B crypto 4H PA + Microstructure + Trend + 8H Funding Carry radar
    crypto_rows = []
    for sym in crypto_symbols:
        bars_4h = store.load_bars(sym, "4h", months=None)
        card = preview_intraday_signal(sym, "4h", months=None, paths=store.paths)
        last_bar = bars_4h.iloc[-1]
        c_px = float(last_bar["close"])
        d20_hi = float(bars_4h["high"].iloc[-21:-1].max())
        d20_lo = float(bars_4h["low"].iloc[-21:-1].min())

        f_ser = bars_4h["funding"].dropna() if "funding" in bars_4h else pd.Series(dtype=float)
        f_fast9 = float(f_ser.tail(9).mean()) * 3.0 * 365.0 if len(f_ser) >= 9 else 0.0
        f_slow21 = float(f_ser.tail(21).mean()) * 3.0 * 365.0 if len(f_ser) >= 21 else 0.0
        carry_state = (
            "ACTIVE_CARRY_ENTRY"
            if (f_fast9 >= 0.098 and f_slow21 >= 0.065)
            else ("FLAT_DEFENSIVE" if (f_fast9 <= 0.022 or f_slow21 <= 0.033) else "HOLD_EXISTING_OR_WAIT")
        )
        vp = card["volume_profile"]  # type: ignore[assignment]
        ov = card["orderflow_single_vote"]  # type: ignore[assignment]
        pa = card["price_action"]  # type: ignore[assignment]
        crypto_rows.append(
            dict(
                symbol=sym,
                as_of_close_time=int(card["as_of_close_time"]),  # type: ignore[arg-type]
                close=round(c_px, 2),
                atr_4h=round(float(last_bar["atr"]), 2),
                pa_cycle=str(pa.get("cycle", "unknown")),  # type: ignore[union-attr]
                frozen_val=vp.get("frozen_val"),  # type: ignore[union-attr]
                poc=vp.get("poc"),  # type: ignore[union-attr]
                frozen_vah=vp.get("frozen_vah"),  # type: ignore[union-attr]
                va_location=str(vp.get("location", "unknown")),  # type: ignore[union-attr]
                flow_vote=round(float(ov.get("flow_vote") or 0.0), 4),  # type: ignore[union-attr]
                flow_dir=str(ov.get("direction", "neutral")),  # type: ignore[union-attr]
                cvd_divergence=card.get("cvd_divergence"),
                donchian20_low=round(d20_lo, 2),
                donchian20_high=round(d20_hi, 2),
                chandelier_stop_dist=round(3.2 * float(last_bar["atr"]), 2),
                funding_fast9_ann=round(f_fast9, 4),
                funding_slow21_ann=round(f_slow21, 4),
                carry_state=carry_state,
            )
        )

    # 3) Latest audited Cross-Asset Risk Gate weights (prefer v2.8 production-gate, fallback to v2.0 portfolio-gate)
    discovered_runs = discover_audited_runs(store.paths.experiments_root)
    eff_gate = gate_exp_dir
    if eff_gate is None:
        for preferred_track in (
            "cross_track_post_tax_production_risk_gate_2_8",
            "portfolio_risk_gate_2_0",
        ):
            for r in discovered_runs:
                if r["track"] == preferred_track:
                    eff_gate = Path(str(r["path"]))
                    break
            if eff_gate is not None:
                break

    gate_doc = None
    if eff_gate is not None and (eff_gate / "weights_hrp_cost_1x.csv").exists():
        w_hrp = pd.read_csv(verify_experiment_file(eff_gate, "weights_hrp_cost_1x.csv"), index_col=0)
        last_dt = str(w_hrp.index[-1])[:10]
        last_w = w_hrp.iloc[-1].sort_values(ascending=False)
        top_w = [(str(k), round(float(v), 4)) for k, v in last_w.items() if float(v) >= 0.01]
        gate_doc = dict(
            gate_version="production_gate_v28",
            experiment_id=eff_gate.name,
            as_of_date=last_dt,
            hrp_invested=round(float(last_w.sum()), 4),
            hrp_top_weights=top_w,
        )
        if (eff_gate / "bootstrap_tail_risk.csv").exists():
            t_df = pd.read_csv(verify_experiment_file(eff_gate, "bootstrap_tail_risk.csv"))
            sub_t = t_df[t_df["strategy"] == "prod_gate/hrp/cost_1x"]
            if not sub_t.empty:
                t_row = sub_t.iloc[0]
                gate_doc["boot_cvar99_daily"] = round(float(t_row["daily_cvar99_loss"]), 5)
                gate_doc["boot_prob_loss_1y"] = round(float(t_row["prob_annual_loss"]), 4)
                gate_doc["boot_prob_dd_gt_5pct"] = round(float(t_row["prob_dd_exceed_5pct"]), 4)
        if (eff_gate / "joint_friction_retention.csv").exists():
            r_df = pd.read_csv(verify_experiment_file(eff_gate, "joint_friction_retention.csv"))
            sub_r = r_df[r_df["method"] == "hrp"]
            if not sub_r.empty:
                gate_doc["sharpe_retention_2x"] = round(float(sub_r.iloc[0]["sharpe_retention_2x"]), 4)
    elif eff_gate is not None and (eff_gate / "weights_hrp.csv").exists():
        w_hrp = pd.read_csv(verify_experiment_file(eff_gate, "weights_hrp.csv"), index_col=0)
        last_dt = str(w_hrp.index[-1])[:10]
        last_w = w_hrp.iloc[-1].sort_values(ascending=False)
        top_w = [(str(k), round(float(v), 4)) for k, v in last_w.items() if float(v) >= 0.01]
        gate_doc = dict(
            gate_version="portfolio_gate_v20",
            experiment_id=eff_gate.name,
            as_of_date=last_dt,
            hrp_invested=round(float(last_w.sum()), 4),
            hrp_top_weights=top_w,
        )

    # 4) Optional latest robustness / stress audit badges
    audit_badges: list[dict[str, str]] = []
    for r in discovered_runs:
        if r["track"] == "equities_structural_invariance_2_8":
            p_si = Path(str(r["path"]))
            if (p_si / "cross_source_congruence.csv").exists():
                cg = pd.read_csv(verify_experiment_file(p_si, "cross_source_congruence.csv"))
                sub_cg = cg[cg["portfolio_line"] == "long_all4_post_tax"]
                if not sub_cg.empty:
                    min_corr = float(sub_cg["daily_return_corr"].min())
                    min_ret = float(sub_cg["sharpe_retention_ratio"].min())
                    audit_badges.append(
                        dict(
                            label="A 股 2×2 跨源结构稳健性 (v2.8)",
                            experiment_id=str(r["id"]),
                            summary=f"纯多头跨源日相关最低 `{min_corr:.3f}`，夏普留存最低 `{min_ret * 100:.1f}%`",
                        )
                    )
            break

    for r in discovered_runs:
        if r["track"] == "equities_st_delist_audit_2_9":
            p_st = Path(str(r["path"]))
            if (p_st / "st_source_cross_audit.csv").exists() and (p_st / "st_delist_stress_summary.csv").exists():
                ca = pd.read_csv(verify_experiment_file(p_st, "st_source_cross_audit.csv"))
                u_row = ca[ca["source"] == "union_all_3"]
                missed_n = int(u_row.iloc[0]["panel_missed_unique_codes"]) if not u_row.empty else 0
                ss = pd.read_csv(verify_experiment_file(p_st, "st_delist_stress_summary.csv"))
                s100 = ss[(ss["strategy"] == "neutral_dual_20m/stress_writeoff_100pct") & (ss["window"] == "2020_2025")]
                ret_100 = f"{float(s100.iloc[0]['sharpe_retention_vs_base']) * 100:.1f}%" if not s100.empty else "—"
                audit_badges.append(
                    dict(
                        label="A 股 ST 盲区与退市核销压力审计 (v2.9)",
                        experiment_id=str(r["id"]),
                        summary=f"三源并集捕获漏标盲区 `{missed_n}` 只；年度最差持仓 100% 核销后 20M 中性线夏普留存 `{ret_100}`",
                    )
                )
            break

    for r in discovered_runs:
        if r["track"] == "intraday_carry_stress_2_9":
            p_cs = Path(str(r["path"]))
            if (p_cs / "carry_stress_scenarios.csv").exists():
                cs = pd.read_csv(verify_experiment_file(p_cs, "carry_stress_scenarios.csv"))
                m_base = cs[(cs["symbol"] == "MULTI") & (cs["scenario"] == "base_1x")]
                m_swan = cs[(cs["symbol"] == "MULTI") & (cs["scenario"] == "combined_black_swan")]
                if not m_base.empty and not m_swan.empty:
                    audit_badges.append(
                        dict(
                            label="赛道 B 8H 费率套利黑天鹅压力审计 (v2.9)",
                            experiment_id=str(r["id"]),
                            summary=f"双币 `base_1x` 夏普 `{float(m_base.iloc[0]['sharpe_ann']):.3f}`，联合黑天鹅净收益 `{float(m_swan.iloc[0]['net_return']) * 100:+.2f}%`（夏普 `{float(m_swan.iloc[0]['sharpe_ann']):.3f}`）",
                        )
                    )
            break

    for r in discovered_runs:
        if r["track"] == "equities_quote_reconcile_2_10":
            p_qr = Path(str(r["path"]))
            if (p_qr / "quote_reconcile_by_date.csv").exists() and (p_qr / "quote_reconcile_portfolio_impact.csv").exists():
                qd = pd.read_csv(verify_experiment_file(p_qr, "quote_reconcile_by_date.csv"))
                qi = pd.read_csv(verify_experiment_file(p_qr, "quote_reconcile_portfolio_impact.csv"))
                n_row = qi[qi["portfolio_line"] == "neutral_dual_20m"]
                if not qd.empty and not n_row.empty:
                    c_exact = float(qd["close_exact_1bp_pct"].mean()) * 100.0
                    sr_ret = float(n_row.iloc[0]["sharpe_retention"]) * 100.0
                    corr_v = float(n_row.iloc[0]["daily_return_corr"])
                    audit_badges.append(
                        dict(
                            label="A 股月边界独立行情交叉对账 (v2.10)",
                            experiment_id=str(r["id"]),
                            summary=f"{len(qd)} 个月边界收盘 1bp 精确一致率 `{c_exact:.2f}%`；独立报价替换后 20M 中性线夏普留存 `{sr_ret:.2f}%`（日相关 `{corr_v:.4f}`）",
                        )
                    )
            break

    for r in discovered_runs:
        if r["track"] == "equities_factor_decay_2_11":
            p_fd = Path(str(r["path"]))
            if (p_fd / "factor_decay_horizons.csv").exists():
                fd = pd.read_csv(verify_experiment_file(p_fd, "factor_decay_horizons.csv"))
                sub_m = fd[(fd["factor"] == "ts2_ortho_mid") & (fd["window"] == "2020_2025")]
                ic_map = {int(row["horizon_months"]): float(row["mean_ic"]) for _, row in sub_m.iterrows()}
                if 1 in ic_map and 6 in ic_map:
                    ic3 = ic_map.get(3, float("nan"))
                    audit_badges.append(
                        dict(
                            label="A 股多持有期因子衰减审计 (v2.11)",
                            experiment_id=str(r["id"]),
                            summary=f"`ts2_ortho_mid` 2020–2025 RankIC：`1m {ic_map[1]:+.4f}` → `3m {ic3:+.4f}` → `6m {ic_map[6]:+.4f}`",
                        )
                    )
            break

    for r in discovered_runs:
        if r["track"] == "equities_turnover_frontier_2_12":
            p_tf = Path(str(r["path"]))
            if (p_tf / "turnover_frontier_summary.csv").exists():
                tf = pd.read_csv(verify_experiment_file(p_tf, "turnover_frontier_summary.csv"))
                s1 = tf[(tf["portfolio_line"] == "all4_long") & (tf["config"] == "n30_ts2_hyst") & (tf["cost_mult"] == 1.0)]
                s3 = tf[(tf["portfolio_line"] == "all4_long") & (tf["config"] == "n30_ts2_hyst") & (tf["cost_mult"] == 3.0)]
                if not s1.empty and not s3.empty:
                    audit_badges.append(
                        dict(
                            label="A 股税后换手-成本帕累托前沿 (v2.12)",
                            experiment_id=str(r["id"]),
                            summary=f"默认 `n30_ts2_hyst` 年化换手 `{float(s1.iloc[0]['turnover_yr_2020_2025']):.2f}x`，3x 摩擦夏普留存 `{float(s3.iloc[0]['sharpe_retention_vs_1x']) * 100:.1f}%`",
                        )
                    )
            break

    for r in discovered_runs:
        if r["track"] == "equities_regime_diagnostics_2_13":
            p_rd = Path(str(r["path"]))
            if (p_rd / "ch3_style_decoupling.csv").exists():
                cd = pd.read_csv(verify_experiment_file(p_rd, "ch3_style_decoupling.csv"))
                sub_cd = cd[(cd["strategy"] == "neutral/equal_rf_cash") & (cd["window"] == "2026_01_09")]
                if sub_cd.empty:
                    sub_cd = cd[(cd["strategy"] == "combo/all4_long") & (cd["window"] == "2026_01_09")]
                if not sub_cd.empty:
                    row_cd = sub_cd.iloc[0]
                    style_m = float(row_cd["smb_contrib_m"]) + float(row_cd["vmg_contrib_m"])
                    res_ann = float(row_cd["residual_alpha_ann"])
                    audit_badges.append(
                        dict(
                            label="A 股因果状态机与 2026 CH-3 风格脱钩归因 (v2.13)",
                            experiment_id=str(r["id"]),
                            summary=f"`{row_cd['strategy']}` 2026.01–09 月均 SMB+VMG 贡献 `{style_m * 100:+.2f}%`，冻结主样本残差年化 Alpha `{res_ann * 100:+.2f}%`",
                        )
                    )
            break

    for r in discovered_runs:
        if r["track"] == "cross_track_corr_stress_2_13":
            p_js = Path(str(r["path"]))
            if (p_js / "guard_protection_delta.csv").exists():
                gd = pd.read_csv(verify_experiment_file(p_js, "guard_protection_delta.csv"))
                s_vol = gd[(gd["method"] == "hrp") & (gd["scenario"] == "vol_spike_2x_corr_07")]
                s_tail = gd[(gd["method"] == "hrp") & (gd["scenario"] == "tail_sync_crisis")]
                if not s_vol.empty and not s_tail.empty:
                    rv = s_vol.iloc[0]
                    rt = s_tail.iloc[0]
                    audit_badges.append(
                        dict(
                            label="跨赛道相关性归 1 与同步尾部压力审计 (v2.13)",
                            experiment_id=str(r["id"]),
                            summary=(
                                f"`hrp` 在 `vol_spike_2x_corr_07` 回撤削减 `{float(rv['dd_reduction_bps']):+.0f}bps` "
                                f"（受护 MaxDD `{float(rv['guarded_max_dd']) * 100:.2f}%`），"
                                f"`tail_sync_crisis` 回撤削减 `{float(rt['dd_reduction_bps']):+.0f}bps`"
                            ),
                        )
                    )
            break

    for r in discovered_runs:
        if r["track"] == "equities_neutral_overlay_2_14":
            p_no = Path(str(r["path"]))
            if (p_no / "neutral_overlay_summary.csv").exists():
                no_df = pd.read_csv(verify_experiment_file(p_no, "neutral_overlay_summary.csv"))
                sub_26 = no_df[
                    (no_df["base_sleeve"] == "neutral/equal_rf_cash")
                    & (no_df["window"] == "2026_01_09")
                    & (no_df["policy"] != "baseline_unmanaged")
                ]
                if not sub_26.empty:
                    best_26 = sub_26.sort_values("dd_reduction_bps_vs_base", ascending=False).iloc[0]
                    pol = str(best_26["policy"])
                    sub_20 = no_df[
                        (no_df["base_sleeve"] == "neutral/equal_rf_cash")
                        & (no_df["window"] == "2020_2025")
                        & (no_df["policy"] == pol)
                    ]
                    sr_ret = f"{float(sub_20.iloc[0]['sharpe_retention_vs_base']) * 100:.1f}%" if not sub_20.empty else "—"
                    audit_badges.append(
                        dict(
                            label="A 股中性线因果风控叠层消融 (v2.14)",
                            experiment_id=str(r["id"]),
                            summary=(
                                f"`{pol}` 在 2026.01–09 回撤削减 `{float(best_26['dd_reduction_bps_vs_base']):+.0f}bps`"
                                f"（MaxDD `{float(best_26['max_drawdown']) * 100:.2f}%`），"
                                f"2020–2025 夏普留存 `{sr_ret}`"
                            ),
                        )
                    )
            break

    for r in discovered_runs:
        if r["track"] == "equities_sector_concentration_2_15":
            p_sc = Path(str(r["path"]))
            if (p_sc / "concentration_summary.csv").exists() and (p_sc / "loso_sector_impact.csv").exists():
                cs_df = pd.read_csv(verify_experiment_file(p_sc, "concentration_summary.csv"))
                ls_df = pd.read_csv(verify_experiment_file(p_sc, "loso_sector_impact.csv"))
                sub_l = ls_df[
                    (ls_df["portfolio_line"] == "neutral_dual_20m")
                    & (ls_df["excluded_sector"] != "NONE_BASELINE")
                ]
                if not cs_df.empty and not sub_l.empty:
                    eff_n = float(cs_df.iloc[0]["mean_effective_n"])
                    ex5 = float(cs_df.iloc[0]["ex_top5_contrib_retention"]) * 100.0
                    min_ret = float(sub_l["sharpe_retention_vs_base"].min()) * 100.0
                    audit_badges.append(
                        dict(
                            label="A 股逐行业剔除 (LOSO) 与集中度审计 (v2.15)",
                            experiment_id=str(r["id"]),
                            summary=(
                                f"有效持股 `{eff_n:.1f}` 只，剔除 Top-5 牛股收益留存 `{ex5:.1f}%`，"
                                f"Top-8 行业逐一剔除后 20M 中性线夏普最低留存 `{min_ret:.1f}%`"
                            ),
                        )
                    )
            break

    for r in discovered_runs:
        if r["track"] == "intraday_exec_stress_2_16":
            p_es = Path(str(r["path"]))
            if (p_es / "exec_stress_scenarios.csv").exists():
                es_df = pd.read_csv(verify_experiment_file(p_es, "exec_stress_scenarios.csv"))
                s50 = es_df[(es_df["symbol"] == "MULTI") & (es_df["scenario"] == "stop_slip_50bps")]
                ssw = es_df[(es_df["symbol"] == "MULTI") & (es_df["scenario"] == "combined_exec_swan")]
                if not s50.empty and not ssw.empty:
                    audit_badges.append(
                        dict(
                            label="赛道 B 4H 执行退化与插针滑点压力 (v2.16)",
                            experiment_id=str(r["id"]),
                            summary=(
                                f"`MULTI` 在 `stop_slip_50bps` 净收益 `{float(s50.iloc[0]['net_return']) * 100:+.2f}%`；"
                                f"`combined_exec_swan` 净收益 `{float(ssw.iloc[0]['net_return']) * 100:+.2f}%`"
                                f"（夏普留存 `{float(ssw.iloc[0]['sharpe_retention_vs_base']) * 100:.1f}%`）"
                            ),
                        )
                    )
            break

    for r in discovered_runs:
        if r["track"] == "equities_rebalance_timing_2_17":
            p_rt = Path(str(r["path"]))
            if (p_rt / "rebalance_tranche_timing.csv").exists() and (p_rt / "execution_lag_decay.csv").exists():
                rt_df = pd.read_csv(verify_experiment_file(p_rt, "rebalance_tranche_timing.csv"))
                lg_df = pd.read_csv(verify_experiment_file(p_rt, "execution_lag_decay.csv"))
                sub_t = rt_df[(rt_df["portfolio_line"] == "all4_long") & (rt_df["tranche"] != "tranche_4way_blend")]
                sub_b = rt_df[(rt_df["portfolio_line"] == "all4_long") & (rt_df["tranche"] == "tranche_4way_blend")]
                sub_l5 = lg_df[(lg_df["portfolio_line"] == "all4_long") & (lg_df["total_exec_delay_label"] == "T+5")]
                if not sub_t.empty and not sub_b.empty and not sub_l5.empty:
                    audit_badges.append(
                        dict(
                            label="A 股四相位调仓运气与执行延迟衰减 (v2.17)",
                            experiment_id=str(r["id"]),
                            summary=(
                                f"4 相位夏普最低留存 `{float(sub_t['sharpe_retention_vs_mend'].min()) * 100:.1f}%`；"
                                f"4 路错峰合成夏普 `{float(sub_b.iloc[0]['sharpe_2020_2025']):.3f}`；"
                                f"`T+5` 延迟留存 `{float(sub_l5.iloc[0]['sharpe_retention_vs_t1']) * 100:.1f}%`"
                            ),
                        )
                    )
            break

    for r in discovered_runs:
        if r["track"] == "equities_weight_perturbation_2_18":
            p_wp = Path(str(r["path"]))
            if (p_wp / "perturbation_envelope_summary.csv").exists():
                pe_df = pd.read_csv(verify_experiment_file(p_wp, "perturbation_envelope_summary.csv"))
                sub_l = pe_df[pe_df["portfolio_line"] == "all4_long"]
                if not sub_l.empty:
                    row_l = sub_l.iloc[0]
                    audit_badges.append(
                        dict(
                            label="A 股 LOFO 与 ±20% 权重扰动稳健性 (v2.18)",
                            experiment_id=str(r["id"]),
                            summary=(
                                f"`all4_long` 纯等权夏普留存 `{float(row_l['equal_weight_retention']) * 100:.1f}%`；"
                                f"10 组 ±20% 扰动夏普留存 `{float(row_l['min_retention']) * 100:.1f}% ~ {float(row_l['max_retention']) * 100:.1f}%`"
                            ),
                        )
                    )
            break

    report: dict[str, object] = dict(
        generated_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        deployable=DEPLOYABLE,
        holdout_promoted=HOLDOUT_PROMOTED,
        ashare_as_of_date=str(target_eq_dt.date()),
        track_a_equities=dict(
            indices=idx_rows,
            csi1000_minus_csi300_60d=round(spread_60, 4),
            style_regime_note=style_note,
            paper_book_snapshot=paper_snap,
        ),
        track_b_crypto=crypto_rows,
        cross_asset_risk_gate=gate_doc,
        audit_badges=audit_badges,
    )

    out_root = output_dir or (store.paths.paper_root / "briefings")
    out_root.mkdir(parents=True, exist_ok=True)
    tag = target_eq_dt.strftime("%Y%m%d")
    json_p = out_root / f"briefing_{tag}.json"
    md_p = out_root / f"briefing_{tag}.md"
    json_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
    md_p.write_text(build_briefing_markdown(report), encoding="utf8")
    return json_p, md_p, report
