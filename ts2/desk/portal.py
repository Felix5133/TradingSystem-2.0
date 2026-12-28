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
            ("maker_15m_summary.csv", "15m 震荡区间冻结价值区边缘拒绝：主动 Taker vs 双边被动 Maker 限价回归消融"),
            ("mtf_execution_summary.csv", "跨周期 4H 趋势信号 + 1H 原生微观回踩 Maker 混合执行消融 (1x vs 2x 摩擦)"),
            ("ts_momentum_summary.csv", "16m 1H 滚动分位数多尺度时序动量、波动率突破与三支柱核心消融 (1x vs 2x 摩擦)"),
            ("plateau_grid_summary.csv", "4H 微观门控趋势二维参数高原网格与多币自适应核心 (1x vs 2x 摩擦)"),
            ("regime_breakdown.csv", "16 个月三阶段行情状态子样本分解 (2024H1 / 2024H2 / 2025Q1-04)"),
            ("vif_audit.csv", "横截面正交去共线 VIF 审计表 (目标 VIF < 1.5)"),
            ("factor_ic_audit.csv", "横截面月度 Spearman RankIC / ICIR / Newey-West HAC 统计审计表"),
            ("exec_5m_algo_summary.csv", "A 股 T+1 调仓日内 5 分钟高频执行算法 (Open / 早盘 TWAP / 全日 VWAP / 尾盘 TWAP) 滑点审计"),
            ("ch3_attribution.csv", "中国三因子 (CH-3) Newey-West HAC 阿尔法归因"),
            ("dividend_tax_audit.csv", "A 股 FIFO 差别化股息红利税 (20%/10%/0%) 真实损耗审计"),
            ("hedging_reality_summary.csv", "200万–4000万 200 元/点离散整手 IC/IM 期指 vs 宽基 ETF 融券对冲对比"),
            ("neutral_summary.csv", "税后离散整手跨市值带残差下行波动率动态中性配置与自由现金增强对比"),
            ("drawdown_episodes.csv", "跨赛道 Top-5 水下回撤四因子正交归因解剖 (Beta / 风格基差 / 特质 Alpha / 摩擦拖累)"),
            ("crisis_stress_matrix.csv", "四大真实历史流动性与去杠杆危机窗口压力测试矩阵"),
            ("multiple_testing_audit.csv", "多重假设检验与过拟合概率审计 (HAC / BY-FDR / DSR / CSCV PBO)"),
            ("capacity_summary.csv", "A 股多市值带真实整手与 1% ADV 流动性排队容量压力测试"),
            ("structural_invariance_summary.csv", "A 股跨财报源 (quarter vs r3_filings 直接现金流) × 跨行业体系 (申万 vs 证监会 CSRC) 2×2 税后结构稳健性汇总"),
            ("cross_source_congruence.csv", "跨数据源与跨行业体系净值相关性、夏普留存率与入选持仓 Jaccard 重合度审计"),
            ("st_source_cross_audit.csv", "A 股 ST 风险警示三源交叉核验汇总 (主面板 vs Qlib vs Baostock)"),
            ("st_blindspot_codes.csv", "主面板 ST 标签漏标盲区个股清单"),
            ("st_delist_stress_summary.csv", "四市值带与 2000 万税后中性组合 ST 屏蔽及极端退市核销 (-50%/-80%/-100%) 压力测试"),
            ("quote_reconcile_by_date.csv", "A 股 2020–2025 月首/月末独立第三方行情报价逐日交叉对账表"),
            ("quote_reconcile_outliers.csv", "月边界独立行情超阈值 (>50bps) 报价偏差个股明细"),
            ("quote_reconcile_portfolio_impact.csv", "独立第三方月边界报价替换对四档旗舰与 2000 万税后中性组合净值/夏普影响核验"),
            ("factor_decay_horizons.csv", "A 股一梯队核心因子与合成总分多持有期 (1m/2m/3m/6m) RankIC 衰减与 HAC 审计"),
            ("factor_ic_by_year.csv", "A 股单因子与合成总分逐自然年 (2020–2026) 1m RankIC 与多空分位收益矩阵"),
            ("turnover_frontier_summary.csv", "A 股 9 组持仓宽度×留仓迟滞税后换手-成本帕累托前沿 (1x/2x/3x 摩擦)"),
            ("strategy_regime_matrix.csv", "A 股因果宏观/风格/波动率状态机条件绩效矩阵 (2020–2025 vs 2026.01–09)"),
            ("ch3_style_decoupling.csv", "CH-3 冻结主样本暴露与 2026 风格脱钩/纯 Alpha 加法归因拆解"),
            ("factor_regime_ic.csv", "核心单因子与总分跨宏观趋势及 CH-3 风格象限条件 1m RankIC 矩阵"),
            ("joint_stress_matrix.csv", "跨赛道相关性归 1 与同步尾部危机压力测试矩阵 (裸组合 vs RiskGuard)"),
            ("guard_protection_delta.csv", "RiskGuard 硬风控网关在极端相关性危机下的回撤与 CVaR 削减增益"),
            ("neutral_overlay_summary.csv", "A 股中性线 6 套严格因果风控叠层消融与 2026 回撤防御汇总 (含 15bps 切换摩擦)"),
            ("concentration_summary.csv", "A 股组合持仓宽度、有效持股数 (Effective N)、HHI 与去极值盈利归因汇总"),
            ("sector_exposure_summary.csv", "A 股申万行业组历史持仓权重分布汇总"),
            ("stock_pnl_top20.csv", "2020–2025 个股累计收益贡献 Top-10 盈利与 Top-10 拖累明细"),
            ("loso_sector_impact.csv", "A 股 Top-8 申万行业逐一剔除 (Leave-One-Sector-Out) 税后稳健性压力测试"),
            ("rebalance_tranche_timing.csv", "A 股月内四相位 (月末/D5/D10/D15) 调仓运气与四路错峰合成稳健性审计"),
            ("execution_lag_decay.csv", "A 股月末信号 T+1 / T+2 / T+3 / T+5 执行延迟衰减审计"),
            ("weight_perturbation_matrix.csv", "A 股逐因子剔除 (LOFO)、零权重纯等权与 ±20% 权重扰动税后稳健性矩阵"),
            ("perturbation_envelope_summary.csv", "±20% 权重扰动包络与纯等权对照汇总"),
            ("ashare_exec_stress_summary.csv", "A 股 7 档极端流动性与非线性冲击执行压力矩阵"),
            ("ashare_exec_order_friction.csv", "A 股极端执行情景订单拒单/部分成交与完成率明细"),
            ("basis_breakeven_thresholds.csv", "期指年化贴水盈亏平衡与 ETF 融券切换临界阈值"),
            ("basis_margin_stress_summary.csv", "A 股 2000 万税后中性线 9 档期指贴水×保证金压力与 ETF 锚点矩阵"),
            ("band_risk_decomposition.csv", "A 股四市值带 Euler 风险贡献、分散化比率与相关性分解"),
            ("lobo_band_impact.csv", "A 股逐市值带剔除 (LOBO) 边际夏普贡献审计"),
            ("band_yearly_attribution.csv", "A 股四市值带逐自然年收益、相关性与集中度 HHI 归因"),
            ("band_tail_correlation.csv", "A 股市场最差 10% 下跌日 vs 正常日带间尾部相关性跳升审计"),
            ("dual_leg_hedge_attribution.csv", "A 股各市值带与大小盘腿相对 IM/IC 指数超额及动态权重归因"),
            ("trade_distribution_summary.csv", "赛道 B 逐笔交易级胜率、盈亏比、PF、持仓时长、连亏与 MFE 回吐统计"),
            ("outlier_removal_survival.csv", "赛道 B 剔除 Top-1/3/5/10% 最大盈利单后的净 R 与 PF 留存审计"),
            ("monte_carlo_order_stress.csv", "赛道 B 2,000 次交易顺序随机重排蒙特卡洛最大回撤与连亏压力分布"),
            ("plateau_trade_envelope.csv", "赛道 B 4H 微观门控参数高原网格交易级指标包络汇总"),
            ("yearly_vif_drift.csv", "A 股主配方逐自然年×市值带 VIF 漂移审计"),
            ("recipe_vif_summary.csv", "A 股各配方全样本峰值 VIF 与 1.5 越界统计"),
            ("factor_pairwise_corr_stability.csv", "A 股一梯队因子成对 Spearman 相关性与 2026 漂移审计"),
            ("yearly_factor_coverage.csv", "A 股核心因子逐年×市值带非空覆盖率审计"),
            ("pillar2_vif_audit.csv", "TS 3.0 第二正交 Alpha 支柱与联合配方 VIF 审计 (目标 < 1.5)"),
            ("pillar2_ic_audit.csv", "TS 3.0 第二正交 Alpha 支柱 RankIC / ICIR / Newey-West HAC 审计"),
            ("pillar_orthogonality_audit.csv", "TS 3.0 双支柱横截面打分与实现日收益正交性审计"),
            ("pillar2_neutral_summary.csv", "TS 3.0 2000 万税后离散 IC+IM 双支柱中性配置汇总"),
            ("pillar2_summary.csv", "TS 3.0 双支柱四市值带与组合多头/中性阶段业绩汇总"),
            ("rev_cool_vif_audit.csv", "TS 3.0 v3.3 残差反转+资金流降温假说与联合配方 VIF 审计 (目标 < 1.5)"),
            ("rev_cool_ic_audit.csv", "TS 3.0 v3.3 残差反转+资金流降温 RankIC / Newey-West HAC 审计"),
            ("rev_cool_horizon_decay.csv", "TS 3.0 v3.3 残差反转+资金流降温多持有期 (1m/2m/3m/6m) 衰减审计"),
            ("rev_cool_yearly_ic.csv", "TS 3.0 v3.3 残差反转+资金流降温逐自然年 (2020–2026) IC 稳定性"),
            ("rev_cool_friction_stress.csv", "TS 3.0 v3.3 多头组合 1x/2x/3x 摩擦压力与控换手对比"),
            ("rev_cool_neutral_summary.csv", "TS 3.0 v3.3 2000 万税后离散 IC+IM 残差反转+资金流降温中性对比"),
            ("utc_4h_slot_breakdown.csv", "赛道 B 24/7 UTC 4H 时段槽位收益与夏普分布"),
            ("weekday_breakdown.csv", "赛道 B UTC 星期一至星期日收益与胜率分布"),
            ("weekend_vs_weekday_summary.csv", "赛道 B 工作日 vs 周末收益、波动率与占比对照"),
            ("entry_session_trade_quality.csv", "赛道 B 亚/欧/美三大开仓流动性会话交易质量归因"),
            ("holdout_eval_summary.csv", "TS 3.0 赛道 B 一次性独立封存集 (Sealed Holdout) 评估汇总"),
            ("holdout_vs_seen_comparison.csv", "独立封存集 vs 已查看研究期夏普对比"),
            ("universe_portfolio_summary.csv", "TS 3.0 多币截面套利轮动与趋势分散组合汇总 (1x vs 2x 摩擦)"),
            ("universe_symbol_breakdown.csv", "TS 3.0 多币宇宙单币种趋势与资金费率套利分窗表现"),
            ("universe_diversification_audit.csv", "TS 3.0 多币截面相关性、分散化比率与 BTC 崩盘尾部相关审计"),
            ("universe_leave_one_coin_out.csv", "TS 3.0 多币宇宙逐币剔除 (LOCO) 稳健性压力测试"),
            ("tca_ashare_algo_summary.csv", "TS 3.0 赛道 A 离线 OMS/EMS 执行算法 (OPEN/TWAP/VWAP) TCA 滑点闭环汇总"),
            ("tca_crypto_maker_vs_taker.csv", "TS 3.0 赛道 B 10 币套利 Taker vs Post-Only Maker TCA 成交率与成本对比"),
            ("tca_carry_maker_pnl_impact.csv", "TS 3.0 混合 Maker→Taker 对 10 币套利篮子净收益与夏普影响"),
            ("oms_risk_gate_audit.csv", "TS 3.0 离线 OMS 前置风控拦截与 SHA256 哈希链审计"),
            ("event_feed_summary.csv", "TS 3.0 v3.4 非结构化公告/事件风险源分布汇总"),
            ("event_avoidance_alpha.csv", "TS 3.0 v3.4 A 股事件雷达 20D 排雷超额收益与尾部暴跌规避率"),
            ("event_radar_ashare_comparison.csv", "TS 3.0 v3.4 A 股四市值带与 20M 中性事件雷达反事实对比"),
            ("event_radar_cross_track_guard.csv", "TS 3.0 v3.4 跨赛道 RiskGuard 事件雷达叠加层反事实对比"),
            ("event_oms_gate_audit.csv", "TS 3.0 v3.4 离线 OMS 前置风控事件拦截与卖单放行审计"),
            ("carry_plateau_grid.csv", "16m 8H 资金费率套利二维迟滞阈值与冷却期参数高原网格"),
            ("carry_stress_scenarios.csv", "8H 资金费率套利极端基差滑点 / 3x 负费率 / 50bps ADL 联合黑天鹅压力矩阵"),
            ("exec_stress_scenarios.csv", "赛道 B 4H 微观趋势与多币核心 8 档极端执行退化/插针滑点压力矩阵"),
            ("blend_envelope_summary.csv", "赛道 B 跨币混合层 48 组参数高原包络汇总 (1x vs 2x 摩擦)"),
            ("blend_marginal_summary.csv", "跨币混合层单维度边缘敏感性汇总 (回看窗口 / 再平衡频率 / 费率切换阈值)"),
            ("blend_plateau_grid.csv", "跨币混合层 48 组网格与静态零参数对照全量明细"),
            ("scale_vehicle_comparison.csv", "跨赛道 5 档资本规模对冲工具胜出对照与最小起投门槛"),
            ("joint_scale_summary.csv", "跨赛道 5 档资本规模 × 对冲工具 × 配置器全量可执行性矩阵"),
            ("joint_rebal_summary.csv", "跨赛道 10 组再平衡频率/漂移带/划转延迟压力汇总"),
            ("rebal_policy_recommendation.csv", "跨赛道再平衡最优漂移带与 3 日延迟 25bps 划转压测建议"),
            ("drift_summary.csv", "四大旗舰严格因果滚动夏普/波动与 CUSUM 下行漂移监测汇总"),
            ("cross_track_corr_drift.csv", "跨赛道 60 日滚动相关系数漂移与脱钩监测"),
            ("cusum_alerts.csv", "策略 CUSUM 下行漂移预警与峰值明细"),
            ("production_gate_summary.csv", "跨赛道税后实盘口径袖套配置与硬风控网关汇总 (1x vs 2x 联合摩擦)"),
            ("bootstrap_tail_risk.csv", "2,000 次环形区块自助 (Circular Block Bootstrap) VaR / CVaR / 溃疡指数与年度回撤越界概率"),
            ("joint_friction_retention.csv", "跨赛道配置器 1x vs 2x 联合摩擦夏普留存率与年化拖累对比"),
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
        non_html_sig = tuple(sorted((str(k), str(v)) for k, v in comp.items() if not str(k).endswith(".html")))
        runs.append(
            dict(
                id=child.name,
                path=child,
                version=str(proto.get("version", "unknown")),
                track=str(proto.get("track", "general")),
                created_utc=str(proto.get("created_utc", "")),
                files=len(comp),
                has_dashboard=(child / "dashboard.html").exists(),
                artifact_fingerprint=non_html_sig,
            )
        )
    runs.sort(key=lambda r: str(r["created_utc"]), reverse=True)
    return runs


def pair_audited_runs(runs: list[dict[str, object]]) -> list[dict[str, object]]:
    """Group sealed runs sharing identical non-HTML SHA256 artifact fingerprints into (main, replica) pairs."""
    buckets: dict[object, list[dict[str, object]]] = {}
    unpaired: list[dict[str, object]] = []
    for r in runs:
        fp = r.get("artifact_fingerprint")
        if fp:
            buckets.setdefault(fp, []).append(r)
        else:
            unpaired.append(dict(r, replica_id=None, replica_count=0, replica_matched=False))

    paired: list[dict[str, object]] = []
    for grp in buckets.values():
        ordered = sorted(grp, key=lambda x: str(x["created_utc"]))
        main_run = dict(ordered[0])
        replicas = ordered[1:]
        main_run["replica_id"] = str(replicas[0]["id"]) if replicas else None
        main_run["replica_count"] = len(replicas)
        main_run["replica_matched"] = len(replicas) >= 1
        paired.append(main_run)

    all_groups = paired + unpaired
    all_groups.sort(key=lambda r: str(r["created_utc"]), reverse=True)
    return all_groups


def _extract_flagship_scorecards(runs: list[dict[str, object]]) -> list[dict[str, str]]:
    """Extract live top-line metrics from latest sealed Track A, Track B, and Cross-Asset Gate runs."""
    cards: list[dict[str, str]] = []

    # 1) Track A flagship / after-tax discrete neutral
    for r in runs:
        p = Path(str(r["path"]))
        ns = p / "neutral_summary.csv"
        if ns.exists():
            df = pd.read_csv(ns)
            sub = df[df["strategy"] == "neutral/equal_rf_cash"]
            if not sub.empty:
                row = sub.iloc[0]
                cards.append(
                    dict(
                        pillar="赛道 A · 税后 2000 万离散 IC+IM 中性",
                        strategy="neutral/equal_rf_cash",
                        headline=f"Sharpe {_fmt_num(row['sharpe_2020_2025'], 3)}",
                        detail=f"2020-25 年化 {_fmt_pct(row['annual_2020_2025'])} ｜ MaxDD {_fmt_pct(row['max_dd_2020_2025'])} ｜ 自由现金增厚 +{_fmt_num(row['cash_yield_boost_bps'], 1)} bps",
                        exp_id=str(r["id"])[:8],
                    )
                )
                break

    # 2) Track B 16-month 4H Multi-Crypto Vol-Adaptive Core
    for r in runs:
        p = Path(str(r["path"]))
        ps = p / "plateau_grid_summary.csv"
        if ps.exists():
            df = pd.read_csv(ps)
            sub = df[df["strategy"] == "MULTI/4h/vol_adaptive_core/cost_1x"]
            if not sub.empty:
                row = sub.iloc[0]
                cards.append(
                    dict(
                        pillar="赛道 B · 16m 4H 多币反波动率自适应核心",
                        strategy="MULTI/4h/vol_adaptive_core (1x)",
                        headline=f"Sharpe {_fmt_num(row['sharpe_ann'], 3)}",
                        detail=f"16m 净收益 {_fmt_pct(row['net_return'])} ｜ MaxDD {_fmt_pct(row['max_drawdown'])} ｜ 48/48 参数高原全盈利",
                        exp_id=str(r["id"])[:8],
                    )
                )
                break

    # 3) Cross-Asset Post-Tax Production Gate (fallback to Phase-4 Gate HRP)
    found_gate_card = False
    for r in runs:
        p = Path(str(r["path"]))
        pgs = p / "production_gate_summary.csv"
        if pgs.exists():
            df = pd.read_csv(pgs)
            sub = df[df["strategy"] == "prod_gate/hrp/cost_1x"]
            if not sub.empty:
                row = sub.iloc[0]
                cards.append(
                    dict(
                        pillar="跨赛道税后实盘网关 · HRP + RiskGuard",
                        strategy="prod_gate/hrp/cost_1x",
                        headline=f"Sharpe {_fmt_num(row['sharpe'], 3)}",
                        detail=f"年化净收益 {_fmt_pct(row['annual_return'])} ｜ MaxDD {_fmt_pct(row['max_drawdown'])} ｜ 平均仓位 {_fmt_num(row['mean_invested'] * 100, 1)}%",
                        exp_id=str(r["id"])[:8],
                    )
                )
                found_gate_card = True
                break
    if not found_gate_card:
        for r in runs:
            p = Path(str(r["path"]))
            gs = p / "gate_summary.csv"
            if gs.exists():
                df = pd.read_csv(gs)
                sub = df[df["method"] == "hrp"]
                if not sub.empty:
                    row = sub.iloc[0]
                    cards.append(
                        dict(
                            pillar="跨赛道网关 · 5% 收缩协方差 HRP + RiskGuard",
                            strategy="gate/hrp",
                            headline=f"Sharpe {_fmt_num(row['sharpe'], 3)}",
                            detail=f"年化净收益 {_fmt_pct(row['annual_return'])} ｜ MaxDD {_fmt_pct(row['max_drawdown'])} ｜ 平均仓位 {_fmt_num(row['mean_invested'] * 100, 1)}%",
                            exp_id=str(r["id"])[:8],
                        )
                    )
                    break

    return cards


def discover_paper_books(paper_root: Path) -> list[dict[str, object]]:
    """Discover both Track A (`paper_book.json`) and Track B (`crypto_book.json`) offline paper books."""
    items: list[dict[str, object]] = []
    if not paper_root.exists():
        return items

    for bp in sorted(paper_root.glob("*/paper_book.json")):
        try:
            doc = json.loads(bp.read_text(encoding="utf8"))
        except Exception:
            continue
        bdir = bp.parent
        nav_p = bdir / "nav_history.csv"
        eq_val = float(doc.get("cash", 0.0))
        cum_ret = float("nan")
        max_dd = float("nan")
        if nav_p.exists():
            try:
                ndf = pd.read_csv(nav_p)
                if not ndf.empty:
                    eq_val = float(ndf["total_equity"].iloc[-1])
                    if "cum_return" in ndf.columns:
                        cum_ret = float(ndf["cum_return"].iloc[-1])
                    if "drawdown" in ndf.columns:
                        max_dd = float(ndf["drawdown"].min())
            except Exception:
                pass
        dash_p = bdir / "paper_dashboard.html"
        items.append(
            dict(
                name=bdir.name,
                track_label="赛道 A (A 股)",
                preset_or_strategy=str(doc.get("preset", "-")),
                unit="元",
                last_date=str(doc.get("last_mark_date") or doc.get("last_signal_date") or "-"),
                ending_equity=eq_val,
                cum_return=cum_ret,
                max_drawdown=max_dd,
                dashboard_rel_link=(f"../paper_desk/{bdir.name}/paper_dashboard.html" if dash_p.exists() else ""),
            )
        )

    for cp in sorted(paper_root.glob("*/crypto_book.json")):
        try:
            doc = json.loads(cp.read_text(encoding="utf8"))
        except Exception:
            continue
        bdir = cp.parent
        dash_p = bdir / "crypto_dashboard.html"
        items.append(
            dict(
                name=bdir.name,
                track_label="赛道 B (加密 4H)",
                preset_or_strategy=str(doc.get("strategy", "-")),
                unit="USDT",
                last_date=str(doc.get("end_utc", "-"))[:10],
                ending_equity=float(doc.get("ending_equity", 0.0)),
                cum_return=float(doc.get("cum_return", float("nan"))),
                max_drawdown=float(doc.get("max_drawdown", float("nan"))),
                dashboard_rel_link=(f"../paper_desk/{bdir.name}/crypto_dashboard.html" if dash_p.exists() else ""),
            )
        )

    for jp in sorted(paper_root.glob("*/joint_book.json")):
        try:
            doc = json.loads(jp.read_text(encoding="utf8"))
        except Exception:
            continue
        bdir = jp.parent
        dash_p = bdir / "joint_dashboard.html"
        items.append(
            dict(
                name=bdir.name,
                track_label="跨赛道联合 (A+B)",
                preset_or_strategy=f"joint/{doc.get('method', '-')}",
                unit="元",
                last_date=str(doc.get("end_date", "-")),
                ending_equity=float(doc.get("ending_equity", 0.0)),
                cum_return=float(doc.get("cum_return", float("nan"))),
                max_drawdown=float(doc.get("max_drawdown", float("nan"))),
                dashboard_rel_link=(f"../paper_desk/{bdir.name}/joint_dashboard.html" if dash_p.exists() else ""),
            )
        )
    return items


def build_research_portal(paths: DataPaths | None = None, output_path: Path | None = None) -> Path:
    """Generate unified zero-dependency dark HTML portal (`experiments/portal.html`)."""
    paths = paths or DataPaths()
    runs = discover_audited_runs(paths.experiments_root)
    paired_runs = pair_audited_runs(runs)
    scorecards = _extract_flagship_scorecards(paired_runs)
    paper_books = discover_paper_books(paths.paper_root)
    target = output_path or (paths.experiments_root / "portal.html")
    target.parent.mkdir(parents=True, exist_ok=True)

    card_html = ""
    if scorecards:
        c_parts = []
        for c in scorecards:
            c_parts.append(
                f'<div class="card"><div class="card-k">{escape(c["pillar"])}</div>'
                f'<div class="card-v">{escape(c["headline"])}</div>'
                f'<div class="card-s"><code>{escape(c["strategy"])}</code> (<code>{escape(c["exp_id"])}</code>)</div>'
                f'<div class="card-d">{escape(c["detail"])}</div></div>'
            )
        card_html = f'<div class="cards">{"".join(c_parts)}</div>'

    row_parts = []
    matched_groups = sum(1 for r in paired_runs if r.get("replica_matched"))
    for r in paired_runs:
        rid = escape(str(r["id"]))
        rep_id = r.get("replica_id")
        if rep_id:
            rep_cell = f'<span class="ok">✓ 双跑一致</span> <code>{escape(str(rep_id)[:12])}…</code>'
        else:
            rep_cell = '<span class="muted">单跑已封印</span>'
        dash_cell = f'<a href="{rid}/dashboard.html">打开看板</a>' if r["has_dashboard"] else "—"
        row_parts.append(
            f"<tr><td><code>{escape(str(r['version']))}</code></td>"
            f"<td>{escape(str(r['track']))}</td>"
            f"<td><code>{rid}</code></td>"
            f"<td>{rep_cell}</td>"
            f"<td>{escape(str(r['created_utc'])[:19].replace('T', ' '))} UTC</td>"
            f"<td>{r['files']}</td>"
            f"<td>{dash_cell}</td></tr>"
        )
    run_rows = "".join(row_parts)

    pb_rows_parts = []
    for pb in paper_books:
        link_url = str(pb["dashboard_rel_link"])
        link_cell = f'<a href="{escape(link_url)}">打开运营看板</a>' if link_url else "—"
        pb_rows_parts.append(
            f"<tr><td><code>{escape(str(pb['name']))}</code></td>"
            f"<td>{escape(str(pb['track_label']))}</td>"
            f"<td><code>{escape(str(pb['preset_or_strategy']))}</code></td>"
            f"<td>{escape(str(pb['last_date']))}</td>"
            f"<td>{float(pb['ending_equity']):,.2f} {escape(str(pb['unit']))}</td>"
            f"<td>{_fmt_pct(pb['cum_return'])}</td>"
            f"<td>{_fmt_pct(pb['max_drawdown'])}</td>"
            f"<td>{link_cell}</td></tr>"
        )
    paper_rows_html = "".join(pb_rows_parts)

    board_banner_html = ""
    b_json_p = paths.paper_root / "crypto_board" / "latest_board.json"
    b_html_p = paths.paper_root / "crypto_board" / "latest_board.html"
    if b_json_p.exists() and b_html_p.exists():
        try:
            bdoc = json.loads(b_json_p.read_text(encoding="utf8"))
            b_items = []
            for sym, sdoc in dict(bdoc.get("symbols") or {}).items():
                cf = dict(sdoc.get("confluence") or {})
                b_items.append(
                    f"<code>{escape(str(sym))}</code>: <strong>{escape(str(cf.get('actionable_regime', '-')))}</strong> "
                    f"({float(cf.get('confluence_score') or 0.0):+.3f})"
                )
            board_banner_html = (
                '<div class="panel"><h2>赛道 B 15m/1h/4h 多周期只读微结构信号看板</h2>'
                f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px">'
                f'<div>快照标签：<code>{escape(str(bdoc.get("board_tag", "latest")))}</code> ｜ {" ｜ ".join(b_items)}</div>'
                f'<a href="../paper_desk/crypto_board/latest_board.html">打开多周期看盘看板</a></div></div>'
            )
        except Exception:
            pass

    dossier_banner_html = ""
    d_json_p = paths.paper_root / "dossier" / "ts2_executive_dossier.json"
    d_html_p = paths.paper_root / "dossier" / "ts2_executive_dossier.html"
    if d_json_p.exists() and d_html_p.exists():
        try:
            ddoc = json.loads(d_json_p.read_text(encoding="utf8"))
            dossier_banner_html = (
                '<div class="panel"><h2>机构级一页式尽调白皮书 (Executive Due-Diligence Dossier)</h2>'
                '<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px">'
                f'<div>系统体检：<code>{escape(str(ddoc.get("doctor_status", "-")))}</code> ｜ '
                f'封印实验：<code>{ddoc.get("sealed_experiments", 0)}</code> 批 ｜ '
                f'双跑一致：<code>{ddoc.get("replica_matched_groups", 0)}/{ddoc.get("paired_groups", 0)}</code> 组</div>'
                '<a href="../paper_desk/dossier/ts2_executive_dossier.html">打开一页式尽调白皮书</a></div></div>'
            )
        except Exception:
            pass

    calendar_banner_html = ""
    c_json_p = paths.paper_root / "ops" / "ts2_monthly_calendar.json"
    c_html_p = paths.paper_root / "ops" / "ts2_monthly_calendar.html"
    if c_json_p.exists() and c_html_p.exists():
        try:
            cdoc = json.loads(c_json_p.read_text(encoding="utf8"))
            calendar_banner_html = (
                '<div class="panel"><h2>四大旗舰月度收益热力日历与水下恢复诊断</h2>'
                '<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px">'
                f'<div>覆盖核心旗舰：<code>{cdoc.get("strategies_included", 0)}</code> 条 ｜ '
                f'生成时间：<code>{escape(str(cdoc.get("generated_utc", "-")))}</code></div>'
                '<a href="../paper_desk/ops/ts2_monthly_calendar.html">打开月度收益热力日历</a></div></div>'
            )
        except Exception:
            pass

    reconcile_banner_html = ""
    rc_json_p = paths.paper_root / "ops" / "latest_paper_reconcile.json"
    if rc_json_p.exists():
        try:
            rcdoc = json.loads(rc_json_p.read_text(encoding="utf8"))
            rc_parts = [
                f"<code>{escape(str(it['book_name']))}</code>: <strong>{escape(str(it['verdict']))}</strong>"
                for it in list(rcdoc.get("items") or [])
            ]
            reconcile_banner_html = (
                '<div class="panel"><h2>模拟盘 vs 封印研究回测逐日对账状态</h2>'
                f'<div>对账账本：<code>{rcdoc.get("books_reconciled", 0)}</code> 套 ｜ '
                f'精确一致：<code>{rcdoc.get("exact_matches", 0)}</code> 套 ｜ {" ｜ ".join(rc_parts)}</div></div>'
            )
        except Exception:
            pass

    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8" />
<title>交易系统 2.0 · 双线统一离线研究门户</title>
<style>
:root{{--bg:#0b1120;--panel:#111827;--border:#334155;--text:#e2e8f0;--muted:#94a3b8;--accent:#38bdf8;--ok:#34d399}}
body{{margin:0;padding:24px;background:var(--bg);color:var(--text);font:13.5px/1.6 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}}
.wrap{{max-width:1320px;margin:0 auto}}h1{{margin:0 0 6px;font-size:24px}}h2{{margin:0 0 12px;font-size:17px;color:var(--accent)}}
.sub{{color:var(--muted);font-size:12.5px;margin-bottom:18px}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:14px;margin-bottom:18px}}
.card{{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:15px 16px}}
.card-k{{color:var(--muted);font-size:12px;font-weight:600}}.card-v{{color:var(--ok);font-size:24px;font-weight:700;margin:4px 0}}
.card-s{{margin-bottom:6px}}.card-d{{color:#cbd5e1;font-size:12.5px}}
.panel{{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:16px;margin-bottom:18px;overflow-x:auto}}
table{{border-collapse:collapse;width:100%;font-size:13px;white-space:nowrap}}
th,td{{border-bottom:1px solid var(--border);padding:8px 10px;text-align:right}}
th{{background:#0f172a;color:#cbd5e1}}td:first-child,th:first-child,td:nth-child(2),th:nth-child(2),td:nth-child(3),th:nth-child(3),td:nth-child(4),th:nth-child(4){{text-align:left}}
a{{color:var(--accent);text-decoration:none;font-weight:600}}a:hover{{text-decoration:underline}}
.ok{{color:var(--ok);font-weight:600}}.muted{{color:var(--muted)}}
code{{background:#1e293b;padding:2px 6px;border-radius:4px;font-size:12px}}
pre{{background:#0f172a;border:1px solid var(--border);border-radius:8px;padding:12px;font-size:12.5px;color:#cbd5e1}}
</style></head><body><div class="wrap">
<h1>交易系统 2.0 · 双线统一离线研究与审计门户</h1>
<div class="sub">生成时间：{now_str} ｜ 已封印实验目录：{len(runs)} 个（折叠为 {len(paired_runs)} 组独立实验，其中 {matched_groups} 组通过 <code>--replica</code> 双跑逐字节 SHA256 核验）｜ 严格只读上游，零私钥，零外链</div>
{card_html}
<div class="panel"><h2>1. 已审计实验与双跑复现配对矩阵（A 股正交多因子 + 日内微观结构 + 跨赛道风控与回撤解剖）</h2>
<table><thead><tr><th>实验版本</th><th>赛道</th><th>主实验 UUID</th><th>Replica 双跑校验</th><th>创建时间</th><th>校验文件数</th><th>交互看板</th></tr></thead>
<tbody>{run_rows or '<tr><td colspan="7">暂无已审计实验</td></tr>'}</tbody></table></div>
<div class="panel"><h2>2. 本地离线模拟盘账本总览（赛道 A + 赛道 B + 跨赛道联合）</h2>
<table><thead><tr><th>账本目录</th><th>赛道</th><th>预设 / 策略</th><th>最新日期</th><th>期末总权益</th><th>累计收益率</th><th>最大回撤</th><th>运营看板</th></tr></thead>
<tbody>{paper_rows_html or '<tr><td colspan="8">暂无离线模拟盘账本</td></tr>'}</tbody></table></div>
{board_banner_html}
{dossier_banner_html}
{calendar_banner_html}
{reconcile_banner_html}
<div class="panel"><h2>3. 标准 CLI 命令速查</h2>
<pre>python -m pytest -v
python -m ts2.cli doctor
python -m ts2.cli equities-study
python -m ts2.cli capacity-stress
python -m ts2.cli hedge-reality
python -m ts2.cli dividend-ablate
python -m ts2.cli factor-expand
python -m ts2.cli ashare-5m-exec
python -m ts2.cli structural-invariance
python -m ts2.cli st-delist-audit
python -m ts2.cli quote-reconcile-audit
python -m ts2.cli factor-decay-audit
python -m ts2.cli turnover-frontier
python -m ts2.cli regime-diagnostics
python -m ts2.cli neutral-enhance
python -m ts2.cli neutral-overlay-audit
python -m ts2.cli sector-concentration-audit
python -m ts2.cli rebalance-timing-audit
python -m ts2.cli weight-perturbation-audit
python -m ts2.cli ashare-exec-stress
python -m ts2.cli basis-stress-audit
python -m ts2.cli check-config-lock
python -m ts2.cli paper-reconcile
python -m ts2.cli intraday-ablate --symbols BTCUSDT ETHUSDT --interval 4h --include-carry --include-trend
python -m ts2.cli intraday-robustness
python -m ts2.cli intraday-carry-stress
python -m ts2.cli intraday-exec-stress
python -m ts2.cli intraday-blend-sensitivity
python -m ts2.cli intraday-mtf-exec
python -m ts2.cli intraday-15m-maker
python -m ts2.cli intraday-ts-momentum
python -m ts2.cli production-gate
python -m ts2.cli joint-stress-audit
python -m ts2.cli joint-scale-audit
python -m ts2.cli drift-monitor
python -m ts2.cli portfolio-gate --equities-exp experiments/&lt;EQ_UUID&gt; --intraday-exp experiments/&lt;IN_UUID&gt;
python -m ts2.cli drawdown-anatomy --equities-exp experiments/&lt;EQ_UUID&gt; --intraday-exp experiments/&lt;IN_UUID&gt; --gate-exp experiments/&lt;GATE_UUID&gt;
python -m ts2.cli verify experiments/&lt;RUN1&gt; --replica experiments/&lt;RUN2&gt;
python -m ts2.cli audit-all
python -m ts2.cli paper-roll paper_desk/ts2_2026_walkforward_2000w --start 2026-01-01 --end 2026-09-30 --capital 20000000 --accrue-rf-cash
python -m ts2.cli paper-report paper_desk/ts2_2026_walkforward_2000w
python -m ts2.cli crypto-paper-roll paper_desk/ts2_crypto_16m_100k --capital 100000 --cost-mult 1.0
python -m ts2.cli joint-paper-roll paper_desk/ts2_joint_hrp_2000w --method hrp --capital 20000000 --cost-mult 1.0
python -m ts2.cli crypto-signal-board
python -m ts2.cli briefing --date 2026-09-30
python -m ts2.cli export-dossier
python -m ts2.cli calendar-report
python -m ts2.cli check-ingest-readiness
python -m ts2.cli export-audit-bundle
python -m ts2.cli verify-audit-bundle paper_desk/bundles/&lt;BUNDLE&gt;.zip
python -m ts2.cli daily-ops --date 2026-09-30</pre></div>
</div></body></html>"""
    target.write_text(html, encoding="utf8")
    return target
