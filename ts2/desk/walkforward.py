"""Multi-period causal walk-forward paper-book rebalancer and daily joint mark-to-market replay."""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from hashlib import sha256
from html import escape
import json
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DEPLOYABLE, HOLDOUT_PROMOTED, DataPaths
from ..data.store import CausalStore
from ..equities.factors import build_ts2_equity_panel
from .paper import (
    TS2_PAPER_PRESETS,
    _append_audit,
    _compute_pit_futures_hedge_plan,
    apply_simulated_fills,
    compute_paper_mark_snapshot,
    init_paper_book,
    load_paper_book,
    plan_rebalance_from_sample,
)

HedgePlannerFn = Callable[
    [dict[str, object], float, dict[str, float], dict[str, str], pd.Timestamp],
    list[dict[str, object]],
]

NAV_COLUMNS: tuple[str, ...] = (
    "mark_date",
    "total_equity",
    "daily_return",
    "cum_return",
    "drawdown",
    "peak_equity",
    "cash",
    "stock_positions",
    "stale_positions",
    "stock_market_value",
    "stock_unrealized_pnl",
    "futures_short_notional",
    "futures_net_pnl",
    "futures_margin_required",
    "margin_utilization",
    "net_market_exposure",
    "is_rebalance_day",
    "alerts",
)

REBALANCE_COLUMNS: tuple[str, ...] = (
    "signal_date",
    "total_equity_before",
    "futures_settled_pnl",
    "target_stock_budget",
    "target_positions",
    "order_count",
    "sell_orders",
    "buy_orders",
    "sell_notional",
    "buy_notional",
    "turnover_notional",
    "est_fees",
    "short_lots",
    "futures_short_notional",
    "capacity_warnings",
    "ending_cash",
)

_EMPTY_ORDERS_COLUMNS: tuple[str, ...] = (
    "priority",
    "side",
    "code",
    "band",
    "industry",
    "ref_close",
    "current_shares",
    "target_shares",
    "order_shares",
    "target_weight",
    "est_notional",
    "est_fees",
    "adv_share",
    "capacity_check",
    "score",
)


def _extract_day_prices(matrix: pd.DataFrame, dt: pd.Timestamp) -> dict[str, float]:
    if matrix.empty or dt not in matrix.index:
        return {}
    row = matrix.loc[dt]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[-1]
    clean = row.dropna()
    return {str(k): float(v) for k, v in clean.items() if np.isfinite(float(v)) and float(v) > 0.0}


def _augment_exit_holdings_prices(
    sub_dt: pd.DataFrame,
    positions: dict[str, dict[str, object]],
    stock_closes: dict[str, float],
    dt: pd.Timestamp,
) -> pd.DataFrame:
    """Attach tradable close prices for held names that dropped out of `scored_panel` so exits price at market close."""
    if not positions:
        return sub_dt
    present = set(sub_dt["code"].astype(str))
    extra_rows: list[dict[str, object]] = []
    for code, info in sorted(positions.items()):
        if code in present:
            continue
        px = stock_closes.get(code)
        if px is None or not np.isfinite(px) or px <= 0.0:
            continue
        extra_rows.append(
            dict(
                date=dt,
                code=code,
                band="__EXIT_HOLDING__",
                industry=str(info.get("industry", "-")),
                close=float(px),
                adv=np.nan,
            )
        )
    if not extra_rows:
        return sub_dt
    return pd.concat([sub_dt, pd.DataFrame(extra_rows)], ignore_index=True)


def _build_walkforward_report_markdown(
    summary: dict[str, object],
    nav_df: pd.DataFrame,
    rebal_df: pd.DataFrame,
    final_snap: dict[str, object],
) -> str:
    """Render a zero-external-link Chinese Markdown reconciliation report for paper walk-forward replay."""
    preset_name = str(summary["preset"])
    preset_desc = str(TS2_PAPER_PRESETS.get(preset_name, {}).get("description", preset_name))
    gen_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines = [
        f"# TS2 模拟盘跨期连续滚动调仓与逐日盯市对账报告（`{summary['start_date']}` 至 `{summary['end_date']}`）",
        "",
        f"> 生成时间：`{gen_utc}` ｜ 运行模式：`OFFLINE_PAPER_ONLY`（`deployable={DEPLOYABLE}`，`holdout_promoted={HOLDOUT_PROMOTED}`）",
        "> 数据边界声明：严格基于本地只读历史归档（已查看研究数据）离线回放，不接触任何实盘交易接口，亦不构成独立封存集（Sealed Holdout）证明。",
        "",
        "## 1. 区间绩效与风控对账摘要",
        "",
        f"- **策略预设**：`{preset_name}`（{preset_desc}）",
        f"- **回放区间**：`{summary['start_date']}` 至 `{summary['end_date']}`（共 `{summary['trading_days']}` 个交易日，区间调仓 `{summary['rebalance_count']}` 次）",
        f"- **资金与净值**：初始本金 **`{float(summary['initial_capital']):,.2f}` 元** → 期末总权益 **`{float(summary['ending_equity']):,.2f}` 元**（累计净收益率 **`{float(summary['cum_return']) * 100:+.2f}%`**）",
        f"- **风险调整收益**：年化波动率 `{float(summary['vol_ann']) * 100:.2f}%` ｜ 年化夏普比率 **`{float(summary['sharpe_ann']):.2f}`** ｜ 最大水下回撤 **`{float(summary['max_drawdown']) * 100:.2f}%`**",
        f"- **执行与摩擦**：累计委托 `{summary['total_orders']}` 笔 ｜ 累计预估交易摩擦 **`{float(summary['total_est_fees']):,.2f}` 元**"
        + (
            f" ｜ 自由现金滞后无风险计息 **`+{float(summary.get('total_rf_interest_cny', 0.0)):,.2f}` 元**"
            if bool(summary.get("accrue_rf_cash", False))
            else ""
        ),
        f"- **保证金与风控告警**：峰值期指保证金占用率 `{float(summary['peak_margin_utilization']) * 100:.2f}%` ｜ 风控告警触发天数 `{summary['alert_days']}` 天",
        f"- **期末资产结构（`{final_snap['mark_date']}`）**：现金 `{float(final_snap['cash']):,.2f}` 元 ｜ "
        f"股票多头 `{final_snap['stock_positions']}` 只（市值 `{float(final_snap['stock_market_value']):,.2f}` 元，浮盈 `{float(final_snap['stock_unrealized_pnl']):+,.2f}` 元） ｜ "
        f"期指空头名义 `{float(final_snap['futures_short_notional']):,.2f}` 元（净浮盈 `{float(final_snap['futures_net_pnl']):+,.2f}` 元，净市场敞口 `{float(final_snap['net_market_exposure']) * 100:+.2f}%`）",
        "",
        "## 2. 历次调仓与期指对冲换仓明细",
        "",
    ]

    if rebal_df.empty:
        lines.append("- 本回放区间内无调仓信号日，仅执行既有账本持仓的逐日联合盯市估值。")
    else:
        lines.extend(
            [
                "| 调仓日期 | 调仓前总权益(元) | 上期期指结转(元) | 目标股票预算(元) | 卖/买笔数 | 双边成交额(元) | 预估摩擦(元) | 期指空头(手) | >1%ADV警告 | 调仓后现金(元) |",
                "| :---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in rebal_df.itertuples(index=False):
            lines.append(
                f"| `{row.signal_date}` | {float(row.total_equity_before):,.2f} | {float(row.futures_settled_pnl):+,.2f} | "
                f"{float(row.target_stock_budget):,.2f} | {int(row.sell_orders)}/{int(row.buy_orders)} | "
                f"{float(row.turnover_notional):,.2f} | {float(row.est_fees):,.2f} | {int(row.short_lots)} | "
                f"{int(row.capacity_warnings)} | {float(row.ending_cash):,.2f} |"
            )

    lines.extend(
        [
            "",
            "## 3. 逐日联合盯市关键节点抽样",
            "",
            "| 盯市日期 | 总权益(元) | 日收益率 | 累计收益率 | 水下回撤 | 股票市值(元) | 期指净损益(元) | 保证金占用率 | 净市场敞口 | 调仓日 | 风控告警 |",
            "| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
        ]
    )

    if not nav_df.empty:
        key_indices: set[int] = {0, len(nav_df) - 1}
        key_indices.add(int(nav_df["total_equity"].astype(float).idxmax()))
        key_indices.add(int(nav_df["drawdown"].astype(float).idxmin()))
        rebal_idx = nav_df.index[nav_df["is_rebalance_day"].astype(bool)].tolist()
        key_indices.update(int(i) for i in rebal_idx)

        for idx in sorted(key_indices):
            r = nav_df.iloc[idx]
            alert_cell = str(r["alerts"]) if str(r["alerts"]) else "-"
            rebal_cell = "是" if bool(r["is_rebalance_day"]) else "-"
            lines.append(
                f"| `{r['mark_date']}` | {float(r['total_equity']):,.2f} | {float(r['daily_return']) * 100:+.2f}% | "
                f"{float(r['cum_return']) * 100:+.2f}% | {float(r['drawdown']) * 100:.2f}% | "
                f"{float(r['stock_market_value']):,.2f} | {float(r['futures_net_pnl']):+,.2f} | "
                f"{float(r['margin_utilization']) * 100:.1f}% | {float(r['net_market_exposure']) * 100:+.2f}% | "
                f"{rebal_cell} | `{alert_cell}` |"
            )

    lines.append("")
    return "\n".join(lines)


def simulate_paper_walkforward_frames(
    book_dir: Path,
    calendar_slice: pd.DatetimeIndex,
    scored_panel: pd.DataFrame,
    daily_close_matrix: pd.DataFrame,
    index_closes_df: pd.DataFrame,
    *,
    preset: str = "ts2_all4_dual_hedged_ic_im",
    capital: float = 20_000_000.0,
    signal_dates: pd.DatetimeIndex,
    futures_plans_by_date: dict[pd.Timestamp, list[dict[str, object]]] | None = None,
    hedge_planner_fn: HedgePlannerFn | None = None,
    rf_monthly_series: pd.Series | None = None,
    overwrite: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Pure data-driven multi-period paper rebalance & daily joint stock/IC/IM mark-to-market simulator."""
    if DEPLOYABLE is not False or HOLDOUT_PROMOTED is not False:
        raise ValueError("offline safety invariants violated")

    book_dir = Path(book_dir)
    cal_idx = pd.DatetimeIndex(calendar_slice).sort_values()
    if cal_idx.empty:
        raise ValueError("calendar_slice must not be empty")

    book_json = book_dir / "paper_book.json"
    nav_csv = book_dir / "nav_history.csv"
    rebal_csv = book_dir / "roll_rebalances.csv"
    report_md = book_dir / "roll_report.md"

    is_continuing = (not overwrite) and book_json.exists()
    if not is_continuing:
        init_paper_book(book_dir, preset=preset, capital=capital, overwrite=overwrite)

    book_now = load_paper_book(book_dir)
    init_cap = float(book_now["initial_capital"])

    # Determine reference prior equity for day-0 daily_return calculation
    prev_equity = init_cap
    if is_continuing and nav_csv.exists():
        prior_nav = pd.read_csv(nav_csv)
        prior_nav = prior_nav[prior_nav["mark_date"].astype(str) < str(cal_idx[0].date())]
        if not prior_nav.empty:
            prev_equity = float(prior_nav["total_equity"].iloc[-1])

    close_mat = daily_close_matrix.copy()
    if not close_mat.empty:
        close_mat.index = pd.DatetimeIndex(close_mat.index)

    idx_mat = index_closes_df.copy()
    if not idx_mat.empty:
        idx_mat.index = pd.DatetimeIndex(idx_mat.index)

    sig_set = set(pd.DatetimeIndex(signal_dates))
    scored_by_date: dict[pd.Timestamp, pd.DataFrame] = {}
    if not scored_panel.empty and "date" in scored_panel.columns:
        work_scored = scored_panel.copy()
        work_scored["date"] = pd.to_datetime(work_scored["date"])
        for d_key, grp in work_scored.groupby("date", sort=False):
            scored_by_date[pd.Timestamp(d_key)] = grp

    fut_plan_lookup: dict[pd.Timestamp, list[dict[str, object]]] = {
        pd.Timestamp(k): list(v) for k, v in (futures_plans_by_date or {}).items()
    }

    # Prepare strictly lagged monthly risk-free lookup (period -> monthly rf rate)
    rf_period_ser: pd.Series | None = None
    if rf_monthly_series is not None and not rf_monthly_series.empty:
        rf_clean = rf_monthly_series.dropna().astype(float).sort_index()
        if not rf_clean.empty:
            p_idx = pd.to_datetime(rf_clean.index).to_period("M")
            rf_period_ser = pd.Series(rf_clean.to_numpy(dtype=float), index=p_idx)
            rf_period_ser = rf_period_ser[~rf_period_ser.index.duplicated(keep="last")].sort_index()

    rebalance_rows: list[dict[str, object]] = []
    nav_rows: list[dict[str, object]] = []
    last_snap: dict[str, object] = {}
    total_rf_interest_cny = 0.0

    for day_i, dt in enumerate(cal_idx):
        ts_dt = pd.Timestamp(dt)
        stock_closes = _extract_day_prices(close_mat, ts_dt)
        index_closes = _extract_day_prices(idx_mat, ts_dt)
        rebalanced_today = False

        # Accrue strictly lagged prior-month risk-free interest on free unencumbered cash
        if rf_period_ser is not None and day_i > 0:
            cur_period = ts_dt.to_period("M")
            prior_rf = rf_period_ser.loc[rf_period_ser.index < cur_period]
            if not prior_rf.empty:
                rf_mon = float(prior_rf.iloc[-1])
                if np.isfinite(rf_mon) and rf_mon > 0.0:
                    pre_mark = compute_paper_mark_snapshot(book_now, stock_closes, index_closes, ts_dt)
                    free_cash = max(float(book_now["cash"]) - float(pre_mark["futures_margin_required"]), 0.0)
                    daily_rf = (1.0 + rf_mon) ** (1.0 / 21.0) - 1.0
                    rf_interest = free_cash * daily_rf
                    if rf_interest > 0.0:
                        book_now["cash"] = round(float(book_now["cash"]) + rf_interest, 2)
                        total_rf_interest_cny += rf_interest
                        book_json.write_text(json.dumps(book_now, indent=2, ensure_ascii=False), encoding="utf8")

        if ts_dt in sig_set and ts_dt in scored_by_date and not scored_by_date[ts_dt].empty:
            book_pre = load_paper_book(book_dir)
            settled_fut_pnl = 0.0

            # Realize and cash-settle expiring/rolling short futures legs before sizing the new rebalance
            if book_pre.get("futures_shorts"):
                pre_snap = compute_paper_mark_snapshot(book_pre, stock_closes, index_closes, ts_dt)
                settled_fut_pnl = float(pre_snap["futures_net_pnl"])
                book_pre["cash"] = round(float(book_pre["cash"]) + settled_fut_pnl, 2)
                book_pre["futures_shorts"] = []
                book_json.write_text(json.dumps(book_pre, indent=2, ensure_ascii=False), encoding="utf8")
                _append_audit(
                    book_dir,
                    dict(
                        event="futures_roll_settlement",
                        signal_date=str(ts_dt.date()),
                        settled_futures_net_pnl=round(settled_fut_pnl, 2),
                        cash_after_settlement=book_pre["cash"],
                    ),
                )

            sub_for_plan = _augment_exit_holdings_prices(
                scored_by_date[ts_dt],
                dict(book_pre.get("positions") or {}),
                stock_closes,
                ts_dt,
            )
            orders_df, plan_summary = plan_rebalance_from_sample(book_pre, sub_for_plan, ts_dt)
            if orders_df.empty:
                orders_df = pd.DataFrame(columns=list(_EMPTY_ORDERS_COLUMNS))

            tgt_weights = dict(plan_summary.get("_target_weights") or {})  # type: ignore[arg-type]
            code_bands = dict(plan_summary.get("_code_bands") or {})  # type: ignore[arg-type]
            stock_budget = float(plan_summary["target_stock_budget"])  # type: ignore[arg-type]

            if hedge_planner_fn is not None:
                f_plan = hedge_planner_fn(book_pre, stock_budget, tgt_weights, code_bands, ts_dt)
            else:
                f_plan = fut_plan_lookup.get(ts_dt, [])

            book_now = apply_simulated_fills(book_dir, orders_df, ts_dt, futures_hedge_plan=f_plan)
            rebalanced_today = True

            sell_notional = (
                float(orders_df.loc[orders_df["side"] == "SELL", "est_notional"].sum())
                if not orders_df.empty
                else 0.0
            )
            buy_notional = (
                float(orders_df.loc[orders_df["side"] == "BUY", "est_notional"].sum())
                if not orders_df.empty
                else 0.0
            )
            active_shorts = list(book_now.get("futures_shorts") or [])  # type: ignore[arg-type]
            short_lots_total = sum(int(leg.get("short_lots", 0)) for leg in active_shorts)
            short_notional_total = sum(
                int(leg.get("short_lots", 0))
                * float(leg.get("entry_index_close", 0.0))
                * float(leg.get("multiplier_cny", 200.0))
                for leg in active_shorts
            )

            rebalance_rows.append(
                dict(
                    signal_date=str(ts_dt.date()),
                    total_equity_before=round(float(plan_summary["total_equity"]), 2),  # type: ignore[arg-type]
                    futures_settled_pnl=round(settled_fut_pnl, 2),
                    target_stock_budget=round(stock_budget, 2),
                    target_positions=int(plan_summary["target_positions"]),  # type: ignore[arg-type]
                    order_count=int(plan_summary["order_count"]),  # type: ignore[arg-type]
                    sell_orders=int(plan_summary["sell_orders"]),  # type: ignore[arg-type]
                    buy_orders=int(plan_summary["buy_orders"]),  # type: ignore[arg-type]
                    sell_notional=round(sell_notional, 2),
                    buy_notional=round(buy_notional, 2),
                    turnover_notional=round(sell_notional + buy_notional, 2),
                    est_fees=round(float(plan_summary["est_total_fees"]), 2),  # type: ignore[arg-type]
                    short_lots=int(short_lots_total),
                    futures_short_notional=round(short_notional_total, 2),
                    capacity_warnings=int(plan_summary["capacity_warnings"]),  # type: ignore[arg-type]
                    ending_cash=round(float(book_now["cash"]), 2),  # type: ignore[arg-type]
                )
            )

        snap = compute_paper_mark_snapshot(book_now, stock_closes, index_closes, ts_dt)
        book_now["peak_equity"] = snap["peak_equity"]
        book_now["last_mark_date"] = snap["mark_date"]
        book_json.write_text(json.dumps(book_now, indent=2, ensure_ascii=False), encoding="utf8")

        cur_eq = float(snap["total_equity"])  # type: ignore[arg-type]
        daily_ret = (cur_eq / max(prev_equity, 1e-9) - 1.0) if prev_equity > 0 else 0.0
        prev_equity = cur_eq
        last_snap = snap

        nav_rows.append(
            dict(
                mark_date=snap["mark_date"],
                total_equity=snap["total_equity"],
                daily_return=round(daily_ret, 6),
                cum_return=snap["cum_return"],
                drawdown=snap["drawdown"],
                peak_equity=snap["peak_equity"],
                cash=snap["cash"],
                stock_positions=snap["stock_positions"],
                stale_positions=snap["stale_positions"],
                stock_market_value=snap["stock_market_value"],
                stock_unrealized_pnl=snap["stock_unrealized_pnl"],
                futures_short_notional=snap["futures_short_notional"],
                futures_net_pnl=snap["futures_net_pnl"],
                futures_margin_required=snap["futures_margin_required"],
                margin_utilization=snap["margin_utilization"],
                net_market_exposure=snap["net_market_exposure"],
                is_rebalance_day=rebalanced_today,
                alerts="|".join(snap["risk_alerts"]),  # type: ignore[arg-type]
            )
        )

    nav_df = pd.DataFrame(nav_rows, columns=list(NAV_COLUMNS))
    rebal_df = pd.DataFrame(rebalance_rows, columns=list(REBALANCE_COLUMNS))

    # Persist CSVs (idempotently append/upsert prior history when continuing an existing book)
    if is_continuing and nav_csv.exists():
        old_nav = pd.read_csv(nav_csv)
        new_dates = set(nav_df["mark_date"].astype(str))
        old_nav = old_nav[~old_nav["mark_date"].astype(str).isin(new_dates)]
        if old_nav.empty:
            nav_to_save = nav_df
        else:
            nav_to_save = pd.concat([old_nav, nav_df], ignore_index=True).sort_values("mark_date")
    else:
        nav_to_save = nav_df
    nav_to_save.to_csv(nav_csv, index=False, encoding="utf-8-sig")

    if is_continuing and rebal_csv.exists():
        old_reb = pd.read_csv(rebal_csv)
        if not old_reb.empty and not rebal_df.empty:
            new_sig_dates = set(rebal_df["signal_date"].astype(str))
            old_reb = old_reb[~old_reb["signal_date"].astype(str).isin(new_sig_dates)]
            rebal_to_save = (
                pd.concat([old_reb, rebal_df], ignore_index=True).sort_values("signal_date")
                if not old_reb.empty
                else rebal_df
            )
        elif not old_reb.empty:
            rebal_to_save = old_reb.sort_values("signal_date")
        else:
            rebal_to_save = rebal_df
    else:
        rebal_to_save = rebal_df
    rebal_to_save.to_csv(rebal_csv, index=False, encoding="utf-8-sig")

    ending_eq = float(nav_df["total_equity"].iloc[-1])
    rets_arr = nav_df["daily_return"].to_numpy(dtype=float)
    if len(rets_arr) >= 2:
        std_d = float(np.std(rets_arr, ddof=1))
    else:
        std_d = 0.0

    if std_d > 1e-12:
        vol_ann = round(std_d * sqrt(252.0), 6)
        sharpe_ann = round(float(np.mean(rets_arr)) / std_d * sqrt(252.0), 4)
    else:
        vol_ann = 0.0
        sharpe_ann = 0.0

    summary_dict: dict[str, object] = dict(
        preset=str(book_now["preset"]),
        start_date=str(cal_idx[0].date()),
        end_date=str(cal_idx[-1].date()),
        trading_days=int(len(nav_df)),
        rebalance_count=int(len(rebal_df)),
        total_orders=int(rebal_df["order_count"].sum()) if not rebal_df.empty else 0,
        total_est_fees=round(float(rebal_df["est_fees"].sum()), 2) if not rebal_df.empty else 0.0,
        initial_capital=round(init_cap, 2),
        ending_equity=round(ending_eq, 2),
        cum_return=round(ending_eq / max(init_cap, 1e-9) - 1.0, 6),
        vol_ann=vol_ann,
        sharpe_ann=sharpe_ann,
        max_drawdown=round(float(nav_df["drawdown"].min()), 6),
        peak_margin_utilization=round(float(nav_df["margin_utilization"].max()), 4),
        alert_days=int((nav_df["alerts"].astype(str) != "").sum()),
        accrue_rf_cash=bool(rf_period_ser is not None),
        total_rf_interest_cny=round(float(total_rf_interest_cny), 2),
    )

    md_text = _build_walkforward_report_markdown(summary_dict, nav_df, rebal_df, last_snap)
    report_md.write_text(md_text, encoding="utf8")
    dash_html = build_paper_book_dashboard(book_dir)

    _append_audit(
        book_dir,
        dict(
            event="walkforward_replay_complete",
            start_date=summary_dict["start_date"],
            end_date=summary_dict["end_date"],
            trading_days=summary_dict["trading_days"],
            rebalance_count=summary_dict["rebalance_count"],
            ending_equity=summary_dict["ending_equity"],
            accrue_rf_cash=summary_dict["accrue_rf_cash"],
            total_rf_interest_cny=summary_dict["total_rf_interest_cny"],
            nav_csv_sha256=sha256(nav_csv.read_bytes()).hexdigest(),
            report_md_sha256=sha256(report_md.read_bytes()).hexdigest(),
            dashboard_html_sha256=sha256(dash_html.read_bytes()).hexdigest(),
        ),
    )
    return nav_df, rebal_df, summary_dict


def build_paper_book_dashboard(book_dir: Path) -> Path:
    """Render a zero-external-link dark HTML operations dashboard (`paper_dashboard.html`) for a local paper book."""
    from .portal import _df_to_html_table, _fmt_num, _fmt_pct, _svg_drawdown_chart, _svg_equity_chart

    book_dir = Path(book_dir)
    nav_csv = book_dir / "nav_history.csv"
    if not nav_csv.exists():
        raise FileNotFoundError(f"missing nav_history.csv in {book_dir}")
    book = load_paper_book(book_dir)
    nav_df = pd.read_csv(nav_csv)
    if nav_df.empty:
        raise ValueError(f"empty nav_history.csv in {book_dir}")

    eq_ser = nav_df["total_equity"].astype(float)
    norm_eq = (eq_ser / max(float(book["initial_capital"]), 1e-9)).reset_index(drop=True)
    dd_ser = nav_df["drawdown"].astype(float).reset_index(drop=True)
    eq_svg = _svg_equity_chart({str(book["preset"]): norm_eq})
    dd_svg = _svg_drawdown_chart({str(book["preset"]): dd_ser})

    ending_eq = float(eq_ser.iloc[-1])
    cum_ret = float(nav_df["cum_return"].iloc[-1])
    max_dd = float(dd_ser.min())
    peak_mu = float(nav_df["margin_utilization"].astype(float).max()) if "margin_utilization" in nav_df.columns else 0.0
    cur_exp = float(nav_df["net_market_exposure"].astype(float).iloc[-1]) if "net_market_exposure" in nav_df.columns else 0.0
    if "daily_return" in nav_df.columns and len(nav_df) >= 2:
        dr = nav_df["daily_return"].astype(float).to_numpy()
        sd = float(np.std(dr, ddof=1))
        sharpe_ann = float(np.mean(dr) / sd * sqrt(252.0)) if sd > 1e-12 else 0.0
    else:
        sharpe_ann = 0.0

    positions = dict(book.get("positions") or {})
    pos_rows = []
    for code, info in sorted(positions.items()):
        sh = int(info.get("shares", 0))
        cp = float(info.get("cost_price", 0.0))
        pos_rows.append(
            dict(
                code=str(code),
                band=str(info.get("band", "-")),
                industry=str(info.get("industry", "-")),
                shares=sh,
                cost_price=round(cp, 2),
                cost_value=round(sh * cp, 2),
            )
        )
    pos_df = pd.DataFrame(pos_rows)
    if not pos_df.empty:
        pos_df = pos_df.sort_values("cost_value", ascending=False).head(30).reset_index(drop=True)

    fut_list = list(book.get("futures_shorts") or [])
    fut_rows = []
    fut_notional_tot = 0.0
    for leg in fut_list:
        lots = int(leg.get("short_lots", 0))
        px = float(leg.get("entry_index_close", 0.0))
        mult = float(leg.get("multiplier_cny", 200.0))
        notional = lots * px * mult
        fut_notional_tot += notional
        fut_rows.append(
            dict(
                contract=str(leg.get("contract", "-")),
                index_code=str(leg.get("index_code", "-")),
                short_lots=lots,
                entry_index_close=round(px, 2),
                notional_cny=round(notional, 2),
                opened_date=str(leg.get("opened_date", "-")),
            )
        )
    fut_df = pd.DataFrame(fut_rows)

    reb_html = ""
    reb_csv = book_dir / "roll_rebalances.csv"
    if reb_csv.exists():
        reb_df = pd.read_csv(reb_csv)
        if not reb_df.empty:
            reb_html = f'<div class="panel"><h2>2. 历次换月调仓与期指结算明细</h2>{_df_to_html_table(reb_df, max_rows=30)}</div>'

    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    preset_lbl = escape(str(book["preset"]))
    start_lbl = escape(str(nav_df["mark_date"].iloc[0]))
    end_lbl = escape(str(nav_df["mark_date"].iloc[-1]))

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8" />
<title>TS2 模拟盘看板 · {preset_lbl}</title>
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
th{{background:#0f172a;color:#cbd5e1}}td:first-child,th:first-child,td:nth-child(2),th:nth-child(2),td:nth-child(3),th:nth-child(3){{text-align:left}}
code{{background:#1e293b;padding:2px 6px;border-radius:4px}}
</style></head><body><div class="wrap">
<h1>交易系统 2.0 · 本地离线模拟盘运营看板 <code>{preset_lbl}</code></h1>
<div class="sub">区间：{start_lbl} 至 {end_lbl}（共 {len(nav_df)} 交易日）｜ 生成时间：{now_str} ｜ 模式：OFFLINE_PAPER_ONLY（deployable=False，零外链）</div>
<div class="cards">
<div class="card"><div class="card-k">期末总权益 / 累计净收益</div><div class="card-v">{ending_eq:,.0f} 元</div><div class="card-d">初始本金 {float(book['initial_capital']):,.0f} 元 ｜ 累计 {_fmt_pct(cum_ret)}</div></div>
<div class="card"><div class="card-k">年化夏普 / 最大水下回撤</div><div class="card-v">{_fmt_num(sharpe_ann, 2)}</div><div class="card-d">最大回撤 {_fmt_pct(max_dd)} ｜ 现金 {float(book['cash']):,.0f} 元</div></div>
<div class="card"><div class="card-k">峰值保证金占用率 / 期末净敞口</div><div class="card-v">{peak_mu * 100:.1f}%</div><div class="card-d">期末净市场敞口 {_fmt_pct(cur_exp)}</div></div>
<div class="card"><div class="card-k">当前股票持仓 / 期指空头名义</div><div class="card-v">{len(positions)} 只</div><div class="card-d">活跃期指空头名义 {fut_notional_tot:,.0f} 元（{len(fut_list)} 条合约腿）</div></div>
</div>
<div class="panel"><h2>1. 归一化净值曲线与水下回撤曲线</h2>{eq_svg}<div style="margin-top:12px">{dd_svg}</div></div>
{reb_html}
<div class="panel"><h2>3. 当前股票多头持仓（Top-30，按成本市值降序）</h2>{_df_to_html_table(pos_df, max_rows=30)}</div>
<div class="panel"><h2>4. 活跃股指期货空头对冲腿（200 元/点整手）</h2>{_df_to_html_table(fut_df, max_rows=10)}</div>
</div></body></html>"""
    out = book_dir / "paper_dashboard.html"
    out.write_text(html, encoding="utf8")
    return out


def roll_paper_book_walkforward(
    book_dir: Path,
    *,
    start_date: str = "2026-01-01",
    end_date: str = "2026-09-30",
    preset: str = "ts2_all4_dual_hedged_ic_im",
    capital: float = 20_000_000.0,
    accrue_rf_cash: bool = False,
    overwrite: bool = True,
    paths: DataPaths | None = None,
) -> tuple[Path, Path, dict[str, object]]:
    """Run causal walk-forward paper-book rebalancing and daily joint MTM replay on read-only A-share archives."""
    if DEPLOYABLE is not False or HOLDOUT_PROMOTED is not False:
        raise ValueError("offline safety invariants violated")

    book_dir = Path(book_dir)
    eff_preset = preset
    if not overwrite and (book_dir / "paper_book.json").exists():
        eff_preset = str(load_paper_book(book_dir)["preset"])
    if eff_preset not in TS2_PAPER_PRESETS:
        raise ValueError(f"unknown TS2 preset: {eff_preset}")

    store = CausalStore(paths)
    ds = store.load_ashare()

    t_start = pd.Timestamp(start_date)
    t_end = pd.Timestamp(end_date)
    if t_end < t_start:
        raise ValueError(f"end_date ({end_date}) precedes start_date ({start_date})")

    cal_slice = ds.calendar[(ds.calendar >= t_start) & (ds.calendar <= t_end)]
    if cal_slice.empty:
        raise ValueError(f"no archived trading sessions between {start_date} and {end_date}")

    preset_cfg = TS2_PAPER_PRESETS[eff_preset]
    if preset_cfg.get("cadence") == "biweekly":
        valid_signals = ds.calendar[:-1:10]
    else:
        ends = ds.calendar[~ds.calendar.to_period("M").duplicated(keep="last")]
        valid_signals = ends[:-1]

    sig_dates = valid_signals[(valid_signals >= cal_slice[0]) & (valid_signals <= cal_slice[-1])]
    needed_bands = tuple(sorted({str(s["band"]) for s in preset_cfg["sleeves"]}))  # type: ignore[union-attr]

    if len(sig_dates) > 0:
        _, scored_panel = build_ts2_equity_panel(store, sig_dates, bands=needed_bands)
    else:
        scored_panel = pd.DataFrame(columns=["date", "code", "band", "industry", "close", "adv"])

    sub_panel = ds.panel.loc[(cal_slice, slice(None)), ["close", "tradable"]]
    daily_close_matrix = (
        sub_panel["close"]
        .where(sub_panel["tradable"].astype(bool))
        .unstack()
        .reindex(cal_slice)
    )
    index_closes_df = pd.DataFrame(
        {
            code: idf["close"].reindex(ds.calendar).ffill().reindex(cal_slice)
            for code, idf in ds.indices.items()
        },
        index=cal_slice,
    )

    def _pit_hedge_planner(
        book_state: dict[str, object],
        stock_budget: float,
        target_weights: dict[str, float],
        code_bands: dict[str, str],
        sig_dt: pd.Timestamp,
    ) -> list[dict[str, object]]:
        return _compute_pit_futures_hedge_plan(
            ds,
            str(book_state["preset"]),
            stock_budget,
            target_weights,
            code_bands,
            sig_dt,
        )

    _, _, summary_dict = simulate_paper_walkforward_frames(
        book_dir,
        cal_slice,
        scored_panel,
        daily_close_matrix,
        index_closes_df,
        preset=eff_preset,
        capital=capital,
        signal_dates=sig_dates,
        hedge_planner_fn=_pit_hedge_planner,
        rf_monthly_series=(ds.ch3["rf_mon"] if accrue_rf_cash else None),
        overwrite=overwrite,
    )
    return book_dir / "nav_history.csv", book_dir / "roll_report.md", summary_dict
