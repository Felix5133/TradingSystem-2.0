"""A-share real-world hedging & tax reality audit: FIFO dividend withholding tax, discrete 200-CNY/pt IC/IM integer-lot futures hedging across account scales, and 100-unit ETF short-selling comparison."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun
from ..config import ALL_BANDS, ASHARE_PHASES, DEFAULT_EQUITY_CAPITAL, DataPaths
from ..data.store import CausalStore
from .execution import audit_holdings, replay
from .factors import build_ts2_equity_panel
from .hedge import diagnose_hedge_fracture, estimate_rolling_beta, replay_dual_index_hedged, replay_index_hedged
from .portfolio import build_targets
from .study import BAND_FLAGSHIP_SCORE, summarize_daily_ledger

DEFAULT_HEDGE_CAPITALS: tuple[float, ...] = (
    2_000_000.0,
    5_000_000.0,
    10_000_000.0,
    20_000_000.0,
    40_000_000.0,
)


def dividend_tax_rate_for_holding_days(holding_days: int) -> float:
    """China A-share differentiated dividend withholding tax schedule (Caishui [2015] No. 101).

    - Holding period <= 30 calendar days (1 month): 20%
    - 30 < Holding period <= 365 calendar days (1 month to 1 year): 10%
    - Holding period > 365 calendar days (> 1 year): 0% (exempt)
    """
    if holding_days <= 30:
        return 0.20
    if holding_days <= 365:
        return 0.10
    return 0.0


@dataclass
class _TaxLot:
    buy_date: pd.Timestamp
    shares: float
    factor: float
    # Accumulated gross cash dividends per current share collected while holding this lot
    dividends_per_share: list[tuple[pd.Timestamp, float]]


def audit_fifo_dividend_withholding_tax(
    panel: pd.DataFrame,
    ledger: pd.DataFrame,
    orders: pd.DataFrame,
    dividends: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Reconstruct lot-by-lot FIFO holdings, match ex-dividend payouts, and deduct differentiated dividend tax on sells.

    A lot bought on `buy_date` receives a cash dividend with ex-date `ex_date` if and only if
    `buy_date < ex_date` and the shares remain held across the close prior to `ex_date`
    (i.e. not sold before `ex_date`; selling at `ex_date` open still collects the ex-date dividend).
    """
    filled = orders.loc[orders["quantity"].gt(0)].copy()
    buys_by_day: dict[pd.Timestamp, list[tuple[str, int]]] = {}
    sells_by_day: dict[pd.Timestamp, list[tuple[str, int]]] = {}
    for row in filled.itertuples():
        dt = pd.Timestamp(row.date)
        if row.side == "buy":
            buys_by_day.setdefault(dt, []).append((str(row.code), int(row.quantity)))
        else:
            sells_by_day.setdefault(dt, []).append((str(row.code), int(row.quantity)))

    sessions = ledger.index
    start_dt, end_dt = sessions[0], sessions[-1]
    div_sub = dividends.loc[(dividends["ex_date"] >= start_dt) & (dividends["ex_date"] <= end_dt)]
    divs_by_day: dict[pd.Timestamp, list[tuple[str, float]]] = {}
    for row in div_sub.itertuples():
        divs_by_day.setdefault(pd.Timestamp(row.ex_date), []).append((str(row.code), float(row.div_per_share)))

    idx = panel.index
    factors = panel["factor"].to_numpy(dtype=float)
    code_to_id = {c: i for i, c in enumerate(idx.levels[1])}
    starts = np.searchsorted(idx.codes[0], idx.levels[0].get_indexer(sessions))
    lookup = np.empty(len(code_to_id), dtype=int)

    lots_book: dict[str, deque[_TaxLot]] = {}
    daily_tax_cny = np.zeros(len(sessions), dtype=float)

    total_gross_div = 0.0
    tax_20_cny = 0.0
    tax_10_cny = 0.0
    exempt_div_cny = 0.0
    taxable_div_events = 0

    for s_idx, (day, a, b) in enumerate(zip(sessions, starts, [*starts[1:], len(panel)])):
        lookup.fill(-1)
        lookup[idx.codes[1][a:b]] = np.arange(a, b)

        # 1) Adjust existing lots for split/bonus share ratio changes before open trades & credit ex-date dividends
        day_divs = dict(divs_by_day.get(day, ()))
        for code in sorted(lots_book.keys()):
            q_lots = lots_book.get(code)
            if not q_lots:
                continue
            cid = code_to_id.get(code, -1)
            row_i = lookup[cid] if cid >= 0 else -1
            if row_i >= 0:
                cur_fac = float(factors[row_i])
                if np.isfinite(cur_fac) and cur_fac > 0:
                    for lot in q_lots:
                        if cur_fac != lot.factor and lot.factor > 0:
                            ratio = cur_fac / lot.factor
                            lot.shares *= ratio
                            lot.dividends_per_share = [(ed, dps / ratio) for ed, dps in lot.dividends_per_share]
                            lot.factor = cur_fac

            if code in day_divs:
                dps_today = day_divs[code]
                for lot in q_lots:
                    if lot.buy_date < day and lot.shares > 0:
                        total_gross_div += lot.shares * dps_today
                        lot.dividends_per_share.append((day, dps_today))
                        taxable_div_events += 1

        # 2) Settle sells at `day` open using strict FIFO and withhold differentiated dividend tax
        for code, sell_qty in sells_by_day.get(day, ()):
            q_lots = lots_book.get(code)
            if not q_lots:
                continue
            rem = float(sell_qty)
            while rem > 1e-6 and q_lots:
                head = q_lots[0]
                take = min(rem, head.shares)
                hold_days = int((day - head.buy_date).days)
                rate = dividend_tax_rate_for_holding_days(hold_days)
                lot_gross_div = sum(dps for _, dps in head.dividends_per_share) * take
                if lot_gross_div > 0:
                    tax_amt = lot_gross_div * rate
                    daily_tax_cny[s_idx] += tax_amt
                    if rate >= 0.19:
                        tax_20_cny += tax_amt
                    elif rate >= 0.09:
                        tax_10_cny += tax_amt
                    else:
                        exempt_div_cny += lot_gross_div
                head.shares -= take
                rem -= take
                if head.shares <= 1e-6:
                    q_lots.popleft()
            if not q_lots:
                lots_book.pop(code, None)

        # 3) Record new buys at `day` open (eligible only for strictly future ex-dates `> day`)
        for code, buy_qty in buys_by_day.get(day, ()):
            cid = code_to_id.get(code, -1)
            row_i = lookup[cid] if cid >= 0 else -1
            cur_fac = float(factors[row_i]) if (row_i >= 0 and np.isfinite(factors[row_i]) and factors[row_i] > 0) else 1.0
            lots_book.setdefault(code, deque()).append(
                _TaxLot(buy_date=day, shares=float(buy_qty), factor=cur_fac, dividends_per_share=[])
            )

    # Compute unrealized accrued tax at terminal date for transparency
    accrued_end_tax = 0.0
    for code in sorted(lots_book.keys()):
        q_lots = lots_book[code]
        for lot in q_lots:
            if lot.shares > 1e-6 and lot.dividends_per_share:
                h_days = int((end_dt - lot.buy_date).days)
                rate = dividend_tax_rate_for_holding_days(h_days)
                accrued_end_tax += lot.shares * sum(dps for _, dps in lot.dividends_per_share) * rate

    # Reconstruct exact compounding after-tax ledger
    orig_eq = ledger["equity"].to_numpy(dtype=float)
    orig_ret = ledger["returns"].to_numpy(dtype=float)
    prev_eq = np.concatenate([[orig_eq[0]], orig_eq[:-1]])
    tax_drag_rate = np.where(prev_eq > 0, daily_tax_cny / prev_eq, 0.0)
    tax_drag_rate[0] = 0.0
    after_ret = orig_ret - tax_drag_rate
    after_ret[0] = 0.0
    after_eq = float(orig_eq[0]) * np.cumprod(1.0 + after_ret)
    after_peak = np.maximum.accumulate(after_eq)
    after_dd = after_eq / after_peak - 1.0
    scale_ratio = np.where(orig_eq > 0, after_eq / orig_eq, 1.0)
    after_cash = np.maximum(0.0, ledger["cash"].to_numpy(dtype=float) * scale_ratio)

    after_ledger = pd.DataFrame(
        {
            "equity": after_eq,
            "returns": after_ret,
            "drawdown": after_dd,
            "cash": after_cash,
            "turnover": ledger["turnover"].to_numpy(dtype=float),
            "costs": ledger["costs"].to_numpy(dtype=float) + daily_tax_cny,
        },
        index=sessions,
    )

    realized_tax_total = float(daily_tax_cny.sum())
    n_years = max(len(sessions) / 243.0, 1.0)
    pre_cagr = float((orig_eq[-1] / orig_eq[0]) ** (1.0 / n_years) - 1.0)
    post_cagr = float((after_eq[-1] / after_eq[0]) ** (1.0 / n_years) - 1.0)

    report = dict(
        gross_dividends_cny=round(total_gross_div, 2),
        realized_tax_cny=round(realized_tax_total, 2),
        tax_20pct_bucket_cny=round(tax_20_cny, 2),
        tax_10pct_bucket_cny=round(tax_10_cny, 2),
        exempt_gt1yr_div_cny=round(exempt_div_cny, 2),
        terminal_accrued_tax_cny=round(accrued_end_tax, 2),
        effective_realized_tax_rate=(realized_tax_total / total_gross_div) if total_gross_div > 0 else 0.0,
        dividend_events_matched=taxable_div_events,
        pre_tax_cagr=pre_cagr,
        after_tax_cagr=post_cagr,
        annual_tax_drag_bps=(pre_cagr - post_cagr) * 10_000.0,
    )
    return after_ledger, report


def replay_discrete_futures_hedged(
    long_returns: pd.Series,
    index_close: pd.Series,
    *,
    capital: float = 10_000_000.0,
    contract_multiplier: float = 200.0,
    margin_rate: float = 0.15,
    max_margin_buffer_usage: float = 0.90,
    equity_alloc: float = 0.80,
    annual_basis_cost: float = 0.06,
    hedge_fee_bps: float = 5.0,
    lookback: int = 60,
    beta_deadband: float = 0.08,
    fracture_guard: bool = True,
    fracture_delever: float = 0.75,
    stock_rebal_fee_bps: float = 15.0,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Simulate causal stock-long + discrete integer-lot CFFEX index futures short (200 CNY/pt) with 15% margin gate.

    At each monthly rebalance (strictly using `index_close[i-1]` to avoid look-ahead), rounds target short
    notional to integer futures contracts `int(round(exact_lots))` subject to `margin_required <= 0.90 * cash_reserve`.
    """
    if capital <= 0 or contract_multiplier <= 0 or not (0.05 <= margin_rate <= 0.50):
        raise ValueError("invalid capital, contract_multiplier, or margin_rate")

    idx = long_returns.index
    px = index_close.reindex(idx).ffill()
    idx_ret = px.pct_change(fill_method=None).fillna(0.0)
    r_long = long_returns.to_numpy(dtype=float)
    r_idx = idx_ret.to_numpy(dtype=float)
    px_arr = px.to_numpy(dtype=float)
    months = idx.to_period("M")
    diag = diagnose_hedge_fracture(long_returns, px, lookback=lookback)

    eq = peak = float(capital)
    cur_alloc = float(equity_alloc)
    target_ratio = 1.0
    # Initialize integer lots at t=0 close
    init_lot_notional = float(px_arr[0]) * contract_multiplier
    init_avail_margin = eq * (1.0 - cur_alloc) * max_margin_buffer_usage
    init_max_lots = int(init_avail_margin // max(init_lot_notional * margin_rate, 1e-9))
    cur_lots = max(0, min(int(round((eq * cur_alloc * target_ratio) / max(init_lot_notional, 1e-9))), init_max_lots))

    margin_capped_rebalances = 0
    total_rebalances = 0
    exposure_gaps: list[float] = []
    margin_utils: list[float] = []
    rows = []

    for i in range(len(idx)):
        rebal_notional_delta = 0.0
        stock_delta = 0.0

        if i > 0 and months[i] != months[i - 1]:
            total_rebalances += 1
            est = estimate_rolling_beta(long_returns.iloc[:i], idx_ret.iloc[:i], lookback=lookback)
            is_frac = fracture_guard and bool(diag["fracture_alert"].iloc[i])
            desired_alloc = float(equity_alloc * fracture_delever) if is_frac else float(equity_alloc)
            if is_frac:
                raw_b = float(diag["realized_beta_60"].iloc[i])
                est = float(np.clip(raw_b if np.isfinite(raw_b) else 0.35, 0.25, 0.50))

            if abs(desired_alloc - cur_alloc) > 1e-9:
                stock_delta = abs(desired_alloc - cur_alloc)
                cur_alloc = desired_alloc
            if abs(est - target_ratio) >= beta_deadband or stock_delta > 0:
                target_ratio = est

            ref_lot_notional = float(px_arr[i - 1]) * contract_multiplier
            target_short_notional = eq * cur_alloc * target_ratio
            desired_lots = int(round(target_short_notional / max(ref_lot_notional, 1e-9)))
            avail_margin = eq * (1.0 - cur_alloc) * max_margin_buffer_usage
            max_lots = int(avail_margin // max(ref_lot_notional * margin_rate, 1e-9))
            if desired_lots > max_lots:
                margin_capped_rebalances += 1
            new_lots = max(0, min(desired_lots, max_lots))
            if new_lots != cur_lots:
                rebal_notional_delta = abs(new_lots - cur_lots) * ref_lot_notional / max(eq, 1e-9)
                cur_lots = new_lots

        if i == 0:
            net_ret = basis_drag = rebal_cost = 0.0
            actual_short_exp = (cur_lots * init_lot_notional) / eq
        else:
            prev_lot_notional = float(px_arr[i - 1]) * contract_multiplier
            actual_short_exp = (cur_lots * prev_lot_notional) / max(eq, 1e-9)
            long_pnl = cur_alloc * r_long[i]
            short_pnl = -actual_short_exp * r_idx[i]
            basis_drag = actual_short_exp * (annual_basis_cost / 252.0)
            rebal_cost = (
                rebal_notional_delta * (hedge_fee_bps / 10_000.0)
                + stock_delta * (stock_rebal_fee_bps / 10_000.0)
            )
            net_ret = long_pnl + short_pnl - basis_drag - rebal_cost

        prev_eq = eq
        eq *= 1.0 + net_ret
        peak = max(peak, eq)

        theo_short_exp = cur_alloc * target_ratio
        exposure_gaps.append(actual_short_exp - theo_short_exp)
        eod_margin_req = cur_lots * float(px_arr[i]) * contract_multiplier * margin_rate
        reserve_cash = max(eq * (1.0 - cur_alloc), 1e-9)
        m_util = eod_margin_req / reserve_cash
        margin_utils.append(m_util)

        rows.append(
            (
                eq,
                net_ret,
                eq / peak - 1.0,
                reserve_cash,
                rebal_notional_delta + stock_delta,
                (basis_drag + rebal_cost) * prev_eq,
                cur_lots,
                actual_short_exp,
                theo_short_exp,
                m_util,
            )
        )

    led = pd.DataFrame(
        rows,
        index=idx,
        columns=[
            "equity",
            "returns",
            "drawdown",
            "cash",
            "turnover",
            "costs",
            "short_lots",
            "actual_short_exp",
            "theo_short_exp",
            "margin_utilization",
        ],
    )
    gaps_arr = np.asarray(exposure_gaps[1:], dtype=float)
    diag_stats = dict(
        capital=float(capital),
        mean_short_lots=float(led["short_lots"].iloc[1:].mean()),
        rmse_exposure_gap=float(np.sqrt(np.mean(gaps_arr * gaps_arr))) if len(gaps_arr) else 0.0,
        max_abs_exposure_gap=float(np.max(np.abs(gaps_arr))) if len(gaps_arr) else 0.0,
        peak_margin_utilization=float(np.max(margin_utils)) if margin_utils else 0.0,
        margin_capped_rebalances=int(margin_capped_rebalances),
        total_rebalances=int(total_rebalances),
    )
    return led, diag_stats


def replay_dual_discrete_futures_hedged(
    small_mid_returns: pd.Series,
    mid_large_returns: pd.Series,
    im_index_close: pd.Series,
    ic_index_close: pd.Series,
    *,
    capital: float = 10_000_000.0,
    small_mid_weight: float = 0.50,
    equity_alloc: float = 0.80,
    im_basis_cost: float = 0.06,
    ic_basis_cost: float = 0.045,
    margin_rate: float = 0.15,
    fracture_guard: bool = True,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Size-matched Dual-Index Discrete Integer-Lot Hedging (Small-Mid vs IM + Mid-Large vs IC, 200 CNY/pt each)."""
    w_sm = float(small_mid_weight)
    w_ml = 1.0 - w_sm
    leg_sm, st_sm = replay_discrete_futures_hedged(
        small_mid_returns,
        im_index_close,
        capital=capital * w_sm,
        equity_alloc=equity_alloc,
        annual_basis_cost=im_basis_cost,
        margin_rate=margin_rate,
        fracture_guard=fracture_guard,
    )
    leg_ml, st_ml = replay_discrete_futures_hedged(
        mid_large_returns,
        ic_index_close,
        capital=capital * w_ml,
        equity_alloc=equity_alloc,
        annual_basis_cost=ic_basis_cost,
        margin_rate=margin_rate,
        fracture_guard=fracture_guard,
    )

    eq = leg_sm["equity"] + leg_ml["equity"]
    rets = eq.pct_change(fill_method=None).fillna(0.0)
    rets.iloc[0] = 0.0
    eq_exact = float(capital) * (1.0 + rets).cumprod()
    dd = eq_exact / eq_exact.cummax() - 1.0
    cash = leg_sm["cash"] + leg_ml["cash"]
    turnover = (leg_sm["turnover"] * leg_sm["equity"].shift(1).bfill() + leg_ml["turnover"] * leg_ml["equity"].shift(1).bfill()) / eq_exact.shift(1).bfill()
    turnover.iloc[0] = 0.0

    led = pd.DataFrame(
        {
            "equity": eq_exact,
            "returns": rets,
            "drawdown": dd,
            "cash": cash,
            "turnover": turnover,
            "costs": leg_sm["costs"] + leg_ml["costs"],
        },
        index=eq.index,
    )
    combined_rmse = float(sqrt(0.5 * st_sm["rmse_exposure_gap"] ** 2 + 0.5 * st_ml["rmse_exposure_gap"] ** 2))
    stats = dict(
        capital=float(capital),
        mean_short_lots=float(st_sm["mean_short_lots"] + st_ml["mean_short_lots"]),
        rmse_exposure_gap=combined_rmse,
        max_abs_exposure_gap=float(max(st_sm["max_abs_exposure_gap"], st_ml["max_abs_exposure_gap"])),
        peak_margin_utilization=float(max(st_sm["peak_margin_utilization"], st_ml["peak_margin_utilization"])),
        margin_capped_rebalances=int(st_sm["margin_capped_rebalances"] + st_ml["margin_capped_rebalances"]),
        total_rebalances=int(st_sm["total_rebalances"]),
    )
    return led, stats


def replay_etf_short_hedged(
    long_returns: pd.Series,
    etf_df: pd.DataFrame,
    *,
    capital: float = 2_000_000.0,
    equity_alloc: float = 0.80,
    annual_borrow_fee: float = 0.0835,
    trade_fee_bps: float = 5.0,
    lookback: int = 60,
    beta_deadband: float = 0.08,
    fracture_guard: bool = True,
    fracture_delever: float = 0.75,
    stock_rebal_fee_bps: float = 15.0,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Simulate 100-unit board-lot broad ETF securities-lending short hedge (e.g. 512100 CSI1000 ETF).

    Uses SHA256-verified `raw_close` for 100-share lot sizing (`~250 CNY/lot`) and `total_return`
    (dividend-inclusive `hfq_close` return, since short sellers owe cash distributions) plus `annual_borrow_fee`.
    """
    idx = long_returns.index
    raw_px = etf_df["raw_close"].reindex(idx).ffill()
    hfq_px = etf_df["hfq_close"].reindex(idx).ffill()
    etf_tot_ret = hfq_px.pct_change(fill_method=None).fillna(0.0)

    r_long = long_returns.to_numpy(dtype=float)
    r_etf = etf_tot_ret.to_numpy(dtype=float)
    px_arr = raw_px.to_numpy(dtype=float)
    months = idx.to_period("M")
    diag = diagnose_hedge_fracture(long_returns, hfq_px, lookback=lookback)

    eq = peak = float(capital)
    cur_alloc = float(equity_alloc)
    target_ratio = 1.0
    lot_val_0 = float(px_arr[0]) * 100.0
    cur_lots = max(0, int(round((eq * cur_alloc * target_ratio) / max(lot_val_0, 1e-9))))

    exposure_gaps: list[float] = []
    rows = []

    for i in range(len(idx)):
        rebal_delta = 0.0
        stock_delta = 0.0
        if i > 0 and months[i] != months[i - 1]:
            est = estimate_rolling_beta(long_returns.iloc[:i], etf_tot_ret.iloc[:i], lookback=lookback)
            is_frac = fracture_guard and bool(diag["fracture_alert"].iloc[i])
            desired_alloc = float(equity_alloc * fracture_delever) if is_frac else float(equity_alloc)
            if is_frac:
                raw_b = float(diag["realized_beta_60"].iloc[i])
                est = float(np.clip(raw_b if np.isfinite(raw_b) else 0.35, 0.25, 0.50))
            if abs(desired_alloc - cur_alloc) > 1e-9:
                stock_delta = abs(desired_alloc - cur_alloc)
                cur_alloc = desired_alloc
            if abs(est - target_ratio) >= beta_deadband or stock_delta > 0:
                target_ratio = est
            ref_lot_val = float(px_arr[i - 1]) * 100.0
            new_lots = max(0, int(round((eq * cur_alloc * target_ratio) / max(ref_lot_val, 1e-9))))
            if new_lots != cur_lots:
                rebal_delta = abs(new_lots - cur_lots) * ref_lot_val / max(eq, 1e-9)
                cur_lots = new_lots

        if i == 0:
            net_ret = borrow_drag = fee_cost = 0.0
            actual_short_exp = (cur_lots * lot_val_0) / eq
        else:
            prev_lot_val = float(px_arr[i - 1]) * 100.0
            actual_short_exp = (cur_lots * prev_lot_val) / max(eq, 1e-9)
            long_pnl = cur_alloc * r_long[i]
            short_pnl = -actual_short_exp * r_etf[i]
            borrow_drag = actual_short_exp * (annual_borrow_fee / 252.0)
            fee_cost = rebal_delta * (trade_fee_bps / 10_000.0) + stock_delta * (stock_rebal_fee_bps / 10_000.0)
            net_ret = long_pnl + short_pnl - borrow_drag - fee_cost

        prev_eq = eq
        eq *= 1.0 + net_ret
        peak = max(peak, eq)
        exposure_gaps.append(actual_short_exp - cur_alloc * target_ratio)
        rows.append(
            (
                eq,
                net_ret,
                eq / peak - 1.0,
                max(eq * (1.0 - cur_alloc), 0.0),
                rebal_delta + stock_delta,
                (borrow_drag + fee_cost) * prev_eq,
            )
        )

    led = pd.DataFrame(rows, index=idx, columns=["equity", "returns", "drawdown", "cash", "turnover", "costs"])
    gaps_arr = np.asarray(exposure_gaps[1:], dtype=float)
    stats = dict(
        capital=float(capital),
        mean_short_lots=0.0,
        rmse_exposure_gap=float(np.sqrt(np.mean(gaps_arr * gaps_arr))) if len(gaps_arr) else 0.0,
        max_abs_exposure_gap=float(np.max(np.abs(gaps_arr))) if len(gaps_arr) else 0.0,
        peak_margin_utilization=0.0,
        margin_capped_rebalances=0,
        total_rebalances=int(len(idx.to_period("M").unique()) - 1),
    )
    return led, stats


def run_hedging_reality_study(
    paths: DataPaths | None = None,
    *,
    capitals: tuple[float, ...] = DEFAULT_HEDGE_CAPITALS,
) -> Path:
    """Execute sealed TS2 v2.3 A-share FIFO dividend tax & discrete integer-lot IC/IM vs ETF hedging study."""
    store = CausalStore(paths)
    ds = store.load_ashare()
    etfs = store.load_etfs()
    dividends = store.load_dividends()

    ends = ds.calendar[~ds.calendar.to_period("M").duplicated(keep="last")]
    monthly_signals = ends[:-1]
    bw_signals = ds.calendar[::10]
    if bw_signals[-1] == ds.calendar[-1]:
        bw_signals = bw_signals[:-1]

    protocol = {
        "track": "equities_hedging_and_tax_reality_2_3",
        "bands": list(ALL_BANDS),
        "capitals_cny": [float(c) for c in capitals],
        "cffex_multiplier_cny": 200.0,
        "futures_margin_rate": 0.15,
        "etf_short_benchmarks": ["512100", "510500"],
        "dividend_tax_schedule": {"le_30d": 0.20, "31_to_365d": 0.10, "gt_365d": 0.0},
    }

    with ExperimentRun("ts2_hedging_tax_reality_v23", protocol, paths=store.paths) as run:
        _, scored = build_ts2_equity_panel(store, monthly_signals, bands=ALL_BANDS)
        _, bw_scored = build_ts2_equity_panel(store, bw_signals, bands=("50-100", "100-200"))

        raw_ledgers: dict[str, pd.DataFrame] = {}
        after_tax_ledgers: dict[str, pd.DataFrame] = {}
        tax_rows: list[dict[str, object]] = []

        # 1) Replay base sleeves & run exact FIFO dividend withholding tax audit
        for band in ALL_BANDS:
            sub = scored[scored["band"] == band]
            is_small = band == "20-50"
            plan = build_targets(
                sub,
                BAND_FLAGSHIP_SCORE[band],
                monthly_signals,
                industry_neutral=True,
                buffer_mult=2 if is_small else 3,
                holding_bonus=0.0 if is_small else 0.06,
                entry_gap_exclude_fraction=0.20,
                weighting="equal" if is_small else "score_invvol",
            )
            led, ords = replay(ds.panel, plan, capital=DEFAULT_EQUITY_CAPITAL, cost_mult=1.0)
            audit_holdings(ds.panel, led, ords)
            key = f"{band}/flagship"
            raw_ledgers[key] = led
            at_led, t_rep = audit_fifo_dividend_withholding_tax(ds.panel, led, ords, dividends)
            after_tax_ledgers[key] = at_led
            tax_rows.append(dict(strategy=key, cadence="monthly", **t_rep))

        for band in ("50-100", "100-200"):
            sub_bw = bw_scored[bw_scored["band"] == band]
            plan_bw = build_targets(
                sub_bw,
                "ts2_biweekly_fast",
                bw_signals,
                industry_neutral=True,
                buffer_mult=2,
                holding_bonus=0.04,
                entry_gap_exclude_fraction=0.20,
                weighting="score_invvol",
            )
            led_bw, ords_bw = replay(ds.panel, plan_bw, capital=DEFAULT_EQUITY_CAPITAL, cost_mult=1.0)
            audit_holdings(ds.panel, led_bw, ords_bw)
            key = f"{band}/biweekly_fast"
            raw_ledgers[key] = led_bw
            at_led_bw, t_rep_bw = audit_fifo_dividend_withholding_tax(ds.panel, led_bw, ords_bw, dividends)
            after_tax_ledgers[key] = at_led_bw
            tax_rows.append(dict(strategy=key, cadence="biweekly_10d", **t_rep_bw))

        pd.DataFrame(tax_rows).to_csv(run.dir / "dividend_tax_audit.csv", index=False)

        # Build after-tax composite long legs for realistic hedging evaluation
        def _combo_ret(src: dict[str, pd.DataFrame], keys: list[str]) -> pd.Series:
            r = pd.concat([src[k]["returns"] for k in keys], axis=1).mean(axis=1)
            r.iloc[0] = 0.0
            return r

        sm_after_ret = _combo_ret(after_tax_ledgers, ["20-50/flagship", "50-100/flagship"])
        sm_dual_leg_ret = _combo_ret(after_tax_ledgers, ["20-50/flagship", "50-100/flagship", "50-100/biweekly_fast"])
        ml_dual_leg_ret = _combo_ret(after_tax_ledgers, ["100-200/flagship", "200-500/flagship", "100-200/biweekly_fast"])

        csi500 = ds.indices["000905"]["close"]
        csi1000 = ds.indices["000852"]["close"]

        all_ledgers: dict[str, pd.DataFrame] = {}
        hedge_summary_rows: list[dict[str, object]] = []

        def _register_hedge(
            name: str,
            family: str,
            vehicle: str,
            cap_val: float,
            led_df: pd.DataFrame,
            diag_doc: dict[str, float],
            ref_sharpe: float | None = None,
        ) -> float:
            all_ledgers[name] = led_df[["equity", "returns", "drawdown", "cash", "turnover", "costs"]].copy()
            hist_blk = led_df.iloc[1:].loc["2020":"2025"]
            new_blk = led_df.iloc[1:].loc["2026":"2026"]
            h_stat = summarize_daily_ledger(hist_blk, 72, annualize=True)
            n_stat = summarize_daily_ledger(new_blk, 9, annualize=False)
            sr = float(h_stat["sharpe"])
            ret_pct = (sr / ref_sharpe) if (ref_sharpe and ref_sharpe > 0) else 1.0
            hedge_summary_rows.append(
                dict(
                    strategy=name,
                    family=family,
                    vehicle=vehicle,
                    capital_wan=int(round(cap_val / 10_000.0)),
                    annual_2020_2025=h_stat["annual"],
                    vol_2020_2025=h_stat["vol_ann"],
                    sharpe_2020_2025=sr,
                    sharpe_retention=ret_pct,
                    max_dd_2020_2025=h_stat["drawdown"],
                    net_2026_seen=n_stat["net"],
                    rmse_exposure_gap=diag_doc["rmse_exposure_gap"],
                    peak_margin_util=diag_doc["peak_margin_utilization"],
                    margin_capped_months=int(diag_doc["margin_capped_rebalances"]),
                    mean_short_lots=diag_doc["mean_short_lots"],
                )
            )
            return sr

        # Continuous after-tax theoretical references
        sm_cont_raw = replay_index_hedged(sm_after_ret, csi1000, annual_basis_cost=0.06, fracture_guard=True)
        sm_cont = pd.DataFrame(
            {
                "equity": sm_cont_raw["equity"],
                "returns": sm_cont_raw["returns"],
                "drawdown": sm_cont_raw["drawdown"],
                "cash": sm_cont_raw["cash_ratio"] * sm_cont_raw["equity"],
                "turnover": sm_cont_raw["turnover"],
                "costs": sm_cont_raw["hedge_costs"],
            },
            index=sm_cont_raw.index,
        )
        zero_diag = dict(
            rmse_exposure_gap=0.0,
            peak_margin_utilization=0.0,
            margin_capped_rebalances=0,
            mean_short_lots=0.0,
        )
        ref_sr_sm = _register_hedge("sm_im/continuous_after_tax", "sm_single_im", "continuous_futures", 1_000_000.0, sm_cont, zero_diag)

        dual_cont_raw = replay_dual_index_hedged(
            sm_dual_leg_ret,
            ml_dual_leg_ret,
            csi1000,
            csi500,
            im_basis_cost=0.06,
            ic_basis_cost=0.045,
            fracture_guard=True,
        )
        dual_cont = pd.DataFrame(
            {
                "equity": dual_cont_raw["equity"],
                "returns": dual_cont_raw["returns"],
                "drawdown": dual_cont_raw["drawdown"],
                "cash": dual_cont_raw["cash_ratio"] * dual_cont_raw["equity"],
                "turnover": dual_cont_raw["turnover"],
                "costs": dual_cont_raw["hedge_costs"],
            },
            index=dual_cont_raw.index,
        )
        ref_sr_dual = _register_hedge("dual_ic_im/continuous_after_tax", "all4_dual_ic_im", "continuous_futures", 1_000_000.0, dual_cont, zero_diag)

        # Small-account 100-share broad ETF securities-lending short hedges at 200w CNY
        etf_sm_835, st_e835 = replay_etf_short_hedged(
            sm_after_ret, etfs["512100"], capital=2_000_000.0, annual_borrow_fee=0.0835
        )
        _register_hedge("sm_etf512100/200w_borrow_835bp", "sm_single_im", "etf_512100_short_8.35%", 2_000_000.0, etf_sm_835, st_e835, ref_sr_sm)

        etf_sm_1035, st_e1035 = replay_etf_short_hedged(
            sm_after_ret, etfs["512100"], capital=2_000_000.0, annual_borrow_fee=0.1035
        )
        _register_hedge("sm_etf512100/200w_borrow_1035bp", "sm_single_im", "etf_512100_short_10.35%", 2_000_000.0, etf_sm_1035, st_e1035, ref_sr_sm)

        # Dual ETF (512100 + 510500) short hedge at 200w CNY (8.35% borrow fee)
        etf_leg_sm, st_l1 = replay_etf_short_hedged(sm_dual_leg_ret, etfs["512100"], capital=1_000_000.0, annual_borrow_fee=0.0835)
        etf_leg_ml, st_l2 = replay_etf_short_hedged(ml_dual_leg_ret, etfs["510500"], capital=1_000_000.0, annual_borrow_fee=0.0835)
        eq_de = etf_leg_sm["equity"] + etf_leg_ml["equity"]
        ret_de = eq_de.pct_change(fill_method=None).fillna(0.0)
        ret_de.iloc[0] = 0.0
        eq_de_exact = 2_000_000.0 * (1.0 + ret_de).cumprod()
        dual_etf_led = pd.DataFrame(
            {
                "equity": eq_de_exact,
                "returns": ret_de,
                "drawdown": eq_de_exact / eq_de_exact.cummax() - 1.0,
                "cash": etf_leg_sm["cash"] + etf_leg_ml["cash"],
                "turnover": 0.5 * (etf_leg_sm["turnover"] + etf_leg_ml["turnover"]),
                "costs": etf_leg_sm["costs"] + etf_leg_ml["costs"],
            },
            index=eq_de.index,
        )
        _register_hedge(
            "dual_etf_512100_510500/200w_borrow_835bp",
            "all4_dual_ic_im",
            "etf_dual_short_8.35%",
            2_000_000.0,
            dual_etf_led,
            dict(
                rmse_exposure_gap=float(sqrt(0.5 * st_l1["rmse_exposure_gap"] ** 2 + 0.5 * st_l2["rmse_exposure_gap"] ** 2)),
                peak_margin_utilization=0.0,
                margin_capped_rebalances=0,
                mean_short_lots=0.0,
            ),
            ref_sr_dual,
        )

        # Discrete 200-CNY/pt integer-lot futures across account scales (200w -> 4000w)
        for cap in capitals:
            w_tag = f"{int(round(cap / 10_000.0))}w"
            d_sm, st_dsm = replay_discrete_futures_hedged(
                sm_after_ret, csi1000, capital=cap, annual_basis_cost=0.06, fracture_guard=True
            )
            _register_hedge(f"sm_im/discrete_{w_tag}", "sm_single_im", "discrete_IM_200pt", cap, d_sm, st_dsm, ref_sr_sm)

            d_dual, st_ddual = replay_dual_discrete_futures_hedged(
                sm_dual_leg_ret,
                ml_dual_leg_ret,
                csi1000,
                csi500,
                capital=cap,
                im_basis_cost=0.06,
                ic_basis_cost=0.045,
                fracture_guard=True,
            )
            _register_hedge(f"dual_ic_im/discrete_{w_tag}", "all4_dual_ic_im", "discrete_IC_IM_200pt", cap, d_dual, st_ddual, ref_sr_dual)

        pd.DataFrame(hedge_summary_rows).to_csv(run.dir / "hedging_reality_summary.csv", index=False)

        daily_frames = [
            v.assign(strategy=k).reset_index().rename(columns={"index": "date"})
            for k, v in all_ledgers.items()
        ]
        pd.concat(daily_frames, ignore_index=True).to_parquet(run.dir / "daily.parquet", index=False)
        return run.dir
