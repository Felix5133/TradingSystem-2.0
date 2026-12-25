"""Intraday structural order rules, Half-Close + Original-SL Lock execution, and realistic friction replay."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np
import pandas as pd

from ..config import (
    DEFAULT_INTRADAY_FEE_BPS,
    DEFAULT_INTRADAY_HALF_SPREAD_BPS,
    DEFAULT_INTRADAY_MAKER_FEE_BPS,
    DEFAULT_INTRADAY_SLIPPAGE_BPS,
    MIN_TP1_ATR,
    RR1_BOUNDS,
)


def enforce_rr1_bounds(
    side: str,
    entry: float,
    sl: float,
    tp1: float,
    tp2: float,
    *,
    rr_min: float = RR1_BOUNDS[0],
    rr_max: float = RR1_BOUNDS[1],
) -> tuple[float, float, float]:
    """Clamp `RR1 = |tp1 - entry| / |entry - sl|` into `[rr_min, rr_max]` by moving ONLY `sl`."""
    if side not in ("buy", "sell"):
        raise ValueError(f"invalid side: {side}")
    if any(not math.isfinite(v) or v <= 0 for v in (entry, sl, tp1, tp2)):
        raise ValueError("entry, sl, tp1, tp2 must be finite positive numbers")

    if side == "buy":
        if not (tp1 > entry and sl < entry):
            raise ValueError("buy order requires tp1 > entry and sl < entry")
        if tp2 < tp1:
            tp2 = tp1
    else:
        if not (tp1 < entry and sl > entry):
            raise ValueError("sell order requires tp1 < entry and sl > entry")
        if tp2 > tp1:
            tp2 = tp1

    reward = abs(tp1 - entry)
    risk = abs(entry - sl)
    if risk <= 0:
        raise ValueError("zero stop-loss distance")
    rr1 = reward / risk
    if rr1 < rr_min or rr1 > rr_max:
        target_rr = rr_min if rr1 < rr_min else rr_max
        new_risk = reward / target_rr
        sl = entry - new_risk if side == "buy" else entry + new_risk
    return float(sl), float(tp1), float(tp2)


@dataclass
class PendingTicket:
    kind: str  # "stop" | "limit"
    side: str  # "buy" | "sell"
    entry: float
    sl: float
    tp1: float
    tp2: float
    signal_time: int
    ttl_bars: int = 8


@dataclass
class ActivePosition:
    side: str
    entry: float
    sl: float  # Permanently locked original structural stop-loss!
    tp1: float
    tp2: float
    signal_time: int
    entry_time: int
    remaining_frac: float = 1.0
    half_closed: bool = False
    realized_gross_r: float = 0.0
    costs_paid: float = 0.0
    funding_paid: float = 0.0
    notional_at_entry: float = 0.0
    max_hold_bars: int = 64
    bars_held: int = 0


def _total_one_way_cost_rate(cost_mult: float) -> float:
    bps = (
        DEFAULT_INTRADAY_FEE_BPS
        + DEFAULT_INTRADAY_HALF_SPREAD_BPS
        + DEFAULT_INTRADAY_SLIPPAGE_BPS
    ) * cost_mult
    return bps / 10_000.0


def _passive_maker_cost_rate(cost_mult: float) -> float:
    return (DEFAULT_INTRADAY_MAKER_FEE_BPS * cost_mult) / 10_000.0


def simulate_intraday_bars(
    base_df: pd.DataFrame,
    high_df: pd.DataFrame,
    decide_fn: Callable[[pd.DataFrame, pd.DataFrame, ActivePosition | None, PendingTicket | None], dict[str, object]],
    *,
    initial_capital: float = 10_000.0,
    risk_per_trade_frac: float = 0.01,
    max_leverage: float = 3.0,
    min_tp1_atr: float = MIN_TP1_ATR,
    cost_mult: float = 1.0,
    warmup_bars: int = 96,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Causal bar-by-bar intraday replay enforcing 3-ATR spatial gate, RR1 SL clamp, and Half-Close Original-SL Lock.

    Timing invariant:
    - Decision at bar `i` close (`signal_time = close_time[i]`) only sees `base_df[:i+1]` and
      `high_df[high_df.close_time <= signal_time]`.
    - Pending orders placed at `signal_time` can fill NO EARLIER than bar `i+1` (`entry_time >= close_time[i+1]`).
    - Same-bar SL/TP ambiguity is resolved conservatively (SL checked before TP) unless tick data overrides.
    """
    if len(base_df) <= warmup_bars + 2:
        raise ValueError("insufficient base_df bars for intraday simulation")

    cost_rate = _total_one_way_cost_rate(cost_mult)
    maker_rate = _passive_maker_cost_rate(cost_mult)
    equity = peak = float(initial_capital)
    pos: ActivePosition | None = None
    pending: PendingTicket | None = None

    ledger_rows: list[tuple] = []
    trade_rows: list[dict[str, object]] = []

    high_close_times = high_df["close_time"].to_numpy(dtype=np.int64)

    for i in range(len(base_df)):
        row = base_df.iloc[i]
        b_open = float(row["open"])
        b_high = float(row["high"])
        b_low = float(row["low"])
        b_close = float(row["close"])
        b_close_time = int(row["close_time"])
        b_atr = float(row["atr"]) if pd.notna(row["atr"]) else np.nan
        b_funding = float(row["funding"]) if ("funding" in row and pd.notna(row["funding"])) else 0.0

        prev_equity = equity
        bar_cost = 0.0

        # 1) Settle existing active position on bar `i` (strictly placed prior to bar `i`)
        if pos is not None:
            pos.bars_held += 1
            sign = 1.0 if pos.side == "buy" else -1.0
            init_risk_px = abs(pos.entry - pos.sl)

            # 8h perpetual funding cashflow on active notional
            if b_funding != 0.0:
                cur_notional = pos.notional_at_entry * pos.remaining_frac
                f_cost = cur_notional * b_funding * sign
                equity -= f_cost
                pos.funding_paid += f_cost

            def _close_fraction(frac: float, fill_px: float, reason: str) -> None:
                nonlocal equity, bar_cost, pos
                assert pos is not None
                leg_notional = pos.notional_at_entry * frac * (fill_px / pos.entry)
                leg_rate = maker_rate if reason in ("tp1_half", "tp2") else cost_rate
                fee = leg_notional * leg_rate
                gross_pnl = pos.notional_at_entry * frac * sign * (fill_px - pos.entry) / pos.entry
                equity += gross_pnl - fee
                bar_cost += fee
                pos.costs_paid += fee
                pos.realized_gross_r += frac * sign * (fill_px - pos.entry) / init_risk_px
                pos.remaining_frac = round(max(0.0, pos.remaining_frac - frac), 8)
                if pos.remaining_frac <= 1e-6:
                    risk_budget = pos.notional_at_entry * (init_risk_px / pos.entry)
                    net_r = (
                        pos.realized_gross_r * risk_budget - pos.costs_paid - pos.funding_paid
                    ) / max(risk_budget, 1e-9)
                    trade_rows.append(
                        dict(
                            signal_time=pos.signal_time,
                            entry_time=pos.entry_time,
                            exit_time=b_close_time,
                            side=pos.side,
                            entry=pos.entry,
                            sl=pos.sl,
                            tp1=pos.tp1,
                            tp2=pos.tp2,
                            exit_price=fill_px,
                            exit_reason=reason,
                            half_tp1_hit=pos.half_closed,
                            gross_r=pos.realized_gross_r,
                            net_r=net_r,
                            costs=pos.costs_paid,
                            funding=pos.funding_paid,
                        )
                    )
                    pos = None

            # Conservative intrabar order: check permanent structural SL first!
            sl_hit = (b_low <= pos.sl) if pos.side == "buy" else (b_high >= pos.sl)
            if sl_hit:
                fill_sl = min(b_open, pos.sl) if pos.side == "buy" else max(b_open, pos.sl)
                _close_fraction(pos.remaining_frac, fill_sl, "sl_after_tp1" if pos.half_closed else "sl")
            else:
                if not pos.half_closed:
                    tp1_hit = (b_high >= pos.tp1) if pos.side == "buy" else (b_low <= pos.tp1)
                    if tp1_hit:
                        pos.half_closed = True
                        _close_fraction(0.5, pos.tp1, "tp1_half")
                if pos is not None:
                    tp2_hit = (b_high >= pos.tp2) if pos.side == "buy" else (b_low <= pos.tp2)
                    if tp2_hit:
                        _close_fraction(pos.remaining_frac, pos.tp2, "tp2")
                    elif pos.bars_held >= pos.max_hold_bars:
                        _close_fraction(pos.remaining_frac, b_close, "timeout")

        # 2) Check pending ticket fill on bar `i` (only if flat and placed strictly before bar `i`)
        elif pending is not None:
            filled_px: float | None = None
            if pending.kind == "stop":
                if pending.side == "buy" and b_high >= pending.entry:
                    filled_px = max(b_open, pending.entry)
                elif pending.side == "sell" and b_low <= pending.entry:
                    filled_px = min(b_open, pending.entry)
            elif pending.kind == "limit":
                if pending.side == "buy" and b_low <= pending.entry:
                    filled_px = min(b_open, pending.entry)
                elif pending.side == "sell" and b_high >= pending.entry:
                    filled_px = max(b_open, pending.entry)

            if filled_px is not None:
                # Re-enforce RR1 bounds around actual fill price if gap altered entry slightly
                try:
                    sl_c, tp1_c, tp2_c = enforce_rr1_bounds(
                        pending.side, filled_px, pending.sl, pending.tp1, pending.tp2
                    )
                    risk_pct = abs(filled_px - sl_c) / filled_px
                    risk_dollars = equity * risk_per_trade_frac
                    notional = min(equity * max_leverage, risk_dollars / max(risk_pct, 1e-6))
                    is_passive_limit = pending.kind == "limit" and (
                        (pending.side == "buy" and b_open >= pending.entry)
                        or (pending.side == "sell" and b_open <= pending.entry)
                    )
                    entry_fee = notional * (maker_rate if is_passive_limit else cost_rate)
                    equity -= entry_fee
                    bar_cost += entry_fee
                    pos = ActivePosition(
                        side=pending.side,
                        entry=filled_px,
                        sl=sl_c,
                        tp1=tp1_c,
                        tp2=tp2_c,
                        signal_time=pending.signal_time,
                        entry_time=b_close_time,
                        costs_paid=entry_fee,
                        notional_at_entry=notional,
                    )
                except ValueError:
                    pass
                pending = None
            else:
                pending.ttl_bars -= 1
                if pending.ttl_bars <= 0:
                    pending = None

        # Record bar-end accounting row before issuing new decision for `i+1`
        peak = max(peak, equity)
        bar_ret = 0.0 if i == 0 else (equity / prev_equity - 1.0)
        ledger_rows.append(
            (
                b_close_time,
                equity,
                bar_ret,
                equity / peak - 1.0,
                max(equity, 0.0),
                bar_cost,
            )
        )

        # 3) At bar `i` close (after warmup), query decider strictly on causal views
        if i < warmup_bars or i >= len(base_df) - 1 or not math.isfinite(b_atr) or b_atr <= 0:
            continue

        base_view = base_df.iloc[max(0, i - 199) : i + 1]
        h_cut = int(np.searchsorted(high_close_times, b_close_time, side="right"))
        if h_cut < 20:
            continue
        high_view = high_df.iloc[max(0, h_cut - 80) : h_cut]

        action_doc = decide_fn(base_view, high_view, pos, pending)
        act = str(action_doc.get("action", "hold"))

        if act == "cancel" and pending is not None:
            pending = None
        elif act == "modify" and pos is not None:
            # Discipline: SL is PERMANENTLY LOCKED; only allow extending TP2 further in profit direction!
            new_tp2 = float(action_doc.get("tp2") or 0.0)
            if pos.side == "buy" and new_tp2 > pos.tp2:
                pos.tp2 = new_tp2
            elif pos.side == "sell" and 0 < new_tp2 < pos.tp2:
                pos.tp2 = new_tp2
        elif act in ("place_stop", "place_limit") and pos is None:
            side = str(action_doc.get("side", ""))
            entry = float(action_doc.get("entry") or 0.0)
            sl = float(action_doc.get("sl") or 0.0)
            tp1 = float(action_doc.get("tp1") or 0.0)
            tp2 = float(action_doc.get("tp2") or 0.0)
            # Hard 3-ATR spatial gate!
            if abs(tp1 - entry) >= (min_tp1_atr - 1e-6) * b_atr:
                try:
                    sl_locked, tp1_ok, tp2_ok = enforce_rr1_bounds(side, entry, sl, tp1, tp2)
                    pending = PendingTicket(
                        kind="stop" if act == "place_stop" else "limit",
                        side=side,
                        entry=entry,
                        sl=sl_locked,
                        tp1=tp1_ok,
                        tp2=tp2_ok,
                        signal_time=b_close_time,
                        ttl_bars=int(action_doc.get("ttl_bars", 6)),
                    )
                except ValueError:
                    pass

    # Force mark-to-market settlement at final close if a position remains open at sample end
    if pos is not None:
        last_close = float(base_df["close"].iloc[-1])
        last_ts = int(base_df["close_time"].iloc[-1])
        sign = 1.0 if pos.side == "buy" else -1.0
        init_risk_px = abs(pos.entry - pos.sl)
        leg_notional = pos.notional_at_entry * pos.remaining_frac * (last_close / pos.entry)
        fee = leg_notional * cost_rate
        gross_pnl = pos.notional_at_entry * pos.remaining_frac * sign * (last_close - pos.entry) / pos.entry
        prev_last_eq = ledger_rows[-2][1]
        equity += gross_pnl - fee
        peak = max(peak, equity)
        pos.costs_paid += fee
        pos.realized_gross_r += pos.remaining_frac * sign * (last_close - pos.entry) / init_risk_px
        risk_budget = pos.notional_at_entry * (init_risk_px / pos.entry)
        net_r = (pos.realized_gross_r * risk_budget - pos.costs_paid - pos.funding_paid) / max(risk_budget, 1e-9)
        trade_rows.append(
            dict(
                signal_time=pos.signal_time,
                entry_time=pos.entry_time,
                exit_time=last_ts,
                side=pos.side,
                entry=pos.entry,
                sl=pos.sl,
                tp1=pos.tp1,
                tp2=pos.tp2,
                exit_price=last_close,
                exit_reason="eod_close",
                half_tp1_hit=pos.half_closed,
                gross_r=pos.realized_gross_r,
                net_r=net_r,
                costs=pos.costs_paid,
                funding=pos.funding_paid,
            )
        )
        ledger_rows[-1] = (
            last_ts,
            equity,
            equity / prev_last_eq - 1.0,
            equity / peak - 1.0,
            max(equity, 0.0),
            ledger_rows[-1][5] + fee,
        )

    ledger_df = pd.DataFrame(
        ledger_rows,
        columns=["time", "equity", "returns", "drawdown", "cash", "costs"],
    )
    trades_df = pd.DataFrame(trade_rows)
    return ledger_df, trades_df
