"""Causal delta-neutral 8-hour funding-rate carry sleeve with hysteresis and two-leg realistic friction."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import (
    DEFAULT_INTRADAY_FEE_BPS,
    DEFAULT_INTRADAY_HALF_SPREAD_BPS,
    DEFAULT_INTRADAY_SLIPPAGE_BPS,
)


def _two_leg_cost_rate(cost_mult: float) -> float:
    """Spot-long + Perp-short delta-neutral entry or exit pays friction on BOTH legs."""
    one_leg_bps = (
        DEFAULT_INTRADAY_FEE_BPS
        + DEFAULT_INTRADAY_HALF_SPREAD_BPS
        + DEFAULT_INTRADAY_SLIPPAGE_BPS
    ) * cost_mult
    return (2.0 * one_leg_bps) / 10_000.0


def simulate_funding_carry(
    base_df: pd.DataFrame,
    *,
    initial_capital: float = 10_000.0,
    notional_alloc: float = 0.80,
    fast_settlements: int = 9,
    slow_settlements: int = 21,
    entry_rate_8h: float = 0.00008,
    exit_rate_8h: float = 0.0,
    cost_mult: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate strictly causal Spot-Long + Perp-Short 8h funding carry on `base_df`.

    Timing & accounting invariants:
    - Settlement cashflow at bar `i` (`funding[i]`) is earned ONLY if carry position was already active
      at the end of bar `i-1` (`active_before_bar == True`).
    - Entry/exit signal after bar `i` sees only settled funding rates up to and including bar `i`,
      taking effect starting bar `i+1`, and immediately deducts two-leg (spot + perp) transaction costs.
    - `notional_alloc` (default 0.80) reserves 20% margin buffer against intra-period perp mark-to-market swings.
    """
    if "funding" not in base_df.columns or "close_time" not in base_df.columns:
        raise ValueError("base_df must contain 'close_time' and 'funding' columns")

    two_leg_fee = _two_leg_cost_rate(cost_mult)
    equity = peak = float(initial_capital)
    active = False
    pending_action: tuple[str, int] | None = None  # ("enter" | "exit", signal_time)
    signal_time = 0
    entry_time = 0
    entry_eq = 0.0
    leg_funding_acc = 0.0
    leg_costs_acc = 0.0
    settled_history: list[float] = []

    ledger_rows: list[tuple] = []
    trade_rows: list[dict[str, object]] = []

    close_times = base_df["close_time"].to_numpy(dtype=np.int64)
    fundings = base_df["funding"].to_numpy(dtype=float)

    for i in range(len(base_df)):
        ts = int(close_times[i])
        f_val = float(fundings[i]) if np.isfinite(fundings[i]) else np.nan
        prev_eq = equity
        bar_cost = 0.0

        # 0) Execute pending state transition signaled at bar `i-1` (`signal_time < ts`)
        if pending_action is not None:
            act_kind, sig_ts = pending_action
            pending_action = None
            if act_kind == "enter" and not active:
                notional = equity * notional_alloc
                fee = notional * two_leg_fee
                equity -= fee
                bar_cost += fee
                active = True
                signal_time = sig_ts
                entry_time = ts
                entry_eq = equity
                leg_funding_acc = 0.0
                leg_costs_acc = fee
            elif act_kind == "exit" and active:
                notional = equity * notional_alloc
                fee = notional * two_leg_fee
                equity -= fee
                bar_cost += fee
                leg_costs_acc += fee
                net_pnl = leg_funding_acc - leg_costs_acc
                risk_unit = max(entry_eq * 0.01, 1e-9)
                trade_rows.append(
                    dict(
                        signal_time=signal_time,
                        entry_time=entry_time,
                        exit_time=ts,
                        side="carry_short_perp",
                        entry=1.0,
                        sl=0.99,
                        tp1=1.01,
                        tp2=1.02,
                        exit_price=1.0,
                        exit_reason="funding_regime_exit",
                        half_tp1_hit=net_pnl > 0,
                        gross_r=leg_funding_acc / risk_unit,
                        net_r=net_pnl / risk_unit,
                        costs=leg_costs_acc,
                        funding=-leg_funding_acc,
                    )
                )
                active = False

        # 1) Receive/pay settled 8h funding strictly on active delta-neutral position
        if active and np.isfinite(f_val):
            notional = equity * notional_alloc
            cashflow = notional * f_val  # Perp short receives positive funding rate
            equity += cashflow
            leg_funding_acc += cashflow

        # 2) Update causal funding history & schedule hysteresis transition for bar `i+1`
        if np.isfinite(f_val):
            settled_history.append(f_val)

        if len(settled_history) >= slow_settlements and i < len(base_df) - 1:
            fast_mean = float(np.mean(settled_history[-fast_settlements:]))
            slow_mean = float(np.mean(settled_history[-slow_settlements:]))

            if not active and fast_mean >= entry_rate_8h and slow_mean > exit_rate_8h:
                pending_action = ("enter", ts)
            elif active and (fast_mean < exit_rate_8h or slow_mean < 0.0):
                pending_action = ("exit", ts)

        peak = max(peak, equity)
        bar_ret = 0.0 if i == 0 else (equity / prev_eq - 1.0)
        ledger_rows.append((ts, equity, bar_ret, equity / peak - 1.0, max(equity, 0.0), bar_cost))

    # Settle open carry leg cleanly at end of sample
    if active:
        last_ts = int(close_times[-1])
        notional = equity * notional_alloc
        fee = notional * two_leg_fee
        prev_last_eq = ledger_rows[-2][1] if len(ledger_rows) >= 2 else initial_capital
        equity -= fee
        peak = max(peak, equity)
        leg_costs_acc += fee
        net_pnl = leg_funding_acc - leg_costs_acc
        risk_unit = max(entry_eq * 0.01, 1e-9)
        trade_rows.append(
            dict(
                signal_time=signal_time,
                entry_time=entry_time,
                exit_time=last_ts,
                side="carry_short_perp",
                entry=1.0,
                sl=0.99,
                tp1=1.01,
                tp2=1.02,
                exit_price=1.0,
                exit_reason="eod_close",
                half_tp1_hit=net_pnl > 0,
                gross_r=leg_funding_acc / risk_unit,
                net_r=net_pnl / risk_unit,
                costs=leg_costs_acc,
                funding=-leg_funding_acc,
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
