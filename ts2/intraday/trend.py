"""Causal 4H Trend-Following (Donchian Breakout + Chandelier ATR Trailing Stop) with Microstructure Gate."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import pandas as pd

from ..config import (
    DEFAULT_INTRADAY_FEE_BPS,
    DEFAULT_INTRADAY_HALF_SPREAD_BPS,
    DEFAULT_INTRADAY_SLIPPAGE_BPS,
)
from .aggregator import aggregate_orderflow_vote
from .microstructure import compute_dynamic_profile, compute_tradeflow_features


def _taker_cost_rate(cost_mult: float) -> float:
    bps = (
        DEFAULT_INTRADAY_FEE_BPS
        + DEFAULT_INTRADAY_HALF_SPREAD_BPS
        + DEFAULT_INTRADAY_SLIPPAGE_BPS
    ) * cost_mult
    return bps / 10_000.0


@dataclass
class _TrendPos:
    side: str  # "buy" | "sell"
    entry: float
    init_sl: float
    trail_sl: float
    extreme_px: float
    signal_time: int
    entry_time: int
    notional: float
    costs_paid: float
    funding_paid: float = 0.0


def simulate_4h_trend_micro(
    base_df: pd.DataFrame,
    high_df: pd.DataFrame,
    *,
    micro_gated: bool = False,
    base_interval: str = "4h",
    donchian_entry: int = 20,
    donchian_exit: int = 10,
    chandelier_atr_mult: float = 3.2,
    initial_capital: float = 10_000.0,
    risk_per_trade_frac: float = 0.012,
    max_leverage: float = 2.0,
    cost_mult: float = 1.0,
    extra_stop_slip_bps: float = 0.0,
    entry_delay_bars: int = 0,
    shared_cache: dict[tuple[int, str], dict[str, object]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate uncapped 4H trend-following with ratcheting Chandelier ATR stop and optional TS2 microstructure gate.

    Strict causality invariants:
    - Signal evaluated at bar `i` close sees only `base_df[:i+1]` and closed `high_df[close_time <= close_time[i]]`.
    - Pending entry signaled at `close_time[i]` fills at bar `i+1` open (`entry_time = close_time[i+1] > signal_time`),
      charging full Taker fee + spread + slippage (`7.5 bps * cost_mult`).
    - Winners are never prematurely capped by fixed TP1/TP2; trailing stop only ratchets in the profitable direction.
    """
    cache = shared_cache if shared_cache is not None else {}
    cost_rate = _taker_cost_rate(cost_mult)
    equity = peak = float(initial_capital)
    pos: _TrendPos | None = None
    pending_entry: tuple[str, int, float, int] | None = None  # (side, signal_time, signal_atr, wait_bars)
    pending_tighten_sl: float | None = None

    ledger_rows: list[tuple] = []
    trade_rows: list[dict[str, object]] = []

    high_close_times = high_df["close_time"].to_numpy(dtype=np.int64)
    warmup = max(donchian_entry + 5, 60)

    for i in range(len(base_df)):
        row = base_df.iloc[i]
        b_open = float(row["open"])
        b_high = float(row["high"])
        b_low = float(row["low"])
        b_close = float(row["close"])
        b_ts = int(row["close_time"])
        b_atr = float(row["atr"]) if pd.notna(row["atr"]) else np.nan
        b_funding = float(row["funding"]) if ("funding" in row and pd.notna(row["funding"])) else 0.0

        prev_eq = equity
        bar_cost = 0.0

        # 0) Apply ratcheted trailing stop tightening scheduled at bar `i-1` close
        if pos is not None and pending_tighten_sl is not None:
            if pos.side == "buy" and pending_tighten_sl > pos.trail_sl:
                pos.trail_sl = pending_tighten_sl
            elif pos.side == "sell" and pending_tighten_sl < pos.trail_sl:
                pos.trail_sl = pending_tighten_sl
        pending_tighten_sl = None

        # 1) Manage & settle existing trend position on bar `i`
        if pos is not None:
            sign = 1.0 if pos.side == "buy" else -1.0
            if b_funding != 0.0:
                f_cost = pos.notional * b_funding * sign
                equity -= f_cost
                pos.funding_paid += f_cost

            sl_hit = (b_low <= pos.trail_sl) if pos.side == "buy" else (b_high >= pos.trail_sl)
            if sl_hit:
                fill_px = min(b_open, pos.trail_sl) if pos.side == "buy" else max(b_open, pos.trail_sl)
                if extra_stop_slip_bps > 0.0:
                    slip = float(extra_stop_slip_bps) / 10_000.0
                    fill_px = fill_px * max(1.0 - slip, 1e-6) if pos.side == "buy" else fill_px * (1.0 + slip)
                leg_notional = pos.notional * (fill_px / pos.entry)
                fee = leg_notional * cost_rate
                gross_pnl = pos.notional * sign * (fill_px - pos.entry) / pos.entry
                equity += gross_pnl - fee
                bar_cost += fee
                pos.costs_paid += fee
                init_risk_px = max(abs(pos.entry - pos.init_sl), 1e-9)
                gross_r = sign * (fill_px - pos.entry) / init_risk_px
                risk_dollars = max(pos.notional * (init_risk_px / pos.entry), 1e-9)
                net_r = (gross_pnl - pos.costs_paid - pos.funding_paid) / risk_dollars
                trade_rows.append(
                    dict(
                        signal_time=pos.signal_time,
                        entry_time=pos.entry_time,
                        exit_time=b_ts,
                        side=pos.side,
                        entry=pos.entry,
                        sl=pos.init_sl,
                        tp1=pos.entry * (1.0 + 0.05 * sign),
                        tp2=pos.extreme_px,
                        exit_price=fill_px,
                        exit_reason="chandelier_trail_stop",
                        half_tp1_hit=gross_r >= 1.0,
                        gross_r=gross_r,
                        net_r=net_r,
                        costs=pos.costs_paid,
                        funding=pos.funding_paid,
                    )
                )
                pos = None
            else:
                # Ratchet extreme & Chandelier stop strictly using closed bar `i` extremes
                if pos.side == "buy":
                    pos.extreme_px = max(pos.extreme_px, b_high)
                    if math.isfinite(b_atr) and b_atr > 0:
                        chan_sl = pos.extreme_px - chandelier_atr_mult * b_atr
                        exit_ch = float(base_df["low"].iloc[max(0, i - donchian_exit + 1) : i + 1].min())
                        pos.trail_sl = max(pos.trail_sl, min(chan_sl, exit_ch) if pos.extreme_px < pos.entry + 1.5 * b_atr else max(chan_sl, exit_ch))
                else:
                    pos.extreme_px = min(pos.extreme_px, b_low)
                    if math.isfinite(b_atr) and b_atr > 0:
                        chan_sl = pos.extreme_px + chandelier_atr_mult * b_atr
                        exit_ch = float(base_df["high"].iloc[max(0, i - donchian_exit + 1) : i + 1].max())
                        pos.trail_sl = min(pos.trail_sl, max(chan_sl, exit_ch) if pos.extreme_px > pos.entry - 1.5 * b_atr else min(chan_sl, exit_ch))

        # 2) Execute pending next-bar open entry signaled at bar `i-1` (`signal_time < b_ts`)
        elif pending_entry is not None:
            p_side, p_sig_ts, p_atr, wait_bars = pending_entry
            if wait_bars > 0:
                pending_entry = (p_side, p_sig_ts, p_atr, wait_bars - 1)
            else:
                pending_entry = None
                if b_open > 0 and p_atr > 0:
                    stop_dist = chandelier_atr_mult * p_atr
                    init_sl = (b_open - stop_dist) if p_side == "buy" else (b_open + stop_dist)
                    if init_sl > 0:
                        risk_pct = stop_dist / b_open
                        notional = min(equity * max_leverage, (equity * risk_per_trade_frac) / max(risk_pct, 1e-6))
                        fee = notional * cost_rate
                        equity -= fee
                        bar_cost += fee
                        pos = _TrendPos(
                            side=p_side,
                            entry=b_open,
                            init_sl=init_sl,
                            trail_sl=init_sl,
                            extreme_px=b_high if p_side == "buy" else b_low,
                            signal_time=p_sig_ts,
                            entry_time=b_ts,
                            notional=notional,
                            costs_paid=fee,
                        )

        peak = max(peak, equity)
        bar_ret = 0.0 if i == 0 else (equity / prev_eq - 1.0)
        ledger_rows.append((b_ts, equity, bar_ret, equity / peak - 1.0, max(equity, 0.0), bar_cost))

        # 3) Causal bar-close signal evaluation for bar `i+1`
        if i < warmup or i >= len(base_df) - 1 or not math.isfinite(b_atr) or b_atr <= 0:
            continue

        h_cut = int(np.searchsorted(high_close_times, b_ts, side="right"))
        if h_cut < 20:
            continue
        h_last = high_df.iloc[h_cut - 1]
        h_ema = float(h_last["ema20"]) if pd.notna(h_last["ema20"]) else float(h_last["close"])
        h_bull = float(h_last["close"]) >= h_ema
        h_bear = float(h_last["close"]) <= h_ema

        base_view = base_df.iloc[max(0, i - 199) : i + 1]

        # When microstructure gate is active and a trend position has >= +3 ATR unrealized gain,
        # tighten trailing stop to 2.0 ATR if climax 3-layer opposing CVD divergence fires!
        if pos is not None:
            if micro_gated:
                unreal_atr = ((b_close - pos.entry) if pos.side == "buy" else (pos.entry - b_close)) / b_atr
                if unreal_atr >= 3.0:
                    fkey = (b_ts, "flow")
                    if fkey not in cache:
                        cache[fkey] = compute_tradeflow_features(base_view, base_interval)
                    div = cache[fkey].get("divergence")
                    if pos.side == "buy" and div == "bearish":
                        pending_tighten_sl = b_close - 2.0 * b_atr
                    elif pos.side == "sell" and div == "bullish":
                        pending_tighten_sl = b_close + 2.0 * b_atr
            continue

        if pending_entry is not None:
            continue

        prior_hi = float(base_df["high"].iloc[i - donchian_entry : i].max())
        prior_lo = float(base_df["low"].iloc[i - donchian_entry : i].min())
        break_up = b_close > prior_hi and h_bull
        break_dn = b_close < prior_lo and h_bear
        if not (break_up or break_dn):
            continue

        if micro_gated:
            vp_key = (b_ts, "vp")
            if vp_key not in cache:
                cache[vp_key] = compute_dynamic_profile(base_view, base_interval)
            fl_key = (b_ts, "flow")
            if fl_key not in cache:
                cache[fl_key] = compute_tradeflow_features(base_view, base_interval)
            vp = cache[vp_key]
            flow = cache[fl_key]
            vote = aggregate_orderflow_vote(flow=flow)
            f_vote = float(vote["flow_vote"]) if vote.get("available") and vote["flow_vote"] is not None else 0.0
            div = flow.get("divergence") if flow.get("available") else None

            recent_f = 0.0
            if "funding" in base_view.columns:
                f_ser = base_view["funding"].tail(12).dropna()
                if len(f_ser) > 0:
                    recent_f = float(f_ser.iloc[-1])

            if break_up:
                if div == "bearish" or (vote.get("available") and f_vote < -0.05):
                    continue
                if vp.get("available") and vp.get("event") == "reject_above":
                    continue
                if recent_f > 0.0006:
                    continue
            if break_dn:
                if div == "bullish" or (vote.get("available") and f_vote > 0.05):
                    continue
                if vp.get("available") and vp.get("event") == "reject_below":
                    continue
                if recent_f < -0.0006:
                    continue

        pending_entry = ("buy" if break_up else "sell", b_ts, b_atr, max(int(entry_delay_bars), 0))

    # Mark-to-market open position at final close
    if pos is not None:
        last_close = float(base_df["close"].iloc[-1])
        last_ts = int(base_df["close_time"].iloc[-1])
        sign = 1.0 if pos.side == "buy" else -1.0
        leg_notional = pos.notional * (last_close / pos.entry)
        fee = leg_notional * cost_rate
        gross_pnl = pos.notional * sign * (last_close - pos.entry) / pos.entry
        prev_last_eq = ledger_rows[-2][1] if len(ledger_rows) >= 2 else initial_capital
        equity += gross_pnl - fee
        peak = max(peak, equity)
        pos.costs_paid += fee
        init_risk_px = max(abs(pos.entry - pos.init_sl), 1e-9)
        gross_r = sign * (last_close - pos.entry) / init_risk_px
        risk_dollars = max(pos.notional * (init_risk_px / pos.entry), 1e-9)
        net_r = (gross_pnl - pos.costs_paid - pos.funding_paid) / risk_dollars
        trade_rows.append(
            dict(
                signal_time=pos.signal_time,
                entry_time=pos.entry_time,
                exit_time=last_ts,
                side=pos.side,
                entry=pos.entry,
                sl=pos.init_sl,
                tp1=pos.entry * (1.0 + 0.05 * sign),
                tp2=pos.extreme_px,
                exit_price=last_close,
                exit_reason="eod_close",
                half_tp1_hit=gross_r >= 1.0,
                gross_r=gross_r,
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
