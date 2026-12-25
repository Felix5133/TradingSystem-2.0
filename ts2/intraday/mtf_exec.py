"""Multi-Timeframe Causal Execution Engine: 4H Micro-Gated Trend Signal + 1H Native Pullback Maker / Momentum Execution."""
from __future__ import annotations

from dataclasses import dataclass
import math
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun, save_json
from ..audit.stats import evaluate_matrix
from ..config import (
    DEFAULT_INTRADAY_FEE_BPS,
    DEFAULT_INTRADAY_HALF_SPREAD_BPS,
    DEFAULT_INTRADAY_MAKER_FEE_BPS,
    DEFAULT_INTRADAY_SLIPPAGE_BPS,
    DataPaths,
    INTRADAY_TF_SECONDS,
)
from ..data.store import CausalStore
from .aggregator import aggregate_orderflow_vote
from .carry import simulate_funding_carry
from .microstructure import compute_dynamic_profile, compute_tradeflow_features
from .trend import simulate_4h_trend_micro


def _taker_rate(cost_mult: float) -> float:
    return (
        (DEFAULT_INTRADAY_FEE_BPS + DEFAULT_INTRADAY_HALF_SPREAD_BPS + DEFAULT_INTRADAY_SLIPPAGE_BPS)
        * cost_mult
        / 10_000.0
    )


def _maker_rate(cost_mult: float) -> float:
    return (DEFAULT_INTRADAY_MAKER_FEE_BPS * cost_mult) / 10_000.0


@dataclass
class _PendingMTFOrder:
    side: str  # "buy" | "sell"
    signal_time: int
    ref_close_4h: float
    atr_4h: float
    limit_px: float
    expiry_close_time: int


@dataclass
class _ActiveMTFPos:
    side: str
    entry: float
    init_sl: float
    trail_sl: float
    extreme_px: float
    signal_time: int
    entry_time: int
    notional: float
    costs_paid: float
    maker_entry: bool
    funding_paid: float = 0.0


def simulate_4h_signal_1h_micro_exec(
    bars_1h: pd.DataFrame,
    bars_4h: pd.DataFrame,
    bars_1d: pd.DataFrame,
    *,
    pullback_atr_frac: float = 0.20,
    patience_1h_bars: int = 4,
    allow_momentum_chase: bool = True,
    donchian_entry: int = 20,
    donchian_exit: int = 10,
    chandelier_atr_mult: float = 3.2,
    initial_capital: float = 10_000.0,
    risk_per_trade_frac: float = 0.012,
    max_leverage: float = 2.0,
    cost_mult: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute 4H micro-gated trend signals on native 1H bars via passive Maker pullback limits + 1H orderflow chase.

    Strict zero-lookahead invariants:
    - At each 1H bar `k` close (`ts = close_time_1h[k]`), only strictly closed 4H bars (`close_time_4h <= ts`)
      and strictly closed 1D bars (`close_time_1d <= ts`) are visible.
    - New 4H breakout signals are evaluated ONLY at exact 4H boundary closes (`ts == close_time_4h[idx4]`).
    - When a 4H signal fires at `ts`, a passive resting Limit order (`ref_close -/+ pullback_atr_frac * atr_4h`)
      is scheduled for subsequent 1H bars `k+1 .. k+patience_1h_bars` (`entry_time > signal_time` always!).
    - Passive resting Limit fills pay Maker fee (`2.0 bps * cost_mult`, zero spread/slippage); if price runs away
      without touching the pullback limit and 1H single-vote orderflow strongly confirms (`|flow_vote_1h| >= 0.22`),
      an optional next-1H-open momentum Taker fill (`7.5 bps * cost_mult`) captures runaway breakouts.
    """
    taker_fee = _taker_rate(cost_mult)
    maker_fee = _maker_rate(cost_mult)

    equity = peak = float(initial_capital)
    pos: _ActiveMTFPos | None = None
    pending_lim: _PendingMTFOrder | None = None
    pending_chase_open: tuple[str, int, float] | None = None  # (side, orig_signal_time, atr_4h)

    c4_times = bars_4h["close_time"].to_numpy(dtype=np.int64)
    c1d_times = bars_1d["close_time"].to_numpy(dtype=np.int64)
    exact_4h_map = {int(ct): idx for idx, ct in enumerate(c4_times)}

    cache_4h: dict[tuple[int, str], dict[str, object]] = {}
    ledger_rows: list[tuple] = []
    trade_rows: list[dict[str, object]] = []

    for k in range(len(bars_1h)):
        row1 = bars_1h.iloc[k]
        o1 = float(row1["open"])
        h1 = float(row1["high"])
        l1 = float(row1["low"])
        c1 = float(row1["close"])
        ts1 = int(row1["close_time"])
        f1 = float(row1["funding"]) if ("funding" in row1 and pd.notna(row1["funding"])) else 0.0

        prev_eq = equity
        bar_cost = 0.0

        # Latest strictly closed 4H bar prior to or at `ts1` for causal ATR reference
        idx4_vis = int(np.searchsorted(c4_times, ts1, side="right")) - 1
        cur_atr_4h = float(bars_4h["atr"].iloc[idx4_vis]) if (idx4_vis >= 0 and pd.notna(bars_4h["atr"].iloc[idx4_vis])) else np.nan

        # 1) Manage active position on 1H bar `k`
        if pos is not None:
            sign = 1.0 if pos.side == "buy" else -1.0
            if f1 != 0.0:
                fc = pos.notional * f1 * sign
                equity -= fc
                pos.funding_paid += fc

            sl_hit = (l1 <= pos.trail_sl) if pos.side == "buy" else (h1 >= pos.trail_sl)
            if sl_hit:
                fill_px = min(o1, pos.trail_sl) if pos.side == "buy" else max(o1, pos.trail_sl)
                leg_notional = pos.notional * (fill_px / pos.entry)
                fee = leg_notional * taker_fee
                gross_pnl = pos.notional * sign * (fill_px - pos.entry) / pos.entry
                equity += gross_pnl - fee
                bar_cost += fee
                pos.costs_paid += fee
                init_risk_px = max(abs(pos.entry - pos.init_sl), 1e-9)
                gross_r = sign * (fill_px - pos.entry) / init_risk_px
                risk_usd = max(pos.notional * (init_risk_px / pos.entry), 1e-9)
                net_r = (gross_pnl - pos.costs_paid - pos.funding_paid) / risk_usd
                trade_rows.append(
                    dict(
                        signal_time=pos.signal_time,
                        entry_time=pos.entry_time,
                        exit_time=ts1,
                        side=pos.side,
                        entry=pos.entry,
                        sl=pos.init_sl,
                        tp1=pos.entry * (1.0 + 0.05 * sign),
                        tp2=pos.extreme_px,
                        exit_price=fill_px,
                        exit_reason="chandelier_1h_stop",
                        entry_mode="maker_limit" if pos.maker_entry else "taker_chase",
                        half_tp1_hit=gross_r >= 1.0,
                        gross_r=gross_r,
                        net_r=net_r,
                        costs=pos.costs_paid,
                        funding=pos.funding_paid,
                    )
                )
                pos = None
            else:
                if pos.side == "buy":
                    pos.extreme_px = max(pos.extreme_px, h1)
                else:
                    pos.extreme_px = min(pos.extreme_px, l1)

                # Ratchet Chandelier trailing stop whenever a complete 4H bar closes
                if ts1 in exact_4h_map and math.isfinite(cur_atr_4h) and cur_atr_4h > 0:
                    i4 = exact_4h_map[ts1]
                    if pos.side == "buy":
                        chan_sl = pos.extreme_px - chandelier_atr_mult * cur_atr_4h
                        exit_ch = float(bars_4h["low"].iloc[max(0, i4 - donchian_exit + 1) : i4 + 1].min())
                        cand = min(chan_sl, exit_ch) if pos.extreme_px < pos.entry + 1.5 * cur_atr_4h else max(chan_sl, exit_ch)
                        pos.trail_sl = max(pos.trail_sl, cand)
                    else:
                        chan_sl = pos.extreme_px + chandelier_atr_mult * cur_atr_4h
                        exit_ch = float(bars_4h["high"].iloc[max(0, i4 - donchian_exit + 1) : i4 + 1].max())
                        cand = max(chan_sl, exit_ch) if pos.extreme_px > pos.entry - 1.5 * cur_atr_4h else min(chan_sl, exit_ch)
                        pos.trail_sl = min(pos.trail_sl, cand)

                    # Climax 4H opposing 3-layer CVD divergence tightening at >= +3 ATR unrealized gain
                    unreal_atr = ((c1 - pos.entry) if pos.side == "buy" else (pos.entry - c1)) / cur_atr_4h
                    if unreal_atr >= 3.0:
                        b4_view = bars_4h.iloc[max(0, i4 - 199) : i4 + 1]
                        fk = (ts1, "flow4")
                        if fk not in cache_4h:
                            cache_4h[fk] = compute_tradeflow_features(b4_view, "4h")
                        div4 = cache_4h[fk].get("divergence")
                        if pos.side == "buy" and div4 == "bearish":
                            pos.trail_sl = max(pos.trail_sl, c1 - 2.0 * cur_atr_4h)
                        elif pos.side == "sell" and div4 == "bullish":
                            pos.trail_sl = min(pos.trail_sl, c1 + 2.0 * cur_atr_4h)

        # 2) Execute pending 1H entry (either resting Maker pullback limit OR scheduled 1H momentum Taker chase)
        else:
            if pending_chase_open is not None:
                c_side, c_sig_ts, c_atr = pending_chase_open
                pending_chase_open = None
                pending_lim = None
                if o1 > 0 and c_atr > 0:
                    stop_dist = chandelier_atr_mult * c_atr
                    init_sl = (o1 - stop_dist) if c_side == "buy" else (o1 + stop_dist)
                    if init_sl > 0:
                        risk_pct = stop_dist / o1
                        notional = min(equity * max_leverage, (equity * risk_per_trade_frac) / max(risk_pct, 1e-6))
                        fee = notional * taker_fee
                        equity -= fee
                        bar_cost += fee
                        pos = _ActiveMTFPos(
                            side=c_side,
                            entry=o1,
                            init_sl=init_sl,
                            trail_sl=init_sl,
                            extreme_px=h1 if c_side == "buy" else l1,
                            signal_time=c_sig_ts,
                            entry_time=ts1,
                            notional=notional,
                            costs_paid=fee,
                            maker_entry=False,
                        )
            elif pending_lim is not None:
                # Resting limit was placed strictly before bar `k` (`signal_time < ts1`)
                touched = (l1 <= pending_lim.limit_px) if pending_lim.side == "buy" else (h1 >= pending_lim.limit_px)
                if touched:
                    # Resting limit never fills worse than limit_px; if open already gapped through limit, still passive resting order
                    fill_px = min(o1, pending_lim.limit_px) if pending_lim.side == "buy" else max(o1, pending_lim.limit_px)
                    stop_dist = chandelier_atr_mult * pending_lim.atr_4h
                    init_sl = (fill_px - stop_dist) if pending_lim.side == "buy" else (fill_px + stop_dist)
                    if fill_px > 0 and init_sl > 0:
                        risk_pct = stop_dist / fill_px
                        notional = min(equity * max_leverage, (equity * risk_per_trade_frac) / max(risk_pct, 1e-6))
                        fee = notional * maker_fee
                        equity -= fee
                        bar_cost += fee
                        pos = _ActiveMTFPos(
                            side=pending_lim.side,
                            entry=fill_px,
                            init_sl=init_sl,
                            trail_sl=init_sl,
                            extreme_px=h1 if pending_lim.side == "buy" else l1,
                            signal_time=pending_lim.signal_time,
                            entry_time=ts1,
                            notional=notional,
                            costs_paid=fee,
                            maker_entry=True,
                        )
                    pending_lim = None
                else:
                    # Not filled by pullback yet: check if 1H momentum + 1H orderflow surges away, or expire after patience window
                    if allow_momentum_chase and k >= 35 and k < len(bars_1h) - 1:
                        v1 = bars_1h.iloc[k - 35 : k + 1]
                        fl1 = compute_tradeflow_features(v1, "1h")
                        vt1 = aggregate_orderflow_vote(flow=fl1)
                        fv1 = float(vt1["flow_vote"]) if (vt1.get("available") and vt1["flow_vote"] is not None) else 0.0
                        if pending_lim.side == "buy" and c1 > pending_lim.ref_close_4h + 0.15 * pending_lim.atr_4h and fv1 >= 0.22:
                            pending_chase_open = ("buy", pending_lim.signal_time, pending_lim.atr_4h)
                        elif pending_lim.side == "sell" and c1 < pending_lim.ref_close_4h - 0.15 * pending_lim.atr_4h and fv1 <= -0.22:
                            pending_chase_open = ("sell", pending_lim.signal_time, pending_lim.atr_4h)

                    if pending_lim is not None and ts1 >= pending_lim.expiry_close_time:
                        pending_lim = None

        peak = max(peak, equity)
        bar_ret = 0.0 if k == 0 else (equity / prev_eq - 1.0)
        ledger_rows.append((ts1, equity, bar_ret, equity / peak - 1.0, max(equity, 0.0), bar_cost))

        # 3) Evaluate new 4H micro-gated trend signal ONLY at exact 4H bar closes when flat
        if pos is not None or pending_chase_open is not None or ts1 not in exact_4h_map or k >= len(bars_1h) - 1:
            continue

        i4 = exact_4h_map[ts1]
        if i4 < max(donchian_entry + 5, 60):
            continue
        row4 = bars_4h.iloc[i4]
        atr4 = float(row4["atr"]) if pd.notna(row4["atr"]) else np.nan
        if not math.isfinite(atr4) or atr4 <= 0:
            continue

        d_cut = int(np.searchsorted(c1d_times, ts1, side="right"))
        if d_cut < 20:
            continue
        d_last = bars_1d.iloc[d_cut - 1]
        d_ema = float(d_last["ema20"]) if pd.notna(d_last["ema20"]) else float(d_last["close"])
        h_bull = float(d_last["close"]) >= d_ema
        h_bear = float(d_last["close"]) <= d_ema

        c4_px = float(row4["close"])
        prior_hi = float(bars_4h["high"].iloc[i4 - donchian_entry : i4].max())
        prior_lo = float(bars_4h["low"].iloc[i4 - donchian_entry : i4].min())
        break_up = c4_px > prior_hi and h_bull
        break_dn = c4_px < prior_lo and h_bear
        if not (break_up or break_dn):
            continue

        b4_view = bars_4h.iloc[max(0, i4 - 199) : i4 + 1]
        vp_k = (ts1, "vp4")
        if vp_k not in cache_4h:
            cache_4h[vp_k] = compute_dynamic_profile(b4_view, "4h")
        fl_k = (ts1, "flow4")
        if fl_k not in cache_4h:
            cache_4h[fl_k] = compute_tradeflow_features(b4_view, "4h")
        vp = cache_4h[vp_k]
        flow = cache_4h[fl_k]
        vote = aggregate_orderflow_vote(flow=flow)
        f_vote = float(vote["flow_vote"]) if vote.get("available") and vote["flow_vote"] is not None else 0.0
        div = flow.get("divergence") if flow.get("available") else None

        recent_f = 0.0
        if "funding" in b4_view.columns:
            f_ser = b4_view["funding"].tail(12).dropna()
            if len(f_ser) > 0:
                recent_f = float(f_ser.iloc[-1])

        if break_up:
            if div == "bearish" or (vote.get("available") and f_vote < -0.05):
                continue
            if vp.get("available") and vp.get("event") == "reject_above":
                continue
            if recent_f > 0.0006:
                continue
            lim_px = c4_px - pullback_atr_frac * atr4
            pending_lim = _PendingMTFOrder(
                side="buy",
                signal_time=ts1,
                ref_close_4h=c4_px,
                atr_4h=atr4,
                limit_px=lim_px,
                expiry_close_time=ts1 + patience_1h_bars * 3600,
            )
        elif break_dn:
            if div == "bullish" or (vote.get("available") and f_vote > 0.05):
                continue
            if vp.get("available") and vp.get("event") == "reject_below":
                continue
            if recent_f < -0.0006:
                continue
            lim_px = c4_px + pullback_atr_frac * atr4
            pending_lim = _PendingMTFOrder(
                side="sell",
                signal_time=ts1,
                ref_close_4h=c4_px,
                atr_4h=atr4,
                limit_px=lim_px,
                expiry_close_time=ts1 + patience_1h_bars * 3600,
            )

    # Mark-to-market open position at final 1H close
    if pos is not None:
        last_c = float(bars_1h["close"].iloc[-1])
        last_ts = int(bars_1h["close_time"].iloc[-1])
        sign = 1.0 if pos.side == "buy" else -1.0
        leg_notional = pos.notional * (last_c / pos.entry)
        fee = leg_notional * taker_fee
        gross_pnl = pos.notional * sign * (last_c - pos.entry) / pos.entry
        prev_last_eq = ledger_rows[-2][1] if len(ledger_rows) >= 2 else initial_capital
        equity += gross_pnl - fee
        peak = max(peak, equity)
        pos.costs_paid += fee
        init_risk_px = max(abs(pos.entry - pos.init_sl), 1e-9)
        gross_r = sign * (last_c - pos.entry) / init_risk_px
        risk_usd = max(pos.notional * (init_risk_px / pos.entry), 1e-9)
        net_r = (gross_pnl - pos.costs_paid - pos.funding_paid) / risk_usd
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
                exit_price=last_c,
                exit_reason="eod_close",
                entry_mode="maker_limit" if pos.maker_entry else "taker_chase",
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


def run_mtf_execution_study(
    paths: DataPaths | None = None,
    *,
    symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT"),
    months: tuple[str, ...] | None = None,
) -> Path:
    """Run 16-month sealed ablation comparing 4H Taker trend execution vs 4H-Signal + 1H-Micro Maker/Hybrid execution."""
    store = CausalStore(paths)
    protocol = {
        "track": "intraday_mtf_4h_signal_1h_micro_execution_2_5",
        "symbols": list(symbols),
        "months": list(months) if months else "all_available_16m",
        "variants": ["taker_4h_open_ref", "mtf_1h_pullback_maker_only", "mtf_1h_hybrid_maker_chase", "combo_mtf_hybrid_carry"],
        "cost_multipliers": [1.0, 2.0],
    }

    bars_yr_1h = (365.0 * 86400.0) / INTRADAY_TF_SECONDS["1h"]
    bars_yr_4h = (365.0 * 86400.0) / INTRADAY_TF_SECONDS["4h"]

    with ExperimentRun("ts2_intraday_mtf_exec_v25", protocol, paths=store.paths) as run:
        summary_rows: list[dict[str, object]] = []
        daily_frames: list[pd.DataFrame] = []
        trade_frames: list[pd.DataFrame] = []

        def _rec(sym: str, v_name: str, tf: str, bpy: float, cm: float, led: pd.DataFrame, trd: pd.DataFrame) -> None:
            s_key = f"{sym}/{v_name}/cost_{int(cm)}x"
            r = led["returns"].iloc[1:]
            net_ret = float(led["equity"].iloc[-1] / led["equity"].iloc[0] - 1.0)
            sd = float(r.std(ddof=1))
            sr = float(r.mean() / sd * sqrt(bpy)) if sd > 1e-12 else 0.0
            dd = float(led["drawdown"].min())
            maker_share = (
                float((trd["entry_mode"] == "maker_limit").mean())
                if (len(trd) > 0 and "entry_mode" in trd.columns)
                else 0.0
            )
            summary_rows.append(
                dict(
                    strategy=s_key,
                    symbol=sym,
                    exec_timeframe=tf,
                    variant=v_name,
                    cost_mult=cm,
                    net_return=net_ret,
                    sharpe_ann=sr,
                    max_drawdown=dd,
                    trades=len(trd),
                    maker_entry_ratio=maker_share,
                    win_rate=float((trd["net_r"] > 0).mean()) if len(trd) > 0 else 0.0,
                    total_costs=float(led["costs"].sum()),
                )
            )
            daily_frames.append(led.assign(strategy=s_key))
            if len(trd) > 0:
                t_clean = trd.drop(columns=["entry_mode"], errors="ignore")
                trade_frames.append(t_clean.assign(strategy=s_key, variant=v_name, symbol=sym, cost_mult=cm))

        for sym in symbols:
            b1h = store.load_bars(sym, "1h", months=months)
            b4h = store.load_bars(sym, "4h", months=months)
            b1d = store.load_bars(sym, "1d", months=months)
            sc4: dict[tuple[int, str], dict[str, object]] = {}

            for cm in (1.0, 2.0):
                # Reference: 4H-only Taker execution
                l4, t4 = simulate_4h_trend_micro(b4h, b1d, micro_gated=True, cost_mult=cm, shared_cache=sc4)
                _rec(sym, "taker_4h_open_ref", "4h", bars_yr_4h, cm, l4, t4)

                # Variant A: 4H signal + 1H passive pullback Maker-only execution (0.20 ATR pullback, no Taker chase)
                lm_only, tm_only = simulate_4h_signal_1h_micro_exec(
                    b1h, b4h, b1d, pullback_atr_frac=0.20, allow_momentum_chase=False, cost_mult=cm
                )
                _rec(sym, "mtf_1h_pullback_maker_only", "1h", bars_yr_1h, cm, lm_only, tm_only)

                # Variant B: 4H signal + 1H Hybrid (Maker pullback limit + 1H single-vote orderflow momentum chase)
                lm_hyb, tm_hyb = simulate_4h_signal_1h_micro_exec(
                    b1h, b4h, b1d, pullback_atr_frac=0.20, allow_momentum_chase=True, cost_mult=cm
                )
                _rec(sym, "mtf_1h_hybrid_maker_chase", "1h", bars_yr_1h, cm, lm_hyb, tm_hyb)

                # Variant C: 50% 1H Hybrid MTF Trend + 50% 1H-grid 8H Funding Carry
                lc_1h, _ = simulate_funding_carry(b1h, cost_mult=cm)
                cre = 0.5 * lm_hyb["returns"].to_numpy(dtype=float) + 0.5 * lc_1h["returns"].to_numpy(dtype=float)
                cre[0] = 0.0
                ceq = float(lm_hyb["equity"].iloc[0]) * np.cumprod(1.0 + cre)
                cpk = np.maximum.accumulate(ceq)
                combo_1h = pd.DataFrame(
                    {
                        "time": lm_hyb["time"].to_numpy(dtype=np.int64),
                        "equity": ceq,
                        "returns": cre,
                        "drawdown": ceq / cpk - 1.0,
                        "cash": np.maximum(ceq, 0.0),
                        "costs": 0.5 * lm_hyb["costs"].to_numpy(dtype=float) + 0.5 * lc_1h["costs"].to_numpy(dtype=float),
                    }
                )
                _rec(sym, "combo_mtf_hybrid_carry", "1h", bars_yr_1h, cm, combo_1h, pd.DataFrame())

        pd.DataFrame(summary_rows).to_csv(run.dir / "mtf_execution_summary.csv", index=False)
        all_daily = pd.concat(daily_frames, ignore_index=True)
        all_daily.to_parquet(run.dir / "daily.parquet", index=False)

        d_1x = all_daily[all_daily["strategy"].str.endswith("/cost_1x")].copy()
        d_1x["day"] = pd.to_datetime(d_1x["time"], unit="s", utc=True).dt.tz_localize(None).dt.normalize()
        day_piv = (
            d_1x.groupby(["day", "strategy"])["returns"]
            .apply(lambda s: float(np.prod(1.0 + s.to_numpy(dtype=float)) - 1.0))
            .unstack("strategy")
            .fillna(0.0)
            .sort_index()
        )
        if len(day_piv) >= 30 and day_piv.shape[1] >= 2:
            cols = list(day_piv.columns)
            inf = evaluate_matrix(day_piv.to_numpy(dtype=float))
            inf["names"] = cols
            save_json(run.dir / "tests.json", inf)
            mt_rows = [
                dict(
                    strategy=nm,
                    mean_day_return=doc["mean"],
                    sharpe_day=doc["sharpe_per_period"],
                    psr=doc["psr"],
                    dsr=doc["dsr"],
                    hac_p=doc["hac_p"],
                    fdr_by=doc["fdr_by"],
                    family_pbo=inf["pbo"],
                )
                for nm, doc in zip(cols, inf["columns"])  # type: ignore[arg-type]
            ]
            pd.DataFrame(mt_rows).to_csv(run.dir / "multiple_testing_audit.csv", index=False)

        if trade_frames:
            pd.concat(trade_frames, ignore_index=True).to_parquet(run.dir / "trades.parquet", index=False)
        else:
            pd.DataFrame(columns=["signal_time", "entry_time", "exit_time", "costs", "variant"]).to_parquet(
                run.dir / "trades.parquet", index=False
            )
        return run.dir
