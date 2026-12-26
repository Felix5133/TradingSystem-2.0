"""15m Zero-Lookahead Frozen Value-Area Boundary Rejection & Dual-Sided Passive Maker Mean-Reversion Engine."""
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
from .microstructure import (
    classify_price_action_structure,
    compute_dynamic_profile,
    compute_tradeflow_features,
    compute_volume_profile,
    nice_bin,
)

MAKER_15M_VARIANTS: tuple[tuple[str, bool, bool], ...] = (
    # (variant_name, passive_maker_execution, require_flow_exhaustion)
    ("va_rev_taker_noflow", False, False),
    ("va_rev_taker_flow", False, True),
    ("va_rev_maker_flow", True, True),
)

_EMPTY_TRADE_COLUMNS: tuple[str, ...] = (
    "signal_time",
    "entry_time",
    "exit_time",
    "side",
    "entry",
    "sl",
    "tp1",
    "tp2",
    "exit_price",
    "exit_reason",
    "execution_mode",
    "half_tp1_hit",
    "gross_r",
    "net_r",
    "costs",
    "funding",
)


def _taker_one_way_rate(cost_mult: float) -> float:
    bps = (
        DEFAULT_INTRADAY_FEE_BPS
        + DEFAULT_INTRADAY_HALF_SPREAD_BPS
        + DEFAULT_INTRADAY_SLIPPAGE_BPS
    ) * cost_mult
    return bps / 10_000.0


def _passive_maker_one_way_rate(cost_mult: float) -> float:
    return (DEFAULT_INTRADAY_MAKER_FEE_BPS * cost_mult) / 10_000.0


def _compute_frozen_poc(df: pd.DataFrame, interval: str = "15m") -> float | None:
    """Extract strictly zero-lookahead `frozen_poc` from `bars[-n-2:-2]` anchored on `nice_bin(bars[-3].close)`."""
    seconds = INTRADAY_TF_SECONDS.get(interval, 900)
    vol_col = "volume" if "volume" in df.columns else "tick_volume"
    if len(df) < 12 or any(c not in df.columns for c in ("high", "low", "close", vol_col)):
        return None

    max_bars = max(54, (72 * 3600) // seconds)
    sub = df.tail(max_bars)
    bars = [
        (float(r.high), float(r.low), float(getattr(r, vol_col)), float(r.close))
        for r in sub[["high", "low", vol_col, "close"]].itertuples(index=False)
    ]
    n = min((len(bars) - 2) // 2, max(20, (24 * 3600) // seconds))
    if n < 4:
        return None

    step = nice_bin(bars[-3][3])
    frozen = compute_volume_profile(bars[-n - 2 : -2], step)
    if not frozen:
        return None
    return float(frozen["poc"])


@dataclass
class _PendingReversalOrder:
    side: str  # "buy" | "sell"
    limit_entry: float
    sl: float
    tp_poc: float
    signal_time: int
    ttl_bars: int


@dataclass
class _ActiveReversalPos:
    side: str  # "buy" | "sell"
    entry: float
    sl: float
    tp_poc: float
    signal_time: int
    entry_time: int
    notional: float
    costs_paid: float
    funding_paid: float = 0.0
    bars_held: int = 0


def simulate_15m_va_maker_reversal(
    base_df: pd.DataFrame,
    high_df: pd.DataFrame,
    *,
    passive_maker_execution: bool = True,
    require_flow_exhaustion: bool = True,
    base_interval: str = "15m",
    max_hold_bars: int = 24,
    initial_capital: float = 10_000.0,
    risk_per_trade_frac: float = 0.008,
    max_leverage: float = 1.5,
    cost_mult: float = 1.0,
    shared_cache: dict[tuple[int, str], dict[str, object]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate 15m zero-lookahead Frozen Value-Area boundary rejection with passive Maker vs active Taker execution.

    Strict causality & conservative execution invariants:
    - Signal evaluated at 15m bar `i` close (`b_ts = close_time[i]`) inspects ONLY `base_df[:i+1]` and
      strictly closed higher-timeframe bars `high_df[close_time <= b_ts]`.
    - Market regime gate: requires Al Brooks `classify_price_action_structure` cycle == `"震荡区间"`
      (or `abs(ema_slope_atr) <= 0.12`) AND wide Frozen Value Area `(frozen_vah - frozen_val) >= 2.2 * b_atr`.
    - Passive Maker mode (`passive_maker_execution=True`): rests post-only limit entry across bars `i+1..i+3`
      (`min(b_close, frozen_val + 0.15 * b_atr)` for buy, `max(b_close, frozen_vah - 0.15 * b_atr)` for sell)
      at `2.0 bps * cost_mult`, and rests limit take-profit at `frozen_poc` (`2.0 bps * cost_mult`).
      Structural stop-loss (`1.35 * b_atr` outside frozen boundary) and `max_hold_bars` timeout always pay
      full Taker friction (`7.5 bps * cost_mult`). Same-bar SL/TP conflict ALWAYS resolves to SL first.
    - Active Taker mode (`passive_maker_execution=False`): enters at bar `i+1` open at Taker friction
      (`7.5 bps * cost_mult`) and settles both TP and SL at Taker friction for single-variable ablation.
    """
    warmup_bars = 64
    if len(base_df) <= warmup_bars + 2:
        raise ValueError("insufficient base_df bars for 15m maker reversal simulation")

    cache: dict[tuple[int, str], dict[str, object]] = shared_cache if shared_cache is not None else {}
    taker_rate = _taker_one_way_rate(cost_mult)
    maker_rate = _passive_maker_one_way_rate(cost_mult)
    exec_label = "passive_maker" if passive_maker_execution else "active_taker"

    equity = peak = float(initial_capital)
    pos: _ActiveReversalPos | None = None
    pending: _PendingReversalOrder | None = None

    ledger_rows: list[tuple[int, float, float, float, float, float]] = []
    trade_rows: list[dict[str, object]] = []

    high_close_times = high_df["close_time"].to_numpy(dtype=np.int64)
    vp_window_bars = max(60, (72 * 3600) // INTRADAY_TF_SECONDS.get(base_interval, 900) + 12)

    def _close_position(fill_px: float, exit_ts: int, exit_rate: float, reason: str) -> float:
        nonlocal equity, pos
        assert pos is not None
        sign = 1.0 if pos.side == "buy" else -1.0
        leg_notional = pos.notional * (fill_px / pos.entry)
        fee = leg_notional * exit_rate
        gross_pnl = pos.notional * sign * (fill_px - pos.entry) / pos.entry
        equity += gross_pnl - fee
        pos.costs_paid += fee

        init_risk_px = max(abs(pos.entry - pos.sl), 1e-9)
        gross_r = sign * (fill_px - pos.entry) / init_risk_px
        risk_budget = max(pos.notional * (init_risk_px / pos.entry), 1e-9)
        net_r = (gross_pnl - pos.costs_paid - pos.funding_paid) / risk_budget

        trade_rows.append(
            dict(
                signal_time=pos.signal_time,
                entry_time=pos.entry_time,
                exit_time=exit_ts,
                side=pos.side,
                entry=pos.entry,
                sl=pos.sl,
                tp1=pos.tp_poc,
                tp2=pos.tp_poc,
                exit_price=fill_px,
                exit_reason=reason,
                execution_mode=exec_label,
                half_tp1_hit=reason in ("tp_poc_maker", "tp_poc_taker"),
                gross_r=gross_r,
                net_r=net_r,
                costs=pos.costs_paid,
                funding=pos.funding_paid,
            )
        )
        pos = None
        return fee

    for i in range(len(base_df)):
        row = base_df.iloc[i]
        b_open = float(row["open"])
        b_high = float(row["high"])
        b_low = float(row["low"])
        b_close = float(row["close"])
        b_ts = int(row["close_time"])
        b_atr = float(row["atr"]) if pd.notna(row["atr"]) else math.nan
        b_funding = float(row["funding"]) if ("funding" in row and pd.notna(row["funding"])) else 0.0

        prev_eq = equity
        bar_cost = 0.0

        # 1) Settle existing active position placed on a strictly earlier bar (`< i`)
        if pos is not None:
            pos.bars_held += 1
            sign = 1.0 if pos.side == "buy" else -1.0
            if b_funding != 0.0:
                f_cost = pos.notional * b_funding * sign
                equity -= f_cost
                pos.funding_paid += f_cost

            # Conservative priority: ALWAYS check structural SL before TP!
            sl_hit = (b_low <= pos.sl) if pos.side == "buy" else (b_high >= pos.sl)
            if sl_hit:
                fill_sl = min(b_open, pos.sl) if pos.side == "buy" else max(b_open, pos.sl)
                bar_cost += _close_position(fill_sl, b_ts, taker_rate, "sl")
            else:
                tp_hit = (b_high >= pos.tp_poc) if pos.side == "buy" else (b_low <= pos.tp_poc)
                if tp_hit:
                    tp_rate = maker_rate if passive_maker_execution else taker_rate
                    tp_reason = "tp_poc_maker" if passive_maker_execution else "tp_poc_taker"
                    bar_cost += _close_position(pos.tp_poc, b_ts, tp_rate, tp_reason)
                elif pos.bars_held >= max_hold_bars:
                    bar_cost += _close_position(b_close, b_ts, taker_rate, "timeout")

        # 2) Attempt fill of pending ticket placed strictly before bar `i` (`signal_time < b_ts`)
        elif pending is not None:
            if passive_maker_execution:
                touched = (b_low <= pending.limit_entry) if pending.side == "buy" else (b_high >= pending.limit_entry)
                if touched:
                    fill_px = pending.limit_entry
                    risk_pct = abs(fill_px - pending.sl) / fill_px
                    notional = min(equity * max_leverage, (equity * risk_per_trade_frac) / max(risk_pct, 1e-6))
                    entry_fee = notional * maker_rate
                    equity -= entry_fee
                    bar_cost += entry_fee
                    pos = _ActiveReversalPos(
                        side=pending.side,
                        entry=fill_px,
                        sl=pending.sl,
                        tp_poc=pending.tp_poc,
                        signal_time=pending.signal_time,
                        entry_time=b_ts,
                        notional=notional,
                        costs_paid=entry_fee,
                    )
                    pending = None

                    # Same-bar adverse sweep protection: if bar also breached SL after limit fill, take SL loss now!
                    # (Never claim same-bar TP on an intrabar limit fill to avoid optimistic ordering bias.)
                    sl_breached = (b_low <= pos.sl) if pos.side == "buy" else (b_high >= pos.sl)
                    if sl_breached:
                        bar_cost += _close_position(pos.sl, b_ts, taker_rate, "sl")
                else:
                    pending.ttl_bars -= 1
                    if pending.ttl_bars <= 0:
                        pending = None
            else:
                # Active Taker baseline: execute at bar `i` open (`b_open`) if still inside valid `(sl, tp_poc)` bracket
                ord_ref = pending
                pending = None
                valid_bracket = (
                    (ord_ref.sl < b_open < ord_ref.tp_poc)
                    if ord_ref.side == "buy"
                    else (ord_ref.tp_poc < b_open < ord_ref.sl)
                )
                if b_open > 0 and valid_bracket:
                    fill_px = b_open
                    risk_pct = abs(fill_px - ord_ref.sl) / fill_px
                    notional = min(equity * max_leverage, (equity * risk_per_trade_frac) / max(risk_pct, 1e-6))
                    entry_fee = notional * taker_rate
                    equity -= entry_fee
                    bar_cost += entry_fee
                    pos = _ActiveReversalPos(
                        side=ord_ref.side,
                        entry=fill_px,
                        sl=ord_ref.sl,
                        tp_poc=ord_ref.tp_poc,
                        signal_time=ord_ref.signal_time,
                        entry_time=b_ts,
                        notional=notional,
                        costs_paid=entry_fee,
                    )
                    # Intrabar range occurs strictly after `b_open`; check SL first, then TP (all at Taker rate)
                    sl_hit = (b_low <= pos.sl) if pos.side == "buy" else (b_high >= pos.sl)
                    if sl_hit:
                        bar_cost += _close_position(pos.sl, b_ts, taker_rate, "sl")
                    else:
                        tp_hit = (b_high >= pos.tp_poc) if pos.side == "buy" else (b_low <= pos.tp_poc)
                        if tp_hit:
                            bar_cost += _close_position(pos.tp_poc, b_ts, taker_rate, "tp_poc_taker")

        # 3) Record end-of-bar accounting row
        peak = max(peak, equity)
        bar_ret = 0.0 if i == 0 else (equity / prev_eq - 1.0)
        ledger_rows.append((b_ts, equity, bar_ret, equity / peak - 1.0, max(equity, 0.0), bar_cost))

        # 4) Evaluate zero-lookahead reversal signal at bar `i` close for bars `i+1..`
        if (
            pos is not None
            or pending is not None
            or i < warmup_bars
            or i >= len(base_df) - 1
            or not math.isfinite(b_atr)
            or b_atr <= 0
        ):
            continue

        h_cut = int(np.searchsorted(high_close_times, b_ts, side="right"))
        if h_cut < 25:
            continue

        base_view = base_df.iloc[max(0, i - vp_window_bars + 1) : i + 1]

        pa_key = (b_ts, "pa")
        if pa_key not in cache:
            cache[pa_key] = classify_price_action_structure(base_view)
        pa = cache[pa_key]
        if not pa.get("available"):
            continue

        cycle = str(pa["cycle"])
        ema_slope_atr = float(pa["ema_slope_atr"])
        if not (cycle == "震荡区间" or abs(ema_slope_atr) <= 0.12):
            continue

        # Higher-timeframe closed structure check: avoid fading extreme HTF runaway spikes
        h_pa_key = (b_ts, "high_pa")
        if h_pa_key not in cache:
            high_view = high_df.iloc[max(0, h_cut - 60) : h_cut]
            cache[h_pa_key] = classify_price_action_structure(high_view)
        h_pa = cache[h_pa_key]
        h_cycle = str(h_pa.get("cycle", "")) if h_pa.get("available") else ""

        vp_key = (b_ts, "vp")
        if vp_key not in cache:
            cache[vp_key] = compute_dynamic_profile(base_view, base_interval)
        vp = cache[vp_key]
        if not vp.get("available"):
            continue

        fpoc_key = (b_ts, "frozen_vp_poc")
        if fpoc_key not in cache:
            cache[fpoc_key] = {"poc": _compute_frozen_poc(base_view, base_interval)}
        frozen_poc_obj = cache[fpoc_key].get("poc")
        if frozen_poc_obj is None:
            continue

        frozen_val = float(vp["frozen_val"])
        frozen_vah = float(vp["frozen_vah"])
        frozen_poc = float(frozen_poc_obj)

        # Spatial width gate: ensure ample room to revert from boundary back to Frozen POC
        if (frozen_vah - frozen_val) < 2.2 * b_atr:
            continue

        prev_row = base_df.iloc[i - 1]
        prev_high = float(prev_row["high"])
        prev_low = float(prev_row["low"])
        vp_event = str(vp.get("event", "none"))

        # Boundary rejection candidates
        short_reject = (vp_event == "reject_above") or (
            (b_high > frozen_vah or prev_high > frozen_vah) and (frozen_poc < b_close < frozen_vah)
        )
        long_reject = (vp_event == "reject_below") or (
            (b_low < frozen_val or prev_low < frozen_val) and (frozen_val < b_close < frozen_poc)
        )
        if not (short_reject or long_reject):
            continue

        flow_vote = 0.0
        div: str | None = None
        if require_flow_exhaustion:
            fl_key = (b_ts, "flow")
            if fl_key not in cache:
                cache[fl_key] = compute_tradeflow_features(base_view, base_interval)
            flow = cache[fl_key]
            vote_key = (b_ts, "flow_vote_doc")
            if vote_key not in cache:
                cache[vote_key] = aggregate_orderflow_vote(flow=flow)
            vote_doc = cache[vote_key]
            if vote_doc.get("available") and vote_doc.get("flow_vote") is not None:
                flow_vote = float(vote_doc["flow_vote"])
            if flow.get("available"):
                div_val = flow.get("divergence")
                div = str(div_val) if div_val is not None else None

        # Evaluate Short Mean-Reversion Candidate (fade Frozen VAH rejection back to Frozen POC)
        if short_reject and h_cycle != "极速上涨":
            flow_ok = (not require_flow_exhaustion) or (flow_vote <= 0.10 or div == "bearish")
            sell_limit = max(b_close, frozen_vah - 0.15 * b_atr)
            sell_sl = frozen_vah + 1.35 * b_atr
            if (
                flow_ok
                and b_high < sell_sl
                and b_close >= frozen_poc + 0.35 * b_atr
                and sell_limit >= frozen_poc + 0.40 * b_atr
            ):
                pending = _PendingReversalOrder(
                    side="sell",
                    limit_entry=sell_limit,
                    sl=sell_sl,
                    tp_poc=frozen_poc,
                    signal_time=b_ts,
                    ttl_bars=3 if passive_maker_execution else 1,
                )
                continue

        # Evaluate Long Mean-Reversion Candidate (fade Frozen VAL rejection back to Frozen POC)
        if long_reject and h_cycle != "极速下跌":
            flow_ok = (not require_flow_exhaustion) or (flow_vote >= -0.10 or div == "bullish")
            buy_limit = min(b_close, frozen_val + 0.15 * b_atr)
            buy_sl = frozen_val - 1.35 * b_atr
            if (
                flow_ok
                and buy_sl > 0
                and b_low > buy_sl
                and b_close <= frozen_poc - 0.35 * b_atr
                and buy_limit <= frozen_poc - 0.40 * b_atr
            ):
                pending = _PendingReversalOrder(
                    side="buy",
                    limit_entry=buy_limit,
                    sl=buy_sl,
                    tp_poc=frozen_poc,
                    signal_time=b_ts,
                    ttl_bars=3 if passive_maker_execution else 1,
                )

    # Force mark-to-market settlement at final close if a position remains open at sample end
    if pos is not None:
        last_close = float(base_df["close"].iloc[-1])
        last_ts = int(base_df["close_time"].iloc[-1])
        prev_last_eq = ledger_rows[-2][1] if len(ledger_rows) >= 2 else float(initial_capital)
        eod_fee = _close_position(last_close, last_ts, taker_rate, "eod_close")
        peak = max(peak, equity)
        ledger_rows[-1] = (
            last_ts,
            equity,
            equity / prev_last_eq - 1.0,
            equity / peak - 1.0,
            max(equity, 0.0),
            ledger_rows[-1][5] + eod_fee,
        )

    ledger_df = pd.DataFrame(
        ledger_rows,
        columns=["time", "equity", "returns", "drawdown", "cash", "costs"],
    )
    trades_df = (
        pd.DataFrame(trade_rows)
        if trade_rows
        else pd.DataFrame(columns=list(_EMPTY_TRADE_COLUMNS))
    )
    return ledger_df, trades_df


def run_15m_maker_reversal_study(
    paths: DataPaths | None = None,
    *,
    symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT"),
    months: tuple[str, ...] | None = ("2025-01",),
) -> Path:
    """Run 15m Frozen-VA boundary rejection Maker vs Taker ablation study under 1x and 2x friction."""
    store = CausalStore(paths)
    base_interval = "15m"
    high_interval = "1h"
    variant_names = [v[0] for v in MAKER_15M_VARIANTS]

    protocol: dict[str, object] = {
        "track": "intraday_15m_va_maker_reversal_2_6",
        "symbols": list(symbols),
        "base_interval": base_interval,
        "high_interval": high_interval,
        "months": list(months) if months else "all_available",
        "variants": variant_names,
        "cost_multipliers": [1.0, 2.0],
        "maker_fee_bps_1x": DEFAULT_INTRADAY_MAKER_FEE_BPS,
        "taker_total_bps_1x": (
            DEFAULT_INTRADAY_FEE_BPS
            + DEFAULT_INTRADAY_HALF_SPREAD_BPS
            + DEFAULT_INTRADAY_SLIPPAGE_BPS
        ),
    }

    bars_per_year = (365.0 * 86400.0) / INTRADAY_TF_SECONDS[base_interval]

    with ExperimentRun("ts2_intraday_15m_maker_v26", protocol, paths=store.paths) as run:
        daily_frames: list[pd.DataFrame] = []
        trade_frames: list[pd.DataFrame] = []
        summary_rows: list[dict[str, object]] = []

        for sym in symbols:
            base_df = store.load_bars(sym, base_interval, months=months)
            high_df = store.load_bars(sym, high_interval, months=months)
            shared_cache: dict[tuple[int, str], dict[str, object]] = {}

            for v_name, use_maker, req_flow in MAKER_15M_VARIANTS:
                for cost_mult in (1.0, 2.0):
                    strat_key = f"{sym}/{base_interval}/{v_name}/cost_{int(cost_mult)}x"
                    led, trd = simulate_15m_va_maker_reversal(
                        base_df,
                        high_df,
                        passive_maker_execution=use_maker,
                        require_flow_exhaustion=req_flow,
                        base_interval=base_interval,
                        cost_mult=cost_mult,
                        shared_cache=shared_cache,
                    )
                    daily_frames.append(led.assign(strategy=strat_key))
                    if len(trd) > 0:
                        trade_frames.append(
                            trd.assign(
                                strategy=strat_key,
                                variant=v_name,
                                symbol=sym,
                                cost_mult=cost_mult,
                            )
                        )

                    r = led["returns"].iloc[1:]
                    net_ret = float(led["equity"].iloc[-1] / led["equity"].iloc[0] - 1.0)
                    max_dd = float(led["drawdown"].min())
                    sd = float(r.std(ddof=1))
                    sharpe = float(r.mean() / sd * sqrt(bars_per_year)) if sd > 1e-12 else 0.0
                    n_trades = len(trd)
                    win_rate = float((trd["net_r"] > 0).mean()) if n_trades > 0 else 0.0
                    mean_gross_r = float(trd["gross_r"].mean()) if n_trades > 0 else 0.0
                    mean_net_r = float(trd["net_r"].mean()) if n_trades > 0 else 0.0
                    poc_tp_rate = float(trd["half_tp1_hit"].mean()) if n_trades > 0 else 0.0
                    sl_rate = float((trd["exit_reason"] == "sl").mean()) if n_trades > 0 else 0.0

                    summary_rows.append(
                        dict(
                            strategy=strat_key,
                            symbol=sym,
                            interval=base_interval,
                            variant=v_name,
                            execution_mode="passive_maker" if use_maker else "active_taker",
                            require_flow_exhaustion=req_flow,
                            cost_mult=cost_mult,
                            net_return=net_ret,
                            sharpe_ann=sharpe,
                            max_drawdown=max_dd,
                            trades=n_trades,
                            win_rate=win_rate,
                            mean_gross_r=mean_gross_r,
                            mean_net_r=mean_net_r,
                            tp1_hit_rate=poc_tp_rate,
                            sl_hit_rate=sl_rate,
                            total_costs=float(led["costs"].sum()),
                        )
                    )

        all_daily = pd.concat(daily_frames, ignore_index=True)
        pd.DataFrame(summary_rows).to_csv(run.dir / "maker_15m_summary.csv", index=False)
        all_daily.to_parquet(run.dir / "daily.parquet", index=False)

        if trade_frames:
            pd.concat(trade_frames, ignore_index=True).to_parquet(run.dir / "trades.parquet", index=False)
        else:
            pd.DataFrame(columns=[*_EMPTY_TRADE_COLUMNS, "strategy", "variant", "symbol", "cost_mult"]).to_parquet(
                run.dir / "trades.parquet", index=False
            )

        # Multi-day HAC / BY-FDR / PBO statistical audit when span >= 30 UTC days
        d_work = all_daily[all_daily["strategy"].str.endswith("/cost_1x")].copy()
        if not d_work.empty:
            d_work["day"] = pd.to_datetime(d_work["time"], unit="s", utc=True).dt.tz_localize(None).dt.normalize()
            day_piv = (
                d_work.groupby(["day", "strategy"])["returns"]
                .apply(lambda s: float(np.prod(1.0 + s.to_numpy(dtype=float)) - 1.0))
                .unstack("strategy")
                .fillna(0.0)
                .sort_index()
            )
            if len(day_piv) >= 30 and day_piv.shape[1] >= 2:
                col_names = list(day_piv.columns)
                inf = evaluate_matrix(day_piv.to_numpy(dtype=float))
                inf["names"] = col_names
                save_json(run.dir / "intraday_stats.json", inf)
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
                    for nm, doc in zip(col_names, inf["columns"])  # type: ignore[arg-type]
                ]
                pd.DataFrame(mt_rows).to_csv(run.dir / "multiple_testing_audit.csv", index=False)

        return run.dir
