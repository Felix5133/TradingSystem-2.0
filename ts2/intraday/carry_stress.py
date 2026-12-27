"""16-month 8H funding-rate carry hysteresis plateau & extreme basis/negative-funding/ADL stress audit (`ts2.cli intraday-carry-stress`)."""
from __future__ import annotations

from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun, save_json
from ..audit.stats import evaluate_matrix
from ..config import DataPaths
from ..data.store import CausalStore
from .carry import _two_leg_cost_rate

ENTRY_RATE_GRID: tuple[float, ...] = (0.00005, 0.00008, 0.00012)
EXIT_RATE_GRID: tuple[float, ...] = (-0.00002, 0.0, 0.00003)
COOLDOWN_GRID: tuple[int, ...] = (0, 3)

CARRY_STRESS_SCENARIOS: tuple[tuple[str, dict[str, float | int]], ...] = (
    ("base_1x", dict(cost_mult=1.0, extra_basis_slip_bps=0.0, negative_funding_shock_mult=1.0, adl_haircut_bps=0.0, cooldown_settlements=0)),
    ("base_2x", dict(cost_mult=2.0, extra_basis_slip_bps=0.0, negative_funding_shock_mult=1.0, adl_haircut_bps=0.0, cooldown_settlements=0)),
    ("basis_slip_15bps", dict(cost_mult=1.0, extra_basis_slip_bps=15.0, negative_funding_shock_mult=1.0, adl_haircut_bps=0.0, cooldown_settlements=0)),
    ("basis_slip_30bps", dict(cost_mult=1.0, extra_basis_slip_bps=30.0, negative_funding_shock_mult=1.0, adl_haircut_bps=0.0, cooldown_settlements=0)),
    ("neg_funding_3x", dict(cost_mult=1.0, extra_basis_slip_bps=0.0, negative_funding_shock_mult=3.0, adl_haircut_bps=0.0, cooldown_settlements=0)),
    ("adl_squeeze_50bps", dict(cost_mult=1.0, extra_basis_slip_bps=0.0, negative_funding_shock_mult=1.0, adl_haircut_bps=50.0, adl_trigger_4h_ret=0.06, cooldown_settlements=3)),
    ("combined_black_swan", dict(cost_mult=2.0, extra_basis_slip_bps=15.0, negative_funding_shock_mult=2.0, adl_haircut_bps=50.0, adl_trigger_4h_ret=0.06, cooldown_settlements=3)),
)


def _compute_carry_stats(
    ledger_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    *,
    bars_per_year: float = 2190.0,
    adl_events: int = 0,
    active_bars: int = 0,
    total_funding_pnl: float = 0.0,
    total_costs: float = 0.0,
) -> dict[str, float]:
    r = ledger_df["returns"].astype(float)
    wealth = (1.0 + r).cumprod()
    n = len(r)
    net_ret = float(wealth.iloc[-1] - 1.0) if n > 0 else 0.0
    n_years = max(n / bars_per_year, 1e-6)
    ann_ret = float(wealth.iloc[-1] ** (1.0 / n_years) - 1.0) if (n > 1 and wealth.iloc[-1] > 0.0) else net_ret
    sd = float(r.std(ddof=1)) if n > 1 else 0.0
    sr = float(r.mean() / sd * sqrt(bars_per_year)) if sd > 1e-12 else 0.0
    dd = float((wealth / wealth.cummax().clip(lower=1.0) - 1.0).min()) if n > 0 else 0.0
    return dict(
        net_return=net_ret,
        annual_return=ann_ret,
        sharpe_ann=sr,
        max_drawdown=dd,
        time_in_market=float(active_bars / max(n, 1)),
        trade_count=float(len(trades_df)),
        adl_events=float(adl_events),
        total_funding_pnl=float(total_funding_pnl),
        total_costs=float(total_costs),
    )


def simulate_funding_carry_stressed(
    base_df: pd.DataFrame,
    *,
    initial_capital: float = 10_000.0,
    notional_alloc: float = 0.80,
    fast_settlements: int = 9,
    slow_settlements: int = 21,
    entry_rate_8h: float = 0.00008,
    exit_rate_8h: float = 0.0,
    cost_mult: float = 1.0,
    cooldown_settlements: int = 0,
    extra_basis_slip_bps: float = 0.0,
    negative_funding_shock_mult: float = 1.0,
    adl_haircut_bps: float = 0.0,
    adl_trigger_4h_ret: float = 0.06,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Simulate strictly causal Spot-Long + Perp-Short 8H carry with basis, negative-rate & ADL stress knobs.

    When stress parameters are left at defaults (`cooldown_settlements=0`, `extra_basis_slip_bps=0.0`,
    `negative_funding_shock_mult=1.0`, `adl_haircut_bps=0.0`), results match `simulate_funding_carry` identically.
    """
    if "funding" not in base_df.columns or "close_time" not in base_df.columns:
        raise ValueError("base_df must contain 'close_time' and 'funding' columns")
    if negative_funding_shock_mult < 0.0 or extra_basis_slip_bps < 0.0 or adl_haircut_bps < 0.0:
        raise ValueError("stress multipliers and slippage bps must be non-negative")

    two_leg_fee = _two_leg_cost_rate(cost_mult) + (2.0 * float(extra_basis_slip_bps) / 10_000.0)
    equity = peak = float(initial_capital)
    active = False
    pending_action: tuple[str, int] | None = None
    signal_time = 0
    entry_time = 0
    entry_eq = 0.0
    leg_funding_acc = 0.0
    leg_costs_acc = 0.0
    total_funding_pnl = 0.0
    total_costs = 0.0
    cooldown_left = 0
    adl_events = 0
    active_bars = 0
    settled_history: list[float] = []

    ledger_rows: list[tuple] = []
    trade_rows: list[dict[str, object]] = []

    close_times = base_df["close_time"].to_numpy(dtype=np.int64)
    fundings = base_df["funding"].to_numpy(dtype=float)
    opens = base_df["open"].to_numpy(dtype=float) if "open" in base_df.columns else np.full(len(base_df), np.nan)
    highs = base_df["high"].to_numpy(dtype=float) if "high" in base_df.columns else np.full(len(base_df), np.nan)
    closes = base_df["close"].to_numpy(dtype=float) if "close" in base_df.columns else np.full(len(base_df), np.nan)

    for i in range(len(base_df)):
        ts = int(close_times[i])
        f_val = float(fundings[i]) if np.isfinite(fundings[i]) else np.nan
        prev_eq = equity
        bar_cost = 0.0

        # 0) Execute pending causal transition signaled on bar `i-1` (`signal_time < ts`)
        if pending_action is not None:
            act_kind, sig_ts = pending_action
            pending_action = None
            if act_kind == "enter" and not active:
                notional = equity * notional_alloc
                fee = notional * two_leg_fee
                equity -= fee
                bar_cost += fee
                total_costs += fee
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
                total_costs += fee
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
                cooldown_left = max(cooldown_left, int(cooldown_settlements))

        # 1) Receive/pay settled 8h funding on active delta-neutral position (with negative-funding shock)
        if active:
            active_bars += 1
            if np.isfinite(f_val):
                notional = equity * notional_alloc
                eff_f = f_val * float(negative_funding_shock_mult) if f_val < 0.0 else f_val
                cashflow = notional * eff_f
                equity += cashflow
                leg_funding_acc += cashflow
                total_funding_pnl += cashflow

        # 2) Intra-bar ADL short-squeeze forced deleveraging shock (if enabled)
        forced_adl_this_bar = False
        if active and adl_haircut_bps > 0.0 and np.isfinite(opens[i]) and opens[i] > 0.0:
            c_ret = (closes[i] / opens[i] - 1.0) if np.isfinite(closes[i]) else 0.0
            h_ret = (highs[i] / opens[i] - 1.0) if np.isfinite(highs[i]) else 0.0
            if c_ret >= adl_trigger_4h_ret or h_ret >= adl_trigger_4h_ret * 1.25:
                notional = equity * notional_alloc
                penalty = notional * (float(adl_haircut_bps) / 10_000.0)
                exit_fee = notional * two_leg_fee
                charge = penalty + exit_fee
                equity -= charge
                bar_cost += charge
                total_costs += charge
                leg_costs_acc += charge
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
                        exit_reason="adl_squeeze_liquidation",
                        half_tp1_hit=net_pnl > 0,
                        gross_r=leg_funding_acc / risk_unit,
                        net_r=net_pnl / risk_unit,
                        costs=leg_costs_acc,
                        funding=-leg_funding_acc,
                    )
                )
                active = False
                pending_action = None
                adl_events += 1
                cooldown_left = max(int(cooldown_settlements), 3)
                forced_adl_this_bar = True

        # 3) Update causal funding history & schedule hysteresis transition for bar `i+1`
        if np.isfinite(f_val):
            settled_history.append(f_val)
            if cooldown_left > 0 and not forced_adl_this_bar:
                cooldown_left -= 1

        if not forced_adl_this_bar and len(settled_history) >= slow_settlements and i < len(base_df) - 1:
            fast_mean = float(np.mean(settled_history[-fast_settlements:]))
            slow_mean = float(np.mean(settled_history[-slow_settlements:]))

            if not active and cooldown_left <= 0 and fast_mean >= entry_rate_8h and slow_mean > exit_rate_8h:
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
        total_costs += fee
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
    stats = _compute_carry_stats(
        ledger_df,
        trades_df,
        adl_events=adl_events,
        active_bars=active_bars,
        total_funding_pnl=total_funding_pnl,
        total_costs=total_costs,
    )
    return ledger_df, trades_df, stats


def run_intraday_carry_stress_study(
    symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT"),
    *,
    months: tuple[str, ...] | None = None,
    paths: DataPaths | None = None,
) -> Path:
    """Run sealed TS2 v2.9 16m 8H funding-rate carry hysteresis plateau & extreme stress audit."""
    store = CausalStore(paths)
    bars_map: dict[str, pd.DataFrame] = {
        sym: store.load_bars(sym, "4h", months=months) for sym in symbols
    }

    protocol = {
        "track": "intraday_carry_stress_2_9",
        "symbols": list(symbols),
        "months": list(months) if months else "all_archived",
        "entry_rate_grid": list(ENTRY_RATE_GRID),
        "exit_rate_grid": list(EXIT_RATE_GRID),
        "cooldown_grid": list(COOLDOWN_GRID),
        "stress_scenarios": [name for name, _ in CARRY_STRESS_SCENARIOS],
    }

    with ExperimentRun("ts2_intraday_carry_stress_v29", protocol, paths=store.paths) as run:
        # Experiment A: 36-cell hysteresis + cooldown plateau grid (1x friction)
        grid_rows: list[dict[str, object]] = []
        for sym in symbols:
            bdf = bars_map[sym]
            for en_r in ENTRY_RATE_GRID:
                for ex_r in EXIT_RATE_GRID:
                    for cd in COOLDOWN_GRID:
                        _, _, st = simulate_funding_carry_stressed(
                            bdf,
                            entry_rate_8h=en_r,
                            exit_rate_8h=ex_r,
                            cooldown_settlements=cd,
                            cost_mult=1.0,
                        )
                        grid_rows.append(
                            dict(
                                symbol=sym,
                                entry_rate_8h=en_r,
                                exit_rate_8h=ex_r,
                                cooldown_settlements=cd,
                                entry_ann_pct=en_r * 3.0 * 365.0 * 100.0,
                                exit_ann_pct=ex_r * 3.0 * 365.0 * 100.0,
                                **st,
                            )
                        )
        pd.DataFrame(grid_rows).to_csv(run.dir / "carry_plateau_grid.csv", index=False)

        # Experiment B: 7 extreme stress scenarios (per-symbol + equal-weight MULTI blend)
        stress_rows: list[dict[str, object]] = []
        daily_frames: list[pd.DataFrame] = []
        eval_returns: dict[str, np.ndarray] = {}
        base_sr_by_sym: dict[str, float] = {}
        base_net_by_sym: dict[str, float] = {}
        multi_base_sr = 0.0
        multi_base_net = 0.0

        for scen_name, kwargs in CARRY_STRESS_SCENARIOS:
            sym_ledgers: list[pd.DataFrame] = []
            sym_stats: list[dict[str, float]] = []
            for sym in symbols:
                led, trd, st = simulate_funding_carry_stressed(bars_map[sym], **kwargs)
                if scen_name == "base_1x":
                    base_sr_by_sym[sym] = st["sharpe_ann"]
                    base_net_by_sym[sym] = st["net_return"]
                sr_ret = float(st["sharpe_ann"] / base_sr_by_sym[sym]) if abs(base_sr_by_sym[sym]) > 1e-9 else float("nan")
                drag_bps = (base_net_by_sym[sym] - st["net_return"]) * 10_000.0
                stress_rows.append(
                    dict(
                        symbol=sym,
                        scenario=scen_name,
                        sharpe_retention=sr_ret,
                        net_return_drag_bps=drag_bps,
                        **st,
                    )
                )
                sym_ledgers.append(led)
                sym_stats.append(st)
                if scen_name in ("base_1x", "combined_black_swan"):
                    s_key = f"{sym}/carry_stress/{scen_name}"
                    daily_frames.append(led.assign(strategy=s_key))
                    if scen_name == "base_1x":
                        eval_returns[s_key] = led["returns"].to_numpy(dtype=float)

            # Equal-weight MULTI blend across symbols aligned on close_time
            if len(sym_ledgers) >= 2:
                base_time = sym_ledgers[0]["time"].to_numpy(dtype=np.int64)
                r_stack = np.column_stack(
                    [
                        led.set_index("time")["returns"].reindex(base_time).fillna(0.0).to_numpy(dtype=float)
                        for led in sym_ledgers
                    ]
                )
                c_stack = np.column_stack(
                    [
                        led.set_index("time")["costs"].reindex(base_time).fillna(0.0).to_numpy(dtype=float)
                        for led in sym_ledgers
                    ]
                )
                m_ret = r_stack.mean(axis=1)
                m_ret[0] = 0.0
                m_eq = 10_000.0 * np.cumprod(1.0 + m_ret)
                m_pk = np.maximum.accumulate(np.maximum(m_eq, 10_000.0))
                m_dd = m_eq / m_pk - 1.0
                m_led = pd.DataFrame(
                    {
                        "time": base_time,
                        "equity": m_eq,
                        "returns": m_ret,
                        "drawdown": m_dd,
                        "cash": m_eq,
                        "costs": c_stack.mean(axis=1),
                    }
                )
                m_st = _compute_carry_stats(
                    m_led,
                    pd.DataFrame(),
                    adl_events=int(sum(s["adl_events"] for s in sym_stats)),
                    active_bars=int(round(np.mean([s["time_in_market"] for s in sym_stats]) * len(m_led))),
                    total_funding_pnl=float(sum(s["total_funding_pnl"] for s in sym_stats)),
                    total_costs=float(sum(s["total_costs"] for s in sym_stats)),
                )
                m_st["trade_count"] = float(sum(s["trade_count"] for s in sym_stats))
                if scen_name == "base_1x":
                    multi_base_sr = m_st["sharpe_ann"]
                    multi_base_net = m_st["net_return"]
                m_sr_ret = float(m_st["sharpe_ann"] / multi_base_sr) if abs(multi_base_sr) > 1e-9 else float("nan")
                m_drag_bps = (multi_base_net - m_st["net_return"]) * 10_000.0
                stress_rows.append(
                    dict(
                        symbol="MULTI",
                        scenario=scen_name,
                        sharpe_retention=m_sr_ret,
                        net_return_drag_bps=m_drag_bps,
                        **m_st,
                    )
                )
                m_key = f"MULTI/carry_stress/{scen_name}"
                daily_frames.append(m_led.assign(strategy=m_key))
                eval_returns[m_key] = m_ret

        pd.DataFrame(stress_rows).to_csv(run.dir / "carry_stress_scenarios.csv", index=False)

        keys = sorted(eval_returns.keys())
        min_len = min(len(eval_returns[k]) for k in keys)
        if keys and min_len >= 30:
            mat = np.column_stack([eval_returns[k][:min_len] for k in keys])
            inf = evaluate_matrix(mat)
            inf["names"] = keys
            save_json(run.dir / "tests.json", inf)
            mt_rows = [
                dict(
                    strategy=nm,
                    mean_bar_return=doc["mean"],
                    sharpe_bar=doc["sharpe_per_period"],
                    psr=doc["psr"],
                    dsr=doc["dsr"],
                    hac_p=doc["hac_p"],
                    fdr_by=doc["fdr_by"],
                    family_pbo=inf["pbo"],
                )
                for nm, doc in zip(keys, inf["columns"])  # type: ignore[arg-type]
            ]
            pd.DataFrame(mt_rows).to_csv(run.dir / "multiple_testing_audit.csv", index=False)

        pd.concat(daily_frames, ignore_index=True).to_parquet(run.dir / "daily.parquet", index=False)
        return run.dir


__all__ = [
    "CARRY_STRESS_SCENARIOS",
    "COOLDOWN_GRID",
    "ENTRY_RATE_GRID",
    "EXIT_RATE_GRID",
    "run_intraday_carry_stress_study",
    "simulate_funding_carry_stressed",
]
