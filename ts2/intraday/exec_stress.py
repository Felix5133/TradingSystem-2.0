"""Track B 4H micro-gated trend & multi-crypto core execution-degradation / wick-slippage stress audit (`ts2.cli intraday-exec-stress`).

Deterministically tests 8 execution stress regimes:
- `base_1x`, `fee_2x`, `fee_3x`
- `stop_slip_25bps`, `stop_slip_50bps` (extra adverse slippage on Chandelier stop-loss fills)
- `wick_expand_125` (1.25x upper/lower wick expansion keeping open/close/atr fixed to isolate stop-hunt sweeps)
- `entry_delay_1bar` (1 extra 4H bar execution delay after bar-close signal)
- `combined_exec_swan` (`fee_2x` + `stop_slip_30bps` + `wick_expand_125`)
"""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun
from ..config import DataPaths, INTRADAY_TF_SECONDS
from ..data.store import CausalStore
from .carry import simulate_funding_carry
from .robustness import blend_cross_symbol_vol_adaptive
from .trend import simulate_4h_trend_micro


@dataclass(frozen=True)
class ExecStressScenario:
    name: str
    cost_mult: float = 1.0
    extra_stop_slip_bps: float = 0.0
    wick_mult: float = 1.0
    entry_delay_bars: int = 0


EXEC_STRESS_SCENARIOS: tuple[ExecStressScenario, ...] = (
    ExecStressScenario("base_1x", cost_mult=1.0),
    ExecStressScenario("fee_2x", cost_mult=2.0),
    ExecStressScenario("fee_3x", cost_mult=3.0),
    ExecStressScenario("stop_slip_25bps", cost_mult=1.0, extra_stop_slip_bps=25.0),
    ExecStressScenario("stop_slip_50bps", cost_mult=1.0, extra_stop_slip_bps=50.0),
    ExecStressScenario("wick_expand_125", cost_mult=1.0, wick_mult=1.25),
    ExecStressScenario("entry_delay_1bar", cost_mult=1.0, entry_delay_bars=1),
    ExecStressScenario("combined_exec_swan", cost_mult=2.0, extra_stop_slip_bps=30.0, wick_mult=1.25),
)


def apply_wick_expansion(bars_df: pd.DataFrame, wick_mult: float) -> pd.DataFrame:
    """Scale upper/lower candle wicks by `wick_mult` while keeping open, close, and ATR fixed."""
    out = bars_df.copy()
    wm = float(wick_mult)
    if abs(wm - 1.0) < 1e-12:
        return out
    if wm <= 0.0:
        raise ValueError(f"wick_mult must be positive, got {wick_mult}")

    o = out["open"].to_numpy(dtype=float)
    h = out["high"].to_numpy(dtype=float)
    lo = out["low"].to_numpy(dtype=float)
    c = out["close"].to_numpy(dtype=float)

    body_hi = np.maximum(o, c)
    body_lo = np.minimum(o, c)
    new_high = body_hi + (h - body_hi) * wm
    new_low = np.maximum(body_lo - (body_lo - lo) * wm, body_lo * 0.1)

    out["high"] = new_high
    out["low"] = new_low
    return out


def _summarize_exec_ledger(led: pd.DataFrame, bars_per_year: float) -> dict[str, float]:
    r = led["returns"].to_numpy(dtype=float)
    if len(r) < 3:
        return dict(net_return=0.0, annual_return=0.0, sharpe_ann=0.0, max_drawdown=0.0, total_costs_usd=0.0)
    wealth = np.cumprod(1.0 + r)
    net_ret = float(wealth[-1] - 1.0)
    n_years = len(r) / bars_per_year
    ann_ret = float(wealth[-1] ** (1.0 / max(n_years, 1e-9)) - 1.0)
    sd = float(np.std(r, ddof=1))
    sharpe = float(np.mean(r) / sd * sqrt(bars_per_year)) if sd > 1e-12 else 0.0
    pk = np.maximum.accumulate(np.maximum(wealth, 1.0))
    max_dd = float(np.min(wealth / pk - 1.0))
    tot_costs = float(led["costs"].sum()) if "costs" in led.columns else 0.0
    return dict(
        net_return=net_ret,
        annual_return=ann_ret,
        sharpe_ann=sharpe,
        max_drawdown=max_dd,
        total_costs_usd=tot_costs,
    )


def run_intraday_exec_stress_study(
    paths: DataPaths | None = None,
    *,
    symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT"),
    months: tuple[str, ...] | None = None,
) -> Path:
    """Execute sealed TS2 v2.16 Track B 4H execution-degradation & wick-slippage stress audit."""
    store = CausalStore(paths)
    base_interval = "4h"
    high_interval = "1d"
    bars_per_year = (365.0 * 86400.0) / INTRADAY_TF_SECONDS[base_interval]

    protocol = {
        "track": "intraday_exec_stress_2_16",
        "symbols": list(symbols),
        "base_interval": base_interval,
        "high_interval": high_interval,
        "months": list(months) if months else "all_available_16m",
        "scenarios": [sc.name for sc in EXEC_STRESS_SCENARIOS],
    }

    with ExperimentRun("ts2_intraday_exec_stress_v216", protocol, paths=store.paths) as run:
        base_map = {sym: store.load_bars(sym, base_interval, months=months) for sym in symbols}
        high_map = {sym: store.load_bars(sym, high_interval, months=months) for sym in symbols}

        wick_variants: dict[tuple[str, float], pd.DataFrame] = {}
        caches: dict[tuple[str, float], dict[tuple[int, str], dict[str, object]]] = {}
        for sym in symbols:
            for wm in (1.0, 1.25):
                wick_variants[(sym, wm)] = apply_wick_expansion(base_map[sym], wm)
                caches[(sym, wm)] = {}

        rows: list[dict[str, object]] = []
        daily_frames: list[pd.DataFrame] = []
        base_metrics: dict[str, dict[str, float]] = {}

        for sc in EXEC_STRESS_SCENARIOS:
            tr_leds: dict[str, pd.DataFrame] = {}
            cy_leds: dict[str, pd.DataFrame] = {}
            tr_counts: dict[str, int] = {}

            for sym in symbols:
                b_df = wick_variants[(sym, sc.wick_mult)]
                h_df = high_map[sym]
                led_tr, tr_df = simulate_4h_trend_micro(
                    b_df,
                    h_df,
                    micro_gated=True,
                    base_interval=base_interval,
                    donchian_entry=20,
                    donchian_exit=10,
                    chandelier_atr_mult=3.2,
                    cost_mult=sc.cost_mult,
                    extra_stop_slip_bps=sc.extra_stop_slip_bps,
                    entry_delay_bars=sc.entry_delay_bars,
                    shared_cache=caches[(sym, sc.wick_mult)],
                )
                led_cy, _ = simulate_funding_carry(
                    base_map[sym],
                    cost_mult=min(sc.cost_mult, 3.0),
                )
                tr_leds[sym] = led_tr
                cy_leds[sym] = led_cy
                tr_counts[sym] = int(len(tr_df))

                st = _summarize_exec_ledger(led_tr, bars_per_year)
                if sc.name == "base_1x":
                    base_metrics[sym] = st
                bm = base_metrics[sym]
                sr_ret = float(st["sharpe_ann"] / bm["sharpe_ann"]) if abs(bm["sharpe_ann"]) > 1e-9 else float("nan")
                rows.append(
                    dict(
                        symbol=sym,
                        scenario=sc.name,
                        cost_mult=sc.cost_mult,
                        extra_stop_slip_bps=sc.extra_stop_slip_bps,
                        wick_mult=sc.wick_mult,
                        entry_delay_bars=sc.entry_delay_bars,
                        net_return=st["net_return"],
                        annual_return=st["annual_return"],
                        sharpe_ann=st["sharpe_ann"],
                        max_drawdown=st["max_drawdown"],
                        trades=int(len(tr_df)),
                        total_costs_usd=st["total_costs_usd"],
                        sharpe_retention_vs_base=sr_ret,
                        net_return_diff_bps=(st["net_return"] - bm["net_return"]) * 10_000.0,
                    )
                )
                if sc.name in ("base_1x", "combined_exec_swan"):
                    daily_frames.append(led_tr.assign(strategy=f"{sym}/4h/{sc.name}"))

            if "BTCUSDT" in tr_leds and "ETHUSDT" in tr_leds:
                m_led = blend_cross_symbol_vol_adaptive(
                    tr_leds["BTCUSDT"],
                    tr_leds["ETHUSDT"],
                    cy_leds["BTCUSDT"],
                    cy_leds["ETHUSDT"],
                    base_map["BTCUSDT"],
                    base_map["ETHUSDT"],
                    initial_capital=10_000.0,
                )
                st_m = _summarize_exec_ledger(m_led, bars_per_year)
                if sc.name == "base_1x":
                    base_metrics["MULTI"] = st_m
                bm_m = base_metrics["MULTI"]
                sr_ret_m = float(st_m["sharpe_ann"] / bm_m["sharpe_ann"]) if abs(bm_m["sharpe_ann"]) > 1e-9 else float("nan")
                rows.append(
                    dict(
                        symbol="MULTI",
                        scenario=sc.name,
                        cost_mult=sc.cost_mult,
                        extra_stop_slip_bps=sc.extra_stop_slip_bps,
                        wick_mult=sc.wick_mult,
                        entry_delay_bars=sc.entry_delay_bars,
                        net_return=st_m["net_return"],
                        annual_return=st_m["annual_return"],
                        sharpe_ann=st_m["sharpe_ann"],
                        max_drawdown=st_m["max_drawdown"],
                        trades=int(tr_counts["BTCUSDT"] + tr_counts["ETHUSDT"]),
                        total_costs_usd=st_m["total_costs_usd"],
                        sharpe_retention_vs_base=sr_ret_m,
                        net_return_diff_bps=(st_m["net_return"] - bm_m["net_return"]) * 10_000.0,
                    )
                )
                daily_frames.append(m_led.assign(strategy=f"MULTI/4h/{sc.name}"))

        pd.DataFrame(rows).to_csv(run.dir / "exec_stress_scenarios.csv", index=False)
        pd.concat(daily_frames, ignore_index=True).to_parquet(run.dir / "daily.parquet", index=False)
        return run.dir


__all__ = [
    "EXEC_STRESS_SCENARIOS",
    "ExecStressScenario",
    "apply_wick_expansion",
    "run_intraday_exec_stress_study",
]
