"""Sealed Track B quantitative ablation study on SHA256-verified Binance archives with realistic friction."""
from __future__ import annotations

from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun, save_json
from ..audit.stats import evaluate_matrix
from ..config import DataPaths, INTRADAY_TF_SECONDS
from ..data.store import CausalStore
from .carry import simulate_funding_carry
from .deciders import AblationConfig, RulePADecider
from .engine import simulate_intraday_bars
from .trend import simulate_4h_trend_micro

ABLATION_VARIANTS: tuple[AblationConfig, ...] = (
    AblationConfig("pa_base"),
    AblationConfig("pa_plus_frozen_vp", use_frozen_vp=True),
    AblationConfig("pa_plus_flow_cvd", use_single_vote_flow=True, use_cvd_divergence_filter=True),
    AblationConfig(
        "ts2_intraday_full",
        use_frozen_vp=True,
        use_single_vote_flow=True,
        use_cvd_divergence_filter=True,
        use_funding_crowding_guard=True,
    ),
)


def run_intraday_ablation(
    paths: DataPaths | None = None,
    *,
    symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT"),
    base_interval: str = "15m",
    high_interval: str = "1h",
    months: tuple[str, ...] | None = ("2025-01",),
    include_funding_carry: bool = False,
    include_trend_4h: bool = False,
) -> Path:
    """Run quantitative ablation across PA & microstructure pillars under 1x (7.5bp) and 2x (15bp) costs."""
    store = CausalStore(paths)
    variant_names = [v.name for v in ABLATION_VARIANTS]
    if include_trend_4h:
        variant_names.extend(["trend_4h_base", "trend_4h_micro"])
    if include_funding_carry:
        variant_names.extend(["funding_carry_8h", "combo_pa_carry"])
        if include_trend_4h:
            variant_names.append("combo_trend_carry")

    protocol = {
        "track": "intraday_microstructure_ablation_2_0",
        "symbols": list(symbols),
        "base_interval": base_interval,
        "high_interval": high_interval,
        "months": list(months) if months else "all_available",
        "variants": variant_names,
        "include_funding_carry": include_funding_carry,
        "include_trend_4h": include_trend_4h,
        "cost_multipliers": [1.0, 2.0],
    }

    bars_per_year = (365.0 * 86400.0) / INTRADAY_TF_SECONDS[base_interval]

    with ExperimentRun("ts2_intraday_ablation_v20", protocol, paths=store.paths) as run:
        daily_frames: list[pd.DataFrame] = []
        trade_frames: list[pd.DataFrame] = []
        summary_rows: list[dict[str, object]] = []

        def _append_summary(sym: str, v_name: str, cost_mult: float, strat_key: str, led: pd.DataFrame, trd: pd.DataFrame) -> None:
            r = led["returns"].iloc[1:]
            net_ret = float(led["equity"].iloc[-1] / led["equity"].iloc[0] - 1.0)
            max_dd = float(led["drawdown"].min())
            sd = float(r.std(ddof=1))
            sharpe = float(r.mean() / sd * sqrt(bars_per_year)) if sd > 1e-12 else 0.0
            n_trades = len(trd)
            win_rate = float((trd["net_r"] > 0).mean()) if n_trades > 0 else 0.0
            avg_net_r = float(trd["net_r"].mean()) if n_trades > 0 else 0.0
            tp1_rate = float(trd["half_tp1_hit"].mean()) if n_trades > 0 else 0.0
            summary_rows.append(
                dict(
                    strategy=strat_key,
                    symbol=sym,
                    interval=base_interval,
                    variant=v_name,
                    cost_mult=cost_mult,
                    net_return=net_ret,
                    sharpe_ann=sharpe,
                    max_drawdown=max_dd,
                    trades=n_trades,
                    win_rate=win_rate,
                    mean_net_r=avg_net_r,
                    tp1_hit_rate=tp1_rate,
                    total_costs=float(led["costs"].sum()),
                )
            )

        for sym in symbols:
            base_df = store.load_bars(sym, base_interval, months=months)
            high_df = store.load_bars(sym, high_interval, months=months)
            shared_cache: dict[tuple[int, str], dict[str, object]] = {}
            sym_ledgers: dict[tuple[str, float], pd.DataFrame] = {}

            for cfg in ABLATION_VARIANTS:
                decider = RulePADecider(cfg, base_interval=base_interval, shared_cache=shared_cache)
                for cost_mult in (1.0, 2.0):
                    strat_key = f"{sym}/{base_interval}/{cfg.name}/cost_{int(cost_mult)}x"
                    led, trd = simulate_intraday_bars(
                        base_df,
                        high_df,
                        decider,
                        cost_mult=cost_mult,
                    )
                    sym_ledgers[(cfg.name, cost_mult)] = led
                    daily_frames.append(led.assign(strategy=strat_key))
                    if len(trd) > 0:
                        trade_frames.append(
                            trd.assign(strategy=strat_key, variant=cfg.name, symbol=sym, cost_mult=cost_mult)
                        )
                    _append_summary(sym, cfg.name, cost_mult, strat_key, led, trd)

            if include_trend_4h:
                for t_name, gated in [("trend_4h_base", False), ("trend_4h_micro", True)]:
                    for cost_mult in (1.0, 2.0):
                        t_key = f"{sym}/{base_interval}/{t_name}/cost_{int(cost_mult)}x"
                        t_led, t_trd = simulate_4h_trend_micro(
                            base_df,
                            high_df,
                            micro_gated=gated,
                            base_interval=base_interval,
                            cost_mult=cost_mult,
                            shared_cache=shared_cache,
                        )
                        sym_ledgers[(t_name, cost_mult)] = t_led
                        daily_frames.append(t_led.assign(strategy=t_key))
                        if len(t_trd) > 0:
                            trade_frames.append(
                                t_trd.assign(strategy=t_key, variant=t_name, symbol=sym, cost_mult=cost_mult)
                            )
                        _append_summary(sym, t_name, cost_mult, t_key, t_led, t_trd)

            if include_funding_carry:
                for cost_mult in (1.0, 2.0):
                    c_key = f"{sym}/{base_interval}/funding_carry_8h/cost_{int(cost_mult)}x"
                    c_led, c_trd = simulate_funding_carry(base_df, cost_mult=cost_mult)
                    sym_ledgers[("funding_carry_8h", cost_mult)] = c_led
                    daily_frames.append(c_led.assign(strategy=c_key))
                    if len(c_trd) > 0:
                        trade_frames.append(
                            c_trd.assign(strategy=c_key, variant="funding_carry_8h", symbol=sym, cost_mult=cost_mult)
                        )
                    _append_summary(sym, "funding_carry_8h", cost_mult, c_key, c_led, c_trd)

                    def _blend_two(led_a: pd.DataFrame, led_b: pd.DataFrame) -> pd.DataFrame:
                        cre = 0.5 * led_a["returns"].to_numpy(dtype=float) + 0.5 * led_b["returns"].to_numpy(dtype=float)
                        cre[0] = 0.0
                        ieq = float(led_a["equity"].iloc[0])
                        ceq = ieq * np.cumprod(1.0 + cre)
                        cpk = np.maximum.accumulate(ceq)
                        return pd.DataFrame(
                            {
                                "time": led_a["time"].to_numpy(dtype=np.int64),
                                "equity": ceq,
                                "returns": cre,
                                "drawdown": ceq / cpk - 1.0,
                                "cash": np.maximum(ceq, 0.0),
                                "costs": 0.5 * led_a["costs"].to_numpy(dtype=float) + 0.5 * led_b["costs"].to_numpy(dtype=float),
                            }
                        )

                    # 50/50 multi-mechanism sleeve: Directional Full Microstructure PA + Delta-Neutral Carry
                    combo_led = _blend_two(sym_ledgers[("ts2_intraday_full", cost_mult)], c_led)
                    m_key = f"{sym}/{base_interval}/combo_pa_carry/cost_{int(cost_mult)}x"
                    daily_frames.append(combo_led.assign(strategy=m_key))
                    _append_summary(sym, "combo_pa_carry", cost_mult, m_key, combo_led, pd.DataFrame())

                    if include_trend_4h:
                        tc_led = _blend_two(sym_ledgers[("trend_4h_micro", cost_mult)], c_led)
                        tc_key = f"{sym}/{base_interval}/combo_trend_carry/cost_{int(cost_mult)}x"
                        daily_frames.append(tc_led.assign(strategy=tc_key))
                        _append_summary(sym, "combo_trend_carry", cost_mult, tc_key, tc_led, pd.DataFrame())

        all_daily = pd.concat(daily_frames, ignore_index=True)
        pd.DataFrame(summary_rows).to_csv(run.dir / "ablation_summary.csv", index=False)
        all_daily.to_parquet(run.dir / "daily.parquet", index=False)

        # Multi-month daily aggregated HAC / BY-FDR / PBO multiple-testing audit when span >= 30 days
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

        if trade_frames:
            pd.concat(trade_frames, ignore_index=True).to_parquet(run.dir / "trades.parquet", index=False)
        else:
            pd.DataFrame(
                columns=["signal_time", "entry_time", "exit_time", "costs", "variant"]
            ).to_parquet(run.dir / "trades.parquet", index=False)
        return run.dir
