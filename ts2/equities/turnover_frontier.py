"""A-share post-tax turnover-cost Pareto frontier & holding-breadth plateau audit (`ts2.cli turnover-frontier`).

Systematically evaluates 9 portfolio construction configurations:
- Breadth `target_n` ∈ `(20, 30, 50)`
- Hysteresis `(buffer_mult, holding_bonus)` ∈ `((1, 0.00), (2, 0.03), (3, 0.06))`

Under unified FIFO differentiated dividend withholding tax (20%/10%/0%) and `1x / 2x / 3x` friction:
- Equal-weight all-4-band post-tax long (`all4_long`) at `1x / 2x / 3x`
- 20M CNY post-tax discrete 200-CNY/pt `IC+IM` + lagged CH-3 free cash market-neutral (`neutral_dual_20m`) at `1x / 2x`.
"""
from __future__ import annotations

from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun, save_json
from ..audit.stats import evaluate_matrix
from ..config import ALL_BANDS, DataPaths
from ..data.ashare import load_cash_dividends
from ..data.store import CausalStore
from .execution import audit_holdings, replay
from .factors import build_ts2_equity_panel
from .hedging_reality import audit_fifo_dividend_withholding_tax, replay_dual_discrete_futures_hedged
from .neutral_allocator import apply_free_margin_cash_yield
from .portfolio import build_targets
from .study import BAND_FLAGSHIP_SCORE

TARGET_N_GRID: tuple[int, ...] = (20, 30, 50)
HYSTERESIS_GRID: tuple[tuple[int, float, str], ...] = (
    (1, 0.00, "no_hyst"),
    (2, 0.03, "mid_hyst"),
    (3, 0.06, "ts2_hyst"),
)
COST_MULTS: tuple[float, ...] = (1.0, 2.0, 3.0)


def summarize_frontier_curve(
    ledger: pd.DataFrame,
    *,
    window_start: str = "2020-01-01",
    window_end: str = "2025-12-31",
) -> dict[str, float]:
    """Compute core annualized performance & turnover metrics on a daily ledger slice."""
    sub = ledger.loc[window_start:window_end]
    if len(sub) < 2:
        return dict(net=0.0, annual=0.0, sharpe=0.0, max_drawdown=0.0, turnover_year=0.0, total_costs_cny=0.0)
    r = sub["returns"].astype(float)
    wealth = (1.0 + r).cumprod()
    net = float(wealth.iloc[-1] - 1.0)
    n_years = len(r) / 242.0
    annual = float(wealth.iloc[-1] ** (1.0 / n_years) - 1.0) if n_years >= 1.0 else net
    sd = float(r.std(ddof=1))
    sharpe = float(r.mean() / sd * sqrt(242.0)) if sd > 1e-12 else 0.0
    max_dd = float((wealth / wealth.cummax().clip(lower=1.0) - 1.0).min())
    turn_yr = float(sub["turnover"].sum() / max(n_years, 1e-6)) if "turnover" in sub.columns else 0.0
    costs = float(sub["costs"].sum()) if "costs" in sub.columns else 0.0
    return dict(
        net=net,
        annual=annual,
        sharpe=sharpe,
        max_drawdown=max_dd,
        turnover_year=turn_yr,
        total_costs_cny=costs,
    )


def run_turnover_frontier_study(
    paths: DataPaths | None = None,
    *,
    capital: float = 20_000_000.0,
) -> Path:
    """Run sealed TS2 v2.12 A-share after-tax turnover-cost Pareto frontier & holding-breadth audit."""
    store = CausalStore(paths)
    ds = store.load_ashare()
    dividends = load_cash_dividends(store.paths)
    ends = ds.calendar[~ds.calendar.to_period("M").duplicated(keep="last")]
    monthly_signals = ends[:-1]

    protocol = {
        "track": "equities_turnover_frontier_2_12",
        "capital_cny": float(capital),
        "target_n_grid": list(TARGET_N_GRID),
        "hysteresis_grid": [list(x) for x in HYSTERESIS_GRID],
        "cost_multipliers": list(COST_MULTS),
        "signal_months": int(len(monthly_signals)),
    }

    with ExperimentRun("ts2_turnover_frontier_v212", protocol, paths=store.paths) as run:
        _, scored = build_ts2_equity_panel(store, monthly_signals, bands=ALL_BANDS)
        im_close = ds.indices["000852"]["close"].reindex(ds.calendar).ffill()
        ic_close = ds.indices["000905"]["close"].reindex(ds.calendar).ffill()

        summary_rows: list[dict[str, object]] = []
        daily_frames: list[pd.DataFrame] = []
        eval_returns: dict[str, np.ndarray] = {}

        for target_n in TARGET_N_GRID:
            max_w = max(0.05, 2.0 / float(target_n)) if target_n < 30 else 0.05
            for buf, bonus, h_tag in HYSTERESIS_GRID:
                cfg_tag = f"n{target_n}_{h_tag}"
                plan_by_band: dict[str, dict[pd.Timestamp, dict[str, float]]] = {}
                for band in ALL_BANDS:
                    is_small = band == "20-50"
                    plan_by_band[band] = build_targets(
                        scored[scored["band"] == band],
                        BAND_FLAGSHIP_SCORE[band],
                        monthly_signals,
                        industry_neutral=True,
                        target_n=target_n,
                        buffer_mult=buf,
                        holding_bonus=0.0 if is_small else bonus,
                        entry_gap_exclude_fraction=0.20,
                        weighting="equal" if is_small else "score_invvol",
                        max_weight=max_w,
                    )

                long_base_sr = 0.0
                neu_base_sr = 0.0
                for cost_mult in COST_MULTS:
                    band_leds: dict[str, pd.DataFrame] = {}
                    tax_rates: list[float] = []
                    for band in ALL_BANDS:
                        led_pre, ords = replay(ds.panel, plan_by_band[band], capital=float(capital), cost_mult=cost_mult)
                        audit_holdings(ds.panel, led_pre, ords)
                        led_post, tax_audit = audit_fifo_dividend_withholding_tax(ds.panel, led_pre, ords, dividends)
                        band_leds[band] = led_post
                        tax_rates.append(float(tax_audit.get("effective_realized_tax_rate", 0.0)))

                    # 1) All-4 equal-weight post-tax long
                    l_ret = pd.concat([band_leds[b]["returns"] for b in ALL_BANDS], axis=1).mean(axis=1)
                    l_ret.iloc[0] = 0.0
                    l_eq = float(capital) * (1.0 + l_ret).cumprod()
                    l_dd = l_eq / l_eq.cummax().clip(lower=float(capital)) - 1.0
                    l_to = pd.concat([band_leds[b]["turnover"] for b in ALL_BANDS], axis=1).mean(axis=1)
                    l_cost = sum(band_leds[b]["costs"] for b in ALL_BANDS)
                    l_led = pd.DataFrame(
                        {"equity": l_eq, "returns": l_ret, "drawdown": l_dd, "cash": 0.0, "turnover": l_to, "costs": l_cost},
                        index=l_ret.index,
                    )
                    st_l_25 = summarize_frontier_curve(l_led, window_start="2020-01-01", window_end="2025-12-31")
                    st_l_26 = summarize_frontier_curve(l_led, window_start="2026-01-01", window_end="2026-09-30")
                    if abs(cost_mult - 1.0) < 1e-9:
                        long_base_sr = st_l_25["sharpe"]
                    sr_ret_l = float(st_l_25["sharpe"] / long_base_sr) if abs(long_base_sr) > 1e-9 else float("nan")
                    summary_rows.append(
                        dict(
                            portfolio_line="all4_long",
                            config=cfg_tag,
                            target_n=target_n,
                            buffer_mult=buf,
                            holding_bonus=bonus,
                            cost_mult=cost_mult,
                            annual_2020_2025=st_l_25["annual"],
                            sharpe_2020_2025=st_l_25["sharpe"],
                            max_dd_2020_2025=st_l_25["max_drawdown"],
                            turnover_yr_2020_2025=st_l_25["turnover_year"],
                            eff_div_tax_rate=float(np.mean(tax_rates)),
                            sharpe_retention_vs_1x=sr_ret_l,
                            net_2026=st_l_26["net"],
                        )
                    )
                    if target_n == 30 and abs(cost_mult - 1.0) < 1e-9:
                        key_l = f"all4_long/{cfg_tag}/cost_1x"
                        daily_frames.append(l_led.assign(strategy=key_l).reset_index().rename(columns={"index": "date"}))

                    # 2) 20M CNY post-tax discrete IC/IM neutral + lagged CH-3 RF cash (1x and 2x)
                    if cost_mult <= 2.0:
                        sm_ret = 0.5 * (band_leds["20-50"]["returns"] + band_leds["50-100"]["returns"])
                        ml_ret = 0.5 * (band_leds["100-200"]["returns"] + band_leds["200-500"]["returns"])
                        n_led, _ = replay_dual_discrete_futures_hedged(
                            sm_ret,
                            ml_ret,
                            im_close.reindex(sm_ret.index).ffill(),
                            ic_close.reindex(ml_ret.index).ffill(),
                            capital=float(capital),
                            small_mid_weight=0.50,
                            equity_alloc=0.80,
                            fracture_guard=True,
                        )
                        n_rf_led, _ = apply_free_margin_cash_yield(n_led, ds.ch3)
                        n_rf_led = n_rf_led.copy()
                        n_rf_led.iloc[0, n_rf_led.columns.get_loc("returns")] = 0.0
                        n_rf_led["equity"] = float(capital) * (1.0 + n_rf_led["returns"]).cumprod()
                        n_rf_led["drawdown"] = n_rf_led["equity"] / n_rf_led["equity"].cummax().clip(lower=float(capital)) - 1.0
                        n_rf_led["cash"] = n_rf_led["cash"].clip(lower=0.0)
                        n_rf_led["turnover"] = l_to.reindex(n_rf_led.index).fillna(0.0) * 0.80
                        n_rf_led["costs"] = n_led["costs"]

                        st_n_25 = summarize_frontier_curve(n_rf_led, window_start="2020-01-01", window_end="2025-12-31")
                        st_n_26 = summarize_frontier_curve(n_rf_led, window_start="2026-01-01", window_end="2026-09-30")
                        if abs(cost_mult - 1.0) < 1e-9:
                            neu_base_sr = st_n_25["sharpe"]
                        sr_ret_n = float(st_n_25["sharpe"] / neu_base_sr) if abs(neu_base_sr) > 1e-9 else float("nan")
                        summary_rows.append(
                            dict(
                                portfolio_line="neutral_dual_20m",
                                config=cfg_tag,
                                target_n=target_n,
                                buffer_mult=buf,
                                holding_bonus=bonus,
                                cost_mult=cost_mult,
                                annual_2020_2025=st_n_25["annual"],
                                sharpe_2020_2025=st_n_25["sharpe"],
                                max_dd_2020_2025=st_n_25["max_drawdown"],
                                turnover_yr_2020_2025=st_n_25["turnover_year"],
                                eff_div_tax_rate=float(np.mean(tax_rates)),
                                sharpe_retention_vs_1x=sr_ret_n,
                                net_2026=st_n_26["net"],
                            )
                        )
                        if abs(cost_mult - 1.0) < 1e-9:
                            key_n = f"neutral_dual_20m/{cfg_tag}/cost_1x"
                            daily_frames.append(
                                n_rf_led[["equity", "returns", "drawdown", "cash", "turnover", "costs"]]
                                .assign(strategy=key_n)
                                .reset_index()
                                .rename(columns={"index": "date"})
                            )
                            eval_returns[key_n] = n_rf_led["returns"].loc["2020-01-01":"2025-12-31"].to_numpy(dtype=float)

        summary_df = (
            pd.DataFrame(summary_rows)
            .sort_values(["portfolio_line", "target_n", "buffer_mult", "cost_mult"])
            .reset_index(drop=True)
        )
        summary_df.to_csv(run.dir / "turnover_frontier_summary.csv", index=False)

        keys = sorted(eval_returns.keys())
        mat = np.column_stack([eval_returns[k] for k in keys])
        inf = evaluate_matrix(mat)
        inf["names"] = keys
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
            for nm, doc in zip(keys, inf["columns"])  # type: ignore[arg-type]
        ]
        pd.DataFrame(mt_rows).to_csv(run.dir / "multiple_testing_audit.csv", index=False)

        pd.concat(daily_frames, ignore_index=True).to_parquet(run.dir / "daily.parquet", index=False)
        return run.dir


__all__ = [
    "COST_MULTS",
    "HYSTERESIS_GRID",
    "TARGET_N_GRID",
    "run_turnover_frontier_study",
    "summarize_frontier_curve",
]
