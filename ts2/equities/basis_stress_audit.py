"""A-share futures basis breakeven & margin-rate hike stress audit (`ts2.cli basis-stress-audit`).

Evaluates 9 deterministic IM/IC annualized basis-drag & margin-rate scenarios against an 8.35% broad ETF
securities-lending anchor on 20M CNY after-tax discrete neutral portfolios, solving:
- `breakeven_avg_basis`: annualized average basis drag where 2020-2025 CAGR crosses 0.0%
- `etf_parity_avg_basis`: annualized average basis drag where futures Sharpe crosses the ETF short anchor
"""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun
from ..config import ALL_BANDS, DataPaths
from ..data.store import CausalStore
from .execution import audit_holdings, replay
from .factors import build_ts2_equity_panel
from .hedging_reality import (
    audit_fifo_dividend_withholding_tax,
    replay_dual_discrete_futures_hedged,
    replay_etf_short_hedged,
)
from .neutral_allocator import apply_free_margin_cash_yield
from .portfolio import build_targets
from .study import BAND_FLAGSHIP_SCORE


@dataclass(frozen=True)
class BasisMarginScenario:
    name: str
    im_basis_cost: float
    ic_basis_cost: float
    margin_rate: float = 0.15


BASIS_MARGIN_SCENARIOS: tuple[BasisMarginScenario, ...] = (
    BasisMarginScenario("contango_neg2pct", im_basis_cost=-0.02, ic_basis_cost=-0.015),
    BasisMarginScenario("zero_basis", im_basis_cost=0.0, ic_basis_cost=0.0),
    BasisMarginScenario("mild_basis_3pct", im_basis_cost=0.03, ic_basis_cost=0.0225),
    BasisMarginScenario("base_6pct_4p5pct", im_basis_cost=0.06, ic_basis_cost=0.045),
    BasisMarginScenario("elevated_9pct_7pct", im_basis_cost=0.09, ic_basis_cost=0.07),
    BasisMarginScenario("stressed_12pct_9p5pct", im_basis_cost=0.12, ic_basis_cost=0.095),
    BasisMarginScenario("extreme_15pct_12pct", im_basis_cost=0.15, ic_basis_cost=0.12),
    BasisMarginScenario("margin_hike_20pct", im_basis_cost=0.06, ic_basis_cost=0.045, margin_rate=0.20),
    BasisMarginScenario("margin_hike_25pct", im_basis_cost=0.06, ic_basis_cost=0.045, margin_rate=0.25),
)


def solve_basis_threshold(
    basis_points: list[tuple[float, float]],
    target_value: float,
) -> float | None:
    """Linearly interpolate the first `avg_basis` where metric crosses downward past `target_value`."""
    if len(basis_points) < 2:
        return None
    pts = sorted(basis_points, key=lambda x: x[0])
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        if y0 >= target_value and y1 < target_value and abs(y0 - y1) > 1e-12:
            frac = (y0 - target_value) / (y0 - y1)
            return float(x0 + frac * (x1 - x0))
    return None


def _summarize_neutral_line(rets: pd.Series) -> dict[str, float]:
    r_hist = rets.loc[(rets.index >= "2020-01-01") & (rets.index <= "2025-12-31")].to_numpy(dtype=float)
    r_2026 = rets.loc[rets.index >= "2026-01-01"].to_numpy(dtype=float)
    w_hist = np.cumprod(1.0 + r_hist) if len(r_hist) else np.array([1.0])
    n_yr = len(r_hist) / 242.0 if len(r_hist) else 1.0
    ann_h = float(w_hist[-1] ** (1.0 / max(n_yr, 1e-9)) - 1.0)
    sd_h = float(np.std(r_hist, ddof=1)) if len(r_hist) > 2 else 0.0
    sr_h = float(np.mean(r_hist) / sd_h * sqrt(242.0)) if sd_h > 1e-12 else 0.0
    pk_h = np.maximum.accumulate(np.maximum(w_hist, 1.0))
    dd_h = float(np.min(w_hist / pk_h - 1.0)) if len(w_hist) else 0.0
    ret_2026 = float(np.prod(1.0 + r_2026) - 1.0) if len(r_2026) else 0.0
    return dict(
        annual_2020_2025=ann_h,
        sharpe_2020_2025=sr_h,
        max_dd_2020_2025=dd_h,
        cum_ret_2026=ret_2026,
    )


def _dual_etf_short_local(
    sm_ret: pd.Series,
    ml_ret: pd.Series,
    etf_1000_df: pd.DataFrame,
    etf_500_df: pd.DataFrame,
    *,
    capital: float,
    annual_borrow_fee: float = 0.0835,
) -> tuple[pd.DataFrame, dict[str, float]]:
    l_sm, st_sm = replay_etf_short_hedged(
        sm_ret, etf_1000_df, capital=capital * 0.5, annual_borrow_fee=annual_borrow_fee
    )
    l_ml, st_ml = replay_etf_short_hedged(
        ml_ret, etf_500_df, capital=capital * 0.5, annual_borrow_fee=annual_borrow_fee
    )
    eq = l_sm["equity"] + l_ml["equity"]
    rets = eq.pct_change(fill_method=None).fillna(0.0)
    rets.iloc[0] = 0.0
    eq_exact = float(capital) * (1.0 + rets).cumprod()
    dd = eq_exact / eq_exact.cummax() - 1.0
    led = pd.DataFrame(
        {"equity": eq_exact, "returns": rets, "drawdown": dd, "cash": l_sm["cash"] + l_ml["cash"]},
        index=eq.index,
    )
    stats = dict(
        mean_short_lots=0.0,
        rmse_exposure_gap=float(sqrt(0.5 * st_sm["rmse_exposure_gap"] ** 2 + 0.5 * st_ml["rmse_exposure_gap"] ** 2)),
        margin_capped_rebalances=0,
        peak_margin_utilization=0.0,
    )
    return led, stats


def run_basis_stress_audit_study(
    paths: DataPaths | None = None,
    *,
    capital: float = 20_000_000.0,
) -> Path:
    """Execute sealed TS2 v2.23 futures basis breakeven & margin-rate hike stress audit."""
    store = CausalStore(paths)
    ds = store.load_ashare()
    dividends = store.load_dividends()
    etfs = store.load_etfs()
    ends = ds.calendar[~ds.calendar.to_period("M").duplicated(keep="last")]
    monthly_signals = ends[:-1]

    protocol = {
        "track": "equities_basis_margin_stress_2_23",
        "capital_cny": float(capital),
        "scenarios": [sc.name for sc in BASIS_MARGIN_SCENARIOS],
        "etf_borrow_anchor": 0.0835,
    }

    with ExperimentRun("ts2_basis_stress_v223", protocol, paths=store.paths) as run:
        _, scored = build_ts2_equity_panel(store, monthly_signals, bands=ALL_BANDS)
        im_close = ds.indices["000852"]["close"].astype(float)
        ic_close = ds.indices["000905"]["close"].astype(float)

        band_cap = float(capital) / 4.0
        band_rets: dict[str, pd.Series] = {}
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
            led_b, ord_b = replay(ds.panel, plan, capital=band_cap, cost_mult=1.0)
            audit_holdings(ds.panel, led_b, ord_b)
            at_b, _ = audit_fifo_dividend_withholding_tax(ds.panel, led_b, ord_b, dividends)
            band_rets[band] = at_b["returns"].astype(float)

        sm_ret = 0.5 * (band_rets["20-50"] + band_rets["50-100"])
        ml_ret = 0.5 * (band_rets["100-200"] + band_rets["200-500"])

        rows: list[dict[str, object]] = []
        plot_frames: list[pd.DataFrame] = []
        plot_keys = {
            "zero_basis",
            "base_6pct_4p5pct",
            "stressed_12pct_9p5pct",
            "extreme_15pct_12pct",
            "margin_hike_25pct",
            "etf_short_8p35pct",
        }
        base_sr = 0.0

        for sc in BASIS_MARGIN_SCENARIOS:
            fut_led, fut_st = replay_dual_discrete_futures_hedged(
                sm_ret,
                ml_ret,
                im_close,
                ic_close,
                capital=float(capital),
                im_basis_cost=sc.im_basis_cost,
                ic_basis_cost=sc.ic_basis_cost,
                margin_rate=sc.margin_rate,
            )
            rf_led, _ = apply_free_margin_cash_yield(fut_led, ds.ch3)
            st_l = _summarize_neutral_line(rf_led["returns"].astype(float))
            if sc.name == "base_6pct_4p5pct":
                base_sr = st_l["sharpe_2020_2025"]
            avg_b = 0.5 * (sc.im_basis_cost + sc.ic_basis_cost)
            rows.append(
                dict(
                    scenario=sc.name,
                    vehicle="dual_futures_ic_im",
                    im_basis_cost=sc.im_basis_cost,
                    ic_basis_cost=sc.ic_basis_cost,
                    avg_basis_cost=avg_b,
                    margin_rate=sc.margin_rate,
                    mean_short_lots=float(fut_st["mean_short_lots"]),
                    rmse_exposure_gap=float(fut_st["rmse_exposure_gap"]),
                    peak_margin_utilization=float(fut_st["peak_margin_utilization"]),
                    margin_capped_rebalances=int(fut_st["margin_capped_rebalances"]),
                    **st_l,
                )
            )
            if sc.name in plot_keys:
                plot_frames.append(
                    pd.DataFrame(
                        {
                            "date": rf_led.index,
                            "equity": rf_led["equity"].to_numpy(dtype=float),
                            "returns": rf_led["returns"].to_numpy(dtype=float),
                            "drawdown": rf_led["drawdown"].to_numpy(dtype=float),
                            "cash": rf_led["cash"].to_numpy(dtype=float),
                            "turnover": np.zeros(len(rf_led), dtype=float),
                            "costs": np.zeros(len(rf_led), dtype=float),
                            "strategy": sc.name,
                        }
                    )
                )

        # ETF short anchor
        etf_led, etf_st = _dual_etf_short_local(
            sm_ret, ml_ret, etfs["512100"], etfs["510500"], capital=float(capital), annual_borrow_fee=0.0835
        )
        etf_stats = _summarize_neutral_line(etf_led["returns"].astype(float))
        rows.append(
            dict(
                scenario="etf_short_8p35pct",
                vehicle="etf_short_512100_510500",
                im_basis_cost=0.0835,
                ic_basis_cost=0.0835,
                avg_basis_cost=0.0835,
                margin_rate=0.0,
                mean_short_lots=0.0,
                rmse_exposure_gap=float(etf_st["rmse_exposure_gap"]),
                peak_margin_utilization=0.0,
                margin_capped_rebalances=0,
                **etf_stats,
            )
        )
        plot_frames.append(
            pd.DataFrame(
                {
                    "date": etf_led.index,
                    "equity": etf_led["equity"].to_numpy(dtype=float),
                    "returns": etf_led["returns"].to_numpy(dtype=float),
                    "drawdown": etf_led["drawdown"].to_numpy(dtype=float),
                    "cash": etf_led["cash"].to_numpy(dtype=float),
                    "turnover": np.zeros(len(etf_led), dtype=float),
                    "costs": np.zeros(len(etf_led), dtype=float),
                    "strategy": "etf_short_8p35pct",
                }
            )
        )

        sum_df = pd.DataFrame(rows)
        sum_df["sharpe_retention_vs_base"] = [
            float(r["sharpe_2020_2025"]) / base_sr if abs(base_sr) > 1e-12 else 0.0
            for _, r in sum_df.iterrows()
        ]
        sum_df.to_csv(run.dir / "basis_margin_stress_summary.csv", index=False)

        # Solve breakeven & ETF-parity basis thresholds on standard 15% margin grid
        grid_15 = sum_df[(sum_df["vehicle"] == "dual_futures_ic_im") & (sum_df["margin_rate"] == 0.15)]
        ann_pts = [(float(r["avg_basis_cost"]), float(r["annual_2020_2025"])) for _, r in grid_15.iterrows()]
        sr_pts = [(float(r["avg_basis_cost"]), float(r["sharpe_2020_2025"])) for _, r in grid_15.iterrows()]

        breakeven_b = solve_basis_threshold(ann_pts, 0.0)
        etf_parity_b = solve_basis_threshold(sr_pts, etf_stats["sharpe_2020_2025"])
        m25_row = sum_df[sum_df["scenario"] == "margin_hike_25pct"].iloc[0]

        thr_df = pd.DataFrame(
            [
                {
                    "capital_cny": float(capital),
                    "base_avg_basis": 0.0525,
                    "base_sharpe_2020_2025": base_sr,
                    "etf_anchor_sharpe_2020_2025": etf_stats["sharpe_2020_2025"],
                    "breakeven_avg_basis": breakeven_b if breakeven_b is not None else np.nan,
                    "etf_parity_avg_basis": etf_parity_b if etf_parity_b is not None else np.nan,
                    "margin_25pct_capped_rebalances": int(m25_row["margin_capped_rebalances"]),
                    "margin_25pct_sharpe_retention": float(m25_row["sharpe_retention_vs_base"]),
                }
            ]
        )
        thr_df.to_csv(run.dir / "basis_breakeven_thresholds.csv", index=False)

        pd.concat(plot_frames, ignore_index=True).to_parquet(run.dir / "daily.parquet", index=False)
        return run.dir


__all__ = [
    "BASIS_MARGIN_SCENARIOS",
    "BasisMarginScenario",
    "run_basis_stress_audit_study",
    "solve_basis_threshold",
]
