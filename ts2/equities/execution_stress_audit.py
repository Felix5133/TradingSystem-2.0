"""A-share 7-scenario extreme liquidity, slippage & limit-tightening execution stress audit (`ts2.cli ashare-exec-stress`)."""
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
from .hedging_reality import audit_fifo_dividend_withholding_tax, replay_dual_discrete_futures_hedged
from .neutral_allocator import apply_free_margin_cash_yield
from .portfolio import build_targets
from .study import BAND_FLAGSHIP_SCORE


@dataclass(frozen=True)
class AShareExecScenario:
    name: str
    cost_mult: float = 1.0
    adv_cap_ratio: float = 0.01
    extra_slip_bps: float = 0.0
    limit_buffer_bps: float = 0.0


ASHARE_EXEC_SCENARIOS: tuple[AShareExecScenario, ...] = (
    AShareExecScenario("base_1x_adv100bps", cost_mult=1.0, adv_cap_ratio=0.01),
    AShareExecScenario("adv_cap_50bps", cost_mult=1.0, adv_cap_ratio=0.005),
    AShareExecScenario("adv_cap_20bps", cost_mult=1.0, adv_cap_ratio=0.002),
    AShareExecScenario("extra_slip_10bps", cost_mult=1.0, adv_cap_ratio=0.01, extra_slip_bps=10.0),
    AShareExecScenario("extra_slip_25bps", cost_mult=1.0, adv_cap_ratio=0.01, extra_slip_bps=25.0),
    AShareExecScenario("limit_tight_100bps", cost_mult=1.0, adv_cap_ratio=0.01, limit_buffer_bps=100.0),
    AShareExecScenario(
        "combined_ashare_exec_swan",
        cost_mult=2.0,
        adv_cap_ratio=0.003,
        extra_slip_bps=15.0,
        limit_buffer_bps=100.0,
    ),
)


def _summarize_equity_line(rets: pd.Series, costs_cny: float) -> dict[str, float]:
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
        total_costs_cny=float(costs_cny),
    )


def run_ashare_exec_stress_study(
    paths: DataPaths | None = None,
    *,
    capital: float = 20_000_000.0,
) -> Path:
    """Execute sealed TS2 v2.22 A-share 7-scenario extreme execution stress audit."""
    store = CausalStore(paths)
    ds = store.load_ashare()
    dividends = store.load_dividends()
    ends = ds.calendar[~ds.calendar.to_period("M").duplicated(keep="last")]
    monthly_signals = ends[:-1]

    protocol = {
        "track": "equities_exec_stress_2_22",
        "capital_cny": float(capital),
        "scenarios": [sc.name for sc in ASHARE_EXEC_SCENARIOS],
    }

    with ExperimentRun("ts2_ashare_exec_stress_v222", protocol, paths=store.paths) as run:
        _, scored = build_ts2_equity_panel(store, monthly_signals, bands=ALL_BANDS)
        im_close = ds.indices["000852"]["close"].astype(float)
        ic_close = ds.indices["000905"]["close"].astype(float)

        band_targets: dict[str, dict[pd.Timestamp, dict[str, float]]] = {}
        for band in ALL_BANDS:
            sub = scored[scored["band"] == band]
            is_small = band == "20-50"
            band_targets[band] = build_targets(
                sub,
                BAND_FLAGSHIP_SCORE[band],
                monthly_signals,
                industry_neutral=True,
                buffer_mult=2 if is_small else 3,
                holding_bonus=0.0 if is_small else 0.06,
                entry_gap_exclude_fraction=0.20,
                weighting="equal" if is_small else "score_invvol",
            )

        band_cap = float(capital) / 4.0
        sum_rows: list[dict[str, object]] = []
        ord_rows: list[dict[str, object]] = []
        plot_frames: list[pd.DataFrame] = []
        base_sr: dict[str, float] = {}

        for sc in ASHARE_EXEC_SCENARIOS:
            band_rets: dict[str, pd.Series] = {}
            tot_cost_long = 0.0
            n_tot = n_fill = n_part = n_blk = 0

            for band in ALL_BANDS:
                led_b, ord_b = replay(
                    ds.panel,
                    band_targets[band],
                    capital=band_cap,
                    cost_mult=sc.cost_mult,
                    adv_cap_ratio=sc.adv_cap_ratio,
                    extra_slip_bps=sc.extra_slip_bps,
                    limit_buffer_bps=sc.limit_buffer_bps,
                )
                audit_holdings(ds.panel, led_b, ord_b)
                at_b, _ = audit_fifo_dividend_withholding_tax(ds.panel, led_b, ord_b, dividends)
                band_rets[band] = at_b["returns"].astype(float)
                tot_cost_long += float(at_b["costs"].sum())

                if not ord_b.empty:
                    st_col = ord_b["status"].astype(str)
                    n_tot += len(ord_b)
                    n_fill += int((st_col == "filled").sum())
                    n_part += int((st_col == "partial").sum())
                    n_blk += int((~st_col.isin(["filled", "partial"])).sum())

            ord_rows.append(
                dict(
                    scenario=sc.name,
                    cost_mult=sc.cost_mult,
                    adv_cap_ratio=sc.adv_cap_ratio,
                    extra_slip_bps=sc.extra_slip_bps,
                    limit_buffer_bps=sc.limit_buffer_bps,
                    total_orders=n_tot,
                    filled_orders=n_fill,
                    partial_orders=n_part,
                    blocked_orders=n_blk,
                    fill_rate=float((n_fill + n_part) / n_tot) if n_tot else 0.0,
                )
            )

            all4_ret = sum(band_rets[b] for b in ALL_BANDS) / 4.0
            sm_ret = 0.5 * (band_rets["20-50"] + band_rets["50-100"])
            ml_ret = 0.5 * (band_rets["100-200"] + band_rets["200-500"])

            fut_led, _ = replay_dual_discrete_futures_hedged(
                sm_ret, ml_ret, im_close, ic_close, capital=float(capital)
            )
            neu_rf_led, _ = apply_free_margin_cash_yield(fut_led, ds.ch3)

            for line_name, l_rets, l_cost in (
                ("all4_long", all4_ret, tot_cost_long),
                ("neutral_dual_20m", neu_rf_led["returns"].astype(float), float(neu_rf_led["costs"].sum())),
            ):
                st_l = _summarize_equity_line(l_rets, l_cost)
                if sc.name == "base_1x_adv100bps":
                    base_sr[line_name] = st_l["sharpe_2020_2025"]
                ret_vs_base = (
                    st_l["sharpe_2020_2025"] / base_sr[line_name]
                    if abs(base_sr.get(line_name, 0.0)) > 1e-12
                    else 0.0
                )
                sum_rows.append(
                    dict(
                        scenario=sc.name,
                        portfolio_line=line_name,
                        cost_mult=sc.cost_mult,
                        adv_cap_ratio=sc.adv_cap_ratio,
                        extra_slip_bps=sc.extra_slip_bps,
                        limit_buffer_bps=sc.limit_buffer_bps,
                        sharpe_retention_vs_base=ret_vs_base,
                        **st_l,
                    )
                )

                if sc.name in ("base_1x_adv100bps", "adv_cap_20bps", "combined_ashare_exec_swan"):
                    w = np.cumprod(1.0 + l_rets.to_numpy(dtype=float)) * float(capital)
                    pk = np.maximum.accumulate(np.maximum(w, float(capital)))
                    plot_frames.append(
                        pd.DataFrame(
                            {
                                "date": l_rets.index,
                                "equity": w,
                                "returns": l_rets.to_numpy(dtype=float),
                                "drawdown": w / pk - 1.0,
                                "cash": np.zeros(len(l_rets), dtype=float),
                                "turnover": np.zeros(len(l_rets), dtype=float),
                                "costs": np.zeros(len(l_rets), dtype=float),
                                "strategy": f"{line_name}/{sc.name}",
                            }
                        )
                    )

        pd.DataFrame(sum_rows).to_csv(run.dir / "ashare_exec_stress_summary.csv", index=False)
        pd.DataFrame(ord_rows).to_csv(run.dir / "ashare_exec_order_friction.csv", index=False)
        pd.concat(plot_frames, ignore_index=True).to_parquet(run.dir / "daily.parquet", index=False)
        return run.dir


__all__ = [
    "ASHARE_EXEC_SCENARIOS",
    "AShareExecScenario",
    "run_ashare_exec_stress_study",
]
