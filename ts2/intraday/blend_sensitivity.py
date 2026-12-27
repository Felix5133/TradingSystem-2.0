"""Track B cross-symbol vol-adaptive blend 48-point parameter-plateau & static benchmark audit (`ts2.cli intraday-blend-sensitivity`).

Audits `blend_cross_symbol_vol_adaptive` across:
- `vol_lookback_bars` ∈ {30, 60, 90, 120} (4H bars: 5d, 10d, 15d, 20d)
- `rebalance_every_bars` ∈ {1, 6, 18, 42} (4H bars: 4h, 1d, 3d, 7d)
- `carry_ann_threshold` ∈ {0.06, 0.10, 0.14} (annualized funding threshold)
against 3 zero-parameter static benchmarks under both 1x and 2x friction plus CSCV PBO multiple-testing audit.
"""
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
from .robustness import blend_cross_symbol_vol_adaptive
from .trend import simulate_4h_trend_micro

VOL_LOOKBACK_GRID: tuple[int, ...] = (30, 60, 90, 120)
REBALANCE_EVERY_GRID: tuple[int, ...] = (1, 6, 18, 42)
CARRY_THRESHOLD_GRID: tuple[float, ...] = (0.06, 0.10, 0.14)

BASE_BLEND_TAG = "blend_lb90_rb6_th10"

STATIC_BENCHMARKS: tuple[tuple[str, tuple[float, float, float, float]], ...] = (
    ("static_equal_4way", (0.25, 0.25, 0.25, 0.25)),
    ("static_trend_only", (0.50, 0.50, 0.0, 0.0)),
    ("static_carry_only", (0.0, 0.0, 0.50, 0.50)),
)


def blend_static_fixed_weights(
    btc_trend: pd.DataFrame,
    eth_trend: pd.DataFrame,
    btc_carry: pd.DataFrame,
    eth_carry: pd.DataFrame,
    weights: tuple[float, float, float, float],
    *,
    rebalance_every_bars: int = 6,
    rebal_fee_bps: float = 2.0,
    initial_capital: float = 10_000.0,
) -> pd.DataFrame:
    """Causally combine BTC & ETH trend/carry sleeves with fixed static weights and periodic rebalance cost."""
    if rebalance_every_bars < 1:
        raise ValueError(f"rebalance_every_bars must be >= 1, got {rebalance_every_bars}")
    target_w = np.asarray(weights, dtype=float)
    if target_w.shape != (4,) or np.any(target_w < 0.0) or not np.isclose(np.sum(target_w), 1.0, atol=1e-9):
        raise ValueError(f"weights must be 4 non-negative floats summing to 1.0, got {weights}")

    t_arr = btc_trend["time"].to_numpy(dtype=np.int64)
    n = len(t_arr)
    if not (len(eth_trend) == len(btc_carry) == len(eth_carry) == n):
        raise ValueError("unaligned 4H bar grids across BTC and ETH sleeves")

    r_mat = np.column_stack(
        [
            btc_trend["returns"].to_numpy(dtype=float),
            eth_trend["returns"].to_numpy(dtype=float),
            btc_carry["returns"].to_numpy(dtype=float),
            eth_carry["returns"].to_numpy(dtype=float),
        ]
    )
    c_mat = np.column_stack(
        [
            btc_trend["costs"].to_numpy(dtype=float),
            eth_trend["costs"].to_numpy(dtype=float),
            btc_carry["costs"].to_numpy(dtype=float),
            eth_carry["costs"].to_numpy(dtype=float),
        ]
    )

    eq = peak = float(initial_capital)
    cur_w = target_w.copy()
    prev_drifted_w = target_w.copy()
    rows: list[tuple] = []

    for i in range(n):
        if i == 0:
            rows.append((int(t_arr[0]), eq, 0.0, 0.0, eq, 0.0))
            continue

        rebal_turn = 0.0
        if i % rebalance_every_bars == 0:
            rebal_turn = float(np.abs(target_w - prev_drifted_w).sum())
            cur_w = target_w.copy()

        fee_rate = rebal_turn * (rebal_fee_bps / 10_000.0)
        gross_ret = float(cur_w @ r_mat[i])
        net_ret = gross_ret - fee_rate
        prev_eq = eq
        eq *= 1.0 + net_ret
        peak = max(peak, eq)

        grown = cur_w * (1.0 + r_mat[i])
        prev_drifted_w = grown / (1.0 + net_ret) if (1.0 + net_ret) > 1e-9 else cur_w.copy()
        under_cost = float(cur_w @ c_mat[i]) * (prev_eq / initial_capital)
        tot_cost = under_cost + fee_rate * prev_eq
        rows.append((int(t_arr[i]), eq, net_ret, eq / peak - 1.0, max(eq, 0.0), tot_cost))

    return pd.DataFrame(rows, columns=["time", "equity", "returns", "drawdown", "cash", "costs"])


def _summarize_blend_ledger(led: pd.DataFrame, bars_per_year: float) -> dict[str, float]:
    r = led["returns"].iloc[1:].to_numpy(dtype=float)
    if len(r) < 3:
        return dict(net_return=0.0, annual_return=0.0, sharpe_ann=0.0, max_drawdown=0.0, calmar=0.0, total_costs_usd=0.0)
    wealth = np.cumprod(1.0 + r)
    net_ret = float(wealth[-1] - 1.0)
    n_years = len(r) / bars_per_year
    ann_ret = float(wealth[-1] ** (1.0 / max(n_years, 1e-9)) - 1.0)
    sd = float(np.std(r, ddof=1))
    sharpe = float(np.mean(r) / sd * sqrt(bars_per_year)) if sd > 1e-12 else 0.0
    pk = np.maximum.accumulate(np.maximum(wealth, 1.0))
    max_dd = float(np.min(wealth / pk - 1.0))
    calmar = float(ann_ret / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0
    tot_costs = float(led["costs"].sum()) if "costs" in led.columns else 0.0
    return dict(
        net_return=net_ret,
        annual_return=ann_ret,
        sharpe_ann=sharpe,
        max_drawdown=max_dd,
        calmar=calmar,
        total_costs_usd=tot_costs,
    )


def _blend_config_tag(lb: int, rb: int, th: float) -> str:
    th_pct = int(round(th * 100))
    return f"blend_lb{lb}_rb{rb}_th{th_pct:02d}"


def run_intraday_blend_sensitivity_study(
    paths: DataPaths | None = None,
    *,
    symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT"),
    months: tuple[str, ...] | None = None,
    vol_lookback_grid: tuple[int, ...] = VOL_LOOKBACK_GRID,
    rebalance_every_grid: tuple[int, ...] = REBALANCE_EVERY_GRID,
    carry_threshold_grid: tuple[float, ...] = CARRY_THRESHOLD_GRID,
) -> Path:
    """Execute sealed TS2 v2.19 Track B cross-symbol vol-adaptive blend parameter-plateau audit."""
    if "BTCUSDT" not in symbols or "ETHUSDT" not in symbols:
        raise ValueError("blend sensitivity audit requires both BTCUSDT and ETHUSDT")

    store = CausalStore(paths)
    base_interval = "4h"
    high_interval = "1d"
    bars_per_year = (365.0 * 86400.0) / INTRADAY_TF_SECONDS[base_interval]

    protocol = {
        "track": "intraday_blend_sensitivity_2_19",
        "symbols": list(symbols),
        "base_interval": base_interval,
        "high_interval": high_interval,
        "months": list(months) if months else "all_available_16m",
        "vol_lookback_grid": list(vol_lookback_grid),
        "rebalance_every_grid": list(rebalance_every_grid),
        "carry_threshold_grid": list(carry_threshold_grid),
        "cost_multipliers": [1.0, 2.0],
    }

    with ExperimentRun("ts2_intraday_blend_sensitivity_v219", protocol, paths=store.paths) as run:
        btc_4h = store.load_bars("BTCUSDT", base_interval, months=months)
        eth_4h = store.load_bars("ETHUSDT", base_interval, months=months)
        btc_1d = store.load_bars("BTCUSDT", high_interval, months=months)
        eth_1d = store.load_bars("ETHUSDT", high_interval, months=months)

        btc_cache: dict[tuple[int, str], dict[str, object]] = {}
        eth_cache: dict[tuple[int, str], dict[str, object]] = {}

        sleeve_ledgers: dict[float, dict[str, pd.DataFrame]] = {}
        for cm in (1.0, 2.0):
            btc_tr, _ = simulate_4h_trend_micro(
                btc_4h,
                btc_1d,
                micro_gated=True,
                base_interval=base_interval,
                donchian_entry=20,
                chandelier_atr_mult=3.2,
                cost_mult=cm,
                shared_cache=btc_cache,
            )
            eth_tr, _ = simulate_4h_trend_micro(
                eth_4h,
                eth_1d,
                micro_gated=True,
                base_interval=base_interval,
                donchian_entry=20,
                chandelier_atr_mult=3.2,
                cost_mult=cm,
                shared_cache=eth_cache,
            )
            btc_cy, _ = simulate_funding_carry(btc_4h, cost_mult=cm)
            eth_cy, _ = simulate_funding_carry(eth_4h, cost_mult=cm)
            sleeve_ledgers[cm] = {
                "btc_trend": btc_tr,
                "eth_trend": eth_tr,
                "btc_carry": btc_cy,
                "eth_carry": eth_cy,
            }

        grid_rows: list[dict[str, object]] = []
        ledgers_1x: dict[str, pd.DataFrame] = {}
        ledgers_2x: dict[str, pd.DataFrame] = {}

        for cm in (1.0, 2.0):
            sl = sleeve_ledgers[cm]
            for lb in vol_lookback_grid:
                for rb in rebalance_every_grid:
                    for th in carry_threshold_grid:
                        tag = _blend_config_tag(lb, rb, th)
                        led = blend_cross_symbol_vol_adaptive(
                            sl["btc_trend"],
                            sl["eth_trend"],
                            sl["btc_carry"],
                            sl["eth_carry"],
                            btc_4h,
                            eth_4h,
                            vol_lookback_bars=lb,
                            rebalance_every_bars=rb,
                            carry_ann_threshold=th,
                        )
                        if cm == 1.0:
                            ledgers_1x[tag] = led
                        else:
                            ledgers_2x[tag] = led
                        st = _summarize_blend_ledger(led, bars_per_year)
                        grid_rows.append(
                            dict(
                                config=tag,
                                kind="adaptive_grid",
                                is_baseline=(tag == BASE_BLEND_TAG),
                                cost_mult=cm,
                                vol_lookback_bars=lb,
                                rebalance_every_bars=rb,
                                carry_ann_threshold=th,
                                **st,
                            )
                        )

            for s_name, s_weights in STATIC_BENCHMARKS:
                s_led = blend_static_fixed_weights(
                    sl["btc_trend"],
                    sl["eth_trend"],
                    sl["btc_carry"],
                    sl["eth_carry"],
                    s_weights,
                )
                if cm == 1.0:
                    ledgers_1x[s_name] = s_led
                else:
                    ledgers_2x[s_name] = s_led
                st = _summarize_blend_ledger(s_led, bars_per_year)
                grid_rows.append(
                    dict(
                        config=s_name,
                        kind="static_benchmark",
                        is_baseline=False,
                        cost_mult=cm,
                        vol_lookback_bars=0,
                        rebalance_every_bars=6,
                        carry_ann_threshold=-1.0,
                        **st,
                    )
                )

        grid_df = pd.DataFrame(grid_rows)
        base_sr_map: dict[float, float] = {}
        sr_1x_map: dict[str, float] = {}
        for cm in (1.0, 2.0):
            sub_base = grid_df[(grid_df["config"] == BASE_BLEND_TAG) & (grid_df["cost_mult"] == cm)]
            if not sub_base.empty:
                base_sr_map[cm] = float(sub_base.iloc[0]["sharpe_ann"])
            else:
                base_sr_map[cm] = float(grid_df[(grid_df["kind"] == "adaptive_grid") & (grid_df["cost_mult"] == cm)]["sharpe_ann"].iloc[0])
        for _, row in grid_df[grid_df["cost_mult"] == 1.0].iterrows():
            sr_1x_map[str(row["config"])] = float(row["sharpe_ann"])

        grid_df["sharpe_retention_vs_base"] = [
            float(row["sharpe_ann"]) / base_sr_map[float(row["cost_mult"])]
            if abs(base_sr_map[float(row["cost_mult"])]) > 1e-12
            else 0.0
            for _, row in grid_df.iterrows()
        ]
        grid_df["sharpe_retention_2x_vs_1x"] = [
            1.0
            if float(row["cost_mult"]) == 1.0
            else (
                float(row["sharpe_ann"]) / sr_1x_map[str(row["config"])]
                if abs(sr_1x_map.get(str(row["config"]), 0.0)) > 1e-12
                else 0.0
            )
            for _, row in grid_df.iterrows()
        ]
        grid_df.to_csv(run.dir / "blend_plateau_grid.csv", index=False)

        # Marginal 1D sensitivity summary across each grid axis
        marginal_rows: list[dict[str, object]] = []
        adapt_df = grid_df[grid_df["kind"] == "adaptive_grid"].copy()
        for cm in (1.0, 2.0):
            sub_cm = adapt_df[adapt_df["cost_mult"] == cm]
            for dim in ("vol_lookback_bars", "rebalance_every_bars", "carry_ann_threshold"):
                for val, grp in sub_cm.groupby(dim, sort=True):
                    marginal_rows.append(
                        dict(
                            cost_mult=cm,
                            dimension=dim,
                            value=str(val),
                            n_configs=int(len(grp)),
                            positive_rate=float((grp["net_return"] > 0.0).mean()),
                            mean_sharpe=float(grp["sharpe_ann"].mean()),
                            min_sharpe=float(grp["sharpe_ann"].min()),
                            max_sharpe=float(grp["sharpe_ann"].max()),
                            mean_net_return=float(grp["net_return"].mean()),
                            mean_max_drawdown=float(grp["max_drawdown"].mean()),
                            mean_retention_vs_base=float(grp["sharpe_retention_vs_base"].mean()),
                        )
                    )
        pd.DataFrame(marginal_rows).to_csv(run.dir / "blend_marginal_summary.csv", index=False)

        # Envelope summary by cost multiplier
        env_rows: list[dict[str, object]] = []
        for cm in (1.0, 2.0):
            sub_a = adapt_df[adapt_df["cost_mult"] == cm]
            sub_b = grid_df[(grid_df["kind"] == "static_benchmark") & (grid_df["cost_mult"] == cm)]
            bm_map = {str(r["config"]): float(r["sharpe_ann"]) for _, r in sub_b.iterrows()}
            eq_sr = bm_map.get("static_equal_4way", 0.0)
            env_rows.append(
                dict(
                    cost_mult=cm,
                    n_grid=int(len(sub_a)),
                    positive_count=int((sub_a["net_return"] > 0.0).sum()),
                    positive_rate=float((sub_a["net_return"] > 0.0).mean()),
                    beats_static_equal_rate=float((sub_a["sharpe_ann"] > eq_sr).mean()),
                    base_sharpe=base_sr_map[cm],
                    min_sharpe=float(sub_a["sharpe_ann"].min()),
                    median_sharpe=float(sub_a["sharpe_ann"].median()),
                    max_sharpe=float(sub_a["sharpe_ann"].max()),
                    min_retention_vs_base=float(sub_a["sharpe_retention_vs_base"].min()),
                    max_retention_vs_base=float(sub_a["sharpe_retention_vs_base"].max()),
                    static_equal_sharpe=eq_sr,
                    static_trend_sharpe=bm_map.get("static_trend_only", 0.0),
                    static_carry_sharpe=bm_map.get("static_carry_only", 0.0),
                )
            )
        pd.DataFrame(env_rows).to_csv(run.dir / "blend_envelope_summary.csv", index=False)

        # Select 6 representative curves for dashboard visualization
        adapt_1x = adapt_df[adapt_df["cost_mult"] == 1.0].sort_values("sharpe_ann", ascending=False)
        best_tag = str(adapt_1x.iloc[0]["config"])
        worst_tag = str(adapt_1x.iloc[-1]["config"])
        base_key = BASE_BLEND_TAG if BASE_BLEND_TAG in ledgers_1x else str(adapt_1x.iloc[0]["config"])

        plot_frames = [
            ledgers_1x[base_key].assign(strategy=f"{base_key}/cost_1x"),
            ledgers_2x[base_key].assign(strategy=f"{base_key}/cost_2x"),
            ledgers_1x[best_tag].assign(strategy=f"best_{best_tag}/cost_1x"),
            ledgers_1x[worst_tag].assign(strategy=f"worst_{worst_tag}/cost_1x"),
            ledgers_1x["static_equal_4way"].assign(strategy="static_equal_4way/cost_1x"),
            ledgers_1x["static_trend_only"].assign(strategy="static_trend_only/cost_1x"),
        ]
        pd.concat(plot_frames, ignore_index=True).to_parquet(run.dir / "daily.parquet", index=False)

        # Multiple-testing & CSCV PBO audit across all 48 adaptive 1x daily-compounded returns
        adapt_tags = [str(x) for x in adapt_1x["config"].tolist()]
        daily_parts = [
            ledgers_1x[tag][["time", "returns"]].assign(strategy=tag)
            for tag in adapt_tags
        ]
        d_1x = pd.concat(daily_parts, ignore_index=True)
        d_1x["day"] = pd.to_datetime(d_1x["time"], unit="s", utc=True).dt.tz_localize(None).dt.normalize()
        day_piv = (
            d_1x.groupby(["day", "strategy"])["returns"]
            .apply(lambda s: float(np.prod(1.0 + s.to_numpy(dtype=float)) - 1.0))
            .unstack("strategy")
            .fillna(0.0)
            .sort_index()
        )
        if len(day_piv) >= 30 and day_piv.shape[1] >= 2:
            col_names = list(day_piv.columns)
            inf = evaluate_matrix(day_piv.to_numpy(dtype=float))
            inf["names"] = col_names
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
                for nm, doc in zip(col_names, inf["columns"])  # type: ignore[arg-type]
            ]
            pd.DataFrame(mt_rows).to_csv(run.dir / "multiple_testing_audit.csv", index=False)

        return run.dir


__all__ = [
    "BASE_BLEND_TAG",
    "CARRY_THRESHOLD_GRID",
    "REBALANCE_EVERY_GRID",
    "STATIC_BENCHMARKS",
    "VOL_LOOKBACK_GRID",
    "blend_static_fixed_weights",
    "run_intraday_blend_sensitivity_study",
]
