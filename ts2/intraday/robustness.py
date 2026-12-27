"""Track B 16-month 4H parameter-plateau audit, regime sub-period breakdown, and causal BTC+ETH vol-adaptive core."""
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
from .trend import simulate_4h_trend_micro

DONCHIAN_GRID: tuple[int, ...] = (15, 20, 25, 30)
CHANDELIER_GRID: tuple[float, ...] = (2.6, 3.2, 3.8)

CRYPTO_REGIMES: tuple[tuple[str, str, str], ...] = (
    ("2024H1_rally_range", "2024-01-01", "2024-06-30"),
    ("2024H2_washout_bull", "2024-07-01", "2024-12-31"),
    ("2025Q1_04_deleveraging", "2025-01-01", "2025-04-30"),
)


def blend_cross_symbol_vol_adaptive(
    btc_trend: pd.DataFrame,
    eth_trend: pd.DataFrame,
    btc_carry: pd.DataFrame,
    eth_carry: pd.DataFrame,
    btc_bars: pd.DataFrame,
    eth_bars: pd.DataFrame,
    *,
    vol_lookback_bars: int = 90,
    rebalance_every_bars: int = 6,
    rebal_fee_bps: float = 2.0,
    initial_capital: float = 10_000.0,
    carry_ann_threshold: float = 0.10,
    high_carry_trend_budget: float = 0.45,
    low_carry_trend_budget: float = 0.65,
) -> pd.DataFrame:
    """Causally combine BTC & ETH 4H micro-gated trend + 8H funding carry using trailing inverse-vol & carry regime.

    Strict causality invariants:
    - Weights for bar `i` are computed strictly from `returns[i - vol_lookback_bars : i]` and settled funding `< close_time[i]`.
    - Rebalance turnover across the 4 sub-sleeves is charged `rebal_fee_bps` on top of underlying sleeve trading friction.
    """
    if vol_lookback_bars < 6:
        raise ValueError(f"vol_lookback_bars must be >= 6, got {vol_lookback_bars}")
    if rebalance_every_bars < 1:
        raise ValueError(f"rebalance_every_bars must be >= 1, got {rebalance_every_bars}")
    if not (0.0 <= high_carry_trend_budget <= 1.0 and 0.0 <= low_carry_trend_budget <= 1.0):
        raise ValueError("trend budget weights must lie within [0.0, 1.0]")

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

    f_btc = btc_bars["funding"].to_numpy(dtype=float) if "funding" in btc_bars else np.full(n, np.nan)
    f_eth = eth_bars["funding"].to_numpy(dtype=float) if "funding" in eth_bars else np.full(n, np.nan)

    eq = peak = float(initial_capital)
    cur_w = np.array([0.25, 0.25, 0.25, 0.25], dtype=float)
    prev_drifted_w = cur_w.copy()
    rows: list[tuple] = []

    for i in range(n):
        if i == 0:
            rows.append((int(t_arr[0]), eq, 0.0, 0.0, eq, 0.0))
            continue

        rebal_turn = 0.0
        if i >= vol_lookback_bars and (i - vol_lookback_bars) % rebalance_every_bars == 0:
            # 1) Inverse-volatility split between BTC trend and ETH trend strictly from lagged bars
            hist_tr = r_mat[i - vol_lookback_bars : i, :2]
            vols = np.std(hist_tr, axis=0, ddof=1)
            inv_v = 1.0 / np.maximum(vols, 1e-5)
            tr_split = inv_v / np.sum(inv_v)

            # 2) Lagged 15-day average settled 8h funding rate across BTC & ETH
            fb_win = f_btc[i - vol_lookback_bars : i]
            fe_win = f_eth[i - vol_lookback_bars : i]
            f_vals = np.concatenate([fb_win[np.isfinite(fb_win)], fe_win[np.isfinite(fe_win)]])
            mean_8h_f = float(np.mean(f_vals)) if len(f_vals) >= 6 else 0.0
            ann_carry_yield = mean_8h_f * 3.0 * 365.0

            # High funding regime (>= carry_ann_threshold): shift toward carry;
            # Low/negative funding regime: shift toward bidirectional trend (carry sits in cash when negative)
            trend_budget = high_carry_trend_budget if ann_carry_yield >= carry_ann_threshold else low_carry_trend_budget
            carry_budget = 1.0 - trend_budget
            new_w = np.array(
                [
                    trend_budget * float(tr_split[0]),
                    trend_budget * float(tr_split[1]),
                    0.5 * carry_budget,
                    0.5 * carry_budget,
                ],
                dtype=float,
            )
            rebal_turn = float(np.abs(new_w - prev_drifted_w).sum())
            cur_w = new_w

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


def _summarize_bar_slice(led_slice: pd.DataFrame, bars_per_year: float) -> dict[str, float]:
    if len(led_slice) < 3:
        return dict(net_return=0.0, sharpe_ann=0.0, max_drawdown=0.0)
    r = led_slice["returns"].to_numpy(dtype=float)
    wealth = np.cumprod(1.0 + r)
    net_ret = float(wealth[-1] - 1.0)
    sd = float(np.std(r, ddof=1))
    sr = float(np.mean(r) / sd * sqrt(bars_per_year)) if sd > 1e-12 else 0.0
    pk = np.maximum.accumulate(np.maximum(wealth, 1.0))
    dd = float(np.min(wealth / pk - 1.0))
    return dict(net_return=net_ret, sharpe_ann=sr, max_drawdown=dd)


def run_intraday_robustness_study(
    paths: DataPaths | None = None,
    *,
    symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT"),
    months: tuple[str, ...] | None = None,
    donchian_grid: tuple[int, ...] = DONCHIAN_GRID,
    chandelier_grid: tuple[float, ...] = CHANDELIER_GRID,
) -> Path:
    """Execute sealed 16-month 4H parameter-plateau grid, 3-regime breakdown, and BTC+ETH vol-adaptive core study."""
    store = CausalStore(paths)
    base_interval = "4h"
    high_interval = "1d"
    bars_per_year = (365.0 * 86400.0) / INTRADAY_TF_SECONDS[base_interval]

    protocol = {
        "track": "intraday_4h_plateau_and_multi_crypto_robustness_2_3",
        "symbols": list(symbols),
        "base_interval": base_interval,
        "high_interval": high_interval,
        "months": list(months) if months else "all_available_16m",
        "donchian_grid": list(donchian_grid),
        "chandelier_grid": list(chandelier_grid),
        "regimes": [r[0] for r in CRYPTO_REGIMES],
        "cost_multipliers": [1.0, 2.0],
    }

    with ExperimentRun("ts2_intraday_robustness_v23", protocol, paths=store.paths) as run:
        base_bars_map: dict[str, pd.DataFrame] = {}
        high_bars_map: dict[str, pd.DataFrame] = {}
        cache_map: dict[str, dict[tuple[int, str], dict[str, object]]] = {}

        for sym in symbols:
            base_bars_map[sym] = store.load_bars(sym, base_interval, months=months)
            high_bars_map[sym] = store.load_bars(sym, high_interval, months=months)
            cache_map[sym] = {}

        plateau_rows: list[dict[str, object]] = []
        daily_frames: list[pd.DataFrame] = []
        trade_frames: list[pd.DataFrame] = []
        core_ledgers: dict[tuple[str, str, float], pd.DataFrame] = {}

        # 1) 2D Parameter-Plateau Grid across Donchian x Chandelier under 1x and 2x friction
        for sym in symbols:
            b_df = base_bars_map[sym]
            h_df = high_bars_map[sym]
            s_cache = cache_map[sym]

            for d_win in donchian_grid:
                for c_mult in chandelier_grid:
                    for cost_mult in (1.0, 2.0):
                        v_tag = f"micro_d{d_win}_c{str(c_mult).replace('.', 'p')}"
                        s_key = f"{sym}/4h/{v_tag}/cost_{int(cost_mult)}x"
                        led, trd = simulate_4h_trend_micro(
                            b_df,
                            h_df,
                            micro_gated=True,
                            base_interval=base_interval,
                            donchian_entry=d_win,
                            chandelier_atr_mult=c_mult,
                            cost_mult=cost_mult,
                            shared_cache=s_cache,
                        )
                        daily_frames.append(led.assign(strategy=s_key))
                        if len(trd) > 0:
                            trade_frames.append(
                                trd.assign(strategy=s_key, variant=v_tag, symbol=sym, cost_mult=cost_mult)
                            )
                        st = _summarize_bar_slice(led.iloc[1:], bars_per_year)
                        plateau_rows.append(
                            dict(
                                strategy=s_key,
                                symbol=sym,
                                donchian_entry=d_win,
                                chandelier_atr=c_mult,
                                cost_mult=cost_mult,
                                net_return=st["net_return"],
                                sharpe_ann=st["sharpe_ann"],
                                max_drawdown=st["max_drawdown"],
                                trades=len(trd),
                                win_rate=float((trd["net_r"] > 0).mean()) if len(trd) > 0 else 0.0,
                            )
                        )
                        if d_win == 20 and abs(c_mult - 3.2) < 1e-9:
                            core_ledgers[(sym, "trend_4h_micro", cost_mult)] = led

            # Base ungated trend (20, 3.2) + 8H funding carry for regime & multi-crypto comparison
            for cost_mult in (1.0, 2.0):
                b_led, b_trd = simulate_4h_trend_micro(
                    b_df,
                    h_df,
                    micro_gated=False,
                    base_interval=base_interval,
                    donchian_entry=20,
                    chandelier_atr_mult=3.2,
                    cost_mult=cost_mult,
                    shared_cache=s_cache,
                )
                b_key = f"{sym}/4h/trend_4h_base/cost_{int(cost_mult)}x"
                core_ledgers[(sym, "trend_4h_base", cost_mult)] = b_led
                daily_frames.append(b_led.assign(strategy=b_key))
                if len(b_trd) > 0:
                    trade_frames.append(
                        b_trd.assign(strategy=b_key, variant="trend_4h_base", symbol=sym, cost_mult=cost_mult)
                    )

                c_led, c_trd = simulate_funding_carry(b_df, cost_mult=cost_mult)
                c_key = f"{sym}/4h/funding_carry_8h/cost_{int(cost_mult)}x"
                core_ledgers[(sym, "funding_carry_8h", cost_mult)] = c_led
                daily_frames.append(c_led.assign(strategy=c_key))
                if len(c_trd) > 0:
                    trade_frames.append(
                        c_trd.assign(strategy=c_key, variant="funding_carry_8h", symbol=sym, cost_mult=cost_mult)
                    )

        # 2) Cross-symbol Vol-Adaptive Trend + Carry Core (`MULTI/4h/vol_adaptive_core`)
        if "BTCUSDT" in base_bars_map and "ETHUSDT" in base_bars_map:
            for cost_mult in (1.0, 2.0):
                mc_led = blend_cross_symbol_vol_adaptive(
                    core_ledgers[("BTCUSDT", "trend_4h_micro", cost_mult)],
                    core_ledgers[("ETHUSDT", "trend_4h_micro", cost_mult)],
                    core_ledgers[("BTCUSDT", "funding_carry_8h", cost_mult)],
                    core_ledgers[("ETHUSDT", "funding_carry_8h", cost_mult)],
                    base_bars_map["BTCUSDT"],
                    base_bars_map["ETHUSDT"],
                )
                mc_key = f"MULTI/4h/vol_adaptive_core/cost_{int(cost_mult)}x"
                core_ledgers[("MULTI", "vol_adaptive_core", cost_mult)] = mc_led
                daily_frames.append(mc_led.assign(strategy=mc_key))
                st_mc = _summarize_bar_slice(mc_led.iloc[1:], bars_per_year)
                plateau_rows.append(
                    dict(
                        strategy=mc_key,
                        symbol="MULTI",
                        donchian_entry=20,
                        chandelier_atr=3.2,
                        cost_mult=cost_mult,
                        net_return=st_mc["net_return"],
                        sharpe_ann=st_mc["sharpe_ann"],
                        max_drawdown=st_mc["max_drawdown"],
                        trades=0,
                        win_rate=float((mc_led["returns"].iloc[1:] > 0).mean()),
                    )
                )

        plateau_df = pd.DataFrame(plateau_rows)
        plateau_df.to_csv(run.dir / "plateau_grid_summary.csv", index=False)

        # 3) 3-Regime Sub-period Walk-Forward Breakdown
        regime_rows: list[dict[str, object]] = []
        for (sym, v_name, cost_mult), led in core_ledgers.items():
            dt_idx = pd.to_datetime(led["time"], unit="s", utc=True).dt.tz_localize(None)
            work = led.copy()
            work["dt"] = dt_idx
            full_st = _summarize_bar_slice(work.iloc[1:], bars_per_year)
            regime_rows.append(
                dict(
                    strategy=f"{sym}/4h/{v_name}/cost_{int(cost_mult)}x",
                    symbol=sym,
                    variant=v_name,
                    cost_mult=cost_mult,
                    regime="full_16m_2024_202504",
                    **full_st,
                )
            )
            for reg_name, r_start, r_end in CRYPTO_REGIMES:
                sub = work.loc[(work["dt"] >= pd.Timestamp(r_start)) & (work["dt"] <= pd.Timestamp(r_end) + pd.Timedelta(days=1))]
                rst = _summarize_bar_slice(sub, bars_per_year)
                regime_rows.append(
                    dict(
                        strategy=f"{sym}/4h/{v_name}/cost_{int(cost_mult)}x",
                        symbol=sym,
                        variant=v_name,
                        cost_mult=cost_mult,
                        regime=reg_name,
                        **rst,
                    )
                )
        pd.DataFrame(regime_rows).to_csv(run.dir / "regime_breakdown.csv", index=False)

        all_daily = pd.concat(daily_frames, ignore_index=True)
        all_daily.to_parquet(run.dir / "daily.parquet", index=False)

        # 4) Multiple-testing & CSCV PBO audit across all 1x plateau & multi-crypto strategies (487 days)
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

        if trade_frames:
            pd.concat(trade_frames, ignore_index=True).to_parquet(run.dir / "trades.parquet", index=False)
        else:
            pd.DataFrame(columns=["signal_time", "entry_time", "exit_time", "costs", "variant"]).to_parquet(
                run.dir / "trades.parquet", index=False
            )
        return run.dir
