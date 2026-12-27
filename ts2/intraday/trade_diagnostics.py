"""Track B trade-level distribution, outlier-removal survival & Monte Carlo order-shuffle stress (`ts2.cli intraday-trade-diagnostics`)."""
from __future__ import annotations

from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun, save_json
from ..config import DataPaths
from ..data.ashare import verify_experiment_file
from ..risk.production_gate import _discover_latest_run_by_version

CORE_TRADE_STRATEGIES: tuple[tuple[str, float], ...] = (
    ("BTCUSDT/4h/micro_d20_c3p2/cost_1x", 0.012),
    ("BTCUSDT/4h/micro_d20_c3p2/cost_2x", 0.012),
    ("ETHUSDT/4h/micro_d20_c3p2/cost_1x", 0.012),
    ("ETHUSDT/4h/micro_d20_c3p2/cost_2x", 0.012),
    ("BTCUSDT/4h/trend_4h_base/cost_1x", 0.012),
    ("ETHUSDT/4h/trend_4h_base/cost_1x", 0.012),
    ("BTCUSDT/4h/funding_carry_8h/cost_1x", 0.010),
    ("ETHUSDT/4h/funding_carry_8h/cost_1x", 0.010),
)

_PF_CAP = 999.0


def _profit_factor(net_r: np.ndarray) -> float:
    pos = float(np.sum(net_r[net_r > 0.0]))
    neg = float(np.sum(net_r[net_r < 0.0]))
    if abs(neg) <= 1e-12:
        return _PF_CAP if pos > 0.0 else 0.0
    return float(min(pos / abs(neg), _PF_CAP))


def _max_streaks(net_r: np.ndarray) -> tuple[int, int, float]:
    max_w = max_l = cur_w = cur_l = 0
    cur_l_sum = 0.0
    worst_l_sum = 0.0
    for val in net_r:
        if val > 0.0:
            cur_w += 1
            cur_l = 0
            cur_l_sum = 0.0
            if cur_w > max_w:
                max_w = cur_w
        elif val < 0.0:
            cur_l += 1
            cur_l_sum += float(val)
            cur_w = 0
            if cur_l > max_l:
                max_l = cur_l
            if cur_l_sum < worst_l_sum:
                worst_l_sum = cur_l_sum
        else:
            cur_w = 0
            cur_l = 0
            cur_l_sum = 0.0
    return int(max_w), int(max_l), float(worst_l_sum)


def _max_drawdown_from_r(net_r: np.ndarray, risk_per_trade_frac: float) -> float:
    if len(net_r) == 0:
        return 0.0
    step_ret = np.clip(net_r * float(risk_per_trade_frac), -0.95, None)
    eq = np.concatenate([[1.0], np.cumprod(1.0 + step_ret)])
    peaks = np.maximum.accumulate(eq)
    return float(np.min(eq / peaks - 1.0))


def compute_trade_distribution_metrics(
    trades_df: pd.DataFrame,
    *,
    strategy_label: str,
    risk_per_trade_frac: float = 0.012,
) -> dict[str, object]:
    """Compute trade-level win/payoff/PF, holding duration, streaks, long/short split, and MFE giveback."""
    if trades_df.empty:
        return dict(
            strategy=strategy_label,
            n_trades=0,
            causal_ok=True,
            win_rate=0.0,
            avg_win_r=0.0,
            avg_loss_r=0.0,
            payoff_ratio=0.0,
            profit_factor=0.0,
            expectancy_r=0.0,
            total_gross_r=0.0,
            total_net_r=0.0,
            cost_plus_funding_drag_r=0.0,
            total_costs_usd=0.0,
            total_funding_usd=0.0,
            mean_hold_hours=0.0,
            median_hold_hours=0.0,
            p90_hold_hours=0.0,
            max_hold_hours=0.0,
            long_trades=0,
            long_win_rate=0.0,
            long_total_net_r=0.0,
            short_trades=0,
            short_win_rate=0.0,
            short_total_net_r=0.0,
            max_consec_wins=0,
            max_consec_losses=0,
            max_consec_loss_r=0.0,
            mean_mfe_r=float("nan"),
            median_mfe_r=float("nan"),
            mean_giveback_ratio=float("nan"),
        )

    df = trades_df.sort_values(["exit_time", "entry_time"]).reset_index(drop=True)
    sig_t = df["signal_time"].to_numpy(dtype=np.int64)
    ent_t = df["entry_time"].to_numpy(dtype=np.int64)
    ext_t = df["exit_time"].to_numpy(dtype=np.int64)
    causal_ok = bool(np.all((ext_t >= ent_t) & (ent_t >= sig_t)))

    net_r = df["net_r"].to_numpy(dtype=float)
    gross_r = df["gross_r"].to_numpy(dtype=float)
    wins = net_r[net_r > 0.0]
    losses = net_r[net_r < 0.0]
    win_rate = float(len(wins) / len(net_r))
    avg_win_r = float(np.mean(wins)) if len(wins) else 0.0
    avg_loss_r = float(np.mean(losses)) if len(losses) else 0.0
    payoff = float(avg_win_r / abs(avg_loss_r)) if abs(avg_loss_r) > 1e-12 else (_PF_CAP if avg_win_r > 0.0 else 0.0)
    pf = _profit_factor(net_r)
    exp_r = float(np.mean(net_r))
    tot_gross = float(np.sum(gross_r))
    tot_net = float(np.sum(net_r))

    hold_h = (ext_t - ent_t) / 3600.0
    max_w, max_l, worst_l_r = _max_streaks(net_r)

    sides = df["side"].astype(str).str.lower()
    long_m = (sides == "buy").to_numpy()
    short_m = (sides == "sell").to_numpy()
    l_r = net_r[long_m]
    s_r = net_r[short_m]

    # MFE & trailing giveback ratio (directional trend trades only)
    trend_mask = long_m | short_m
    mean_mfe = float("nan")
    med_mfe = float("nan")
    mean_gb = float("nan")
    if np.any(trend_mask) and {"entry", "sl", "tp2"}.issubset(df.columns):
        sub_t = df.loc[trend_mask]
        sign = np.where(sub_t["side"].astype(str).str.lower() == "buy", 1.0, -1.0)
        entry_px = sub_t["entry"].to_numpy(dtype=float)
        sl_px = sub_t["sl"].to_numpy(dtype=float)
        tp2_px = sub_t["tp2"].to_numpy(dtype=float)
        g_r = sub_t["gross_r"].to_numpy(dtype=float)
        init_risk = np.abs(entry_px - sl_px)
        valid_r = init_risk > 1e-12
        if np.any(valid_r):
            mfe_r = np.maximum(0.0, sign[valid_r] * (tp2_px[valid_r] - entry_px[valid_r]) / init_risk[valid_r])
            mean_mfe = float(np.mean(mfe_r))
            med_mfe = float(np.median(mfe_r))
            gb_mask = mfe_r >= 0.5
            if np.any(gb_mask):
                gb = np.clip((mfe_r[gb_mask] - g_r[valid_r][gb_mask]) / mfe_r[gb_mask], 0.0, 2.0)
                mean_gb = float(np.mean(gb))

    return dict(
        strategy=strategy_label,
        n_trades=int(len(net_r)),
        causal_ok=causal_ok,
        win_rate=win_rate,
        avg_win_r=avg_win_r,
        avg_loss_r=avg_loss_r,
        payoff_ratio=payoff,
        profit_factor=pf,
        expectancy_r=exp_r,
        total_gross_r=tot_gross,
        total_net_r=tot_net,
        cost_plus_funding_drag_r=float(tot_gross - tot_net),
        total_costs_usd=float(df["costs"].sum()) if "costs" in df.columns else 0.0,
        total_funding_usd=float(df["funding"].sum()) if "funding" in df.columns else 0.0,
        mean_hold_hours=float(np.mean(hold_h)),
        median_hold_hours=float(np.median(hold_h)),
        p90_hold_hours=float(np.quantile(hold_h, 0.90)),
        max_hold_hours=float(np.max(hold_h)),
        long_trades=int(len(l_r)),
        long_win_rate=float(np.mean(l_r > 0.0)) if len(l_r) else 0.0,
        long_total_net_r=float(np.sum(l_r)) if len(l_r) else 0.0,
        short_trades=int(len(s_r)),
        short_win_rate=float(np.mean(s_r > 0.0)) if len(s_r) else 0.0,
        short_total_net_r=float(np.sum(s_r)) if len(s_r) else 0.0,
        max_consec_wins=max_w,
        max_consec_losses=max_l,
        max_consec_loss_r=worst_l_r,
        mean_mfe_r=mean_mfe,
        median_mfe_r=med_mfe,
        mean_giveback_ratio=mean_gb,
    )


def compute_outlier_removal_survival(
    trades_df: pd.DataFrame,
    *,
    strategy_label: str,
) -> list[dict[str, object]]:
    """Measure remaining total net R, PF, and expectancy after dropping the largest winning trades."""
    net_r = trades_df["net_r"].to_numpy(dtype=float) if not trades_df.empty else np.array([], dtype=float)
    n = len(net_r)
    if n == 0:
        return []
    sorted_desc = np.sort(net_r)[::-1]
    base_tot = float(np.sum(sorted_desc))
    k_10pct = max(1, int(round(0.10 * n)))
    specs = [
        ("baseline", 0),
        ("drop_top1", 1),
        ("drop_top3", 3),
        ("drop_top5", 5),
        ("drop_top10pct", k_10pct),
    ]
    rows: list[dict[str, object]] = []
    for label, k in specs:
        rem_k = min(k, max(0, n - 1))
        if k > 0 and k >= n:
            continue
        removed = sorted_desc[:rem_k]
        rem = sorted_desc[rem_k:]
        rem_tot = float(np.sum(rem))
        retention = float(rem_tot / base_tot) if abs(base_tot) > 1e-12 else 0.0
        rows.append(
            dict(
                strategy=strategy_label,
                trim_level=label,
                removed_trades=int(len(removed)),
                remaining_trades=int(len(rem)),
                removed_net_r=float(np.sum(removed)),
                remaining_net_r=rem_tot,
                net_r_retention=retention,
                remaining_profit_factor=_profit_factor(rem),
                remaining_expectancy_r=float(np.mean(rem)),
                remaining_win_rate=float(np.mean(rem > 0.0)),
            )
        )
    return rows


def run_monte_carlo_trade_order_stress(
    net_r_values: np.ndarray,
    *,
    strategy_label: str,
    risk_per_trade_frac: float = 0.012,
    n_sims: int = 2000,
    seed: int = 20260401,
) -> dict[str, object]:
    """Shuffle trade execution order `n_sims` times to estimate path-dependent max drawdown quantiles."""
    arr = np.asarray(net_r_values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2:
        act_dd = _max_drawdown_from_r(arr, risk_per_trade_frac)
        _, act_l, _ = _max_streaks(arr)
        return dict(
            strategy=strategy_label,
            n_trades=int(n),
            risk_per_trade_frac=float(risk_per_trade_frac),
            n_sims=0,
            seed=int(seed),
            actual_max_dd=act_dd,
            mc_max_dd_p50=act_dd,
            mc_max_dd_p90=act_dd,
            mc_max_dd_p95=act_dd,
            mc_max_dd_p99=act_dd,
            prob_mc_worse_than_actual=0.0,
            prob_dd_worse_15pct=float(act_dd <= -0.15),
            prob_dd_worse_25pct=float(act_dd <= -0.25),
            actual_max_consec_losses=int(act_l),
            mc_consec_loss_p95=float(act_l),
        )

    act_dd = _max_drawdown_from_r(arr, risk_per_trade_frac)
    _, act_l, _ = _max_streaks(arr)
    rng = np.random.default_rng(int(seed))
    mc_dds = np.empty(int(n_sims), dtype=float)
    mc_consec = np.empty(int(n_sims), dtype=int)
    for i in range(int(n_sims)):
        perm = rng.permutation(arr)
        mc_dds[i] = _max_drawdown_from_r(perm, risk_per_trade_frac)
        _, ml, _ = _max_streaks(perm)
        mc_consec[i] = ml

    return dict(
        strategy=strategy_label,
        n_trades=int(n),
        risk_per_trade_frac=float(risk_per_trade_frac),
        n_sims=int(n_sims),
        seed=int(seed),
        actual_max_dd=act_dd,
        mc_max_dd_p50=float(np.quantile(mc_dds, 0.50)),
        mc_max_dd_p90=float(np.quantile(mc_dds, 0.10)),
        mc_max_dd_p95=float(np.quantile(mc_dds, 0.05)),
        mc_max_dd_p99=float(np.quantile(mc_dds, 0.01)),
        prob_mc_worse_than_actual=float(np.mean(mc_dds <= act_dd)),
        prob_dd_worse_15pct=float(np.mean(mc_dds <= -0.15)),
        prob_dd_worse_25pct=float(np.mean(mc_dds <= -0.25)),
        actual_max_consec_losses=int(act_l),
        mc_consec_loss_p95=float(np.quantile(mc_consec, 0.95)),
    )


def _compute_plateau_envelope(trades: pd.DataFrame) -> pd.DataFrame:
    sub = trades[(trades["cost_mult"] == 1.0) & (trades["variant"].astype(str).str.startswith("micro_d"))]
    rows: list[dict[str, object]] = []
    for sym, sym_df in sub.groupby("symbol", sort=True):
        per_var = []
        for strat, grp in sym_df.groupby("strategy", sort=True):
            per_var.append(compute_trade_distribution_metrics(grp, strategy_label=str(strat)))
        pdf = pd.DataFrame(per_var)
        if pdf.empty:
            continue
        row: dict[str, object] = {"symbol": str(sym), "n_grid_variants": int(len(pdf))}
        for col in ("n_trades", "win_rate", "payoff_ratio", "profit_factor", "expectancy_r", "max_consec_losses", "mean_mfe_r"):
            vals = pdf[col].dropna().to_numpy(dtype=float)
            row[f"{col}_min"] = float(np.min(vals)) if len(vals) else float("nan")
            row[f"{col}_median"] = float(np.median(vals)) if len(vals) else float("nan")
            row[f"{col}_max"] = float(np.max(vals)) if len(vals) else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def run_intraday_trade_diagnostics_study(
    paths: DataPaths | None = None,
    *,
    robustness_exp_dir: Path | None = None,
    n_sims: int = 2000,
    seed: int = 20260401,
) -> Path:
    """Execute sealed TS2 v2.24 Track B trade-level diagnostics & Monte Carlo order-shuffle stress."""
    paths = paths or DataPaths()
    rb_dir = robustness_exp_dir or _discover_latest_run_by_version(paths.experiments_root, "ts2_intraday_robustness_v23")

    protocol: dict[str, object] = {
        "track": "intraday_trade_diagnostics_2_24",
        "robustness_exp_id": rb_dir.name,
        "n_sims": int(n_sims),
        "seed": int(seed),
    }

    with ExperimentRun("ts2_intraday_trade_diag_v224", protocol, paths=paths) as run:
        trades = pd.read_parquet(verify_experiment_file(rb_dir, "trades.parquet"))
        daily = pd.read_parquet(verify_experiment_file(rb_dir, "daily.parquet"))

        dist_rows: list[dict[str, object]] = []
        outlier_rows: list[dict[str, object]] = []
        mc_rows: list[dict[str, object]] = []

        for strat_name, risk_frac in CORE_TRADE_STRATEGIES:
            sub = trades[trades["strategy"] == strat_name].sort_values(["exit_time", "entry_time"]).reset_index(drop=True)
            if sub.empty:
                continue
            dist_rows.append(compute_trade_distribution_metrics(sub, strategy_label=strat_name, risk_per_trade_frac=risk_frac))
            outlier_rows.extend(compute_outlier_removal_survival(sub, strategy_label=strat_name))
            mc_rows.append(
                run_monte_carlo_trade_order_stress(
                    sub["net_r"].to_numpy(dtype=float),
                    strategy_label=strat_name,
                    risk_per_trade_frac=risk_frac,
                    n_sims=n_sims,
                    seed=seed,
                )
            )

        # Combined BTC+ETH equal-risk-split pools (1x and 2x)
        for cm in ("cost_1x", "cost_2x"):
            s_btc = f"BTCUSDT/4h/micro_d20_c3p2/{cm}"
            s_eth = f"ETHUSDT/4h/micro_d20_c3p2/{cm}"
            comb = trades[trades["strategy"].isin([s_btc, s_eth])].sort_values(["exit_time", "entry_time"]).reset_index(drop=True)
            if comb.empty:
                continue
            lbl = f"MULTI/4h/micro_d20_c3p2_combined/{cm}"
            dist_rows.append(compute_trade_distribution_metrics(comb, strategy_label=lbl, risk_per_trade_frac=0.006))
            outlier_rows.extend(compute_outlier_removal_survival(comb, strategy_label=lbl))
            mc_rows.append(
                run_monte_carlo_trade_order_stress(
                    comb["net_r"].to_numpy(dtype=float),
                    strategy_label=lbl,
                    risk_per_trade_frac=0.006,
                    n_sims=n_sims,
                    seed=seed,
                )
            )

        dist_df = pd.DataFrame(dist_rows)
        outlier_df = pd.DataFrame(outlier_rows)
        mc_df = pd.DataFrame(mc_rows)
        plateau_env_df = _compute_plateau_envelope(trades)

        keep_daily = [
            "MULTI/4h/vol_adaptive_core/cost_1x",
            "BTCUSDT/4h/micro_d20_c3p2/cost_1x",
            "ETHUSDT/4h/micro_d20_c3p2/cost_1x",
            "BTCUSDT/4h/funding_carry_8h/cost_1x",
            "ETHUSDT/4h/funding_carry_8h/cost_1x",
        ]
        daily_out = daily[daily["strategy"].isin(keep_daily)].copy()
        if daily_out.empty:
            daily_out = daily.copy()

        m1 = dist_df[dist_df["strategy"] == "MULTI/4h/micro_d20_c3p2_combined/cost_1x"]
        o3 = outlier_df[
            (outlier_df["strategy"] == "MULTI/4h/micro_d20_c3p2_combined/cost_1x")
            & (outlier_df["trim_level"] == "drop_top3")
        ]
        mc1 = mc_df[mc_df["strategy"] == "MULTI/4h/micro_d20_c3p2_combined/cost_1x"]

        daily_out.to_parquet(run.dir / "daily.parquet", index=False)
        dist_df.to_csv(run.dir / "trade_distribution_summary.csv", index=False)
        outlier_df.to_csv(run.dir / "outlier_removal_survival.csv", index=False)
        mc_df.to_csv(run.dir / "monte_carlo_order_stress.csv", index=False)
        plateau_env_df.to_csv(run.dir / "plateau_trade_envelope.csv", index=False)
        save_json(
            run.dir / "tests.json",
            {
                "robustness_exp_id": rb_dir.name,
                "all_causal_ok": bool(dist_df["causal_ok"].all()) if not dist_df.empty else True,
                "combined_1x_n_trades": int(m1.iloc[0]["n_trades"]) if not m1.empty else 0,
                "combined_1x_profit_factor": float(m1.iloc[0]["profit_factor"]) if not m1.empty else 0.0,
                "combined_1x_payoff_ratio": float(m1.iloc[0]["payoff_ratio"]) if not m1.empty else 0.0,
                "combined_1x_drop_top3_retention": float(o3.iloc[0]["net_r_retention"]) if not o3.empty else 0.0,
                "combined_1x_mc_max_dd_p95": float(mc1.iloc[0]["mc_max_dd_p95"]) if not mc1.empty else 0.0,
            },
        )
        return run.dir
