"""Track B 24/7 UTC 4H slot, weekday/weekend effect & entry-session trade quality audit (`ts2.cli intraday-seasonality-audit`)."""
from __future__ import annotations

from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun, save_json
from ..config import DataPaths
from ..data.ashare import verify_experiment_file
from ..risk.production_gate import _discover_latest_run_by_version
from .trade_diagnostics import _profit_factor

BAR_TARGET_STRATEGIES: tuple[str, ...] = (
    "MULTI/4h/vol_adaptive_core/cost_1x",
    "BTCUSDT/4h/micro_d20_c3p2/cost_1x",
    "ETHUSDT/4h/micro_d20_c3p2/cost_1x",
    "BTCUSDT/4h/funding_carry_8h/cost_1x",
    "ETHUSDT/4h/funding_carry_8h/cost_1x",
)

TRADE_TARGET_STRATEGIES: tuple[str, ...] = (
    "BTCUSDT/4h/micro_d20_c3p2/cost_1x",
    "ETHUSDT/4h/micro_d20_c3p2/cost_1x",
)

WEEKDAY_NAMES: dict[int, str] = {
    0: "Mon",
    1: "Tue",
    2: "Wed",
    3: "Thu",
    4: "Fri",
    5: "Sat",
    6: "Sun",
}


def _session_label(utc_hour: int) -> str:
    if 0 <= utc_hour < 8:
        return "Asia_00_08"
    if 8 <= utc_hour < 16:
        return "Europe_08_16"
    return "US_16_24"


def compute_utc_4h_slot_breakdown(
    daily_df: pd.DataFrame,
    *,
    strategies: list[str] | tuple[str, ...] = BAR_TARGET_STRATEGIES,
) -> pd.DataFrame:
    """Break down 4H bar returns by UTC 4H slot ({0, 4, 8, 12, 16, 20})."""
    rows: list[dict[str, object]] = []
    for strat in strategies:
        sub = daily_df[daily_df["strategy"] == strat].sort_values("time").copy()
        if sub.empty:
            continue
        ts = pd.to_datetime(sub["time"], unit="s", utc=True)
        sub["utc_hour"] = (ts.dt.hour // 4) * 4
        tot_cum = float(np.prod(1.0 + sub["returns"].to_numpy(dtype=float)) - 1.0)
        for hr, grp in sub.groupby("utc_hour", sort=True):
            r = grp["returns"].to_numpy(dtype=float)
            sd = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
            sr = float(np.mean(r) / sd * sqrt(365.0)) if sd > 1e-12 else 0.0
            cum = float(np.prod(1.0 + r) - 1.0)
            rows.append(
                dict(
                    strategy=str(strat),
                    utc_hour=int(hr),
                    n_bars=int(len(r)),
                    mean_ret_bps=float(np.mean(r) * 10_000.0),
                    std_ret_bps=float(sd * 10_000.0),
                    cum_ret=cum,
                    win_rate=float(np.mean(r > 0.0)),
                    slot_sharpe_ann=sr,
                    pct_of_total_cum_ret=float(cum / tot_cum) if abs(tot_cum) > 1e-12 else 0.0,
                )
            )
    return pd.DataFrame(rows)


def compute_weekday_weekend_breakdown(
    daily_df: pd.DataFrame,
    *,
    strategies: list[str] | tuple[str, ...] = BAR_TARGET_STRATEGIES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Break down 4H returns by UTC weekday (0=Mon..6=Sun) and Weekday vs Weekend summary."""
    wk_rows: list[dict[str, object]] = []
    sum_rows: list[dict[str, object]] = []

    for strat in strategies:
        sub = daily_df[daily_df["strategy"] == strat].sort_values("time").copy()
        if sub.empty:
            continue
        ts = pd.to_datetime(sub["time"], unit="s", utc=True)
        sub["weekday"] = ts.dt.dayofweek
        for wd, grp in sub.groupby("weekday", sort=True):
            r = grp["returns"].to_numpy(dtype=float)
            sd = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
            wk_rows.append(
                dict(
                    strategy=str(strat),
                    weekday=int(wd),
                    weekday_name=WEEKDAY_NAMES.get(int(wd), str(wd)),
                    n_bars=int(len(r)),
                    mean_ret_bps=float(np.mean(r) * 10_000.0),
                    std_ret_bps=float(sd * 10_000.0),
                    cum_ret=float(np.prod(1.0 + r) - 1.0),
                    win_rate=float(np.mean(r > 0.0)),
                )
            )

        r_all = sub["returns"].to_numpy(dtype=float)
        tot_cum = float(np.prod(1.0 + r_all) - 1.0)
        is_wknd = sub["weekday"].isin([5, 6]).to_numpy()
        r_wd = r_all[~is_wknd]
        r_we = r_all[is_wknd]
        wd_cum = float(np.prod(1.0 + r_wd) - 1.0) if len(r_wd) else 0.0
        we_cum = float(np.prod(1.0 + r_we) - 1.0) if len(r_we) else 0.0
        wd_mean_bps = float(np.mean(r_wd) * 10_000.0) if len(r_wd) else 0.0
        we_mean_bps = float(np.mean(r_we) * 10_000.0) if len(r_we) else 0.0
        wd_vol = float(np.std(r_wd, ddof=1) * sqrt(365.0 * 6.0)) if len(r_wd) > 1 else 0.0
        we_vol = float(np.std(r_we, ddof=1) * sqrt(365.0 * 6.0)) if len(r_we) > 1 else 0.0

        sum_rows.append(
            dict(
                strategy=str(strat),
                weekday_bars=int(len(r_wd)),
                weekday_cum_ret=wd_cum,
                weekday_mean_bps=wd_mean_bps,
                weekday_vol_ann=wd_vol,
                weekend_bars=int(len(r_we)),
                weekend_cum_ret=we_cum,
                weekend_mean_bps=we_mean_bps,
                weekend_vol_ann=we_vol,
                weekend_share_of_return=float(we_cum / tot_cum) if abs(tot_cum) > 1e-12 else 0.0,
                weekend_vs_weekday_bps_diff=float(we_mean_bps - wd_mean_bps),
            )
        )

    return pd.DataFrame(wk_rows), pd.DataFrame(sum_rows)


def compute_entry_session_trade_quality(
    trades_df: pd.DataFrame,
    *,
    strategies: list[str] | tuple[str, ...] = TRADE_TARGET_STRATEGIES,
) -> pd.DataFrame:
    """Attribute trade-level win rate, payoff, PF and net R to Asia/Europe/US UTC entry sessions."""
    groups: list[tuple[str, pd.DataFrame]] = []
    for strat in strategies:
        sub = trades_df[trades_df["strategy"] == strat].copy()
        if not sub.empty:
            groups.append((str(strat), sub))

    comb = trades_df[trades_df["strategy"].isin(list(strategies))].copy()
    if not comb.empty:
        groups.append(("MULTI/4h/micro_d20_c3p2_combined/cost_1x", comb))

    rows: list[dict[str, object]] = []
    for label, g_df in groups:
        g = g_df.sort_values(["entry_time", "exit_time"]).copy()
        hrs = pd.to_datetime(g["entry_time"], unit="s", utc=True).dt.hour
        g["session"] = [_session_label(int(h)) for h in hrs]
        tot_n = len(g)
        tot_r = float(g["net_r"].sum())
        for sess in ("Asia_00_08", "Europe_08_16", "US_16_24"):
            sg = g[g["session"] == sess]
            if sg.empty:
                continue
            nr = sg["net_r"].to_numpy(dtype=float)
            wins = nr[nr > 0.0]
            losses = nr[nr < 0.0]
            avg_w = float(np.mean(wins)) if len(wins) else 0.0
            avg_l = float(np.mean(losses)) if len(losses) else 0.0
            payoff = float(avg_w / abs(avg_l)) if abs(avg_l) > 1e-12 else (999.0 if avg_w > 0.0 else 0.0)
            hold_h = (sg["exit_time"].to_numpy(dtype=np.int64) - sg["entry_time"].to_numpy(dtype=np.int64)) / 3600.0
            rows.append(
                dict(
                    strategy=label,
                    session=sess,
                    n_trades=int(len(nr)),
                    trade_share=float(len(nr) / max(tot_n, 1)),
                    win_rate=float(len(wins) / len(nr)),
                    payoff_ratio=payoff,
                    profit_factor=_profit_factor(nr),
                    expectancy_r=float(np.mean(nr)),
                    total_net_r=float(np.sum(nr)),
                    share_of_total_net_r=float(np.sum(nr) / tot_r) if abs(tot_r) > 1e-12 else 0.0,
                    median_hold_hours=float(np.median(hold_h)),
                )
            )
    return pd.DataFrame(rows)


def run_intraday_seasonality_audit_study(
    paths: DataPaths | None = None,
    *,
    robustness_exp_dir: Path | None = None,
) -> Path:
    """Execute sealed TS2 v2.26 Track B 24/7 seasonality & entry-session quality audit."""
    paths = paths or DataPaths()
    rb_dir = robustness_exp_dir or _discover_latest_run_by_version(paths.experiments_root, "ts2_intraday_robustness_v23")

    protocol: dict[str, object] = {
        "track": "intraday_seasonality_2_26",
        "robustness_exp_id": rb_dir.name,
        "bar_strategies": list(BAR_TARGET_STRATEGIES),
        "trade_strategies": list(TRADE_TARGET_STRATEGIES),
    }

    with ExperimentRun("ts2_intraday_seasonality_v226", protocol, paths=paths) as run:
        daily = pd.read_parquet(verify_experiment_file(rb_dir, "daily.parquet"))
        trades = pd.read_parquet(verify_experiment_file(rb_dir, "trades.parquet"))

        slot_df = compute_utc_4h_slot_breakdown(daily)
        wk_df, we_df = compute_weekday_weekend_breakdown(daily)
        sess_df = compute_entry_session_trade_quality(trades)

        daily_keep = daily[daily["strategy"].isin(list(BAR_TARGET_STRATEGIES))].copy()
        daily_keep.to_parquet(run.dir / "daily.parquet", index=False)
        slot_df.to_csv(run.dir / "utc_4h_slot_breakdown.csv", index=False)
        wk_df.to_csv(run.dir / "weekday_breakdown.csv", index=False)
        we_df.to_csv(run.dir / "weekend_vs_weekday_summary.csv", index=False)
        sess_df.to_csv(run.dir / "entry_session_trade_quality.csv", index=False)

        m_we = we_df[we_df["strategy"] == "MULTI/4h/vol_adaptive_core/cost_1x"]
        m_slot = slot_df[slot_df["strategy"] == "MULTI/4h/vol_adaptive_core/cost_1x"]
        best_slot = int(m_slot.sort_values("cum_ret", ascending=False).iloc[0]["utc_hour"]) if not m_slot.empty else -1
        m_sess = sess_df[sess_df["strategy"] == "MULTI/4h/micro_d20_c3p2_combined/cost_1x"]
        best_sess = str(m_sess.sort_values("total_net_r", ascending=False).iloc[0]["session"]) if not m_sess.empty else "—"

        save_json(
            run.dir / "tests.json",
            {
                "robustness_exp_id": rb_dir.name,
                "multi_best_utc_4h_slot": best_slot,
                "multi_weekend_share_of_return": float(m_we.iloc[0]["weekend_share_of_return"]) if not m_we.empty else 0.0,
                "multi_weekend_vs_weekday_bps_diff": float(m_we.iloc[0]["weekend_vs_weekday_bps_diff"]) if not m_we.empty else 0.0,
                "combined_best_entry_session": best_sess,
            },
        )
        return run.dir
