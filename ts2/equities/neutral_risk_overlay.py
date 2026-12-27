"""A-share market-neutral causal risk-overlay ablation audit (`ts2.cli neutral-overlay-audit`).

Evaluates 6 strictly causal (`t-1` lagged, zero lookahead) prior-threshold risk overlays on top of
TS2's post-tax discrete-lot IC/IM market-neutral sleeves (`neutral/equal_rf_cash` and
`neutral/inv_resid_downvol_rf_cash`), charging 15 bps one-way combined stock+futures switch cost
on every exposure change and parking de-risked capital in lagged CH-3 risk-free cash.
"""
from __future__ import annotations

from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun, save_json
from ..audit.stats import evaluate_matrix
from ..config import DataPaths
from ..data.ashare import verify_experiment_file
from ..data.store import CausalStore
from ..desk.portal import discover_audited_runs

OVERLAY_POLICIES: tuple[str, ...] = (
    "baseline_unmanaged",
    "vol_target_6pct",
    "resid_dd_throttle",
    "ewma_neg_momentum_guard",
    "corr_fracture_throttle",
    "composite_causal_guard",
)

OVERLAY_SWITCH_COST_BPS: float = 15.0


def compute_lagged_daily_rf(dates: pd.DatetimeIndex, ch3_monthly: pd.DataFrame) -> np.ndarray:
    """Compute strictly lagged daily risk-free rate from completed prior calendar month's CH-3 `rf_mon`."""
    idx = pd.DatetimeIndex(dates)
    n_days = len(idx)
    if n_days == 0:
        return np.zeros(0, dtype=float)
    if "rf_mon" not in ch3_monthly.columns:
        raise KeyError("ch3_monthly must contain 'rf_mon' column")

    rf_series = ch3_monthly["rf_mon"].dropna().astype(float)
    if len(rf_series) == 0:
        return np.zeros(n_days, dtype=float)

    if isinstance(rf_series.index, pd.PeriodIndex):
        rf_periods = rf_series.index.asfreq("M")
    else:
        rf_periods = pd.DatetimeIndex(rf_series.index).to_period("M")

    rf_map = (
        pd.Series(rf_series.to_numpy(dtype=float), index=rf_periods)
        .groupby(level=0)
        .last()
        .sort_index()
    )
    rf_keys = rf_map.index.to_numpy()
    rf_vals = rf_map.to_numpy(dtype=float)

    out = np.zeros(n_days, dtype=float)
    day_periods = idx.to_period("M").to_numpy()
    for i, cur_p in enumerate(day_periods):
        pos = int(np.searchsorted(rf_keys, cur_p, side="left")) - 1
        rf_m = float(rf_vals[pos]) if pos >= 0 else 0.0
        rf_m = max(rf_m, -0.5)
        out[i] = float((1.0 + rf_m) ** (1.0 / 21.0) - 1.0)
    return out


def compute_causal_overlay_exposures(
    neutral_returns: pd.Series,
    long_returns: pd.Series,
    hedge_bench_returns: pd.Series,
) -> dict[str, pd.Series]:
    """Compute strictly causal (`t-1` lagged) target exposures in `[0.0, 1.0]` for all 6 overlay policies."""
    idx = pd.DatetimeIndex(neutral_returns.index).sort_values()
    nr = neutral_returns.reindex(idx).fillna(0.0).astype(float)
    lr = long_returns.reindex(idx).fillna(0.0).astype(float)
    hr = hedge_bench_returns.reindex(idx).fillna(0.0).astype(float)
    n = len(idx)

    # 1) Baseline unmanaged
    exp_base = pd.Series(1.0, index=idx, dtype=float)

    # 2) Volatility targeting 6% annualized (lagged 20d realized vol)
    lag_vol20 = nr.rolling(20, min_periods=20).std(ddof=1).shift(1) * sqrt(252.0)
    vt_arr = np.where(
        lag_vol20.notna() & (lag_vol20 > 1e-8),
        np.clip(0.06 / np.maximum(lag_vol20.to_numpy(dtype=float), 1e-8), 0.25, 1.0),
        1.0,
    )
    exp_vt = pd.Series(vt_arr, index=idx, dtype=float)

    # 3) Residual drawdown hysteresis throttle (lagged 1d equity drawdown)
    raw_eq = (1.0 + nr).cumprod()
    raw_pk = raw_eq.cummax().clip(lower=1.0)
    raw_dd = raw_eq / raw_pk - 1.0
    lag_dd = raw_dd.shift(1).to_numpy(dtype=float)

    dd_arr = np.ones(n, dtype=float)
    cur_dd_w = 1.0
    for i in range(n):
        d = lag_dd[i]
        if np.isfinite(d):
            if d <= -0.045:
                cur_dd_w = 0.35
            elif d <= -0.025:
                cur_dd_w = 0.65
            elif d > -0.015:
                cur_dd_w = 1.0
        dd_arr[i] = cur_dd_w
    exp_dd = pd.Series(dd_arr, index=idx, dtype=float)

    # 4) Negative momentum & high-vol regime guard (all shifted by 1 session)
    lag_eq = raw_eq.shift(1)
    lag_ma20 = raw_eq.rolling(20, min_periods=20).mean().shift(1)
    lag_ma60 = raw_eq.rolling(60, min_periods=60).mean().shift(1)
    vol20_raw = nr.rolling(20, min_periods=20).std(ddof=1) * sqrt(252.0)
    lag_vol_med = vol20_raw.rolling(252, min_periods=60).median().shift(1)

    eq_v = lag_eq.to_numpy(dtype=float)
    ma20_v = lag_ma20.to_numpy(dtype=float)
    ma60_v = lag_ma60.to_numpy(dtype=float)
    v20_v = lag_vol20.to_numpy(dtype=float)
    vmed_v = lag_vol_med.to_numpy(dtype=float)

    mom_arr = np.ones(n, dtype=float)
    for i in range(n):
        if np.isfinite(eq_v[i]) and np.isfinite(ma60_v[i]):
            below_60 = eq_v[i] < ma60_v[i]
            below_20 = np.isfinite(ma20_v[i]) and (eq_v[i] < ma20_v[i])
            high_vol = np.isfinite(v20_v[i]) and np.isfinite(vmed_v[i]) and (v20_v[i] > vmed_v[i])
            if below_20 and below_60 and high_vol:
                mom_arr[i] = 0.25
            elif below_60:
                mom_arr[i] = 0.50
    exp_mom = pd.Series(mom_arr, index=idx, dtype=float)

    # 5) Correlation fracture / high residual-vol throttle (lagged 60d)
    lag_corr60 = lr.rolling(60, min_periods=60).corr(hr).shift(1).to_numpy(dtype=float)
    lag_rvol60 = (nr.rolling(60, min_periods=60).std(ddof=1) * sqrt(252.0)).shift(1).to_numpy(dtype=float)
    cf_arr = np.ones(n, dtype=float)
    for i in range(n):
        c_bad = np.isfinite(lag_corr60[i]) and (lag_corr60[i] < 0.75)
        v_bad = np.isfinite(lag_rvol60[i]) and (lag_rvol60[i] > 0.08)
        if c_bad or v_bad:
            cf_arr[i] = 0.50
    exp_cf = pd.Series(cf_arr, index=idx, dtype=float)

    # 6) Composite causal guard (min of vol targeting and drawdown hysteresis throttle)
    exp_comp = pd.Series(np.minimum(vt_arr, dd_arr), index=idx, dtype=float)

    return {
        "baseline_unmanaged": exp_base,
        "vol_target_6pct": exp_vt,
        "resid_dd_throttle": exp_dd,
        "ewma_neg_momentum_guard": exp_mom,
        "corr_fracture_throttle": exp_cf,
        "composite_causal_guard": exp_comp,
    }


def replay_neutral_overlay(
    neutral_returns: pd.Series,
    exposure: pd.Series,
    rf_daily: np.ndarray,
    *,
    switch_cost_bps: float = OVERLAY_SWITCH_COST_BPS,
    capital: float = 20_000_000.0,
) -> pd.DataFrame:
    """Replay daily equity curve with de-risked cash accruing lagged CH-3 RF and one-way switch friction."""
    idx = pd.DatetimeIndex(neutral_returns.index)
    nr = neutral_returns.to_numpy(dtype=float)
    ex = np.clip(exposure.reindex(idx).fillna(1.0).to_numpy(dtype=float), 0.0, 1.0)
    rf = np.asarray(rf_daily, dtype=float)
    if len(rf) != len(idx):
        raise ValueError("rf_daily length must match neutral_returns length")

    n = len(idx)
    eq_arr = np.empty(n, dtype=float)
    ret_arr = np.empty(n, dtype=float)
    dd_arr = np.empty(n, dtype=float)
    cash_arr = np.empty(n, dtype=float)
    turn_arr = np.empty(n, dtype=float)
    cost_arr = np.empty(n, dtype=float)

    equity = float(capital)
    peak = float(capital)
    prev_w = float(ex[0]) if n > 0 else 1.0

    for i in range(n):
        w_t = float(ex[i])
        delta_w = abs(w_t - prev_w)
        cost_rate = delta_w * (float(switch_cost_bps) / 10_000.0)
        gross_ret = w_t * float(nr[i]) + (1.0 - w_t) * float(rf[i])
        net_ret = gross_ret - cost_rate

        prev_eq = equity
        equity = prev_eq * (1.0 + net_ret)
        peak = max(peak, equity)

        eq_arr[i] = equity
        ret_arr[i] = equity / prev_eq - 1.0
        dd_arr[i] = equity / peak - 1.0
        cash_arr[i] = max(0.0, equity * (1.0 - w_t))
        turn_arr[i] = delta_w
        cost_arr[i] = cost_rate * prev_eq
        prev_w = w_t

    return pd.DataFrame(
        {
            "equity": eq_arr,
            "returns": ret_arr,
            "drawdown": dd_arr,
            "cash": cash_arr,
            "turnover": turn_arr,
            "costs": cost_arr,
            "exposure": ex,
        },
        index=idx,
    )


def evaluate_neutral_overlay_suite(
    neutral_returns: pd.Series,
    long_returns: pd.Series,
    hedge_bench_returns: pd.Series,
    ch3_monthly: pd.DataFrame,
    *,
    base_name: str = "neutral/equal_rf_cash",
    switch_cost_bps: float = OVERLAY_SWITCH_COST_BPS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate all 6 causal overlay policies across `2020_2025`, `2026_01_09`, and `2020_2026` windows."""
    idx = pd.DatetimeIndex(neutral_returns.index).sort_values()
    nr = neutral_returns.reindex(idx).fillna(0.0).astype(float)
    rf_daily = compute_lagged_daily_rf(idx, ch3_monthly)
    exposures = compute_causal_overlay_exposures(nr, long_returns, hedge_bench_returns)

    ledgers: dict[str, pd.DataFrame] = {}
    daily_frames: list[pd.DataFrame] = []
    for policy in OVERLAY_POLICIES:
        led = replay_neutral_overlay(nr, exposures[policy], rf_daily, switch_cost_bps=switch_cost_bps)
        ledgers[policy] = led
        daily_frames.append(
            led[["equity", "returns", "drawdown", "cash", "turnover", "costs"]]
            .assign(strategy=f"{base_name}/{policy}")
            .reset_index()
            .rename(columns={"index": "date"})
        )

    windows = [
        ("2020_2025", idx <= pd.Timestamp("2025-12-31")),
        ("2026_01_09", idx >= pd.Timestamp("2026-01-01")),
        ("2020_2026", np.ones(len(idx), dtype=bool)),
    ]

    summary_rows: list[dict[str, object]] = []
    for win_name, mask in windows:
        w_idx = idx[mask]
        if len(w_idx) == 0:
            continue
        base_r = ledgers["baseline_unmanaged"].loc[w_idx, "returns"]
        base_w = (1.0 + base_r).cumprod()
        base_sd = float(base_r.std(ddof=1)) if len(base_r) >= 2 else 0.0
        base_sr = float(base_r.mean() / base_sd * sqrt(242.0)) if base_sd > 1e-12 else 0.0
        base_dd = float((base_w / base_w.cummax().clip(lower=1.0) - 1.0).min())

        for policy in OVERLAY_POLICIES:
            led_w = ledgers[policy].loc[w_idx]
            r = led_w["returns"]
            wealth = (1.0 + r).cumprod()
            n_years = len(r) / 242.0
            net_ret = float(wealth.iloc[-1] - 1.0)
            ann_ret = float(wealth.iloc[-1] ** (1.0 / n_years) - 1.0) if n_years >= 1.0 else net_ret
            sd = float(r.std(ddof=1)) if len(r) >= 2 else 0.0
            ann_vol = sd * sqrt(242.0)
            sr = float(r.mean() / sd * sqrt(242.0)) if sd > 1e-12 else 0.0
            down = r[r < 0.0].to_numpy(dtype=float)
            down_sd = float(np.sqrt(np.mean(np.square(down)))) if len(down) > 0 else 0.0
            sortino = float(r.mean() / down_sd * sqrt(242.0)) if down_sd > 1e-12 else 0.0
            max_dd = float((wealth / wealth.cummax().clip(lower=1.0) - 1.0).min())
            calmar = float(ann_ret / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0
            ann_turn = float(led_w["turnover"].sum() / max(n_years, 1e-9))
            tot_cost_bps = float(led_w["turnover"].sum() * float(switch_cost_bps))
            sr_ret = float(sr / base_sr) if abs(base_sr) > 1e-9 else float("nan")
            dd_red_bps = (max_dd - base_dd) * 10_000.0

            summary_rows.append(
                dict(
                    base_sleeve=base_name,
                    policy=policy,
                    window=win_name,
                    n_days=int(len(r)),
                    net_return=net_ret,
                    annual_return=ann_ret,
                    annual_vol=ann_vol,
                    sharpe=sr,
                    sortino=sortino,
                    max_drawdown=max_dd,
                    calmar=calmar,
                    mean_exposure=float(led_w["exposure"].mean()),
                    annual_switch_turnover=ann_turn,
                    total_switch_cost_bps=tot_cost_bps,
                    sharpe_retention_vs_base=sr_ret,
                    dd_reduction_bps_vs_base=dd_red_bps,
                )
            )

    summary_df = pd.DataFrame(summary_rows)
    daily_df = pd.concat(daily_frames, ignore_index=True)
    return summary_df, daily_df


def _discover_latest_version(experiments_root: Path, version: str) -> Path:
    runs = discover_audited_runs(experiments_root)
    for r in runs:
        if str(r.get("version")) == version:
            return Path(str(r["path"]))
    raise FileNotFoundError(
        f"no sealed experiment with version={version!r} found in {experiments_root}; run prerequisite study first"
    )


def run_neutral_overlay_audit_study(
    paths: DataPaths | None = None,
    *,
    neutral_exp_dir: Path | None = None,
    equities_exp_dir: Path | None = None,
) -> Path:
    """Execute sealed TS2 v2.14 A-share market-neutral causal risk-overlay ablation study."""
    store = CausalStore(paths)
    neu_dir = neutral_exp_dir or _discover_latest_version(store.paths.experiments_root, "ts2_neutral_enhancement_v25")
    eq_dir = equities_exp_dir or _discover_latest_version(store.paths.experiments_root, "ts2_equities_flagship_v20")

    neu_daily = pd.read_parquet(verify_experiment_file(neu_dir, "daily.parquet"))
    neu_piv = neu_daily.pivot(index="date", columns="strategy", values="returns").sort_index()
    neu_piv.index = pd.to_datetime(neu_piv.index).normalize()

    eq_daily = pd.read_parquet(verify_experiment_file(eq_dir, "daily.parquet"))
    eq_piv = eq_daily.pivot(index="date", columns="strategy", values="returns").sort_index()
    eq_piv.index = pd.to_datetime(eq_piv.index).normalize()

    base_sleeves = [
        c for c in ("neutral/equal_rf_cash", "neutral/inv_resid_downvol_rf_cash") if c in neu_piv.columns
    ]
    if not base_sleeves:
        raise ValueError("required neutral sleeves not found in parent neutral experiment")
    if "combo/all4_long" not in eq_piv.columns:
        raise ValueError("combo/all4_long not found in parent equities experiment")

    ds = store.load_ashare()
    ic_ret = ds.indices["000905"]["close"].astype(float).pct_change(fill_method=None).fillna(0.0)
    im_ret = ds.indices["000852"]["close"].astype(float).pct_change(fill_method=None).fillna(0.0)
    hedge_bench = (0.5 * ic_ret + 0.5 * im_ret).astype(float)

    common_idx = neu_piv.index.intersection(eq_piv.index).sort_values()
    long_ser = eq_piv.loc[common_idx, "combo/all4_long"].astype(float)

    protocol = {
        "track": "equities_neutral_overlay_2_14",
        "parent_neutral_exp": neu_dir.name,
        "parent_equities_exp": eq_dir.name,
        "base_sleeves": base_sleeves,
        "policies": list(OVERLAY_POLICIES),
        "switch_cost_bps": OVERLAY_SWITCH_COST_BPS,
        "window_start": str(common_idx[0].date()),
        "window_end": str(common_idx[-1].date()),
        "trading_days": int(len(common_idx)),
    }

    with ExperimentRun("ts2_neutral_overlay_v214", protocol, paths=store.paths) as run:
        all_summaries: list[pd.DataFrame] = []
        all_dailies: list[pd.DataFrame] = []
        for bs in base_sleeves:
            s_df, d_df = evaluate_neutral_overlay_suite(
                neu_piv.loc[common_idx, bs].astype(float),
                long_ser,
                hedge_bench.reindex(common_idx).fillna(0.0),
                ds.ch3,
                base_name=bs,
                switch_cost_bps=OVERLAY_SWITCH_COST_BPS,
            )
            all_summaries.append(s_df)
            all_dailies.append(d_df)

        summary_df = pd.concat(all_summaries, ignore_index=True)
        daily_df = pd.concat(all_dailies, ignore_index=True)
        summary_df.to_csv(run.dir / "neutral_overlay_summary.csv", index=False)
        daily_df.to_parquet(run.dir / "daily.parquet", index=False)

        # Multiple-testing audit strictly on 2020-2025 main sample
        piv_all = daily_df.pivot(index="date", columns="strategy", values="returns").sort_index()
        piv_hist = piv_all.loc[:"2025-12-31"].dropna()
        keys = sorted(piv_hist.columns)
        if keys and len(piv_hist) >= 30:
            mat = np.column_stack([piv_hist[k].to_numpy(dtype=float) for k in keys])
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

        return run.dir


__all__ = [
    "OVERLAY_POLICIES",
    "OVERLAY_SWITCH_COST_BPS",
    "compute_causal_overlay_exposures",
    "compute_lagged_daily_rf",
    "evaluate_neutral_overlay_suite",
    "replay_neutral_overlay",
    "run_neutral_overlay_audit_study",
]
