"""Cross-track causal rolling drift & downside CUSUM decay monitor (`ts2.cli drift-monitor`).

Monitors all 4 flagship sleeves with strictly zero-lookahead statistics:
- Expanding-window standardized residual downside CUSUM (`cusum[i] = max(0, cusum[i-1] - z_i - k)`)
- Trailing 60d / 120d annualized Sharpe ratio & 60d annualized volatility
- Cross-track 60d rolling correlation drift monitor (`DECORRELATED_OK` vs `CORR_WARN`)
"""
from __future__ import annotations

from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun
from ..config import DataPaths
from ..data.ashare import verify_experiment_file
from .production_gate import _discover_latest_run_by_version, build_production_sleeve_matrices


def compute_causal_cusum_drift(
    daily_returns: pd.Series,
    *,
    warmup: int = 60,
    allowance_k: float = 0.25,
    watch_threshold: float = 6.0,
    alert_threshold: float = 10.0,
    periods_per_year: float = 242.0,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Compute strictly causal downside CUSUM decay statistic and rolling Sharpe/vol series."""
    if not isinstance(daily_returns.index, pd.DatetimeIndex):
        raise TypeError("daily_returns must have a DatetimeIndex")
    s = daily_returns.dropna().astype(float).sort_index()
    n = len(s)
    if n < warmup + 10:
        raise ValueError(f"insufficient length ({n}) for warmup={warmup} drift monitor")

    r = s.to_numpy(dtype=float)
    cusum = np.zeros(n, dtype=float)
    z_arr = np.zeros(n, dtype=float)
    status_arr: list[str] = ["WARMUP"] * n

    for i in range(warmup, n):
        hist = r[:i]
        mu_prev = float(np.mean(hist))
        sd_prev = max(float(np.std(hist, ddof=1)), 1e-5)
        zi = (float(r[i]) - mu_prev) / sd_prev
        z_arr[i] = zi
        cusum[i] = max(0.0, cusum[i - 1] - zi - allowance_k)
        if cusum[i] >= alert_threshold:
            status_arr[i] = "DRIFT_ALERT"
        elif cusum[i] >= watch_threshold:
            status_arr[i] = "DRIFT_WATCH"
        else:
            status_arr[i] = "NORMAL"

    ann_factor = sqrt(float(periods_per_year))
    roll_m60 = s.rolling(60).mean()
    roll_s60 = s.rolling(60).std(ddof=1).replace(0.0, np.nan)
    roll_sr60 = (roll_m60 / roll_s60 * ann_factor).fillna(0.0)

    roll_m120 = s.rolling(120).mean()
    roll_s120 = s.rolling(120).std(ddof=1).replace(0.0, np.nan)
    roll_sr120 = (roll_m120 / roll_s120 * ann_factor).fillna(0.0)

    roll_vol60 = (roll_s60 * ann_factor).fillna(0.0)

    df = pd.DataFrame(
        {
            "returns": r,
            "z_score": z_arr,
            "cusum_down": cusum,
            "roll_sharpe_60": roll_sr60.to_numpy(dtype=float),
            "roll_sharpe_120": roll_sr120.to_numpy(dtype=float),
            "roll_vol_60": roll_vol60.to_numpy(dtype=float),
            "status": status_arr,
        },
        index=s.index,
    )

    valid_sr60 = roll_sr60.iloc[60:].to_numpy(dtype=float)
    valid_v60 = roll_vol60.iloc[60:].to_numpy(dtype=float)
    end_sr60 = float(df["roll_sharpe_60"].iloc[-1])
    end_v60 = float(df["roll_vol_60"].iloc[-1])
    sr60_pct = float(np.mean(valid_sr60 <= end_sr60)) if len(valid_sr60) else 0.5
    v60_pct = float(np.mean(valid_v60 <= end_v60)) if len(valid_v60) else 0.5

    max_idx = int(np.argmax(cusum))
    watch_days = int(sum(1 for st in status_arr[warmup:] if st == "DRIFT_WATCH"))
    alert_days = int(sum(1 for st in status_arr[warmup:] if st == "DRIFT_ALERT"))

    summary: dict[str, object] = {
        "start_date": str(s.index[0].date()),
        "end_date": str(s.index[-1].date()),
        "obs_days": int(n),
        "end_roll_sharpe_60": end_sr60,
        "end_roll_sharpe_120": float(df["roll_sharpe_120"].iloc[-1]),
        "end_sharpe60_pctile": sr60_pct,
        "end_roll_vol_60": end_v60,
        "end_vol60_pctile": v60_pct,
        "max_cusum": float(cusum[max_idx]),
        "max_cusum_date": str(s.index[max_idx].date()),
        "end_cusum": float(cusum[-1]),
        "watch_days": watch_days,
        "alert_days": alert_days,
        "end_status": status_arr[-1],
    }
    return df, summary


def compute_rolling_cross_track_correlation(
    series_a: pd.Series,
    series_b: pd.Series,
    *,
    pair_name: str,
    window: int = 60,
    warn_abs_corr: float = 0.40,
) -> dict[str, object]:
    """Audit rolling correlation stability & decorrelation drift between two return series."""
    aligned = pd.concat([series_a.rename("a"), series_b.rename("b")], axis=1).dropna().sort_index()
    rc = aligned["a"].rolling(window).corr(aligned["b"]).dropna()
    if rc.empty:
        raise ValueError(f"insufficient overlapping observations for pair={pair_name!r}, window={window}")
    vals = rc.to_numpy(dtype=float)
    end_c = float(vals[-1])
    pct = float(np.mean(vals <= end_c))
    exceed_days = int(np.sum(np.abs(vals) >= warn_abs_corr))
    return {
        "pair_name": pair_name,
        "obs_days": int(len(vals)),
        "mean_corr": float(np.mean(vals)),
        "min_corr": float(np.min(vals)),
        "max_corr": float(np.max(vals)),
        "end_corr": end_c,
        "end_corr_pctile": pct,
        "abs_exceed_days": exceed_days,
        "abs_exceed_rate": float(exceed_days / len(vals)),
        "status": "CORR_WARN" if abs(end_c) >= warn_abs_corr else "DECORRELATED_OK",
    }


def _load_strategy_series(exp_dir: Path, strategy: str, *, is_unix_time: bool = False, skip_warmup: int = 0) -> pd.Series:
    df = pd.read_parquet(verify_experiment_file(exp_dir, "daily.parquet"))
    sub = df[df["strategy"] == strategy].copy()
    if sub.empty:
        raise KeyError(f"strategy {strategy!r} missing from {exp_dir / 'daily.parquet'}")
    if is_unix_time:
        sub["day"] = pd.to_datetime(sub["time"], unit="s", utc=True).dt.tz_localize(None).dt.normalize()
        s = sub.groupby("day")["returns"].apply(lambda x: float(np.prod(1.0 + x.to_numpy(dtype=float)) - 1.0)).sort_index()
    else:
        sub["day"] = pd.to_datetime(sub["date"]).dt.normalize()
        sub = sub.sort_values("day")
        s = pd.Series(sub["returns"].to_numpy(dtype=float), index=pd.DatetimeIndex(sub["day"]))
    if skip_warmup > 0 and len(s) > skip_warmup + 15:
        s = s.iloc[skip_warmup:]
    return s


def run_drift_monitor_study(
    paths: DataPaths | None = None,
    *,
    neutral_exp_dir: Path | None = None,
    equities_exp_dir: Path | None = None,
    robustness_exp_dir: Path | None = None,
    prod_gate_exp_dir: Path | None = None,
) -> Path:
    """Execute sealed TS2 v2.21 cross-track rolling drift & downside CUSUM decay audit."""
    paths = paths or DataPaths()
    neu_dir = neutral_exp_dir or _discover_latest_run_by_version(paths.experiments_root, "ts2_neutral_enhancement_v25")
    eq_dir = equities_exp_dir or _discover_latest_run_by_version(paths.experiments_root, "ts2_equities_flagship_v20")
    rob_dir = robustness_exp_dir or _discover_latest_run_by_version(paths.experiments_root, "ts2_intraday_robustness_v23")
    pg_dir = prod_gate_exp_dir or _discover_latest_run_by_version(paths.experiments_root, "ts2_production_gate_v28")

    protocol = {
        "track": "cross_track_drift_monitor_2_21",
        "warmup_days": 60,
        "allowance_k": 0.25,
        "watch_threshold": 6.0,
        "alert_threshold": 10.0,
        "corr_window": 60,
        "corr_warn_abs": 0.40,
        "parent_neutral_exp": neu_dir.name,
        "parent_equities_exp": eq_dir.name,
        "parent_robustness_exp": rob_dir.name,
        "parent_prod_gate_exp": pg_dir.name,
    }

    with ExperimentRun("ts2_drift_monitor_v221", protocol, paths=paths) as run:
        specs = [
            ("track_a/all4_long", eq_dir, "combo/all4_long", False, 0, 242.0),
            ("track_a/neutral_equal_rf_20m", neu_dir, "neutral/equal_rf_cash", False, 0, 242.0),
            ("track_b/multi_vol_adaptive_1x", rob_dir, "MULTI/4h/vol_adaptive_core/cost_1x", True, 0, 365.0),
            ("cross_track/prod_gate_hrp_1x", pg_dir, "prod_gate/hrp/cost_1x", False, 60, 242.0),
        ]

        drift_rows: list[dict[str, object]] = []
        alert_rows: list[dict[str, object]] = []
        plot_frames: list[pd.DataFrame] = []

        for label, exp_p, strat, is_unix, skip_w, ppy in specs:
            ser = _load_strategy_series(exp_p, strat, is_unix_time=is_unix, skip_warmup=skip_w)
            df_d, summ = compute_causal_cusum_drift(ser, periods_per_year=ppy)
            drift_rows.append(dict(strategy=label, **summ))
            if int(summ["watch_days"]) > 0 or int(summ["alert_days"]) > 0:
                alert_rows.append(
                    dict(
                        strategy=label,
                        peak_date=str(summ["max_cusum_date"]),
                        max_cusum=float(summ["max_cusum"]),
                        watch_days=int(summ["watch_days"]),
                        alert_days=int(summ["alert_days"]),
                        end_status=str(summ["end_status"]),
                    )
                )
            wealth = np.cumprod(1.0 + df_d["returns"].to_numpy(dtype=float))
            pk = np.maximum.accumulate(np.maximum(wealth, 1.0))
            plot_frames.append(
                pd.DataFrame(
                    {
                        "date": df_d.index,
                        "equity": wealth,
                        "returns": df_d["returns"].to_numpy(dtype=float),
                        "drawdown": wealth / pk - 1.0,
                        "cash": np.zeros(len(df_d), dtype=float),
                        "turnover": np.zeros(len(df_d), dtype=float),
                        "costs": np.zeros(len(df_d), dtype=float),
                        "strategy": label,
                    }
                )
            )

        pd.DataFrame(drift_rows).to_csv(run.dir / "drift_summary.csv", index=False)
        if alert_rows:
            pd.DataFrame(alert_rows).to_csv(run.dir / "cusum_alerts.csv", index=False)
        else:
            pd.DataFrame(
                columns=["strategy", "peak_date", "max_cusum", "watch_days", "alert_days", "end_status"]
            ).to_csv(run.dir / "cusum_alerts.csv", index=False)

        # Cross-track 60d rolling correlation drift
        mat_1x, _ = build_production_sleeve_matrices(neu_dir, eq_dir, rob_dir)
        corr_rows = [
            compute_rolling_cross_track_correlation(
                mat_1x["eq_neutral_equal_rf"],
                mat_1x["crypto_multi_vol_adaptive"],
                pair_name="eq_neutral_equal_rf_vs_crypto_multi",
            ),
            compute_rolling_cross_track_correlation(
                mat_1x["eq_asym_overlay"],
                mat_1x["crypto_multi_vol_adaptive"],
                pair_name="eq_asym_overlay_vs_crypto_multi",
            ),
        ]
        pd.DataFrame(corr_rows).to_csv(run.dir / "cross_track_corr_drift.csv", index=False)

        pd.concat(plot_frames, ignore_index=True).to_parquet(run.dir / "daily.parquet", index=False)
        return run.dir


__all__ = [
    "compute_causal_cusum_drift",
    "compute_rolling_cross_track_correlation",
    "run_drift_monitor_study",
]
