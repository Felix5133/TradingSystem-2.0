"""A-share multi-horizon factor decay (half-life) & calendar-year RankIC stability audit (`ts2.cli factor-decay-audit`).

Evaluates TS2's retained Tier-1 orthogonal factors and composite flagship scores across:
- Four strictly causal forward holding horizons: `1m`, `2m`, `3m`, `6m`
- Overlap-aware Newey-West HAC t-statistics (`lags = max(h, 3)`) preventing Hansen-Hodrick underestimation
- Calendar-year `2020..2026` 1m Spearman RankIC, IC win-rate, and Top-20% minus Bottom-20% equal-weight spread
- Monthly long-short equity curves stored in `daily.parquet` for independent verification & SVG charting.
"""
from __future__ import annotations

from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun, save_json
from ..audit.stats import evaluate_matrix, hac_se
from ..config import ALL_BANDS, DataPaths
from ..data.store import CausalStore
from .factors import build_ts2_equity_panel

DECAY_FACTORS: tuple[str, ...] = (
    "f_ivol",
    "f_parkinson",
    "f_lowvol_blend",
    "f_upper_shadow_ortho",
    "f_quality_clean",
    "f_value_ep",
    "f_value_bp",
    "f_value_blend",
    "f_roe_stability",
    "ts2_small_def3",
    "ts2_ortho_mid",
    "ts2_ortho_large",
)

DECAY_HORIZONS: tuple[int, ...] = (1, 2, 3, 6)

CORE_LS_FACTORS: tuple[str, ...] = (
    "ts2_small_def3",
    "ts2_ortho_mid",
    "ts2_ortho_large",
    "f_lowvol_blend",
    "f_quality_clean",
    "f_value_ep",
)


def compute_forward_horizon_returns(
    warmup_adj: pd.DataFrame,
    signal_dates: pd.DatetimeIndex,
    horizons: tuple[int, ...] = DECAY_HORIZONS,
) -> dict[int, pd.DataFrame]:
    """Compute strictly causal forward `h`-month adjusted close-to-close returns for each signal month-end.

    Truncates naturally near the end of the archive where `k + h >= len(signal_dates)`.
    """
    sig_idx = pd.DatetimeIndex(signal_dates).sort_values()
    result: dict[int, pd.DataFrame] = {}
    for h in sorted(int(x) for x in horizons):
        if h <= 0:
            raise ValueError(f"horizon must be positive, got {h}")
        frames: list[pd.DataFrame] = []
        for k in range(len(sig_idx) - h):
            dt_start = sig_idx[k]
            dt_end = sig_idx[k + h]
            if dt_start not in warmup_adj.index or dt_end not in warmup_adj.index:
                continue
            p0 = warmup_adj.loc[dt_start]
            p1 = warmup_adj.loc[dt_end]
            valid = p0.notna() & p1.notna() & (p0 > 0.0) & (p1 > 0.0)
            if not valid.any():
                continue
            fwd = (p1.loc[valid] / p0.loc[valid] - 1.0).astype(float)
            frames.append(
                pd.DataFrame(
                    {
                        "date": dt_start,
                        "code": fwd.index.astype(str),
                        "fwd_ret": fwd.to_numpy(dtype=float),
                    }
                )
            )
        if frames:
            out_h = pd.concat(frames, ignore_index=True).sort_values(["date", "code"]).reset_index(drop=True)
        else:
            out_h = pd.DataFrame(columns=["date", "code", "fwd_ret"])
        result[h] = out_h
    return result


def _monthly_spearman_ic(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 30:
        return float("nan")
    rx = pd.Series(x[mask]).rank(method="average").to_numpy(dtype=float)
    ry = pd.Series(y[mask]).rank(method="average").to_numpy(dtype=float)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom <= 1e-12:
        return float("nan")
    return float(np.sum(rx * ry) / denom)


def _monthly_top_minus_bot(x: np.ndarray, y: np.ndarray, q: float = 0.20) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    xv = x[mask]
    yv = y[mask]
    n = len(xv)
    if n < 30:
        return float("nan")
    k = max(5, int(n * q))
    order = np.argsort(xv, kind="mergesort")
    bot_ret = float(np.mean(yv[order[:k]]))
    top_ret = float(np.mean(yv[order[-k:]]))
    return top_ret - bot_ret


def _summarize_ic_series(ic_ser: pd.Series, horizon: int) -> dict[str, float]:
    vals = ic_ser.dropna().to_numpy(dtype=float)
    n = len(vals)
    if n < 3:
        return dict(n_months=float(n), mean_ic=float("nan"), ic_std=float("nan"), icir=float("nan"), hac_t=float("nan"), ic_win_rate=float("nan"))
    m_ic = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1))
    icir = float(m_ic / sd) if sd > 1e-12 else 0.0
    se = float(hac_se(vals, lags=max(int(horizon), 3)))
    hac_t = float(m_ic / se) if (np.isfinite(se) and se > 1e-12) else 0.0
    win_rate = float(np.mean(vals > 0.0))
    return dict(
        n_months=float(n),
        mean_ic=m_ic,
        ic_std=sd,
        icir=icir,
        hac_t=hac_t,
        ic_win_rate=win_rate,
    )


def compute_factor_decay_and_yearly_ic(
    scored: pd.DataFrame,
    fwd_by_horizon: dict[int, pd.DataFrame],
    factors: tuple[str, ...] = DECAY_FACTORS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute multi-horizon RankIC decay, calendar-year 1m IC/LS spread, and core monthly LS equity curves."""
    avail_factors = [f for f in factors if f in scored.columns]
    if not avail_factors:
        raise ValueError("none of the requested decay factors exist in scored panel")

    decay_rows: list[dict[str, object]] = []
    yearly_rows: list[dict[str, object]] = []
    ls_frames: list[pd.DataFrame] = []

    work_scored = scored[["date", "code", *avail_factors]].copy()
    work_scored["date"] = pd.to_datetime(work_scored["date"]).dt.normalize().astype("datetime64[ns]")
    work_scored["code"] = work_scored["code"].astype(str)

    # Pre-merge per horizon once
    merged_by_h: dict[int, pd.DataFrame] = {}
    for h in sorted(fwd_by_horizon.keys()):
        f_df = fwd_by_horizon[h]
        if f_df.empty:
            continue
        f_clean = f_df.copy()
        f_clean["date"] = pd.to_datetime(f_clean["date"]).dt.normalize().astype("datetime64[ns]")
        f_clean["code"] = f_clean["code"].astype(str)
        merged_by_h[h] = work_scored.merge(f_clean, on=["date", "code"], how="inner")

    for fac in avail_factors:
        base_ic_mean: dict[str, float] = {}
        for h in sorted(merged_by_h.keys()):
            mdf = merged_by_h[h]
            ic_by_dt: dict[pd.Timestamp, float] = {}
            ls_by_dt: dict[pd.Timestamp, float] = {}
            for dt_val, grp in mdf.groupby("date", sort=True):
                x = grp[fac].to_numpy(dtype=float)
                y = grp["fwd_ret"].to_numpy(dtype=float)
                ic_by_dt[pd.Timestamp(dt_val)] = _monthly_spearman_ic(x, y)
                if h == 1:
                    ls_by_dt[pd.Timestamp(dt_val)] = _monthly_top_minus_bot(x, y, q=0.20)

            ic_ser = pd.Series(ic_by_dt, dtype=float).sort_index()
            for win_name, win_ser in (
                ("2020_2025", ic_ser.loc[:"2025-12-31"]),
                ("2020_2026", ic_ser),
            ):
                st = _summarize_ic_series(win_ser, h)
                if h == 1:
                    base_ic_mean[win_name] = st["mean_ic"]
                b_m = base_ic_mean.get(win_name, float("nan"))
                decay_ratio = (
                    float(st["mean_ic"] / b_m)
                    if (np.isfinite(b_m) and abs(b_m) > 1e-6 and np.isfinite(st["mean_ic"]))
                    else float("nan")
                )
                decay_rows.append(
                    dict(
                        factor=fac,
                        window=win_name,
                        horizon_months=int(h),
                        n_months=int(st["n_months"]),
                        mean_ic=st["mean_ic"],
                        ic_std=st["ic_std"],
                        icir=st["icir"],
                        hac_t=st["hac_t"],
                        ic_win_rate=st["ic_win_rate"],
                        decay_ratio_vs_1m=decay_ratio,
                    )
                )

            if h == 1:
                ls_ser = pd.Series(ls_by_dt, dtype=float).sort_index().dropna()
                ic_clean = ic_ser.dropna()
                for yr in sorted(ic_clean.index.year.unique()):
                    ic_yr = ic_clean[ic_clean.index.year == yr]
                    ls_yr = ls_ser[ls_ser.index.year == yr]
                    yearly_rows.append(
                        dict(
                            factor=fac,
                            year=int(yr),
                            n_months=int(len(ic_yr)),
                            mean_ic_1m=float(ic_yr.mean()),
                            ic_win_rate_1m=float((ic_yr > 0.0).mean()),
                            top_minus_bot_monthly_ret=float(ls_yr.mean()) if len(ls_yr) > 0 else float("nan"),
                        )
                    )

                if fac in CORE_LS_FACTORS and not ls_ser.empty:
                    r_arr = ls_ser.clip(lower=-0.95).to_numpy(dtype=float)
                    eq = np.cumprod(1.0 + r_arr)
                    pk = np.maximum.accumulate(np.maximum(eq, 1.0))
                    dd = eq / pk - 1.0
                    ls_frames.append(
                        pd.DataFrame(
                            {
                                "date": ls_ser.index,
                                "equity": eq,
                                "returns": r_arr,
                                "drawdown": dd,
                                "cash": eq,
                                "turnover": 0.0,
                                "costs": 0.0,
                                "strategy": f"ls_1m/{fac}",
                            }
                        )
                    )

    decay_df = pd.DataFrame(decay_rows)
    yearly_df = pd.DataFrame(yearly_rows)
    monthly_ls_df = pd.concat(ls_frames, ignore_index=True) if ls_frames else pd.DataFrame(
        columns=["date", "equity", "returns", "drawdown", "cash", "turnover", "costs", "strategy"]
    )
    return decay_df, yearly_df, monthly_ls_df


def run_factor_decay_audit_study(paths: DataPaths | None = None) -> Path:
    """Run sealed TS2 v2.11 multi-horizon factor decay & calendar-year RankIC stability audit."""
    store = CausalStore(paths)
    ds = store.load_ashare()
    ends = ds.calendar[~ds.calendar.to_period("M").duplicated(keep="last")]
    monthly_signals = ends[:-1]

    protocol = {
        "track": "equities_factor_decay_2_11",
        "factors": list(DECAY_FACTORS),
        "horizons_months": list(DECAY_HORIZONS),
        "signal_months": int(len(monthly_signals)),
        "window_start": str(monthly_signals[0].date()),
        "window_end": str(ends[-1].date()),
    }

    with ExperimentRun("ts2_factor_decay_v211", protocol, paths=store.paths) as run:
        _, scored = build_ts2_equity_panel(store, monthly_signals, bands=ALL_BANDS)
        fwd_by_h = compute_forward_horizon_returns(ds.warmup_adj, ends, horizons=DECAY_HORIZONS)
        decay_df, yearly_df, monthly_ls_df = compute_factor_decay_and_yearly_ic(scored, fwd_by_h, factors=DECAY_FACTORS)

        decay_df.to_csv(run.dir / "factor_decay_horizons.csv", index=False)
        yearly_df.to_csv(run.dir / "factor_ic_by_year.csv", index=False)
        monthly_ls_df.to_parquet(run.dir / "daily.parquet", index=False)

        if not monthly_ls_df.empty:
            piv = monthly_ls_df.pivot(index="date", columns="strategy", values="returns").dropna()
            keys = sorted(piv.columns)
            if keys and len(piv) >= 24:
                mat = np.column_stack([piv[k].to_numpy(dtype=float) for k in keys])
                inf = evaluate_matrix(mat)
                inf["names"] = keys
                save_json(run.dir / "tests.json", inf)
                mt_rows = [
                    dict(
                        strategy=nm,
                        mean_month_return=doc["mean"],
                        sharpe_month=doc["sharpe_per_period"],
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
    "CORE_LS_FACTORS",
    "DECAY_FACTORS",
    "DECAY_HORIZONS",
    "compute_factor_decay_and_yearly_ic",
    "compute_forward_horizon_returns",
    "run_factor_decay_audit_study",
]
