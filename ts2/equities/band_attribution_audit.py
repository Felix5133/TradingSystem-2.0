"""Track A cross-cap-band contribution anatomy, diversification & dual-leg hedge attribution (`ts2.cli band-attribution-audit`)."""
from __future__ import annotations

from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun, save_json
from ..config import ALL_BANDS, DataPaths
from ..data.ashare import verify_experiment_file
from ..data.store import CausalStore
from ..risk.production_gate import _discover_latest_run_by_version

BAND_STRATEGY_MAP: dict[str, str] = {b: f"{b}/flagship" for b in ALL_BANDS}


def _summarize_series(r: pd.Series, ann_days: float = 242.0) -> dict[str, float]:
    arr = r.dropna().to_numpy(dtype=float)
    if len(arr) == 0:
        return dict(annual=0.0, vol=0.0, sharpe=0.0, max_dd=0.0, calmar=0.0, cum_ret=0.0)
    wealth = np.cumprod(1.0 + arr)
    cum_ret = float(wealth[-1] - 1.0)
    n_yr = max(len(arr) / float(ann_days), 1e-9)
    annual = float(wealth[-1] ** (1.0 / n_yr) - 1.0) if wealth[-1] > 0.0 else -1.0
    vol = float(np.std(arr, ddof=1) * sqrt(float(ann_days))) if len(arr) > 1 else 0.0
    sharpe = float(np.mean(arr) / np.std(arr, ddof=1) * sqrt(float(ann_days))) if len(arr) > 1 and np.std(arr, ddof=1) > 1e-12 else 0.0
    peaks = np.maximum.accumulate(np.maximum(wealth, 1.0))
    max_dd = float(np.min(wealth / peaks - 1.0))
    calmar = float(annual / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0
    return dict(annual=annual, vol=vol, sharpe=sharpe, max_dd=max_dd, calmar=calmar, cum_ret=cum_ret)


def _mean_pairwise_corr(corr_mat: np.ndarray) -> float:
    k = corr_mat.shape[0]
    if k < 2:
        return 1.0
    vals = []
    for i in range(k):
        for j in range(i + 1, k):
            v = float(corr_mat[i, j])
            if np.isfinite(v):
                vals.append(v)
    return float(np.mean(vals)) if vals else 0.0


def _diversification_metrics(df: pd.DataFrame, weights: np.ndarray | None = None, ann_days: float = 242.0) -> tuple[float, float]:
    cols = list(df.columns)
    k = len(cols)
    if k == 0 or len(df) < 2:
        return 1.0, 0.0
    w = np.full(k, 1.0 / k, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    w = w / np.sum(w)
    cov = df.cov().to_numpy(dtype=float) * float(ann_days)
    cov = np.nan_to_num(cov, nan=0.0)
    indiv_vols = np.sqrt(np.maximum(np.diag(cov), 0.0))
    port_var = float(w @ cov @ w)
    port_vol = sqrt(max(port_var, 0.0))
    dr = float((w @ indiv_vols) / port_vol) if port_vol > 1e-12 else 1.0
    corr = df.corr().to_numpy(dtype=float)
    return dr, _mean_pairwise_corr(corr)


def compute_band_risk_decomposition(
    band_rets: pd.DataFrame,
    weights: dict[str, float] | None = None,
    *,
    window_label: str = "full",
    ann_days: float = 242.0,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compute Euler risk contributions, diversification ratio, and pairwise correlation across cap bands."""
    clean = band_rets.dropna(how="any").sort_index()
    cols = list(clean.columns)
    k = len(cols)
    if k == 0 or len(clean) < 2:
        raise ValueError("band_rets must contain at least 1 column and 2 rows")

    if weights is None:
        w = np.full(k, 1.0 / k, dtype=float)
    else:
        raw_w = np.array([float(weights.get(c, 0.0)) for c in cols], dtype=float)
        if np.sum(raw_w) <= 0.0:
            raise ValueError("weights must sum to a positive value")
        w = raw_w / np.sum(raw_w)

    cov = clean.cov().to_numpy(dtype=float) * float(ann_days)
    cov = np.nan_to_num(cov, nan=0.0)
    corr = clean.corr().to_numpy(dtype=float)
    port_ret = pd.Series(clean.to_numpy(dtype=float) @ w, index=clean.index)
    indiv_vols = np.sqrt(np.maximum(np.diag(cov), 0.0))
    port_var = float(w @ cov @ w)
    port_vol = sqrt(max(port_var, 0.0))
    mrc = (cov @ w) / max(port_vol, 1e-12)
    rc = w * mrc
    rc_sum = float(np.sum(rc))
    rc_pct = (rc / rc_sum) if abs(rc_sum) > 1e-12 else np.full(k, 1.0 / k, dtype=float)

    dr = float((w @ indiv_vols) / port_vol) if port_vol > 1e-12 else 1.0
    mpc = _mean_pairwise_corr(corr)
    eff_n_risk = float(1.0 / np.sum(rc_pct ** 2)) if float(np.sum(rc_pct ** 2)) > 1e-12 else 0.0
    p_stats = _summarize_series(port_ret, ann_days=ann_days)

    rows: list[dict[str, object]] = []
    for i, band in enumerate(cols):
        b_ser = clean[band]
        bs = _summarize_series(b_ser, ann_days=ann_days)
        c_port = float(b_ser.corr(port_ret)) if float(b_ser.std(ddof=1)) > 1e-12 and float(port_ret.std(ddof=1)) > 1e-12 else 1.0
        others = [float(corr[i, j]) for j in range(k) if j != i and np.isfinite(corr[i, j])]
        avg_other = float(np.mean(others)) if others else 1.0
        rows.append(
            dict(
                window=window_label,
                band=str(band),
                weight=float(w[i]),
                annual=bs["annual"],
                vol=bs["vol"],
                sharpe=bs["sharpe"],
                max_dd=bs["max_dd"],
                risk_contrib_pct=float(rc_pct[i]),
                corr_to_portfolio=c_port,
                avg_corr_to_others=avg_other,
                portfolio_diversification_ratio=dr,
                portfolio_mean_pairwise_corr=mpc,
                effective_n_risk=eff_n_risk,
            )
        )

    portfolio_stats: dict[str, float] = {
        "annual": p_stats["annual"],
        "vol": p_stats["vol"],
        "sharpe": p_stats["sharpe"],
        "max_dd": p_stats["max_dd"],
        "calmar": p_stats["calmar"],
        "diversification_ratio": dr,
        "mean_pairwise_corr": mpc,
        "effective_n_risk": eff_n_risk,
    }
    return pd.DataFrame(rows), portfolio_stats


def _split_audit_windows(idx: pd.DatetimeIndex) -> list[tuple[str, pd.DatetimeIndex]]:
    hist = idx[(idx >= "2020-01-01") & (idx <= "2025-12-31")]
    ext = idx[idx >= "2026-01-01"]
    windows: list[tuple[str, pd.DatetimeIndex]] = []
    if len(hist) >= 2:
        windows.append(("history", hist))
    if len(ext) >= 2:
        windows.append(("new", ext))
    if not windows:
        windows.append(("full", idx))
    return windows


def compute_leave_one_band_out(band_rets: pd.DataFrame, *, ann_days: float = 242.0) -> pd.DataFrame:
    """Run Leave-One-Band-Out (LOBO) marginal Sharpe contribution test across windows."""
    clean = band_rets.dropna(how="any").sort_index()
    cols = list(clean.columns)
    rows: list[dict[str, object]] = []
    for win_name, win_idx in _split_audit_windows(clean.index):
        sub = clean.loc[win_idx]
        all_ser = sub.mean(axis=1)
        all_st = _summarize_series(all_ser, ann_days=ann_days)
        rows.append(
            dict(
                window=win_name,
                variant="all4_equal",
                dropped_band="NONE",
                annual=all_st["annual"],
                vol=all_st["vol"],
                sharpe=all_st["sharpe"],
                max_dd=all_st["max_dd"],
                calmar=all_st["calmar"],
                sharpe_retention_vs_all4=1.0,
                marginal_sharpe_delta=0.0,
            )
        )
        for drop_b in cols:
            keep = [c for c in cols if c != drop_b]
            if not keep:
                continue
            lobo_ser = sub[keep].mean(axis=1)
            ls = _summarize_series(lobo_ser, ann_days=ann_days)
            ret_ratio = float(ls["sharpe"] / all_st["sharpe"]) if abs(all_st["sharpe"]) > 1e-12 else 1.0
            rows.append(
                dict(
                    window=win_name,
                    variant=f"lobo_drop_{drop_b}",
                    dropped_band=str(drop_b),
                    annual=ls["annual"],
                    vol=ls["vol"],
                    sharpe=ls["sharpe"],
                    max_dd=ls["max_dd"],
                    calmar=ls["calmar"],
                    sharpe_retention_vs_all4=ret_ratio,
                    marginal_sharpe_delta=float(all_st["sharpe"] - ls["sharpe"]),
                )
            )
    return pd.DataFrame(rows)


def compute_band_calendar_and_regime_breakdown(
    band_rets: pd.DataFrame,
    benchmark_ret: pd.Series,
    *,
    roll_window: int = 60,
    ann_days: float = 242.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-calendar-year attribution and crash-day vs normal-day tail correlation jump."""
    clean = band_rets.dropna(how="any").sort_index()
    cols = list(clean.columns)
    yearly_rows: list[dict[str, object]] = []
    for yr, grp in clean.groupby(clean.index.year):
        if len(grp) < 2:
            continue
        port_y = grp.mean(axis=1)
        ps = _summarize_series(port_y, ann_days=ann_days)
        dr_y, mpc_y = _diversification_metrics(grp, ann_days=ann_days)
        band_cums: dict[str, float] = {}
        row: dict[str, object] = {
            "year": int(yr),
            "obs_days": int(len(grp)),
            "all4_annual": ps["annual"],
            "all4_cum_ret": ps["cum_ret"],
            "all4_sharpe": ps["sharpe"],
            "mean_pairwise_corr": mpc_y,
            "diversification_ratio": dr_y,
        }
        for b in cols:
            bs = _summarize_series(grp[b], ann_days=ann_days)
            band_cums[str(b)] = bs["cum_ret"]
            row[f"cum_{b}"] = bs["cum_ret"]
        abs_tot = sum(abs(v) for v in band_cums.values())
        hhi = sum((abs(v) / abs_tot) ** 2 for v in band_cums.values()) if abs_tot > 1e-12 else 0.0
        best_b = max(band_cums.items(), key=lambda x: x[1])[0]
        worst_b = min(band_cums.items(), key=lambda x: x[1])[0]
        row["best_band"] = best_b
        row["worst_band"] = worst_b
        row["return_contrib_hhi"] = float(hhi)
        yearly_rows.append(row)

    yearly_df = pd.DataFrame(yearly_rows)

    # Align with benchmark for tail correlation jump
    bmk = benchmark_ret.dropna().sort_index()
    common = clean.index.intersection(bmk.index)
    aligned = clean.loc[common]
    bmk_a = bmk.loc[common]
    q10 = float(bmk_a.quantile(0.10)) if len(bmk_a) else 0.0
    crash_mask = bmk_a <= q10
    norm_mask = ~crash_mask

    dr_full, mpc_full = _diversification_metrics(aligned, ann_days=ann_days)
    dr_norm, mpc_norm = _diversification_metrics(aligned.loc[norm_mask], ann_days=ann_days)
    dr_crash, mpc_crash = _diversification_metrics(aligned.loc[crash_mask], ann_days=ann_days)
    tail_jump = float(mpc_crash - mpc_norm)

    # Rolling average pairwise correlation
    roll_vals: list[float] = []
    roll_dates: list[pd.Timestamp] = []
    if len(aligned) >= roll_window and len(cols) >= 2:
        for i in range(roll_window - 1, len(aligned)):
            win_df = aligned.iloc[i - roll_window + 1 : i + 1]
            c_mat = win_df.corr().to_numpy(dtype=float)
            roll_vals.append(_mean_pairwise_corr(c_mat))
            roll_dates.append(aligned.index[i])
    roll_arr = np.asarray(roll_vals, dtype=float) if roll_vals else np.array([mpc_full], dtype=float)
    max_i = int(np.argmax(roll_arr))
    max_dt = str(roll_dates[max_i].date()) if roll_dates else str(aligned.index[-1].date())

    tail_rows = [
        dict(
            regime="full_sample",
            obs_days=int(len(aligned)),
            mean_pairwise_corr=mpc_full,
            diversification_ratio=dr_full,
            tail_corr_jump=0.0,
            roll60_mean=float(np.mean(roll_arr)),
            roll60_p90=float(np.quantile(roll_arr, 0.90)),
            roll60_max=float(roll_arr[max_i]),
            roll60_max_date=max_dt,
            roll60_end=float(roll_arr[-1]),
        ),
        dict(
            regime="normal_90pct_days",
            obs_days=int(norm_mask.sum()),
            mean_pairwise_corr=mpc_norm,
            diversification_ratio=dr_norm,
            tail_corr_jump=0.0,
            roll60_mean=float("nan"),
            roll60_p90=float("nan"),
            roll60_max=float("nan"),
            roll60_max_date="",
            roll60_end=float("nan"),
        ),
        dict(
            regime="crash_worst_10pct_days",
            obs_days=int(crash_mask.sum()),
            mean_pairwise_corr=mpc_crash,
            diversification_ratio=dr_crash,
            tail_corr_jump=tail_jump,
            roll60_mean=float("nan"),
            roll60_p90=float("nan"),
            roll60_max=float("nan"),
            roll60_max_date="",
            roll60_end=float("nan"),
        ),
    ]
    return yearly_df, pd.DataFrame(tail_rows)


def compute_dual_leg_hedge_attribution(
    band_rets: pd.DataFrame,
    im_ret: pd.Series,
    ic_ret: pd.Series,
    dynamic_weights: pd.DataFrame | None = None,
    *,
    ann_days: float = 242.0,
) -> pd.DataFrame:
    """Attribute each cap band and SM/ML leg excess return vs its paired futures index (IM/IC)."""
    clean = band_rets.dropna(how="any").sort_index()
    common = clean.index.intersection(im_ret.index).intersection(ic_ret.index)
    b_a = clean.loc[common]
    im_a = im_ret.loc[common].astype(float)
    ic_a = ic_ret.loc[common].astype(float)

    legs: list[tuple[str, pd.Series, str, pd.Series]] = []
    for b in ("20-50", "50-100"):
        if b in b_a.columns:
            legs.append((b, b_a[b], "IM_000852", im_a))
    if "20-50" in b_a.columns and "50-100" in b_a.columns:
        legs.append(("sm_leg", 0.5 * (b_a["20-50"] + b_a["50-100"]), "IM_000852", im_a))
    for b in ("100-200", "200-500"):
        if b in b_a.columns:
            legs.append((b, b_a[b], "IC_000905", ic_a))
    if "100-200" in b_a.columns and "200-500" in b_a.columns:
        legs.append(("ml_leg", 0.5 * (b_a["100-200"] + b_a["200-500"]), "IC_000905", ic_a))

    dw_aligned: pd.DataFrame | None = None
    if dynamic_weights is not None and not dynamic_weights.empty:
        dw = dynamic_weights.copy()
        if "date" in dw.columns:
            dw["date"] = pd.to_datetime(dw["date"]).dt.normalize()
            dw = dw.set_index("date")
        dw_aligned = dw.reindex(common)

    rows: list[dict[str, object]] = []
    for win_name, win_idx in _split_audit_windows(common):
        label = "2020_2025" if win_name == "history" else ("2026_ext" if win_name == "new" else win_name)
        for leg_name, long_s, idx_name, idx_s in legs:
            ls = long_s.loc[win_idx]
            ix = idx_s.loc[win_idx]
            ex = ls - ix
            st_l = _summarize_series(ls, ann_days=ann_days)
            st_i = _summarize_series(ix, ann_days=ann_days)
            st_e = _summarize_series(ex, ann_days=ann_days)
            var_i = float(np.var(ix.to_numpy(dtype=float), ddof=1)) if len(ix) > 1 else 0.0
            beta = float(np.cov(ls.to_numpy(dtype=float), ix.to_numpy(dtype=float), ddof=1)[0, 1] / var_i) if var_i > 1e-12 else 0.0
            mean_dw = float("nan")
            if dw_aligned is not None:
                if leg_name in dw_aligned.columns:
                    mean_dw = float(dw_aligned.loc[win_idx, leg_name].dropna().mean())
                elif leg_name == "sm_leg" and {"20-50", "50-100"}.issubset(dw_aligned.columns):
                    mean_dw = float((dw_aligned.loc[win_idx, "20-50"] + dw_aligned.loc[win_idx, "50-100"]).dropna().mean())
                elif leg_name == "ml_leg" and {"100-200", "200-500"}.issubset(dw_aligned.columns):
                    mean_dw = float((dw_aligned.loc[win_idx, "100-200"] + dw_aligned.loc[win_idx, "200-500"]).dropna().mean())
            rows.append(
                dict(
                    window=label,
                    leg=leg_name,
                    benchmark=idx_name,
                    long_annual=st_l["annual"],
                    bench_annual=st_i["annual"],
                    excess_annual=st_e["annual"],
                    excess_vol=st_e["vol"],
                    excess_ir=st_e["sharpe"],
                    excess_max_dd=st_e["max_dd"],
                    ols_beta=beta,
                    mean_dyn_weight=mean_dw,
                )
            )
    return pd.DataFrame(rows)


def _long_daily_df(series_map: dict[str, pd.Series]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for name, rets in series_map.items():
        s = rets.fillna(0.0).astype(float).sort_index()
        eq = (1.0 + s).cumprod()
        dd = eq / eq.cummax().clip(lower=1.0) - 1.0
        frames.append(
            pd.DataFrame(
                {
                    "date": s.index,
                    "equity": eq.to_numpy(dtype=float),
                    "returns": s.to_numpy(dtype=float),
                    "drawdown": dd.to_numpy(dtype=float),
                    "strategy": name,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def run_band_attribution_audit_study(
    paths: DataPaths | None = None,
    *,
    equities_exp_dir: Path | None = None,
    neutral_exp_dir: Path | None = None,
) -> Path:
    """Execute sealed TS2 v2.24 Track A cross-cap-band attribution & diversification audit."""
    store = CausalStore(paths)
    ds = store.load_ashare()
    im_ret = ds.indices["000852"]["close"].astype(float).pct_change(fill_method=None).fillna(0.0)
    ic_ret = ds.indices["000905"]["close"].astype(float).pct_change(fill_method=None).fillna(0.0)
    hs300_ret = ds.indices["000300"]["close"].astype(float).pct_change(fill_method=None).fillna(0.0)
    im_ret.index = pd.to_datetime(im_ret.index).normalize()
    ic_ret.index = pd.to_datetime(ic_ret.index).normalize()
    hs300_ret.index = pd.to_datetime(hs300_ret.index).normalize()

    eq_dir = equities_exp_dir or _discover_latest_run_by_version(store.paths.experiments_root, "ts2_equities_flagship_v20")
    ne_dir = neutral_exp_dir
    if ne_dir is None:
        try:
            ne_dir = _discover_latest_run_by_version(store.paths.experiments_root, "ts2_neutral_enhancement_v25")
        except FileNotFoundError:
            ne_dir = None

    protocol: dict[str, object] = {
        "track": "equities_band_attribution_2_24",
        "equities_exp_id": eq_dir.name,
        "neutral_exp_id": ne_dir.name if ne_dir is not None else None,
        "bands": list(ALL_BANDS),
    }

    with ExperimentRun("ts2_band_attribution_v224", protocol, paths=store.paths) as run:
        eq_daily = pd.read_parquet(verify_experiment_file(eq_dir, "daily.parquet"))
        eq_daily["date"] = pd.to_datetime(eq_daily["date"]).dt.normalize()
        piv = eq_daily.pivot(index="date", columns="strategy", values="returns").sort_index()
        missing = [BAND_STRATEGY_MAP[b] for b in ALL_BANDS if BAND_STRATEGY_MAP[b] not in piv.columns]
        if missing:
            raise ValueError(f"missing band strategies in {eq_dir}: {missing}")
        band_rets = piv[[BAND_STRATEGY_MAP[b] for b in ALL_BANDS]].copy()
        band_rets.columns = list(ALL_BANDS)
        band_rets = band_rets.dropna(how="any")

        dyn_weights: pd.DataFrame | None = None
        if ne_dir is not None and (ne_dir / "band_dynamic_weights.csv").exists():
            dyn_weights = pd.read_csv(verify_experiment_file(ne_dir, "band_dynamic_weights.csv"))

        decomp_frames: list[pd.DataFrame] = []
        win_stats: dict[str, dict[str, float]] = {}
        for win_name, win_idx in _split_audit_windows(band_rets.index):
            df_w, st_w = compute_band_risk_decomposition(band_rets.loc[win_idx], window_label=win_name)
            decomp_frames.append(df_w)
            win_stats[win_name] = st_w
        df_full, st_full = compute_band_risk_decomposition(band_rets, window_label="full")
        decomp_frames.append(df_full)
        win_stats["full"] = st_full
        decomp_df = pd.concat(decomp_frames, ignore_index=True)

        lobo_df = compute_leave_one_band_out(band_rets)
        yearly_df, tail_df = compute_band_calendar_and_regime_breakdown(band_rets, hs300_ret)
        dual_df = compute_dual_leg_hedge_attribution(band_rets, im_ret, ic_ret, dynamic_weights=dyn_weights)

        series_map: dict[str, pd.Series] = {"all4_equal": band_rets.mean(axis=1)}
        for b in ALL_BANDS:
            series_map[f"band_{b}"] = band_rets[b]
        common_idx = band_rets.index.intersection(im_ret.index).intersection(ic_ret.index)
        series_map["sm_excess_im"] = 0.5 * (band_rets.loc[common_idx, "20-50"] + band_rets.loc[common_idx, "50-100"]) - im_ret.loc[common_idx]
        series_map["ml_excess_ic"] = 0.5 * (band_rets.loc[common_idx, "100-200"] + band_rets.loc[common_idx, "200-500"]) - ic_ret.loc[common_idx]
        daily_out = _long_daily_df(series_map)

        hist_lobo = lobo_df[(lobo_df["window"] == "history") & (lobo_df["dropped_band"] != "NONE")]
        min_lobo_ret = float(hist_lobo["sharpe_retention_vs_all4"].min()) if not hist_lobo.empty else 0.0
        crash_row = tail_df[tail_df["regime"] == "crash_worst_10pct_days"].iloc[0]

        daily_out.to_parquet(run.dir / "daily.parquet", index=False)
        decomp_df.to_csv(run.dir / "band_risk_decomposition.csv", index=False)
        lobo_df.to_csv(run.dir / "lobo_band_impact.csv", index=False)
        yearly_df.to_csv(run.dir / "band_yearly_attribution.csv", index=False)
        tail_df.to_csv(run.dir / "band_tail_correlation.csv", index=False)
        dual_df.to_csv(run.dir / "dual_leg_hedge_attribution.csv", index=False)
        save_json(
            run.dir / "tests.json",
            {
                "equities_exp_id": eq_dir.name,
                "neutral_exp_id": ne_dir.name if ne_dir is not None else None,
                "history_diversification_ratio": win_stats.get("history", st_full)["diversification_ratio"],
                "history_mean_pairwise_corr": win_stats.get("history", st_full)["mean_pairwise_corr"],
                "history_effective_n_risk": win_stats.get("history", st_full)["effective_n_risk"],
                "history_lobo_min_sharpe_retention": min_lobo_ret,
                "crash_mean_pairwise_corr": float(crash_row["mean_pairwise_corr"]),
                "tail_corr_jump": float(crash_row["tail_corr_jump"]),
            },
        )
        return run.dir
