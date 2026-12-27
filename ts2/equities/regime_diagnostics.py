"""A-share causal macro/style/volatility regime conditioning & 2026 CH-3 style decoupling audit (`ts2.cli regime-diagnostics`).

Strictly causal: day-`t` regime labels are computed exclusively from `t-1` and earlier index closes
(`.shift(1)` after rolling calculations). For the 2026.01-09 viewed extension (9 months < 12),
we freeze the 2020-2025 main-sample CH-3 betas (`mktrf / SMB / VMG`) and decompose realized excess
returns via the exact additive identity:
`actual_excess_mean_m == beta_mkt * mean(mktrf) + beta_smb * mean(SMB) + beta_vmg * mean(VMG) + residual_alpha_m`.
"""
from __future__ import annotations

from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun
from ..audit.stats import ch3_regression
from ..config import ALL_BANDS, DataPaths
from ..data.ashare import verify_experiment_file
from ..data.store import CausalStore
from ..desk.portal import discover_audited_runs
from .factor_decay import (
    _monthly_spearman_ic,
    _monthly_top_minus_bot,
    compute_forward_horizon_returns,
)
from .factors import build_ts2_equity_panel

REGIME_STRATEGIES: tuple[str, ...] = (
    "combo/all4_long",
    "overlay/all4_asym_downvol",
    "hedged/all4_dual_ic_im",
    "neutral/equal_rf_cash",
    "neutral/inv_resid_downvol_rf_cash",
    "50-100/flagship",
)

REGIME_FACTORS: tuple[str, ...] = (
    "ts2_ortho_mid",
    "ts2_small_def3",
    "ts2_ortho_large",
    "f_lowvol_blend",
    "f_quality_clean",
    "f_value_ep",
    "f_roe_stability",
    "f_upper_shadow_ortho",
)


def classify_daily_causal_regimes(indices: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Classify every trading session using strictly lagged (`t-1` and earlier) index indicators."""
    for code in ("000300", "000852"):
        if code not in indices:
            raise ValueError(f"missing required index {code!r} for causal regime classification")

    s300 = indices["000300"]["close"].astype(float).sort_index()
    s1000 = indices["000852"]["close"].astype(float).sort_index()
    common_idx = s300.index.intersection(s1000.index)
    if len(common_idx) < 2:
        raise ValueError("insufficient aligned index dates between 000300 and 000852")
    s300 = s300.loc[common_idx]
    s1000 = s1000.loc[common_idx]

    hs300_ret = s300.pct_change(fill_method=None)
    ret60_300 = s300 / s300.shift(60) - 1.0
    ret60_1000 = s1000 / s1000.shift(60) - 1.0
    ma60_300 = s300.rolling(60, min_periods=60).mean()
    vol20_300 = hs300_ret.rolling(20, min_periods=20).std(ddof=1) * sqrt(252.0)
    vol_med252 = vol20_300.rolling(252, min_periods=60).median()

    # Strictly lag all conditioning variables by 1 session so day `t` never sees day `t` close
    lag_close = s300.shift(1)
    lag_ma60 = ma60_300.shift(1)
    lag_ret60 = ret60_300.shift(1)
    lag_spread60 = (ret60_1000 - ret60_300).shift(1)
    lag_vol20 = vol20_300.shift(1)
    lag_vol_med = vol_med252.shift(1)

    trend = np.where(
        (lag_close > lag_ma60) & (lag_ret60 >= 0.03),
        "bull",
        np.where((lag_close < lag_ma60) & (lag_ret60 <= -0.03), "bear", "sideways"),
    )
    style = np.where(
        lag_spread60 >= 0.03,
        "small_tailwind",
        np.where(lag_spread60 <= -0.03, "large_tailwind", "style_balanced"),
    )
    vol_reg = np.where(
        lag_vol20.notna() & lag_vol_med.notna() & (lag_vol20 > lag_vol_med),
        "high_vol",
        "low_vol",
    )

    out = pd.DataFrame(
        {
            "hs300_ret": hs300_ret.astype(float),
            "lag_hs300_ret60": lag_ret60.astype(float),
            "lag_style_spread60": lag_spread60.astype(float),
            "lag_vol20_ann": lag_vol20.astype(float),
            "trend_regime": trend,
            "style_regime": style,
            "vol_regime": vol_reg,
        },
        index=common_idx,
    )
    out.index.name = "date"
    return out


def compute_strategy_regime_matrix(
    strategy_returns: pd.DataFrame,
    regimes: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate strategy performance across `(window, regime_axis, regime_label)` cells."""
    sr_df = strategy_returns.copy()
    sr_df.index = pd.to_datetime(sr_df.index).normalize()
    rg_df = regimes.copy()
    rg_df.index = pd.to_datetime(rg_df.index).normalize()

    common_idx = sr_df.index.intersection(rg_df.index).sort_values()
    if common_idx.empty:
        raise ValueError("no overlapping dates between strategy_returns and regimes")
    sr_aligned = sr_df.loc[common_idx]
    rg_aligned = rg_df.loc[common_idx]

    windows = [
        ("2020_2025", common_idx <= pd.Timestamp("2025-12-31")),
        ("2026_01_09", common_idx >= pd.Timestamp("2026-01-01")),
        ("2020_2026", np.ones(len(common_idx), dtype=bool)),
    ]
    axes = ("trend_regime", "style_regime", "vol_regime")

    rows: list[dict[str, object]] = []
    for win_name, win_mask in windows:
        w_dates = common_idx[win_mask]
        if len(w_dates) == 0:
            continue
        for axis in axes:
            labels = rg_aligned.loc[w_dates, axis].astype(str)
            for lbl in sorted(labels.unique()):
                sub_dates = w_dates[labels.to_numpy() == lbl]
                if len(sub_dates) == 0:
                    continue
                bench_r = rg_aligned.loc[sub_dates, "hs300_ret"].fillna(0.0).to_numpy(dtype=float)
                bench_mean_ann = float(np.mean(bench_r) * 242.0)
                for strat in sr_aligned.columns:
                    vals = sr_aligned.loc[sub_dates, strat].dropna().to_numpy(dtype=float)
                    if len(vals) == 0:
                        continue
                    cum_ret = float(np.prod(1.0 + vals) - 1.0)
                    mean_day = float(np.mean(vals))
                    ann_ret = mean_day * 242.0
                    sd_day = float(np.std(vals, ddof=1)) if len(vals) >= 2 else 0.0
                    ann_vol = sd_day * sqrt(242.0)
                    sharpe = float(mean_day / sd_day * sqrt(242.0)) if sd_day > 1e-12 else 0.0
                    win_rate = float(np.mean(vals > 0.0))
                    rows.append(
                        dict(
                            window=win_name,
                            regime_axis=axis,
                            regime_label=lbl,
                            strategy=str(strat),
                            n_days=int(len(vals)),
                            cum_return=cum_ret,
                            ann_return=ann_ret,
                            ann_vol=ann_vol,
                            sharpe_ann=sharpe,
                            daily_win_rate=win_rate,
                            excess_vs_hs300_ann=ann_ret - bench_mean_ann,
                        )
                    )
    return pd.DataFrame(rows)


def compute_ch3_style_decoupling(
    strategy_returns: pd.DataFrame,
    ch3: pd.DataFrame,
) -> pd.DataFrame:
    """Freeze 2020-2025 main-sample CH-3 betas and decompose 2020-2025 / 2026.01-09 / full excess returns."""
    sr_df = strategy_returns.copy()
    sr_df.index = pd.to_datetime(sr_df.index).normalize()
    monthly_ret = (1.0 + sr_df).groupby(sr_df.index.to_period("M")).prod() - 1.0

    fac = ch3.copy()
    fac.index = pd.to_datetime(fac.index).to_period("M")

    rows: list[dict[str, object]] = []
    for strat in monthly_ret.columns:
        ser_m = monthly_ret[strat].dropna()
        common_p = ser_m.index.intersection(fac.index).sort_values()
        if len(common_p) < 12:
            continue
        hist_p = common_p[common_p <= pd.Period("2025-12", freq="M")]
        if len(hist_p) < 12:
            continue

        # Run HAC CH-3 regression ONLY on the >=12m main sample and freeze betas
        reg_idx = hist_p.to_timestamp(how="end").normalize()
        reg_ser = pd.Series(ser_m.loc[hist_p].to_numpy(dtype=float), index=reg_idx)
        reg_res = ch3_regression(reg_ser, ch3)

        b_mkt = float(reg_res["beta_mkt"])
        b_smb = float(reg_res["beta_smb"])
        b_vmg = float(reg_res["beta_vmg"])
        alpha_hist_m = float(reg_res["alpha_month"])
        alpha_hist_t = float(reg_res["alpha_t"])
        r2_hist = float(reg_res["r_squared"])

        windows = [
            ("2020_2025", hist_p),
            ("2026_01_09", common_p[common_p >= pd.Period("2026-01", freq="M")]),
            ("2020_2026", common_p),
        ]
        for win_name, p_idx in windows:
            if len(p_idx) == 0:
                continue
            r_w = ser_m.loc[p_idx].to_numpy(dtype=float)
            f_w = fac.loc[p_idx]
            rf_w = f_w["rf_mon"].to_numpy(dtype=float)
            mkt_w = f_w["mktrf"].to_numpy(dtype=float)
            smb_w = f_w["SMB"].to_numpy(dtype=float)
            vmg_w = f_w["VMG"].to_numpy(dtype=float)

            actual_excess_m = float(np.mean(r_w - rf_w))
            mean_mkt_m = float(np.mean(mkt_w))
            mean_smb_m = float(np.mean(smb_w))
            mean_vmg_m = float(np.mean(vmg_w))

            mkt_contrib_m = b_mkt * mean_mkt_m
            smb_contrib_m = b_smb * mean_smb_m
            vmg_contrib_m = b_vmg * mean_vmg_m
            factor_explained_m = mkt_contrib_m + smb_contrib_m + vmg_contrib_m
            residual_alpha_m = actual_excess_m - factor_explained_m

            rows.append(
                dict(
                    strategy=str(strat),
                    window=win_name,
                    n_months=int(len(p_idx)),
                    beta_mkt_hist=b_mkt,
                    beta_smb_hist=b_smb,
                    beta_vmg_hist=b_vmg,
                    alpha_month_hist=alpha_hist_m,
                    alpha_t_hist=alpha_hist_t,
                    r_squared_hist=r2_hist,
                    actual_excess_mean_m=actual_excess_m,
                    mkt_contrib_m=mkt_contrib_m,
                    smb_contrib_m=smb_contrib_m,
                    vmg_contrib_m=vmg_contrib_m,
                    factor_explained_m=factor_explained_m,
                    residual_alpha_m=residual_alpha_m,
                    residual_alpha_ann=residual_alpha_m * 12.0,
                    mean_mktrf_m=mean_mkt_m,
                    mean_smb_m=mean_smb_m,
                    mean_vmg_m=mean_vmg_m,
                    cum_actual_ret=float(np.prod(1.0 + r_w) - 1.0),
                    cum_smb=float(np.prod(1.0 + smb_w) - 1.0),
                    cum_vmg=float(np.prod(1.0 + vmg_w) - 1.0),
                )
            )
    return pd.DataFrame(rows)


def compute_factor_regime_ic(
    scored: pd.DataFrame,
    fwd_1m: pd.DataFrame,
    regimes: pd.DataFrame,
    ch3: pd.DataFrame,
    factors: tuple[str, ...] = REGIME_FACTORS,
) -> pd.DataFrame:
    """Compute conditional 1m Spearman RankIC and Top-Bot spread across trend & next-month CH-3 style quadrants."""
    avail = [f for f in factors if f in scored.columns]
    if not avail:
        raise ValueError("none of the requested regime factors exist in scored panel")
    if fwd_1m.empty:
        return pd.DataFrame(
            columns=["period", "regime_axis", "regime_label", "factor", "n_months", "mean_ic_1m", "ic_win_rate", "top_minus_bot_monthly_ret"]
        )

    ws = scored[["date", "code", *avail]].copy()
    ws["date"] = pd.to_datetime(ws["date"]).dt.normalize().astype("datetime64[ns]")
    ws["code"] = ws["code"].astype(str)

    wf = fwd_1m[["date", "code", "fwd_ret"]].copy()
    wf["date"] = pd.to_datetime(wf["date"]).dt.normalize().astype("datetime64[ns]")
    wf["code"] = wf["code"].astype(str)
    merged = ws.merge(wf, on=["date", "code"], how="inner")

    rg_norm = regimes.copy()
    rg_norm.index = pd.to_datetime(rg_norm.index).normalize()
    fac_p = ch3.copy()
    fac_p.index = pd.to_datetime(fac_p.index).to_period("M")

    # Pre-tag each signal month-end date with causal trend regime and realized next-month CH-3 style direction
    date_meta: dict[pd.Timestamp, dict[str, str]] = {}
    for dt_raw in sorted(merged["date"].unique()):
        dt = pd.Timestamp(dt_raw).normalize()
        t_lbl = str(rg_norm.loc[dt, "trend_regime"]) if dt in rg_norm.index else "sideways"
        next_p = dt.to_period("M") + 1
        if next_p in fac_p.index:
            smb_lbl = "smb_pos" if float(fac_p.loc[next_p, "SMB"]) >= 0.0 else "smb_neg"
            vmg_lbl = "vmg_pos" if float(fac_p.loc[next_p, "VMG"]) >= 0.0 else "vmg_neg"
        else:
            smb_lbl = "unknown"
            vmg_lbl = "unknown"
        period_lbl = "2020_2025" if dt <= pd.Timestamp("2025-12-31") else "2026_01_08"
        date_meta[dt] = {
            "period": period_lbl,
            "trend_regime": t_lbl,
            "next_month_smb": smb_lbl,
            "next_month_vmg": vmg_lbl,
        }

    raw_rows: list[dict[str, object]] = []
    for dt_raw, grp in merged.groupby("date", sort=True):
        dt = pd.Timestamp(dt_raw).normalize()
        meta = date_meta[dt]
        y = grp["fwd_ret"].to_numpy(dtype=float)
        for fac in avail:
            x = grp[fac].to_numpy(dtype=float)
            ic_v = _monthly_spearman_ic(x, y)
            ls_v = _monthly_top_minus_bot(x, y, q=0.20)
            if np.isfinite(ic_v):
                raw_rows.append(
                    dict(
                        date=dt,
                        period=meta["period"],
                        trend_regime=meta["trend_regime"],
                        next_month_smb=meta["next_month_smb"],
                        next_month_vmg=meta["next_month_vmg"],
                        factor=fac,
                        ic=float(ic_v),
                        ls=float(ls_v) if np.isfinite(ls_v) else float("nan"),
                    )
                )

    if not raw_rows:
        return pd.DataFrame(
            columns=["period", "regime_axis", "regime_label", "factor", "n_months", "mean_ic_1m", "ic_win_rate", "top_minus_bot_monthly_ret"]
        )
    rdf = pd.DataFrame(raw_rows)

    out_rows: list[dict[str, object]] = []
    for period_lbl in ("2020_2025", "2026_01_08"):
        sub_p = rdf[rdf["period"] == period_lbl]
        if sub_p.empty:
            continue
        for axis in ("trend_regime", "next_month_smb", "next_month_vmg"):
            valid_a = sub_p[sub_p[axis] != "unknown"]
            for lbl, g_lbl in valid_a.groupby(axis, sort=True):
                for fac, g_f in g_lbl.groupby("factor", sort=True):
                    ic_arr = g_f["ic"].to_numpy(dtype=float)
                    ls_arr = g_f["ls"].dropna().to_numpy(dtype=float)
                    out_rows.append(
                        dict(
                            period=period_lbl,
                            regime_axis=axis,
                            regime_label=str(lbl),
                            factor=str(fac),
                            n_months=int(len(ic_arr)),
                            mean_ic_1m=float(np.mean(ic_arr)),
                            ic_win_rate=float(np.mean(ic_arr > 0.0)),
                            top_minus_bot_monthly_ret=float(np.mean(ls_arr)) if len(ls_arr) > 0 else float("nan"),
                        )
                    )
    return pd.DataFrame(out_rows)


def _discover_latest_version(experiments_root: Path, version: str) -> Path:
    runs = discover_audited_runs(experiments_root)
    for r in runs:
        if str(r.get("version")) == version:
            return Path(str(r["path"]))
    raise FileNotFoundError(
        f"no sealed experiment with version={version!r} found in {experiments_root}; run prerequisite study first"
    )


def run_regime_diagnostics_study(
    paths: DataPaths | None = None,
    *,
    equities_exp_dir: Path | None = None,
    neutral_exp_dir: Path | None = None,
) -> Path:
    """Execute sealed TS2 v2.13 A-share causal macro/style regime & 2026 CH-3 decoupling audit."""
    store = CausalStore(paths)
    eq_dir = equities_exp_dir or _discover_latest_version(store.paths.experiments_root, "ts2_equities_flagship_v20")
    neu_dir = neutral_exp_dir or _discover_latest_version(store.paths.experiments_root, "ts2_neutral_enhancement_v25")

    eq_daily = pd.read_parquet(verify_experiment_file(eq_dir, "daily.parquet"))
    eq_piv = eq_daily.pivot(index="date", columns="strategy", values="returns").sort_index()
    eq_piv.index = pd.to_datetime(eq_piv.index).normalize()

    neu_daily = pd.read_parquet(verify_experiment_file(neu_dir, "daily.parquet"))
    neu_piv = neu_daily.pivot(index="date", columns="strategy", values="returns").sort_index()
    neu_piv.index = pd.to_datetime(neu_piv.index).normalize()

    combined = pd.concat([eq_piv, neu_piv], axis=1)
    keep_cols = [c for c in REGIME_STRATEGIES if c in combined.columns]
    if not keep_cols:
        raise ValueError("no REGIME_STRATEGIES columns found in parent equities/neutral experiments")
    strat_df = combined[keep_cols].sort_index().fillna(0.0)

    ds = store.load_ashare()
    ends = ds.calendar[~ds.calendar.to_period("M").duplicated(keep="last")]
    monthly_signals = ends[:-1]

    protocol = {
        "track": "equities_regime_diagnostics_2_13",
        "parent_equities_exp": eq_dir.name,
        "parent_neutral_exp": neu_dir.name,
        "strategies": keep_cols,
        "factors": list(REGIME_FACTORS),
        "window_start": str(strat_df.index[0].date()),
        "window_end": str(strat_df.index[-1].date()),
        "trading_days": int(len(strat_df)),
    }

    with ExperimentRun("ts2_regime_diagnostics_v213", protocol, paths=store.paths) as run:
        regimes = classify_daily_causal_regimes(ds.indices)
        strat_reg_df = compute_strategy_regime_matrix(strat_df, regimes)
        ch3_dec_df = compute_ch3_style_decoupling(strat_df, ds.ch3)

        _, scored = build_ts2_equity_panel(store, monthly_signals, bands=ALL_BANDS)
        fwd_1m = compute_forward_horizon_returns(ds.warmup_adj, ends, horizons=(1,))[1]
        fac_reg_df = compute_factor_regime_ic(scored, fwd_1m, regimes, ds.ch3, factors=REGIME_FACTORS)

        strat_reg_df.to_csv(run.dir / "strategy_regime_matrix.csv", index=False)
        ch3_dec_df.to_csv(run.dir / "ch3_style_decoupling.csv", index=False)
        fac_reg_df.to_csv(run.dir / "factor_regime_ic.csv", index=False)

        daily_frames: list[pd.DataFrame] = []
        for col in keep_cols:
            r_arr = strat_df[col].to_numpy(dtype=float)
            eq = np.cumprod(1.0 + r_arr)
            pk = np.maximum.accumulate(np.maximum(eq, 1.0))
            dd = eq / pk - 1.0
            daily_frames.append(
                pd.DataFrame(
                    {
                        "date": strat_df.index,
                        "equity": eq,
                        "returns": r_arr,
                        "drawdown": dd,
                        "cash": eq,
                        "turnover": 0.0,
                        "costs": 0.0,
                        "strategy": col,
                    }
                )
            )
        pd.concat(daily_frames, ignore_index=True).to_parquet(run.dir / "daily.parquet", index=False)
        return run.dir


__all__ = [
    "REGIME_FACTORS",
    "REGIME_STRATEGIES",
    "classify_daily_causal_regimes",
    "compute_ch3_style_decoupling",
    "compute_factor_regime_ic",
    "compute_strategy_regime_matrix",
    "run_regime_diagnostics_study",
]
