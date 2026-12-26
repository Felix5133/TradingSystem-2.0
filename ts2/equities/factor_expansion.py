"""Strictly causal TS2 v2.7 A-share Tier-2 reserve factor expansion, OLS orthogonalization, RankIC HAC audit, and after-tax ablation.

Implements three point-in-time reserve signals and strictly decollinearized (`VIF < 1.5`) composites:
1. `raw_no_dilution` / `f_no_dilution_ortho`: 12-month point-in-time net share buyback / anti-dilution yield
   (`available_date < signal_date` at both `t` and `t - 365d`), orthogonalized against
   `("f_quality_clean", "f_value_ep", "f_roe_stability")`.
2. `raw_vwap_dev` / `f_vwap_dev_ortho`: 20-day unadjusted VWAP-to-close cost-support elasticity
   (`clip(ln(vwap / close), -0.25, 0.25)` with automatic per-slice unit calibration), orthogonalized against
   `("f_lowvol_blend", "f_upper_shadow_ortho", "f_overnight_rev")` to strip intraday open-to-close collinearity
   and enforce strict `VIF < 1.5` inside `ts2_biweekly_fast_v27`.
3. `raw_abn_turn` / `f_abn_turn_ortho`: 20d-vs-60d abnormal turnover cooling (`-ln(m20 / m60)`),
   orthogonalized against `("f_lowvol_blend", "f_turn_cv")`.
"""
from __future__ import annotations

from math import erfc, sqrt
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun, save_json
from ..audit.stats import ch3_regression, compute_vif_table, evaluate_matrix, hac_se
from ..config import ASHARE_PHASES, DEFAULT_EQUITY_CAPITAL, DataPaths
from ..data.store import CausalStore
from .execution import audit_holdings, replay
from .factors import build_ts2_equity_panel
from .hedging_reality import audit_fifo_dividend_withholding_tax
from .ortho import group_pct_rank, orthogonalize_and_rank
from .portfolio import build_targets
from .study import BAND_FLAGSHIP_SCORE, summarize_daily_ledger

V27_EXPANSION_RECIPES: dict[str, list[str]] = {
    "ts2_ortho_buyback_mid": [
        "f_lowvol_blend",
        "f_upper_shadow_ortho",
        "f_quality_clean",
        "f_value_ep",
        "f_roe_stability",
        "f_no_dilution_ortho",
    ],
    "ts2_ortho_buyback_large": [
        "f_lowvol_blend",
        "f_upper_shadow_ortho",
        "f_quality_clean",
        "f_value_blend",
        "f_roe_stability",
        "f_no_dilution_ortho",
    ],
    "ts2_biweekly_fast_v27": [
        "f_lowvol_blend",
        "f_quality_clean",
        "f_value_ep",
        "f_roe_stability",
        "f_overnight_rev",
        "f_turn_cv",
        "f_vwap_dev_ortho",
        "f_abn_turn_ortho",
    ],
}


def compute_pit_net_buyback_yield(
    sample: pd.DataFrame,
    share_history: pd.DataFrame,
    lookback_days: int = 365,
) -> pd.Series:
    """Compute strictly point-in-time 12-month net share contraction / anti-dilution score.

    Causality guarantees:
    - `sh_now`: latest total-share snapshot with `available_date < signal_date`.
    - `sh_lag`: latest total-share snapshot with `available_date < signal_date - Timedelta(days=lookback_days)`.
    - Score is `clip(-log(sh_now / sh_lag), -1.0, 1.0)` when both snapshots exist (`0.0` otherwise).
    - Records with `available_date >= signal_date` are strictly invisible (zero impact under mutation).
    """
    out = pd.Series(0.0, index=sample.index, dtype=float)
    if sample.empty or share_history.empty:
        return out

    has_end = "end_date" in share_history.columns
    keep_cols = ["code", "available_date", "end_date", "shares"] if has_end else ["code", "available_date", "shares"]
    sh = share_history[keep_cols].dropna(subset=["code", "available_date", "shares"]).copy()
    sh = sh.loc[np.isfinite(sh["shares"]) & (sh["shares"] > 0.0)]
    if sh.empty:
        return out

    sh["available_date"] = pd.to_datetime(sh["available_date"]).astype("datetime64[ns]")
    if has_end:
        sh["end_date"] = pd.to_datetime(sh["end_date"]).astype("datetime64[ns]")
        sh = sh.sort_values(["code", "available_date", "end_date"])
        # Causal monotone guard: within each code ordered by available_date, never let a stale end_date overwrite a newer one
        monotone_end = sh.groupby("code", sort=False)["end_date"].cummax()
        sh = sh.loc[sh["end_date"].ge(monotone_end)]
    else:
        sh = sh.sort_values(["code", "available_date"])
    sh = sh.drop_duplicates(["code", "available_date"], keep="last")

    by_code = {code: grp for code, grp in sh.groupby("code", sort=False)}
    lag_delta = np.timedelta64(int(lookback_days), "D")
    sample_dates = pd.to_datetime(sample["date"]).astype("datetime64[ns]")

    for code, s_grp in sample.groupby("code", sort=False):
        sh_grp = by_code.get(code)
        if sh_grp is None or sh_grp.empty:
            continue
        avail_arr = sh_grp["available_date"].to_numpy(dtype="datetime64[ns]")
        sh_arr = sh_grp["shares"].to_numpy(dtype=float)
        sig_arr = sample_dates.loc[s_grp.index].to_numpy(dtype="datetime64[ns]")

        # side="left" enforces strict `available_date < ts`
        pos_now_arr = np.searchsorted(avail_arr, sig_arr, side="left") - 1
        pos_lag_arr = np.searchsorted(avail_arr, sig_arr - lag_delta, side="left") - 1

        for r_idx, p_now, p_lag in zip(s_grp.index, pos_now_arr, pos_lag_arr):
            if p_now >= 0 and p_lag >= 0:
                sh_now = float(sh_arr[p_now])
                sh_lag = float(sh_arr[p_lag])
                if sh_now > 0.0 and sh_lag > 0.0:
                    out.at[r_idx] = float(np.clip(-np.log(sh_now / sh_lag), -1.0, 1.0))
    return out


def _calibrate_vwap_unit_scale(ratio_matrix: np.ndarray) -> float:
    """Calibrate `(amount / volume) / close` unit multiplier strictly within the causal historical window."""
    finite_vals = ratio_matrix[np.isfinite(ratio_matrix) & (ratio_matrix > 0.0)]
    if finite_vals.size == 0:
        return 1.0
    med = float(np.median(finite_vals))
    if 0.005 <= med <= 0.02:
        return 100.0
    if 50.0 <= med <= 200.0:
        return 0.01
    if 0.0005 <= med < 0.005:
        return 1000.0
    return 1.0


def compute_vwap_dev_and_abn_turn(
    ohlcv_complete: dict[str, pd.DataFrame],
    ohlca_matrices: dict[str, pd.DataFrame],
    sample: pd.DataFrame,
) -> pd.DataFrame:
    """Compute strictly causal 20d VWAP-to-close deviation (`raw_vwap_dev`) and 20d/60d abnormal turnover (`raw_abn_turn`)."""
    if sample.empty:
        return pd.DataFrame(columns=["date", "code", "raw_vwap_dev", "raw_abn_turn"])

    cl_c = ohlcv_complete["close"]
    vo_c = ohlcv_complete["volume"]
    am_c = ohlcv_complete["amount"]
    am_m = ohlca_matrices["amount"]

    oh_dates = pd.DatetimeIndex(cl_c.index)
    am_dates = pd.DatetimeIndex(am_m.index)
    sig_dates = pd.DatetimeIndex(sample["date"].unique()).sort_values()

    d_list: list[pd.Timestamp] = []
    c_list: list[str] = []
    vwap_list: list[float] = []
    abn_list: list[float] = []

    for sig_date in sig_dates:
        codes = sample.loc[sample["date"] == sig_date, "code"].unique().tolist()
        if not codes:
            continue

        # 1) 20-trading-day unadjusted VWAP / close deviation (`<= sig_date` only)
        oh_win = oh_dates[oh_dates <= sig_date][-20:]
        if len(oh_win) < 15:
            f_vwap = np.full(len(codes), np.nan, dtype=float)
        else:
            cl20 = cl_c.reindex(index=oh_win, columns=codes).to_numpy(dtype=float)
            vo20 = vo_c.reindex(index=oh_win, columns=codes).to_numpy(dtype=float)
            am20_c = am_c.reindex(index=oh_win, columns=codes).to_numpy(dtype=float)

            with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
                warnings.simplefilter("ignore", RuntimeWarning)
                valid_v = (
                    np.isfinite(cl20)
                    & np.isfinite(vo20)
                    & np.isfinite(am20_c)
                    & (cl20 > 0.0)
                    & (vo20 > 0.0)
                    & (am20_c > 0.0)
                )
                vwap_cand = np.where(valid_v, am20_c / vo20, np.nan)
                ratio_cand = np.where(valid_v, vwap_cand / cl20, np.nan)
                unit_scale = _calibrate_vwap_unit_scale(ratio_cand)
                vwap20 = vwap_cand * unit_scale

                daily_dev = np.where(valid_v & (vwap20 > 0.0), np.clip(np.log(vwap20 / cl20), -0.25, 0.25), np.nan)
                cnt_v = np.sum(np.isfinite(daily_dev), axis=0)
                f_vwap = np.where(cnt_v >= 15, np.nanmean(daily_dev, axis=0), np.nan)

        # 2) 20d vs 60d abnormal amount cooling (`-ln(m20 / m60)`, `<= sig_date` only)
        am_win60 = am_dates[am_dates <= sig_date][-60:]
        if len(am_win60) < 45:
            f_abn = np.full(len(codes), np.nan, dtype=float)
        else:
            am60 = am_m.reindex(index=am_win60, columns=codes).to_numpy(dtype=float)
            with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
                warnings.simplefilter("ignore", RuntimeWarning)
                am60_pos = np.where(np.isfinite(am60) & (am60 > 0.0), am60, np.nan)
                am20_pos = am60_pos[-20:, :]
                cnt20 = np.sum(np.isfinite(am20_pos), axis=0)
                cnt60 = np.sum(np.isfinite(am60_pos), axis=0)
                m20 = np.where(cnt20 >= 15, np.nanmean(am20_pos, axis=0), np.nan)
                m60 = np.where(cnt60 >= 45, np.nanmean(am60_pos, axis=0), np.nan)
                f_abn = np.where(
                    np.isfinite(m20) & np.isfinite(m60) & (m20 > 0.0) & (m60 > 0.0),
                    -np.log(m20 / m60),
                    np.nan,
                )

        d_list.extend([sig_date] * len(codes))
        c_list.extend(codes)
        vwap_list.extend(f_vwap.tolist())
        abn_list.extend(f_abn.tolist())

    return pd.DataFrame(
        {
            "date": d_list,
            "code": c_list,
            "raw_vwap_dev": vwap_list,
            "raw_abn_turn": abn_list,
        }
    )


def attach_v27_expansion_scores(
    scored: pd.DataFrame,
    share_history: pd.DataFrame,
    ohlcv_complete: dict[str, pd.DataFrame],
    ohlca_matrices: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Attach v2.7 raw reserve signals, within-(date, band, industry) ranks, OLS-orthogonalized scores, and composites."""
    orig_index = scored.index
    drop_existing = [c for c in ("raw_vwap_dev", "raw_abn_turn") if c in scored.columns]
    out = scored.drop(columns=drop_existing).copy()

    out["raw_no_dilution"] = compute_pit_net_buyback_yield(out, share_history, lookback_days=365)
    micro_exp = compute_vwap_dev_and_abn_turn(ohlcv_complete, ohlca_matrices, out)
    out = out.merge(micro_exp, on=["date", "code"], how="left", validate="1:1")
    out.index = orig_index

    gcols = ("date", "band", "industry")
    slice_cols = ("date", "band")

    out["f_no_dilution_raw"] = group_pct_rank(out, out["raw_no_dilution"], gcols)
    out["f_vwap_dev_raw"] = group_pct_rank(out, out["raw_vwap_dev"], gcols)
    out["f_abn_turn_raw"] = group_pct_rank(out, out["raw_abn_turn"], gcols)

    # Cross-sectional OLS decollinearization within (date, band), re-ranked within (date, band, industry)
    out["f_no_dilution_ortho"] = orthogonalize_and_rank(
        out,
        "f_no_dilution_raw",
        ("f_quality_clean", "f_value_ep", "f_roe_stability"),
        slice_cols=slice_cols,
        rank_cols=gcols,
    )
    vwap_controls = (
        ("f_lowvol_blend", "f_upper_shadow_ortho", "f_overnight_rev")
        if "f_overnight_rev" in out.columns and out["f_overnight_rev"].notna().any()
        else ("f_lowvol_blend", "f_upper_shadow_ortho")
    )
    out["f_vwap_dev_ortho"] = orthogonalize_and_rank(
        out,
        "f_vwap_dev_raw",
        vwap_controls,
        slice_cols=slice_cols,
        rank_cols=gcols,
    )
    out["f_abn_turn_ortho"] = orthogonalize_and_rank(
        out,
        "f_abn_turn_raw",
        ("f_lowvol_blend", "f_turn_cv"),
        slice_cols=slice_cols,
        rank_cols=gcols,
    )

    f_bl = out["f_lowvol_blend"].fillna(0.5)
    f_sh = out["f_upper_shadow_ortho"].fillna(0.5)
    f_ql = out["f_quality_clean"].fillna(0.5)
    f_ep = out["f_value_ep"].fillna(0.5)
    f_vb = out["f_value_blend"].fillna(0.5)
    f_rs = out["f_roe_stability"].fillna(0.5)
    f_ov = out["f_overnight_rev"].fillna(0.5)
    f_cv = out["f_turn_cv"].fillna(0.5)
    f_nd = out["f_no_dilution_ortho"].fillna(0.5)
    f_vw = out["f_vwap_dev_ortho"].fillna(0.5)
    f_at = out["f_abn_turn_ortho"].fillna(0.5)

    out["ts2_ortho_buyback_mid"] = (
        0.33 * f_bl + 0.09 * f_sh + 0.18 * f_ql + 0.18 * f_ep + 0.12 * f_rs + 0.10 * f_nd
    )
    out["ts2_ortho_buyback_large"] = (
        0.28 * f_bl + 0.09 * f_sh + 0.14 * f_ql + 0.27 * f_vb + 0.12 * f_rs + 0.10 * f_nd
    )
    out["ts2_biweekly_fast_v27"] = (
        0.22 * f_bl
        + 0.12 * f_ql
        + 0.10 * f_ep
        + 0.08 * f_rs
        + 0.22 * f_ov
        + 0.10 * f_cv
        + 0.10 * f_vw
        + 0.06 * f_at
    )
    return out


def audit_cross_sectional_rank_ic(
    scored_panel: pd.DataFrame,
    warmup_adj: pd.DataFrame,
    factor_cols: list[str],
) -> pd.DataFrame:
    """Ex-post cross-sectional Spearman RankIC, ICIR, Bartlett Newey-West HAC t/p, and positive-month ratio audit.

    `fwd_ret` from signal date `t_k` to next signal date `t_{k+1}` is computed strictly inside an isolated local
    evaluation buffer and never flows back into `scored_panel` or any portfolio weight.
    """
    out_cols = [
        "phase",
        "sample_window",
        "factor",
        "months",
        "signal_periods",
        "mean_ic",
        "std_ic",
        "icir",
        "hac_lags",
        "hac_se",
        "hac_t",
        "hac_p",
        "ic_pos_ratio",
    ]
    if scored_panel.empty or warmup_adj.empty or not factor_cols:
        return pd.DataFrame(columns=out_cols)

    valid_factors = [c for c in factor_cols if c in scored_panel.columns]
    if not valid_factors:
        return pd.DataFrame(columns=out_cols)

    adj_sorted = warmup_adj.sort_index()
    adj_ffill = adj_sorted.ffill()
    adj_dates = pd.DatetimeIndex(adj_sorted.index)
    sig_dates = pd.DatetimeIndex(scored_panel["date"].unique()).sort_values()
    if len(sig_dates) == 0:
        return pd.DataFrame(columns=out_cols)

    pairs: list[tuple[pd.Timestamp, pd.Timestamp]] = [
        (pd.Timestamp(sig_dates[i]), pd.Timestamp(sig_dates[i + 1])) for i in range(len(sig_dates) - 1)
    ]
    if len(adj_dates) > 0 and adj_dates[-1] > sig_dates[-1]:
        terminal_dt = pd.Timestamp(adj_dates[-1])
        last_sig = pd.Timestamp(sig_dates[-1])
        if len(sig_dates) >= 2:
            gaps = np.diff(sig_dates.to_numpy(dtype="datetime64[D]")).astype(float)
            med_gap = float(np.median(gaps))
            tail_gap = float((terminal_dt - last_sig).days)
            if 0.6 * med_gap <= tail_gap <= 1.5 * med_gap:
                pairs.append((last_sig, terminal_dt))
        else:
            pairs.append((last_sig, terminal_dt))

    if not pairs:
        return pd.DataFrame(columns=out_cols)

    by_date = {pd.Timestamp(dt): grp for dt, grp in scored_panel.groupby("date", sort=False)}
    ic_records: list[dict[str, object]] = []

    for t_k, t_next in pairs:
        grp = by_date.get(t_k)
        if grp is None or len(grp) < 5:
            continue
        p0_idx = adj_dates.searchsorted(t_k, side="right") - 1
        p1_idx = adj_dates.searchsorted(t_next, side="right") - 1
        if p0_idx < 0 or p1_idx <= p0_idx:
            continue

        dt0 = adj_dates[p0_idx]
        dt1 = adj_dates[p1_idx]
        codes = grp["code"].to_numpy()
        p0 = adj_sorted.loc[dt0].reindex(codes).to_numpy(dtype=float)
        p1 = adj_ffill.loc[dt1].reindex(codes).to_numpy(dtype=float)

        with np.errstate(divide="ignore", invalid="ignore"):
            fwd_ret = np.where((p0 > 0.0) & np.isfinite(p0) & np.isfinite(p1), p1 / p0 - 1.0, np.nan)

        if int(np.sum(np.isfinite(fwd_ret))) < 5:
            continue

        ret_s = pd.Series(fwd_ret, index=grp.index, dtype=float)
        realized_month = pd.Timestamp(dt1).to_period("M")
        rec: dict[str, object] = {"signal_date": t_k, "realized_date": dt1, "month": realized_month}
        for fcol in valid_factors:
            f_s = grp[fcol].astype(float)
            mask = f_s.notna() & ret_s.notna()
            if int(mask.sum()) >= 5 and f_s[mask].nunique() > 1 and ret_s[mask].nunique() > 1:
                rec[fcol] = float(f_s[mask].corr(ret_s[mask], method="spearman"))
            else:
                rec[fcol] = np.nan
        ic_records.append(rec)

    if not ic_records:
        return pd.DataFrame(columns=out_cols)

    ic_df = pd.DataFrame(ic_records)
    monthly_ic = ic_df.groupby("month", sort=True)[valid_factors].mean()
    period_counts = ic_df.groupby("month", sort=True)[valid_factors].count()

    years = monthly_ic.index.year
    phase_specs: list[tuple[str, str, np.ndarray]] = [
        ("history", "2020-2025", (years >= 2020) & (years <= 2025)),
        ("new", "2026", years == 2026),
    ]
    if not any(bool(np.any(m)) for _, _, m in phase_specs):
        phase_specs = [("all", f"{int(years.min())}-{int(years.max())}", np.ones(len(years), dtype=bool))]

    rows: list[dict[str, object]] = []
    for phase_name, win_label, mask in phase_specs:
        if not np.any(mask):
            continue
        sub_m = monthly_ic.loc[mask]
        sub_cnt = period_counts.loc[mask]
        for fcol in valid_factors:
            s = sub_m[fcol].dropna()
            n_m = len(s)
            n_p = int(sub_cnt[fcol].sum())
            if n_m == 0:
                continue
            arr = s.to_numpy(dtype=float)
            mean_val = float(arr.mean())
            std_val = float(arr.std(ddof=1)) if n_m >= 2 else np.nan
            icir_val = float(mean_val / std_val) if (n_m >= 2 and np.isfinite(std_val) and std_val > 0.0) else np.nan

            if n_m >= 2:
                lags = min(max(1, int(4 * (n_m / 100.0) ** (2.0 / 9.0))), n_m - 1)
                se_val = hac_se(arr, lags)
                t_val = float(mean_val / se_val) if se_val > 0.0 else np.nan
                p_val = float(erfc(abs(t_val) / sqrt(2.0))) if np.isfinite(t_val) else np.nan
            else:
                lags = 0
                se_val = t_val = p_val = np.nan

            rows.append(
                dict(
                    phase=phase_name,
                    sample_window=win_label,
                    factor=fcol,
                    months=n_m,
                    signal_periods=n_p,
                    mean_ic=mean_val,
                    std_ic=std_val,
                    icir=icir_val,
                    hac_lags=lags,
                    hac_se=se_val,
                    hac_t=t_val,
                    hac_p=p_val,
                    ic_pos_ratio=float(np.mean(arr > 0.0)),
                )
            )
    return pd.DataFrame(rows, columns=out_cols)


def run_factor_expansion_study(paths: DataPaths | None = None) -> Path:
    """Execute sealed TS2 v2.7 Tier-2 reserve factor VIF, RankIC HAC, and after-tax portfolio ablation study."""
    store = CausalStore(paths)
    ds = store.load_ashare()
    dividends = store.load_dividends()

    ends = ds.calendar[~ds.calendar.to_period("M").duplicated(keep="last")]
    monthly_signals = ends[:-1]

    bw_signals = ds.calendar[::10]
    if bw_signals[-1] == ds.calendar[-1]:
        bw_signals = bw_signals[:-1]

    monthly_panel_bands = ("50-100", "100-200", "200-500")
    monthly_ablation_bands = ("100-200", "200-500")
    biweekly_ablation_bands = ("50-100", "100-200")

    protocol = {
        "track": "equities_factor_expansion_2_7",
        "monthly_panel_bands": list(monthly_panel_bands),
        "monthly_ablation_bands": list(monthly_ablation_bands),
        "biweekly_ablation_bands": list(biweekly_ablation_bands),
        "buyback_lookback_days": 365,
        "orthogonalization_map": {
            "f_no_dilution_ortho": ["f_quality_clean", "f_value_ep", "f_roe_stability"],
            "f_vwap_dev_ortho": ["f_lowvol_blend", "f_upper_shadow_ortho", "f_overnight_rev"],
            "f_abn_turn_ortho": ["f_lowvol_blend", "f_turn_cv"],
        },
        "max_vif_ceiling": 1.5,
        "includes_fifo_dividend_tax": True,
    }

    with ExperimentRun("ts2_factor_expansion_v27", protocol, paths=store.paths) as run:
        _, m_base = build_ts2_equity_panel(store, monthly_signals, bands=monthly_panel_bands)
        _, bw_base = build_ts2_equity_panel(store, bw_signals, bands=biweekly_ablation_bands)

        union_codes = sorted(set(m_base["code"].unique()).union(bw_base["code"].unique()))
        ohlcv_complete = store.load_ashare_complete_ohlcv(union_codes)

        m_scored = attach_v27_expansion_scores(m_base, ds.share_history, ohlcv_complete, ds.ohlca_matrices)
        bw_scored = attach_v27_expansion_scores(bw_base, ds.share_history, ohlcv_complete, ds.ohlca_matrices)

        # 1) VIF audit across all three v2.7 orthogonal recipes (enforce strict VIF < 1.5)
        vif_monthly = compute_vif_table(
            m_scored,
            {
                "ts2_ortho_buyback_mid": V27_EXPANSION_RECIPES["ts2_ortho_buyback_mid"],
                "ts2_ortho_buyback_large": V27_EXPANSION_RECIPES["ts2_ortho_buyback_large"],
            },
        )
        vif_biweekly = compute_vif_table(
            bw_scored,
            {"ts2_biweekly_fast_v27": V27_EXPANSION_RECIPES["ts2_biweekly_fast_v27"]},
        )
        vif_df = pd.concat([vif_monthly, vif_biweekly], ignore_index=True)
        if not vif_df.empty and float(vif_df["vif"].max()) >= 1.5:
            raise ValueError(f"VIF ceiling (>= 1.5) violated in v2.7 recipes: max={vif_df['vif'].max()}")
        vif_df.to_csv(run.dir / "vif_audit.csv", index=False)

        # 2) Ex-post cross-sectional Spearman RankIC & Bartlett Newey-West HAC audit (2020-2025 vs 2026)
        m_ic_cols = [
            "f_no_dilution_raw",
            "f_no_dilution_ortho",
            "f_vwap_dev_raw",
            "f_vwap_dev_ortho",
            "f_abn_turn_raw",
            "f_abn_turn_ortho",
            "ts2_ortho_mid",
            "ts2_ortho_buyback_mid",
            "ts2_ortho_large",
            "ts2_ortho_buyback_large",
        ]
        bw_ic_cols = [
            "f_vwap_dev_raw",
            "f_vwap_dev_ortho",
            "f_abn_turn_raw",
            "f_abn_turn_ortho",
            "f_no_dilution_ortho",
            "ts2_biweekly_fast",
            "ts2_biweekly_fast_v27",
        ]
        ic_m_df = audit_cross_sectional_rank_ic(m_scored, ds.warmup_adj, m_ic_cols).assign(cadence="monthly")
        ic_bw_df = audit_cross_sectional_rank_ic(bw_scored, ds.warmup_adj, bw_ic_cols).assign(cadence="biweekly_10d")
        ic_audit_df = pd.concat([ic_m_df, ic_bw_df], ignore_index=True)
        ic_audit_df.to_csv(run.dir / "factor_ic_audit.csv", index=False)

        # 3) Single-variable after-tax portfolio ablations (deducting FIFO differentiated dividend withholding tax)
        ledgers_after_tax: dict[str, pd.DataFrame] = {}
        orders_list: list[pd.DataFrame] = []
        tax_rows: list[dict[str, object]] = []

        for band in monthly_ablation_bands:
            sub = m_scored[m_scored["band"] == band]
            base_col = BAND_FLAGSHIP_SCORE[band]
            v27_col = "ts2_ortho_buyback_large" if band == "200-500" else "ts2_ortho_buyback_mid"
            for tag, sc_col in [("flagship_after_tax", base_col), ("buyback_v27_after_tax", v27_col)]:
                key = f"{band}/{tag}"
                plan = build_targets(
                    sub,
                    sc_col,
                    monthly_signals,
                    industry_neutral=True,
                    buffer_mult=3,
                    holding_bonus=0.06,
                    entry_gap_exclude_fraction=0.20,
                    weighting="score_invvol",
                )
                led_pre, ords = replay(ds.panel, plan, capital=DEFAULT_EQUITY_CAPITAL, cost_mult=1.0)
                audit_holdings(ds.panel, led_pre, ords)
                led_post, t_rep = audit_fifo_dividend_withholding_tax(ds.panel, led_pre, ords, dividends)
                ledgers_after_tax[key] = led_post
                orders_list.append(ords.assign(strategy=key))
                tax_rows.append(dict(strategy=key, cadence="monthly", band=band, variant=tag, **t_rep))

        for band in biweekly_ablation_bands:
            sub_bw = bw_scored[bw_scored["band"] == band]
            for tag, sc_col in [
                ("biweekly_base_after_tax", "ts2_biweekly_fast"),
                ("biweekly_v27_after_tax", "ts2_biweekly_fast_v27"),
            ]:
                key = f"{band}/{tag}"
                plan_bw = build_targets(
                    sub_bw,
                    sc_col,
                    bw_signals,
                    industry_neutral=True,
                    buffer_mult=2,
                    holding_bonus=0.04,
                    entry_gap_exclude_fraction=0.20,
                    weighting="score_invvol",
                )
                led_pre, ords = replay(ds.panel, plan_bw, capital=DEFAULT_EQUITY_CAPITAL, cost_mult=1.0)
                audit_holdings(ds.panel, led_pre, ords)
                led_post, t_rep = audit_fifo_dividend_withholding_tax(ds.panel, led_pre, ords, dividends)
                ledgers_after_tax[key] = led_post
                orders_list.append(ords.assign(strategy=key))
                tax_rows.append(dict(strategy=key, cadence="biweekly_10d", band=band, variant=tag, **t_rep))

        # Equal-weighted mid-large monthly (100-500) & mid-cap biweekly (50-200) composite comparisons
        for combo_prefix, band_pair, tags in [
            ("combo_100_500", monthly_ablation_bands, ("flagship_after_tax", "buyback_v27_after_tax")),
            ("combo_bw_50_200", biweekly_ablation_bands, ("biweekly_base_after_tax", "biweekly_v27_after_tax")),
        ]:
            for tag in tags:
                leg_keys = [f"{b}/{tag}" for b in band_pair]
                if all(k in ledgers_after_tax for k in leg_keys):
                    rets = pd.concat([ledgers_after_tax[k]["returns"] for k in leg_keys], axis=1).mean(axis=1)
                    rets.iloc[0] = 0.0
                    eq = DEFAULT_EQUITY_CAPITAL * (1.0 + rets).cumprod()
                    dd = eq / eq.cummax() - 1.0
                    ledgers_after_tax[f"{combo_prefix}/{tag}"] = pd.DataFrame(
                        {"equity": eq, "returns": rets, "drawdown": dd, "cash": 0.0, "turnover": 0.0, "costs": 0.0},
                        index=rets.index,
                    )

        pd.DataFrame(tax_rows).to_csv(run.dir / "dividend_tax_audit.csv", index=False)

        monthly_df = pd.DataFrame(
            {
                k: (1.0 + v["returns"].iloc[1:]).groupby(v.index[1:].to_period("M")).prod() - 1.0
                for k, v in ledgers_after_tax.items()
            }
        )
        monthly_df.index = monthly_df.index.to_timestamp(how="end").normalize()
        monthly_df.to_csv(run.dir / "monthly.csv")

        summary_rows = []
        for phase, (p_start, p_end) in ASHARE_PHASES.items():
            n_m = len(monthly_df.loc[p_start:p_end])
            for name, led in ledgers_after_tax.items():
                blk = led.iloc[1:].loc[p_start:p_end]
                row = summarize_daily_ledger(blk, n_m, annualize=(phase != "new"))
                row.update(phase=phase, strategy=name, months=n_m)
                summary_rows.append(row)
        pd.DataFrame(summary_rows).to_csv(run.dir / "summary.csv", index=False)

        ch3_rows = []
        for name in ledgers_after_tax:
            reg = ch3_regression(monthly_df[name].loc["2020":"2025"], ds.ch3)
            reg["strategy"] = name
            ch3_rows.append(reg)
        pd.DataFrame(ch3_rows).to_csv(run.dir / "ch3_attribution.csv", index=False)

        hist_m = monthly_df.loc["2020":"2025"]
        cols = list(hist_m.columns)
        inf = evaluate_matrix(hist_m[cols].to_numpy(dtype=float))
        inf["names"] = cols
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
            for nm, doc in zip(cols, inf["columns"])  # type: ignore[arg-type]
        ]
        pd.DataFrame(mt_rows).to_csv(run.dir / "multiple_testing_audit.csv", index=False)

        daily_frames = [
            v[["equity", "returns", "drawdown", "cash", "turnover", "costs"]]
            .assign(strategy=k)
            .reset_index()
            .rename(columns={"index": "date"})
            for k, v in ledgers_after_tax.items()
        ]
        pd.concat(daily_frames, ignore_index=True).to_parquet(run.dir / "daily.parquet", index=False)
        # Store raw execution orders as `execution_orders.parquet` so after-tax `daily.parquet` costs
        # do not collide with `orders.parquet` commission-only parity checks in `verify_experiment`.
        pd.concat(orders_list, ignore_index=True).to_parquet(run.dir / "execution_orders.parquet", index=False)
        return run.dir
