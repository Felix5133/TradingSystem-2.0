"""Strictly causal TS 3.0 Track A Pillar 2 orthogonal Alpha module (`ts2.cli pillar2-alpha-audit`).

Constructs a second orthogonal equity Alpha pillar explicitly designed to diversify away from
TS 2.0's defensive low-vol/value/quality core (Pillar 1), without mutating any locked Pillar 1
config (`TS2_RECIPES`, `BAND_FLAGSHIP_SCORE`):
1. `raw_resid_mom` / `f_resid_mom_ortho`: 60d risk-adjusted market+LOO-industry residual momentum
   skipping the most recent 5 trading days (`skip_days=5`) to avoid short-term reversal.
2. `raw_roe_accel`, `raw_cfo_accel` / `f_roe_accel_ortho`: strictly point-in-time YoY TTM ROE &
   CFO/Book acceleration (`available_date < signal_date`).
3. `raw_cmf_20`, `raw_high_prox_60` / `f_moneyflow_str_ortho`: 20d amount-weighted Chaikin Money
   Flow close-location intensity & 60d adjusted-price high proximity.

Every Pillar 2 factor is OLS-orthogonalized sequentially within `(date, band)` against Pillar 1
anchors and prior Pillar 2 factors to enforce strict `VIF < 1.5` across all joint recipes.
All Pillar 2 weights (`0.40 / 0.35 / 0.25`) and Pillar 1/2 portfolio blends (`70/30`, `50/50`)
are frozen a priori with zero ex-post grid tuning.
"""
from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun, save_json
from ..audit.stats import ch3_regression, compute_vif_table, evaluate_matrix
from ..config import ALL_BANDS, ASHARE_PHASES, DEFAULT_EQUITY_CAPITAL, FINANCIAL_INDUSTRIES, DataPaths
from ..data.store import CausalStore
from .execution import audit_holdings, replay
from .factor_expansion import audit_cross_sectional_rank_ic
from .factors import build_ts2_equity_panel
from .hedging_reality import audit_fifo_dividend_withholding_tax
from .neutral_allocator import (
    DEFAULT_NEUTRAL_CAPITAL,
    NEUTRAL_BAND_COLUMNS,
    apply_free_margin_cash_yield,
    replay_dynamic_dual_discrete_futures_hedged,
)
from .ortho import group_pct_rank, orthogonalize_and_rank
from .portfolio import build_targets
from .study import BAND_FLAGSHIP_SCORE, summarize_daily_ledger

PILLAR1_CONTROL_FACTORS: tuple[str, ...] = (
    "f_lowvol_blend",
    "f_quality_clean",
    "f_value_blend",
    "f_roe_stability",
)

PILLAR2_FACTORS: list[str] = [
    "f_resid_mom_ortho",
    "f_roe_accel_ortho",
    "f_moneyflow_str_ortho",
]

PILLAR2_RECIPES: dict[str, list[str]] = {
    "ts3_pillar2_core": list(PILLAR2_FACTORS),
    "ts3_joint_ortho_mid": [
        "f_lowvol_blend",
        "f_quality_clean",
        "f_value_ep",
        "f_roe_stability",
        "f_resid_mom_ortho",
        "f_roe_accel_ortho",
        "f_moneyflow_str_ortho",
    ],
    "ts3_joint_ortho_large": [
        "f_lowvol_blend",
        "f_quality_clean",
        "f_value_blend",
        "f_roe_stability",
        "f_resid_mom_ortho",
        "f_roe_accel_ortho",
        "f_moneyflow_str_ortho",
    ],
}


def compute_residual_momentum_60d(
    warmup_adj: pd.DataFrame,
    market_close: pd.Series,
    sample: pd.DataFrame,
    *,
    lookback: int = 60,
    skip_days: int = 5,
    min_obs: int = 40,
) -> pd.DataFrame:
    """Compute causal risk-adjusted market + LOO-industry residual momentum skipping recent `skip_days`."""
    if sample.empty:
        return pd.DataFrame(columns=["date", "code", "raw_resid_mom"])

    daily_ret = warmup_adj.pct_change(fill_method=None)
    mkt_ret = market_close.pct_change(fill_method=None).reindex(daily_ret.index)
    all_dates = daily_ret.index

    out_dates: list[pd.Timestamp] = []
    out_codes: list[str] = []
    out_vals: list[float] = []

    for sig_date, grp in sample.groupby("date", sort=True, observed=True):
        pos = all_dates.get_loc(sig_date)
        if not isinstance(pos, (int, np.integer)) or pos < lookback + skip_days:
            raise ValueError(
                f"insufficient warm-up history before {sig_date} for lookback={lookback}, skip_days={skip_days}"
            )

        end_excl = int(pos) - int(skip_days) + 1
        start_incl = end_excl - int(lookback)
        win_dates = all_dates[start_incl:end_excl]

        codes = grp["code"].tolist()
        valid_codes = [c for c in codes if c in daily_ret.columns]
        if not valid_codes:
            continue

        sub = daily_ret.loc[win_dates, valid_codes].to_numpy(dtype=float)
        mkt = mkt_ret.loc[win_dates].to_numpy(dtype=float)
        ind_arr = grp.set_index("code").loc[valid_codes, "industry"].to_numpy()
        n_stocks = len(valid_codes)

        ind_ret_mat = np.full_like(sub, np.nan)
        has_peer = np.zeros(n_stocks, dtype=bool)
        for ind in np.unique(ind_arr):
            idx = np.flatnonzero(ind_arr == ind)
            if len(idx) < 2:
                continue
            blk = sub[:, idx]
            cnt_tot = np.sum(np.isfinite(blk), axis=1, keepdims=True)
            sum_tot = np.nansum(blk, axis=1, keepdims=True)
            loo_cnt = cnt_tot - np.isfinite(blk).astype(int)
            loo_sum = sum_tot - np.where(np.isfinite(blk), blk, 0.0)
            with np.errstate(invalid="ignore", divide="ignore"):
                ind_ret_mat[:, idx] = np.where(loo_cnt >= 1, loo_sum / np.maximum(loo_cnt, 1), np.nan)
            has_peer[idx] = np.any(loo_cnt >= 1, axis=0)

        rmom = np.full(n_stocks, np.nan, dtype=float)
        fin_mkt = np.isfinite(mkt)[:, None]

        peer_idx = np.flatnonzero(has_peer)
        if len(peer_idx):
            Y = sub[:, peer_idx]
            X2 = ind_ret_mat[:, peer_idx]
            X1 = np.broadcast_to(mkt[:, None], Y.shape)
            mask = np.isfinite(Y) & fin_mkt & np.isfinite(X2)
            n_obs = mask.sum(axis=0)
            ok = n_obs >= min_obs
            if np.any(ok):
                idx_ok = peer_idx[ok]
                m = mask[:, ok].astype(float)
                y = np.where(mask[:, ok], Y[:, ok], 0.0)
                x1 = np.where(mask[:, ok], X1[:, ok], 0.0)
                x2 = np.where(mask[:, ok], X2[:, ok], 0.0)
                n_v = n_obs[ok].astype(float)

                s1, s2 = x1.sum(axis=0), x2.sum(axis=0)
                s11, s12, s22 = (x1 * x1).sum(axis=0), (x1 * x2).sum(axis=0), (x2 * x2).sum(axis=0)
                sy, s1y, s2y = y.sum(axis=0), (x1 * y).sum(axis=0), (x2 * y).sum(axis=0)

                k_len = len(idx_ok)
                A = np.empty((k_len, 3, 3), dtype=float)
                A[:, 0, 0] = n_v
                A[:, 0, 1] = A[:, 1, 0] = s1
                A[:, 0, 2] = A[:, 2, 0] = s2
                A[:, 1, 1] = s11
                A[:, 1, 2] = A[:, 2, 1] = s12
                A[:, 2, 2] = s22
                b = np.stack([sy, s1y, s2y], axis=1)

                det = np.linalg.det(A)
                good_det = np.abs(det) > 1e-18
                coef = np.zeros((k_len, 3), dtype=float)
                if np.any(good_det):
                    coef[good_det] = np.linalg.solve(A[good_det], b[good_det][..., None])[..., 0]
                for j_bad in np.flatnonzero(~good_det):
                    design = np.column_stack([m[:, j_bad], x1[:, j_bad], x2[:, j_bad]])
                    coef[j_bad], _, _, _ = np.linalg.lstsq(design, y[:, j_bad], rcond=None)

                # Residual relative to beta-adjusted market + industry (keep intercept = stock alpha)
                resid = (y - coef[:, 1] * x1 - coef[:, 2] * x2) * m
                r_mean = resid.sum(axis=0) / n_v
                r_var = (((resid - r_mean) * m) ** 2).sum(axis=0) / np.maximum(n_v - 1.0, 1.0)
                r_std = np.sqrt(np.maximum(r_var, 0.0))
                r_sum = resid.sum(axis=0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    rmom[idx_ok] = np.where(r_std > 1e-12, np.clip(r_sum / r_std, -10.0, 10.0), np.nan)

        solo_idx = np.flatnonzero(~has_peer)
        if len(solo_idx):
            Y = sub[:, solo_idx]
            X1 = np.broadcast_to(mkt[:, None], Y.shape)
            mask = np.isfinite(Y) & fin_mkt
            n_obs = mask.sum(axis=0)
            ok = n_obs >= min_obs
            if np.any(ok):
                idx_ok = solo_idx[ok]
                m = mask[:, ok].astype(float)
                y = np.where(mask[:, ok], Y[:, ok], 0.0)
                x1 = np.where(mask[:, ok], X1[:, ok], 0.0)
                n_v = n_obs[ok].astype(float)
                xm = x1.sum(axis=0) / n_v
                ym = y.sum(axis=0) / n_v
                dx, dy = (x1 - xm) * m, (y - ym) * m
                var_x = (dx * dx).sum(axis=0)
                beta = np.where(var_x > 1e-18, (dx * dy).sum(axis=0) / np.maximum(var_x, 1e-18), 0.0)
                resid = (y - beta * x1) * m
                r_mean = resid.sum(axis=0) / n_v
                r_var = (((resid - r_mean) * m) ** 2).sum(axis=0) / np.maximum(n_v - 1.0, 1.0)
                r_std = np.sqrt(np.maximum(r_var, 0.0))
                r_sum = resid.sum(axis=0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    rmom[idx_ok] = np.where(r_std > 1e-12, np.clip(r_sum / r_std, -10.0, 10.0), np.nan)

        out_dates.extend([sig_date] * n_stocks)
        out_codes.extend(valid_codes)
        out_vals.extend(rmom.tolist())

    return pd.DataFrame({"date": out_dates, "code": out_codes, "raw_resid_mom": out_vals})


def compute_pit_roe_cfo_acceleration(
    sample_keys: pd.DataFrame,
    trailing_q: pd.DataFrame,
) -> pd.DataFrame:
    """Compute strictly causal YoY TTM ROE and CFO/Book acceleration (`available_date < signal_date`)."""
    out = pd.DataFrame(
        {"raw_roe_accel": np.nan, "raw_cfo_accel": np.nan},
        index=sample_keys.index,
        dtype=float,
    )
    if sample_keys.empty or trailing_q.empty:
        return out

    req_cols = ["code", "available_date", "period_end", "q_roe", "q_cash", "q_book"]
    q = trailing_q[req_cols].dropna(subset=["code", "available_date", "period_end"]).copy()
    if q.empty:
        return out

    q["available_date"] = pd.to_datetime(q["available_date"]).astype("datetime64[ns]")
    q["period_end"] = pd.to_datetime(q["period_end"]).astype("datetime64[ns]")
    q = q.sort_values(["code", "available_date", "period_end"])
    grouped_q = {code: grp for code, grp in q.groupby("code", sort=False)}
    sig_dates = pd.to_datetime(sample_keys["date"]).astype("datetime64[ns]")

    for code, idx_grp in sample_keys.groupby("code", sort=False, observed=True):
        qg = grouped_q.get(code)
        if qg is None or len(qg) < 2:
            continue
        avail = qg["available_date"].to_numpy(dtype="datetime64[ns]")
        rdate = qg["period_end"].to_numpy(dtype="datetime64[ns]")
        roes = qg["q_roe"].to_numpy(dtype=float)
        cashes = qg["q_cash"].to_numpy(dtype=float)
        books = qg["q_book"].to_numpy(dtype=float)

        for row_idx in idx_grp.index:
            sig_dt = sig_dates.at[row_idx].to_datetime64()
            # Strict point-in-time: available_date < sig_dt
            pos = int(np.searchsorted(avail, sig_dt, side="left"))
            if pos < 2:
                continue

            seen_roe: dict[pd.Timestamp, float] = {}
            seen_cfo: dict[pd.Timestamp, float] = {}
            for k in range(pos):
                rd = pd.Timestamp(rdate[k])
                if np.isfinite(roes[k]):
                    seen_roe[rd] = float(roes[k])
                if np.isfinite(cashes[k]) and np.isfinite(books[k]) and books[k] > 0.0:
                    seen_cfo[rd] = float(cashes[k] / books[k])

            if len(seen_roe) >= 2:
                periods_r = sorted(seen_roe.keys())
                p_now = periods_r[-1]
                best_yoy = None
                best_dist = 9999
                for p_cand in periods_r[:-1]:
                    gap = int((p_now - p_cand).days)
                    if 300 <= gap <= 430:
                        dist = abs(gap - 365)
                        if dist < best_dist:
                            best_dist = dist
                            best_yoy = p_cand
                if best_yoy is not None:
                    out.at[row_idx, "raw_roe_accel"] = float(np.clip(seen_roe[p_now] - seen_roe[best_yoy], -0.5, 0.5))

            if len(seen_cfo) >= 2:
                periods_c = sorted(seen_cfo.keys())
                p_now = periods_c[-1]
                best_yoy = None
                best_dist = 9999
                for p_cand in periods_c[:-1]:
                    gap = int((p_now - p_cand).days)
                    if 300 <= gap <= 430:
                        dist = abs(gap - 365)
                        if dist < best_dist:
                            best_dist = dist
                            best_yoy = p_cand
                if best_yoy is not None:
                    out.at[row_idx, "raw_cfo_accel"] = float(np.clip(seen_cfo[p_now] - seen_cfo[best_yoy], -0.5, 0.5))

    return out


def compute_moneyflow_high_proximity(
    ohlcv_complete: dict[str, pd.DataFrame],
    warmup_adj: pd.DataFrame,
    sample: pd.DataFrame,
    *,
    flow_window: int = 20,
    high_window: int = 60,
) -> pd.DataFrame:
    """Compute causal 20d amount-weighted CMF (`raw_cmf_20`) & 60d adjusted-price high proximity (`raw_high_prox_60`)."""
    if sample.empty:
        return pd.DataFrame(columns=["date", "code", "raw_cmf_20", "raw_high_prox_60"])

    hi_c = ohlcv_complete["high"]
    lo_c = ohlcv_complete["low"]
    cl_c = ohlcv_complete["close"]
    am_c = ohlcv_complete["amount"]

    oh_dates = pd.DatetimeIndex(cl_c.index)
    adj_dates = pd.DatetimeIndex(warmup_adj.index)
    sig_dates = pd.DatetimeIndex(sample["date"].unique()).sort_values()

    d_list: list[pd.Timestamp] = []
    c_list: list[str] = []
    cmf_list: list[float] = []
    hp_list: list[float] = []

    for sig_date in sig_dates:
        codes = sample.loc[sample["date"] == sig_date, "code"].unique().tolist()
        if not codes:
            continue

        # 1) 20d amount-weighted close-location money flow (strictly <= sig_date)
        oh_win = oh_dates[oh_dates <= sig_date][-flow_window:]
        if len(oh_win) < 15:
            f_cmf = np.full(len(codes), np.nan, dtype=float)
        else:
            hi20 = hi_c.reindex(index=oh_win, columns=codes).to_numpy(dtype=float)
            lo20 = lo_c.reindex(index=oh_win, columns=codes).to_numpy(dtype=float)
            cl20 = cl_c.reindex(index=oh_win, columns=codes).to_numpy(dtype=float)
            am20 = am_c.reindex(index=oh_win, columns=codes).to_numpy(dtype=float)
            with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
                warnings.simplefilter("ignore", RuntimeWarning)
                rng20 = hi20 - lo20
                valid = (
                    np.isfinite(hi20)
                    & np.isfinite(lo20)
                    & np.isfinite(cl20)
                    & np.isfinite(am20)
                    & (rng20 > 0.0)
                    & (am20 > 0.0)
                )
                clv = np.where(valid, ((cl20 - lo20) - (hi20 - cl20)) / np.where(valid, rng20, 1.0), 0.0)
                amt_v = np.where(valid, am20, 0.0)
                cnt = np.sum(valid, axis=0)
                amt_sum = np.sum(amt_v, axis=0)
                mf_sum = np.sum(clv * amt_v, axis=0)
                f_cmf = np.where(
                    (cnt >= 15) & (amt_sum > 0.0),
                    np.clip(mf_sum / np.where(amt_sum > 0.0, amt_sum, 1.0), -1.0, 1.0),
                    np.nan,
                )

        # 2) 60d adjusted-price high proximity (strictly <= sig_date)
        adj_win = adj_dates[adj_dates <= sig_date][-high_window:]
        if len(adj_win) < 40 or sig_date not in warmup_adj.index:
            f_hp = np.full(len(codes), np.nan, dtype=float)
        else:
            px60 = warmup_adj.reindex(index=adj_win, columns=codes).to_numpy(dtype=float)
            px_now = warmup_adj.reindex(index=[sig_date], columns=codes).to_numpy(dtype=float)[0]
            with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
                warnings.simplefilter("ignore", RuntimeWarning)
                valid_px = np.isfinite(px60) & (px60 > 0.0)
                cnt_px = np.sum(valid_px, axis=0)
                hi60 = np.nanmax(np.where(valid_px, px60, np.nan), axis=0)
                ok_hp = (cnt_px >= 40) & np.isfinite(px_now) & (px_now > 0.0) & np.isfinite(hi60) & (hi60 > 0.0)
                f_hp = np.where(ok_hp, np.clip(px_now / np.where(ok_hp, hi60, 1.0), 0.0, 1.0), np.nan)

        d_list.extend([sig_date] * len(codes))
        c_list.extend(codes)
        cmf_list.extend(f_cmf.tolist())
        hp_list.extend(f_hp.tolist())

    return pd.DataFrame(
        {
            "date": d_list,
            "code": c_list,
            "raw_cmf_20": cmf_list,
            "raw_high_prox_60": hp_list,
        }
    )


def attach_pillar2_scores(
    scored: pd.DataFrame,
    warmup_adj: pd.DataFrame,
    market_close: pd.Series,
    trailing_q: pd.DataFrame,
    ohlcv_complete: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Attach Pillar 2 raw signals, OLS-orthogonalized ranks (vs Pillar 1), and frozen composite score."""
    orig_index = scored.index
    drop_existing = [
        c for c in ("raw_resid_mom", "raw_roe_accel", "raw_cfo_accel", "raw_cmf_20", "raw_high_prox_60") if c in scored.columns
    ]
    out = scored.drop(columns=drop_existing).copy()

    rmom_df = compute_residual_momentum_60d(warmup_adj, market_close, out)
    out = out.merge(rmom_df, on=["date", "code"], how="left", validate="1:1")
    out.index = orig_index

    accel_df = compute_pit_roe_cfo_acceleration(out[["date", "code"]], trailing_q)
    out["raw_roe_accel"] = accel_df["raw_roe_accel"]
    out["raw_cfo_accel"] = accel_df["raw_cfo_accel"]

    mf_df = compute_moneyflow_high_proximity(ohlcv_complete, warmup_adj, out)
    out = out.merge(mf_df, on=["date", "code"], how="left", validate="1:1")
    out.index = orig_index

    gcols = ("date", "band", "industry")
    slice_cols = ("date", "band")

    out["f_resid_mom_raw"] = group_pct_rank(out, out["raw_resid_mom"], gcols)

    r_roe_acc = group_pct_rank(out, out["raw_roe_accel"], gcols)
    r_cfo_acc = group_pct_rank(out, out["raw_cfo_accel"], gcols)
    is_fin = out["industry"].isin(FINANCIAL_INDUSTRIES)
    raw_accel_blend = r_roe_acc.where(is_fin, 0.5 * r_roe_acc.fillna(0.5) + 0.5 * r_cfo_acc.fillna(0.5))
    out["f_roe_accel_raw"] = group_pct_rank(out, raw_accel_blend, gcols)

    r_cmf = group_pct_rank(out, out["raw_cmf_20"], gcols)
    r_hp = group_pct_rank(out, out["raw_high_prox_60"], gcols)
    raw_mf_blend = 0.5 * r_cmf.fillna(0.5) + 0.5 * r_hp.fillna(0.5)
    out["f_moneyflow_str_raw"] = group_pct_rank(out, raw_mf_blend, gcols)

    # Sequential OLS orthogonalization against Pillar 1 anchors and earlier Pillar 2 factors
    out["f_resid_mom_ortho"] = orthogonalize_and_rank(
        out,
        "f_resid_mom_raw",
        PILLAR1_CONTROL_FACTORS,
        slice_cols=slice_cols,
        rank_cols=gcols,
    )
    out["f_roe_accel_ortho"] = orthogonalize_and_rank(
        out,
        "f_roe_accel_raw",
        (*PILLAR1_CONTROL_FACTORS, "f_resid_mom_ortho"),
        slice_cols=slice_cols,
        rank_cols=gcols,
    )
    out["f_moneyflow_str_ortho"] = orthogonalize_and_rank(
        out,
        "f_moneyflow_str_raw",
        (*PILLAR1_CONTROL_FACTORS, "f_resid_mom_ortho", "f_roe_accel_ortho"),
        slice_cols=slice_cols,
        rank_cols=gcols,
    )

    # Frozen a-priori Pillar 2 composite (zero grid search)
    out["ts3_pillar2_core"] = (
        0.40 * out["f_resid_mom_ortho"].fillna(0.5)
        + 0.35 * out["f_roe_accel_ortho"].fillna(0.5)
        + 0.25 * out["f_moneyflow_str_ortho"].fillna(0.5)
    )

    # Reference Pillar 1 band-specific flagship score for cross-sectional comparison
    p1_vals = pd.Series(np.nan, index=out.index, dtype=float)
    for band_name, score_col in BAND_FLAGSHIP_SCORE.items():
        if score_col in out.columns:
            mask = out["band"].astype(str) == band_name
            p1_vals.loc[mask] = out.loc[mask, score_col]
    out["p1_band_score"] = p1_vals
    return out


def compute_pillar_orthogonality_audit(
    scored: pd.DataFrame,
    long_ledgers: dict[str, pd.DataFrame],
    neutral_ledgers: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Measure cross-sectional score correlation and realized daily return correlation between Pillar 1 and Pillar 2."""
    rows: list[dict[str, object]] = []
    dates_s = pd.to_datetime(scored["date"])
    win_masks = {
        "2020_2025": (dates_s >= "2020-01-01") & (dates_s <= "2025-12-31"),
        "2026_01_09": (dates_s >= "2026-01-01") & (dates_s <= "2026-09-30"),
        "2020_2026": (dates_s >= "2020-01-01") & (dates_s <= "2026-09-30"),
    }

    cmp_cols = ["p1_band_score", *PILLAR1_CONTROL_FACTORS]
    for win_name, mask in win_masks.items():
        sub = scored.loc[mask]
        if sub.empty:
            continue
        for ccol in cmp_cols:
            if ccol not in sub.columns or "ts3_pillar2_core" not in sub.columns:
                continue
            corrs: list[float] = []
            for _, grp in sub.groupby(["date", "band"], observed=True):
                pair = grp[["ts3_pillar2_core", ccol]].dropna()
                if len(pair) >= 20 and pair["ts3_pillar2_core"].nunique() > 1 and pair[ccol].nunique() > 1:
                    val = float(pair["ts3_pillar2_core"].corr(pair[ccol], method="spearman"))
                    if np.isfinite(val):
                        corrs.append(val)
            if corrs:
                rows.append(
                    dict(
                        metric_type="cross_sectional_spearman",
                        window=win_name,
                        pair=f"ts3_pillar2_core_vs_{ccol}",
                        n_obs=len(corrs),
                        mean_corr=float(np.mean(corrs)),
                        max_abs_corr=float(np.max(np.abs(corrs))),
                    )
                )

    for line_name, k1, k2, src in (
        ("long_all4", "combo/pillar1_long", "combo/pillar2_long", long_ledgers),
        ("neutral_20m", "neutral/pillar1_base", "neutral/pillar2_pure", neutral_ledgers),
    ):
        if k1 not in src or k2 not in src:
            continue
        df = pd.concat(
            [src[k1]["returns"].iloc[1:].rename("p1"), src[k2]["returns"].iloc[1:].rename("p2")],
            axis=1,
        ).dropna()
        if df.empty:
            continue
        r_idx = pd.DatetimeIndex(df.index)
        r_masks = {
            "2020_2025": (r_idx >= "2020-01-01") & (r_idx <= "2025-12-31"),
            "2026_01_09": (r_idx >= "2026-01-01") & (r_idx <= "2026-09-30"),
            "2020_2026": (r_idx >= "2020-01-01") & (r_idx <= "2026-09-30"),
        }
        q10 = float(df["p1"].quantile(0.10))
        r_masks["p1_worst_10pct_days"] = df["p1"] <= q10

        for w_name, rm in r_masks.items():
            sub_r = df.loc[rm]
            if len(sub_r) >= 10:
                cval = float(sub_r["p1"].corr(sub_r["p2"]))
                rows.append(
                    dict(
                        metric_type="daily_return_pearson",
                        window=w_name,
                        pair=f"{line_name}:p2_vs_p1",
                        n_obs=len(sub_r),
                        mean_corr=cval,
                        max_abs_corr=abs(cval),
                    )
                )

    return pd.DataFrame(rows)


def _blend_daily_ledger(ledgers: dict[str, pd.DataFrame], weights: dict[str, float], capital: float) -> pd.DataFrame:
    parts = [ledgers[k]["returns"] * float(w) for k, w in weights.items()]
    rets = pd.concat(parts, axis=1).sum(axis=1)
    rets.iloc[0] = 0.0
    eq = float(capital) * (1.0 + rets).cumprod()
    dd = eq / eq.cummax() - 1.0
    return pd.DataFrame(
        {"equity": eq, "returns": rets, "drawdown": dd, "cash": 0.0, "turnover": 0.0, "costs": 0.0},
        index=rets.index,
    )


def run_pillar2_alpha_study(
    capital: float = DEFAULT_NEUTRAL_CAPITAL,
    paths: DataPaths | None = None,
) -> Path:
    """Execute sealed TS 3.0 Stage 2 Pillar 2 orthogonal Alpha & dual-pillar neutral evaluation."""
    store = CausalStore(paths)
    ds = store.load_ashare()
    dividends = store.load_dividends()

    ends = ds.calendar[~ds.calendar.to_period("M").duplicated(keep="last")]
    monthly_signals = ends[:-1]

    protocol: dict[str, object] = {
        "track": "equities_pillar2_alpha_3_1",
        "capital": float(capital),
        "bands": list(ALL_BANDS),
        "pillar2_weights": {"f_resid_mom_ortho": 0.40, "f_roe_accel_ortho": 0.35, "f_moneyflow_str_ortho": 0.25},
        "pillar1_control_factors": list(PILLAR1_CONTROL_FACTORS),
        "dual_pillar_blends": ["70_30", "50_50"],
        "max_vif_ceiling": 1.5,
        "includes_fifo_dividend_tax": True,
    }

    with ExperimentRun("ts3_pillar2_alpha_v31", protocol, paths=store.paths) as run:
        _, base_scored = build_ts2_equity_panel(store, monthly_signals, bands=ALL_BANDS)
        ohlcv_complete = store.load_ashare_complete_ohlcv(sorted(base_scored["code"].unique().tolist()))
        scored = attach_pillar2_scores(
            base_scored,
            ds.warmup_adj,
            ds.indices["000300"]["close"],
            ds.trailing_quarterly,
            ohlcv_complete,
        )

        # 1) VIF check across pure Pillar 2 and joint Pillar 1 + Pillar 2 recipes
        vif_df = compute_vif_table(scored, PILLAR2_RECIPES)
        vif_df.to_csv(run.dir / "pillar2_vif_audit.csv", index=False)
        if not vif_df.empty and float(vif_df["vif"].max()) >= 1.5:
            raise ValueError(f"VIF ceiling (>= 1.5) violated in Pillar 2 recipes: max={vif_df['vif'].max():.4f}")

        # 2) Cross-sectional Spearman RankIC + Newey-West HAC audit
        ic_cols = [
            "f_resid_mom_raw",
            "f_resid_mom_ortho",
            "f_roe_accel_raw",
            "f_roe_accel_ortho",
            "f_moneyflow_str_raw",
            "f_moneyflow_str_ortho",
            "ts3_pillar2_core",
            "p1_band_score",
        ]
        ic_df = audit_cross_sectional_rank_ic(scored, ds.warmup_adj, ic_cols)
        ic_df.to_csv(run.dir / "pillar2_ic_audit.csv", index=False)

        # 3) Band-level after-tax FIFO long ledgers for Pillar 1 and Pillar 2
        band_p1: dict[str, pd.DataFrame] = {}
        band_p2: dict[str, pd.DataFrame] = {}
        long_ledgers: dict[str, pd.DataFrame] = {}
        orders_list: list[pd.DataFrame] = []

        for band in ALL_BANDS:
            sub = scored[scored["band"] == band]
            for label, sc_col, store_map in (
                (f"{band}/pillar1", BAND_FLAGSHIP_SCORE[band], band_p1),
                (f"{band}/pillar2", "ts3_pillar2_core", band_p2),
            ):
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
                led_post, _ = audit_fifo_dividend_withholding_tax(ds.panel, led_pre, ords, dividends)
                store_map[band] = led_post
                long_ledgers[label] = led_post
                orders_list.append(ords.assign(strategy=label))

        # 4) Equal-weighted 4-band long composites
        long_ledgers["combo/pillar1_long"] = _blend_daily_ledger(
            band_p1, {b: 0.25 for b in ALL_BANDS}, DEFAULT_EQUITY_CAPITAL
        )
        long_ledgers["combo/pillar2_long"] = _blend_daily_ledger(
            band_p2, {b: 0.25 for b in ALL_BANDS}, DEFAULT_EQUITY_CAPITAL
        )
        band_70_30 = {b: _blend_daily_ledger({"p1": band_p1[b], "p2": band_p2[b]}, {"p1": 0.70, "p2": 0.30}, DEFAULT_EQUITY_CAPITAL) for b in ALL_BANDS}
        band_50_50 = {b: _blend_daily_ledger({"p1": band_p1[b], "p2": band_p2[b]}, {"p1": 0.50, "p2": 0.50}, DEFAULT_EQUITY_CAPITAL) for b in ALL_BANDS}
        long_ledgers["combo/dual_70_30_long"] = _blend_daily_ledger(
            band_70_30, {b: 0.25 for b in ALL_BANDS}, DEFAULT_EQUITY_CAPITAL
        )
        long_ledgers["combo/dual_50_50_long"] = _blend_daily_ledger(
            band_50_50, {b: 0.25 for b in ALL_BANDS}, DEFAULT_EQUITY_CAPITAL
        )

        # 5) 20M CNY post-tax discrete IC+IM market-neutral lines + lagged CH-3 RF cash yield
        im_close = ds.indices["000852"]["close"]
        ic_close = ds.indices["000905"]["close"]
        neutral_ledgers: dict[str, pd.DataFrame] = {}
        neutral_rows: list[dict[str, object]] = []

        for n_name, b_map in (
            ("neutral/pillar1_base", band_p1),
            ("neutral/pillar2_pure", band_p2),
            ("neutral/dual_70_30", band_70_30),
            ("neutral/dual_50_50", band_50_50),
        ):
            r_mat = pd.DataFrame({b: b_map[b]["returns"] for b in NEUTRAL_BAND_COLUMNS})
            w_eq = pd.DataFrame(0.25, index=r_mat.index, columns=list(NEUTRAL_BAND_COLUMNS))
            disc_led, d_stats = replay_dynamic_dual_discrete_futures_hedged(
                r_mat,
                w_eq,
                im_close,
                ic_close,
                capital=capital,
                fracture_guard=True,
            )
            enh_led, c_stats = apply_free_margin_cash_yield(disc_led, ds.ch3)
            neutral_ledgers[n_name] = enh_led

            row_m: dict[str, object] = {"strategy": n_name, **d_stats, **c_stats}
            for phase_key, (p_start, p_end) in ASHARE_PHASES.items():
                blk = enh_led.iloc[1:].loc[p_start:p_end]
                n_m = len(blk.index.to_period("M").unique())
                st = summarize_daily_ledger(blk, n_m, annualize=(phase_key != "new"))
                for sk in ("net_return", "annual", "sharpe", "max_dd", "vol"):
                    if sk in st:
                        row_m[f"{sk}_{phase_key}"] = st[sk]
            neutral_rows.append(row_m)

        pd.DataFrame(neutral_rows).to_csv(run.dir / "pillar2_neutral_summary.csv", index=False)

        # 6) Orthogonality audit (cross-sectional score + daily return correlations)
        ortho_df = compute_pillar_orthogonality_audit(scored, long_ledgers, neutral_ledgers)
        ortho_df.to_csv(run.dir / "pillar_orthogonality_audit.csv", index=False)

        all_ledgers = {**long_ledgers, **neutral_ledgers}
        monthly_df = pd.DataFrame(
            {
                k: (1.0 + v["returns"].iloc[1:]).groupby(v.index[1:].to_period("M")).prod() - 1.0
                for k, v in all_ledgers.items()
            }
        )
        monthly_df.index = monthly_df.index.to_timestamp(how="end").normalize()
        monthly_df.to_csv(run.dir / "monthly.csv")

        summary_rows = []
        for phase, (p_start, p_end) in ASHARE_PHASES.items():
            n_m = len(monthly_df.loc[p_start:p_end])
            for name, led in all_ledgers.items():
                blk = led.iloc[1:].loc[p_start:p_end]
                row = summarize_daily_ledger(blk, n_m, annualize=(phase != "new"))
                row.update(phase=phase, strategy=name, months=n_m)
                summary_rows.append(row)
        pd.DataFrame(summary_rows).to_csv(run.dir / "pillar2_summary.csv", index=False)

        ch3_rows = []
        for name in all_ledgers:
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
            for k, v in all_ledgers.items()
        ]
        pd.concat(daily_frames, ignore_index=True).to_parquet(run.dir / "daily.parquet", index=False)
        pd.concat(orders_list, ignore_index=True).to_parquet(run.dir / "execution_orders.parquet", index=False)
        return run.dir


__all__ = [
    "PILLAR1_CONTROL_FACTORS",
    "PILLAR2_FACTORS",
    "PILLAR2_RECIPES",
    "attach_pillar2_scores",
    "compute_moneyflow_high_proximity",
    "compute_pillar_orthogonality_audit",
    "compute_pit_roe_cfo_acceleration",
    "compute_residual_momentum_60d",
    "run_pillar2_alpha_study",
]
