"""Causal market-neutral cross-band residual allocator and free-margin risk-free cash yield enhancement."""
from __future__ import annotations

from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun, save_json
from ..audit.stats import ch3_regression, evaluate_matrix
from ..config import (
    ALL_BANDS,
    DEFAULT_EQUITY_CAPITAL,
    HEDGE_BETA_FRACTURE_WARN,
    HEDGE_CORR_FRACTURE_WARN,
    DataPaths,
)
from ..data.store import CausalStore
from .execution import audit_holdings, replay
from .factors import build_ts2_equity_panel
from .hedging_reality import audit_fifo_dividend_withholding_tax
from .portfolio import build_targets
from .study import BAND_FLAGSHIP_SCORE, summarize_daily_ledger

NEUTRAL_BAND_COLUMNS: tuple[str, ...] = ("20-50", "50-100", "100-200", "200-500")
DEFAULT_NEUTRAL_CAPITAL: float = 20_000_000.0


def _project_bounded_simplex(raw_weights: np.ndarray, min_weight: float, max_weight: float) -> np.ndarray:
    """Scale positive raw weights onto the bounded simplex `[min_weight, max_weight]^K` summing to 1.0."""
    k = len(raw_weights)
    if min_weight < 0.0 or min_weight > max_weight or max_weight > 1.0:
        raise ValueError(f"invalid weight bounds [{min_weight}, {max_weight}]")
    if k * min_weight > 1.0 + 1e-9 or k * max_weight < 1.0 - 1e-9:
        raise ValueError(f"infeasible simplex bounds [{min_weight}, {max_weight}] for {k} bands")

    r = np.asarray(raw_weights, dtype=float)
    if not np.isfinite(r).all() or float(np.sum(r)) <= 0.0:
        return np.full(k, 1.0 / k, dtype=float)

    w0 = r / float(np.sum(r))
    if bool(np.all((w0 >= min_weight) & (w0 <= max_weight))):
        return w0

    r_pos = np.maximum(r, 1e-18)
    lo = 0.0
    hi = max_weight / float(np.min(r_pos)) * 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if float(np.clip(mid * r_pos, min_weight, max_weight).sum()) < 1.0:
            lo = mid
        else:
            hi = mid

    w = np.clip(0.5 * (lo + hi) * r_pos, min_weight, max_weight)
    diff = 1.0 - float(w.sum())
    if abs(diff) > 0.0:
        free = (w > min_weight + 1e-12) & (w < max_weight - 1e-12)
        target_idx = int(np.argmax(free)) if bool(free.any()) else int(np.argmax(w))
        w[target_idx] = float(np.clip(w[target_idx] + diff, min_weight, max_weight))
    return w


def compute_causal_band_residual_weights(
    band_returns: pd.DataFrame,
    im_returns: pd.Series,
    ic_returns: pd.Series,
    *,
    lookback: int = 60,
    min_weight: float = 0.12,
    max_weight: float = 0.42,
) -> pd.DataFrame:
    """Compute strictly causal monthly band weights inversely proportional to hedged residual downside volatility.

    On the first trading day `i` of each month (`months[i] != months[i - 1]` and `i >= lookback`),
    uses strictly lagged window `[i - lookback : i]` (zero look-ahead into day `i` or future):
    - `"20-50"` and `"50-100"` hedged against `im_returns` (`000852`) via window OLS residual `eps = y - beta * x`;
    - `"100-200"` and `"200-500"` hedged against `ic_returns` (`000905`) via window OLS residual `eps = y - beta * x`;
    - Annualized residual downside semi-volatility `down_vol = sqrt(mean(minimum(eps, 0.0)**2) * 252.0)`;
    - Inverse downside-vol raw score `1.0 / maximum(down_vol, 0.015)` projected onto `[min_weight, max_weight]`
      with exact sum `1.0`. Holds `[0.25, 0.25, 0.25, 0.25]` for `i < lookback` and carries weights within months.
    """
    if lookback < 10:
        raise ValueError("lookback must be >= 10")
    missing = [c for c in NEUTRAL_BAND_COLUMNS if c not in band_returns.columns]
    if missing:
        raise KeyError(f"band_returns missing required columns: {missing}")
    # Validate bounds early even if series is shorter than lookback
    _project_bounded_simplex(np.ones(len(NEUTRAL_BAND_COLUMNS), dtype=float), min_weight, max_weight)

    idx = pd.DatetimeIndex(band_returns.index)
    cols = list(NEUTRAL_BAND_COLUMNS)
    y_mat = band_returns[cols].to_numpy(dtype=float)
    im_arr = im_returns.reindex(idx).fillna(0.0).to_numpy(dtype=float)
    ic_arr = ic_returns.reindex(idx).fillna(0.0).to_numpy(dtype=float)
    months = idx.to_period("M")

    n_days = len(idx)
    weights = np.empty((n_days, len(cols)), dtype=float)
    cur_w = np.full(len(cols), 0.25, dtype=float)

    for i in range(n_days):
        if i >= lookback and i > 0 and months[i] != months[i - 1]:
            raw_w = np.empty(len(cols), dtype=float)
            x_im = im_arr[i - lookback : i]
            x_ic = ic_arr[i - lookback : i]
            for j in range(len(cols)):
                y_win = y_mat[i - lookback : i, j]
                x_win = x_im if j < 2 else x_ic
                mask = np.isfinite(y_win) & np.isfinite(x_win)
                if int(mask.sum()) >= 10:
                    ym = y_win[mask]
                    xm = x_win[mask]
                    var_x = float(np.var(xm, ddof=1))
                    if var_x > 1e-12:
                        cov_xy = float(np.cov(ym, xm, ddof=1)[0, 1])
                        beta = cov_xy / var_x
                    else:
                        beta = 0.0
                    eps = ym - beta * xm
                    neg_eps = np.minimum(eps, 0.0)
                    down_vol = float(np.sqrt(np.mean(neg_eps * neg_eps) * 252.0))
                else:
                    down_vol = 0.10
                raw_w[j] = 1.0 / max(down_vol, 0.015)
            cur_w = _project_bounded_simplex(raw_w, min_weight, max_weight)
        weights[i] = cur_w

    return pd.DataFrame(weights, index=band_returns.index, columns=cols)


def apply_free_margin_cash_yield(
    discrete_ledger: pd.DataFrame,
    ch3_monthly: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Accrue strictly causal lagged risk-free yield on unencumbered cash outside futures margin requirements.

    On trading day `d`, uses only the latest known historical monthly `rf_mon` from a calendar month strictly
    prior to `d`'s month (`rf_day = (1.0 + rf_mon_lag)**(1.0 / 21.0) - 1.0`, falling back to the earliest
    known month or `0.0` if unavailable), and compounds exact daily returns to preserve accounting identities.
    """
    required_cols = {"equity", "returns", "drawdown", "cash", "turnover", "costs"}
    missing = required_cols - set(discrete_ledger.columns)
    if missing:
        raise KeyError(f"discrete_ledger missing required columns: {sorted(missing)}")
    if "rf_mon" not in ch3_monthly.columns:
        raise KeyError("ch3_monthly must contain 'rf_mon' column")

    idx = pd.DatetimeIndex(discrete_ledger.index)
    n_days = len(idx)
    if n_days == 0:
        raise ValueError("discrete_ledger cannot be empty")

    rf_series = ch3_monthly["rf_mon"].dropna().astype(float)
    if len(rf_series) == 0:
        rf_mon_lags = np.zeros(n_days, dtype=float)
    else:
        if isinstance(rf_series.index, pd.PeriodIndex):
            rf_periods = rf_series.index.asfreq("M")
        else:
            rf_periods = pd.DatetimeIndex(rf_series.index).to_period("M")
        rf_by_month = rf_series.groupby(rf_periods).last().sort_index()
        known_ordinals = np.asarray([p.ordinal for p in rf_by_month.index], dtype=np.int64)
        known_vals = rf_by_month.to_numpy(dtype=float)
        earliest_rf = float(known_vals[0]) if np.isfinite(known_vals[0]) else 0.0

        day_ordinals = np.asarray([p.ordinal for p in idx.to_period("M")], dtype=np.int64)
        pos = np.searchsorted(known_ordinals, day_ordinals, side="left") - 1
        rf_mon_lags = np.where(pos >= 0, known_vals[np.maximum(pos, 0)], earliest_rf)
        rf_mon_lags = np.where(np.isfinite(rf_mon_lags), rf_mon_lags, 0.0)

    rf_days = np.power(np.maximum(1.0 + rf_mon_lags, 1e-6), 1.0 / 21.0) - 1.0

    eq_orig = discrete_ledger["equity"].to_numpy(dtype=float)
    r_orig = discrete_ledger["returns"].to_numpy(dtype=float)
    cash_orig = discrete_ledger["cash"].to_numpy(dtype=float)
    has_margin_util = "margin_utilization" in discrete_ledger.columns
    m_util_arr = (
        discrete_ledger["margin_utilization"].to_numpy(dtype=float)
        if has_margin_util
        else np.empty(0, dtype=float)
    )

    r_enh = np.zeros(n_days, dtype=float)
    free_cash_shares = np.zeros(n_days, dtype=float)

    for i in range(1, n_days):
        cash_share = float(np.clip(cash_orig[i - 1] / max(eq_orig[i - 1], 1e-9), 0.0, 1.0))
        if has_margin_util:
            m_prev = float(m_util_arr[i - 1])
            m_clip = float(np.clip(m_prev, 0.0, 1.0)) if np.isfinite(m_prev) else 0.65
            free_share = cash_share * max(0.0, 1.0 - m_clip)
        else:
            free_share = cash_share * 0.35
        free_cash_shares[i] = free_share
        r_enh[i] = r_orig[i] + free_share * float(rf_days[i])

    eq_enh = float(eq_orig[0]) * np.cumprod(1.0 + r_enh)
    dd_enh = eq_enh / np.maximum.accumulate(eq_enh) - 1.0
    scale_ratio = np.where(eq_orig > 0.0, eq_enh / eq_orig, 1.0)
    cash_enh = np.maximum(0.0, cash_orig * scale_ratio)

    enhanced = discrete_ledger.copy()
    enhanced["equity"] = eq_enh
    enhanced["returns"] = r_enh
    enhanced["drawdown"] = dd_enh
    enhanced["cash"] = cash_enh

    if n_days > 1:
        n_months = len(idx[1:].to_period("M").unique())
        ann_power = (12.0 / n_months) if n_months >= 12 else (252.0 / float(n_days - 1))
        ann_orig = float((eq_orig[-1] / max(eq_orig[0], 1e-9)) ** ann_power - 1.0)
        ann_enh = float((eq_enh[-1] / max(eq_enh[0], 1e-9)) ** ann_power - 1.0)
        mean_free = float(np.mean(free_cash_shares[1:]))
        mean_ann_rf = float(np.mean(np.power(1.0 + rf_days[1:], 252.0) - 1.0))
        boost_bps = float((ann_enh - ann_orig) * 10_000.0)
    else:
        mean_free = 0.0
        mean_ann_rf = 0.0
        boost_bps = 0.0

    stats = dict(
        mean_free_cash_share=mean_free,
        mean_annualized_rf=mean_ann_rf,
        cash_yield_boost_bps=boost_bps,
    )
    return enhanced, stats


def _causal_leg_beta_and_fracture(
    leg_hist: np.ndarray,
    idx_hist: np.ndarray,
    *,
    lookback: int = 60,
    min_beta: float = 0.50,
    max_beta: float = 1.30,
    corr_warn: float = HEDGE_CORR_FRACTURE_WARN,
    beta_warn: float = HEDGE_BETA_FRACTURE_WARN,
) -> tuple[float, float, bool]:
    """Estimate causal OLS beta and style-fracture alert strictly from historical slice `[:i]`."""
    n = min(len(leg_hist), len(idx_hist))
    if n < 20:
        return 1.0, np.nan, False
    yp = leg_hist[-lookback:]
    xm = idx_hist[-lookback:]
    ok = np.isfinite(yp) & np.isfinite(xm)
    if int(ok.sum()) < 20:
        return 1.0, np.nan, False
    y_s = yp[ok]
    x_s = xm[ok]
    vx = float(np.var(x_s, ddof=1))
    vy = float(np.var(y_s, ddof=1))
    if vx <= 1e-12:
        return 1.0, np.nan, False
    cov = float(np.cov(y_s, x_s, ddof=1)[0, 1])
    raw_beta = cov / vx
    est_beta = float(np.clip(raw_beta, min_beta, max_beta))
    is_frac = False
    if n >= lookback and vy > 1e-12:
        corr = cov / sqrt(vx * vy)
        is_frac = bool((corr < corr_warn) and (raw_beta < beta_warn))
    return est_beta, raw_beta, is_frac


def replay_dynamic_dual_discrete_futures_hedged(
    band_returns: pd.DataFrame,
    band_weights: pd.DataFrame,
    im_index_close: pd.Series,
    ic_index_close: pd.Series,
    *,
    capital: float = DEFAULT_NEUTRAL_CAPITAL,
    contract_multiplier: float = 200.0,
    margin_rate: float = 0.15,
    max_margin_buffer_usage: float = 0.90,
    equity_alloc: float = 0.80,
    im_basis_cost: float = 0.06,
    ic_basis_cost: float = 0.045,
    hedge_fee_bps: float = 5.0,
    lookback: int = 60,
    beta_deadband: float = 0.08,
    fracture_guard: bool = True,
    fracture_delever: float = 0.75,
    stock_rebal_fee_bps: float = 15.0,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Simulate dynamic 4-band stock portfolio hedged via dual 200-CNY/pt integer-lot IM & IC futures.

    Tracks combined account equity, deducts `15.0 bps` on monthly cross-band weight turnover `|w_t - w_{t-1}|_1`,
    sizes discrete integer IM (`000852`) and IC (`000905`) contracts against dynamic leg budgets `eq * w_sm_t`
    and `eq * (1 - w_sm_t)` strictly from `t - 1` index closes, and records combined `margin_utilization`.
    """
    if capital <= 0.0 or contract_multiplier <= 0.0 or not (0.05 <= margin_rate <= 0.50):
        raise ValueError("invalid capital, contract_multiplier, or margin_rate")

    cols = list(NEUTRAL_BAND_COLUMNS)
    idx = pd.DatetimeIndex(band_returns.index)
    r_mat = band_returns[cols].to_numpy(dtype=float)
    w_mat = band_weights.reindex(idx)[cols].to_numpy(dtype=float)

    im_px = im_index_close.reindex(idx).ffill().to_numpy(dtype=float)
    ic_px = ic_index_close.reindex(idx).ffill().to_numpy(dtype=float)
    im_ret = pd.Series(im_px, index=idx).pct_change(fill_method=None).fillna(0.0).to_numpy(dtype=float)
    ic_ret = pd.Series(ic_px, index=idx).pct_change(fill_method=None).fillna(0.0).to_numpy(dtype=float)
    months = idx.to_period("M")

    eq = peak = float(capital)
    cur_alloc_sm = float(equity_alloc)
    cur_alloc_ml = float(equity_alloc)
    target_ratio_sm = 1.0
    target_ratio_ml = 1.0

    w0 = w_mat[0]
    w_sm0 = float(w0[0] + w0[1])
    w_ml0 = float(1.0 - w_sm0)
    im_lot_0 = float(im_px[0]) * contract_multiplier
    ic_lot_0 = float(ic_px[0]) * contract_multiplier

    avail_m_sm0 = (eq * w_sm0) * (1.0 - cur_alloc_sm) * max_margin_buffer_usage
    max_lots_sm0 = int(avail_m_sm0 // max(im_lot_0 * margin_rate, 1e-9))
    cur_lots_sm = max(
        0,
        min(int(round(((eq * w_sm0) * cur_alloc_sm * target_ratio_sm) / max(im_lot_0, 1e-9))), max_lots_sm0),
    )

    avail_m_ml0 = (eq * w_ml0) * (1.0 - cur_alloc_ml) * max_margin_buffer_usage
    max_lots_ml0 = int(avail_m_ml0 // max(ic_lot_0 * margin_rate, 1e-9))
    cur_lots_ml = max(
        0,
        min(int(round(((eq * w_ml0) * cur_alloc_ml * target_ratio_ml) / max(ic_lot_0, 1e-9))), max_lots_ml0),
    )

    margin_capped_rebalances = 0
    total_rebalances = 0
    exposure_gaps: list[float] = []
    margin_utils: list[float] = []
    cross_band_turnovers: list[float] = []
    rows = []

    for i in range(len(idx)):
        w_i = w_mat[i]
        w_sm_i = float(np.clip(w_i[0] + w_i[1], 1e-6, 1.0 - 1e-6))
        w_ml_i = float(1.0 - w_sm_i)

        fut_rebal_delta = 0.0
        stock_rebal_delta = 0.0

        if i > 0 and months[i] != months[i - 1]:
            total_rebalances += 1
            cross_turn = float(np.abs(w_i - w_mat[i - 1]).sum())
            cross_band_turnovers.append(cross_turn)

            sm_hist = (w_i[0] * r_mat[:i, 0] + w_i[1] * r_mat[:i, 1]) / w_sm_i
            ml_hist = (w_i[2] * r_mat[:i, 2] + w_i[3] * r_mat[:i, 3]) / w_ml_i

            est_sm, raw_b_sm, frac_sm = _causal_leg_beta_and_fracture(sm_hist, im_ret[:i], lookback=lookback)
            est_ml, raw_b_ml, frac_ml = _causal_leg_beta_and_fracture(ml_hist, ic_ret[:i], lookback=lookback)

            is_frac_sm = fracture_guard and frac_sm
            desired_alloc_sm = float(equity_alloc * fracture_delever) if is_frac_sm else float(equity_alloc)
            if is_frac_sm:
                est_sm = float(np.clip(raw_b_sm if np.isfinite(raw_b_sm) else 0.35, 0.25, 0.50))

            is_frac_ml = fracture_guard and frac_ml
            desired_alloc_ml = float(equity_alloc * fracture_delever) if is_frac_ml else float(equity_alloc)
            if is_frac_ml:
                est_ml = float(np.clip(raw_b_ml if np.isfinite(raw_b_ml) else 0.35, 0.25, 0.50))

            delta_alloc_sm = abs(desired_alloc_sm - cur_alloc_sm)
            delta_alloc_ml = abs(desired_alloc_ml - cur_alloc_ml)
            if delta_alloc_sm > 1e-9:
                cur_alloc_sm = desired_alloc_sm
            if delta_alloc_ml > 1e-9:
                cur_alloc_ml = desired_alloc_ml

            if abs(est_sm - target_ratio_sm) >= beta_deadband or delta_alloc_sm > 1e-9:
                target_ratio_sm = est_sm
            if abs(est_ml - target_ratio_ml) >= beta_deadband or delta_alloc_ml > 1e-9:
                target_ratio_ml = est_ml

            stock_rebal_delta = cross_turn + w_sm_i * delta_alloc_sm + w_ml_i * delta_alloc_ml

            cap_sm = eq * w_sm_i
            cap_ml = eq * w_ml_i
            ref_im_lot = float(im_px[i - 1]) * contract_multiplier
            ref_ic_lot = float(ic_px[i - 1]) * contract_multiplier

            des_lots_sm = int(round((cap_sm * cur_alloc_sm * target_ratio_sm) / max(ref_im_lot, 1e-9)))
            max_lots_sm = int((cap_sm * (1.0 - cur_alloc_sm) * max_margin_buffer_usage) // max(ref_im_lot * margin_rate, 1e-9))
            des_lots_ml = int(round((cap_ml * cur_alloc_ml * target_ratio_ml) / max(ref_ic_lot, 1e-9)))
            max_lots_ml = int((cap_ml * (1.0 - cur_alloc_ml) * max_margin_buffer_usage) // max(ref_ic_lot * margin_rate, 1e-9))

            if des_lots_sm > max_lots_sm or des_lots_ml > max_lots_ml:
                margin_capped_rebalances += 1

            new_lots_sm = max(0, min(des_lots_sm, max_lots_sm))
            new_lots_ml = max(0, min(des_lots_ml, max_lots_ml))

            if new_lots_sm != cur_lots_sm:
                fut_rebal_delta += abs(new_lots_sm - cur_lots_sm) * ref_im_lot / max(eq, 1e-9)
                cur_lots_sm = new_lots_sm
            if new_lots_ml != cur_lots_ml:
                fut_rebal_delta += abs(new_lots_ml - cur_lots_ml) * ref_ic_lot / max(eq, 1e-9)
                cur_lots_ml = new_lots_ml

        r_sm_day = float((w_i[0] * r_mat[i, 0] + w_i[1] * r_mat[i, 1]) / w_sm_i)
        r_ml_day = float((w_i[2] * r_mat[i, 2] + w_i[3] * r_mat[i, 3]) / w_ml_i)
        long_exp_sm = w_sm_i * cur_alloc_sm
        long_exp_ml = w_ml_i * cur_alloc_ml
        total_long_exp = long_exp_sm + long_exp_ml

        if i == 0:
            net_ret = basis_drag = rebal_cost = 0.0
            actual_short_sm = (cur_lots_sm * im_lot_0) / eq
            actual_short_ml = (cur_lots_ml * ic_lot_0) / eq
        else:
            prev_im_lot = float(im_px[i - 1]) * contract_multiplier
            prev_ic_lot = float(ic_px[i - 1]) * contract_multiplier
            actual_short_sm = (cur_lots_sm * prev_im_lot) / max(eq, 1e-9)
            actual_short_ml = (cur_lots_ml * prev_ic_lot) / max(eq, 1e-9)

            long_pnl = long_exp_sm * r_sm_day + long_exp_ml * r_ml_day
            short_pnl = -actual_short_sm * float(im_ret[i]) - actual_short_ml * float(ic_ret[i])
            basis_drag = actual_short_sm * (im_basis_cost / 252.0) + actual_short_ml * (ic_basis_cost / 252.0)
            rebal_cost = (
                fut_rebal_delta * (hedge_fee_bps / 10_000.0)
                + stock_rebal_delta * (stock_rebal_fee_bps / 10_000.0)
            )
            net_ret = long_pnl + short_pnl - basis_drag - rebal_cost

        prev_eq = eq
        eq *= 1.0 + net_ret
        peak = max(peak, eq)

        actual_short_tot = actual_short_sm + actual_short_ml
        theo_short_tot = long_exp_sm * target_ratio_sm + long_exp_ml * target_ratio_ml
        exposure_gaps.append(actual_short_tot - theo_short_tot)

        reserve_cash = max(eq * max(1.0 - total_long_exp, 0.0), 1e-9)
        eod_margin_req = (
            (cur_lots_sm * float(im_px[i]) + cur_lots_ml * float(ic_px[i]))
            * contract_multiplier
            * margin_rate
        )
        m_util = eod_margin_req / reserve_cash
        margin_utils.append(m_util)

        rows.append(
            (
                eq,
                net_ret,
                eq / peak - 1.0,
                max(eq * max(1.0 - total_long_exp, 0.0), 0.0),
                fut_rebal_delta + stock_rebal_delta,
                (basis_drag + rebal_cost) * prev_eq,
                cur_lots_sm,
                cur_lots_ml,
                cur_lots_sm + cur_lots_ml,
                actual_short_tot,
                theo_short_tot,
                m_util,
            )
        )

    led = pd.DataFrame(
        rows,
        index=band_returns.index,
        columns=[
            "equity",
            "returns",
            "drawdown",
            "cash",
            "turnover",
            "costs",
            "im_short_lots",
            "ic_short_lots",
            "short_lots",
            "actual_short_exp",
            "theo_short_exp",
            "margin_utilization",
        ],
    )
    # Enforce exact floating-point compounding parity
    exact_ret = led["returns"].to_numpy(dtype=float).copy()
    exact_ret[0] = 0.0
    exact_eq = float(capital) * np.cumprod(1.0 + exact_ret)
    led["returns"] = exact_ret
    led["equity"] = exact_eq
    led["drawdown"] = exact_eq / np.maximum.accumulate(exact_eq) - 1.0

    gaps_arr = np.asarray(exposure_gaps[1:], dtype=float)
    diag_stats = dict(
        capital=float(capital),
        mean_short_lots=float(led["short_lots"].iloc[1:].mean()) if len(led) > 1 else 0.0,
        mean_im_lots=float(led["im_short_lots"].iloc[1:].mean()) if len(led) > 1 else 0.0,
        mean_ic_lots=float(led["ic_short_lots"].iloc[1:].mean()) if len(led) > 1 else 0.0,
        rmse_exposure_gap=float(np.sqrt(np.mean(gaps_arr * gaps_arr))) if len(gaps_arr) else 0.0,
        max_abs_exposure_gap=float(np.max(np.abs(gaps_arr))) if len(gaps_arr) else 0.0,
        mean_margin_utilization=float(np.mean(margin_utils[1:])) if len(margin_utils) > 1 else 0.0,
        peak_margin_utilization=float(np.max(margin_utils)) if margin_utils else 0.0,
        mean_monthly_cross_band_turnover=float(np.mean(cross_band_turnovers)) if cross_band_turnovers else 0.0,
        margin_capped_rebalances=int(margin_capped_rebalances),
        total_rebalances=int(total_rebalances),
    )
    return led, diag_stats


def run_neutral_enhancement_study(
    paths: DataPaths | None = None,
    *,
    capital: float = DEFAULT_NEUTRAL_CAPITAL,
) -> Path:
    """Execute sealed TS2 v2.5 causal band residual allocator & free-margin cash yield enhancement study."""
    store = CausalStore(paths)
    ds = store.load_ashare()
    dividends = store.load_dividends()

    ends = ds.calendar[~ds.calendar.to_period("M").duplicated(keep="last")]
    monthly_signals = ends[:-1]

    protocol = {
        "track": "equities_neutral_enhancement_2_5",
        "bands": list(ALL_BANDS),
        "capital_cny": float(capital),
        "cffex_multiplier_cny": 200.0,
        "futures_margin_rate": 0.15,
        "im_annual_basis_cost": 0.06,
        "ic_annual_basis_cost": 0.045,
        "cross_band_rebal_fee_bps": 15.0,
        "residual_downvol_lookback": 60,
        "band_weight_bounds": [0.12, 0.42],
    }

    with ExperimentRun("ts2_neutral_enhancement_v25", protocol, paths=store.paths) as run:
        _, scored = build_ts2_equity_panel(store, monthly_signals, bands=ALL_BANDS)

        after_tax_returns: dict[str, pd.Series] = {}
        for band in NEUTRAL_BAND_COLUMNS:
            sub = scored[scored["band"] == band]
            is_small = band == "20-50"
            plan = build_targets(
                sub,
                BAND_FLAGSHIP_SCORE[band],
                monthly_signals,
                industry_neutral=True,
                buffer_mult=2 if is_small else 3,
                holding_bonus=0.0 if is_small else 0.06,
                entry_gap_exclude_fraction=0.20,
                weighting="equal" if is_small else "score_invvol",
            )
            led, ords = replay(ds.panel, plan, capital=DEFAULT_EQUITY_CAPITAL, cost_mult=1.0)
            audit_holdings(ds.panel, led, ords)
            at_led, _ = audit_fifo_dividend_withholding_tax(ds.panel, led, ords, dividends)
            r_band = at_led["returns"].copy()
            r_band.iloc[0] = 0.0
            after_tax_returns[band] = r_band

        band_ret_df = pd.DataFrame(after_tax_returns)[list(NEUTRAL_BAND_COLUMNS)]
        sessions = band_ret_df.index

        csi500 = ds.indices["000905"]["close"].reindex(sessions).ffill()
        csi1000 = ds.indices["000852"]["close"].reindex(sessions).ffill()
        im_returns = csi1000.pct_change(fill_method=None).fillna(0.0)
        ic_returns = csi500.pct_change(fill_method=None).fillna(0.0)

        # 1) Equal-weight baseline (sm_eq = 0.5*20-50 + 0.5*50-100, ml_eq = 0.5*100-200 + 0.5*200-500)
        eq_weights_df = pd.DataFrame(
            0.25,
            index=sessions,
            columns=list(NEUTRAL_BAND_COLUMNS),
        )
        led_eq_zero, diag_eq = replay_dynamic_dual_discrete_futures_hedged(
            band_ret_df,
            eq_weights_df,
            csi1000,
            csi500,
            capital=capital,
            im_basis_cost=0.06,
            ic_basis_cost=0.045,
            fracture_guard=True,
        )
        led_eq_rf, cash_stats_eq = apply_free_margin_cash_yield(led_eq_zero, ds.ch3)

        # 2) Causal inverse hedged-residual downside-volatility dynamic band allocator
        w_df = compute_causal_band_residual_weights(
            band_ret_df,
            im_returns,
            ic_returns,
            lookback=60,
            min_weight=0.12,
            max_weight=0.42,
        )
        w_out = w_df.copy()
        w_out.index.name = "date"
        w_out.to_csv(run.dir / "band_dynamic_weights.csv")

        led_dyn_zero, diag_dyn = replay_dynamic_dual_discrete_futures_hedged(
            band_ret_df,
            w_df,
            csi1000,
            csi500,
            capital=capital,
            im_basis_cost=0.06,
            ic_basis_cost=0.045,
            fracture_guard=True,
        )
        led_dyn_rf, cash_stats_dyn = apply_free_margin_cash_yield(led_dyn_zero, ds.ch3)

        registered: list[tuple[str, str, str, pd.DataFrame, dict[str, float], dict[str, float], pd.DataFrame]] = [
            (
                "neutral/equal_zero_cash",
                "equal_weight",
                "zero_cash",
                led_eq_zero,
                diag_eq,
                dict(mean_free_cash_share=0.0, mean_annualized_rf=0.0, cash_yield_boost_bps=0.0),
                led_eq_zero,
            ),
            (
                "neutral/equal_rf_cash",
                "equal_weight",
                "rf_free_margin",
                led_eq_rf,
                diag_eq,
                cash_stats_eq,
                led_eq_zero,
            ),
            (
                "neutral/inv_resid_downvol_zero_cash",
                "inv_resid_downvol",
                "zero_cash",
                led_dyn_zero,
                diag_dyn,
                dict(mean_free_cash_share=0.0, mean_annualized_rf=0.0, cash_yield_boost_bps=0.0),
                led_dyn_zero,
            ),
            (
                "neutral/inv_resid_downvol_rf_cash",
                "inv_resid_downvol",
                "rf_free_margin",
                led_dyn_rf,
                diag_dyn,
                cash_stats_dyn,
                led_dyn_zero,
            ),
        ]

        ledgers: dict[str, pd.DataFrame] = {}
        summary_rows: list[dict[str, object]] = []
        ledger_cols = ["equity", "returns", "drawdown", "cash", "turnover", "costs"]

        for name, scheme, cash_mode, led_df, diag_doc, c_stats, base_zero_df in registered:
            ledgers[name] = led_df[ledger_cols].copy()
            hist_blk = led_df.iloc[1:].loc["2020":"2025"]
            base_hist_blk = base_zero_df.iloc[1:].loc["2020":"2025"]
            y2024_blk = led_df.iloc[1:].loc["2024":"2024"]
            new_blk = led_df.iloc[1:].loc["2026":"2026"]

            h_stat = summarize_daily_ledger(hist_blk, 72, annualize=True)
            base_h_stat = summarize_daily_ledger(base_hist_blk, 72, annualize=True)
            y24_stat = summarize_daily_ledger(y2024_blk, 12, annualize=True)
            n_stat = summarize_daily_ledger(new_blk, 9, annualize=False)

            hist_cash_boost_bps = (
                0.0
                if cash_mode == "zero_cash"
                else float((h_stat["annual"] - base_h_stat["annual"]) * 10_000.0)
            )

            summary_rows.append(
                dict(
                    strategy=name,
                    allocation_scheme=scheme,
                    cash_mode=cash_mode,
                    capital_wan=int(round(capital / 10_000.0)),
                    annual_2020_2025=h_stat["annual"],
                    vol_2020_2025=h_stat["vol_ann"],
                    sharpe_2020_2025=h_stat["sharpe"],
                    sortino_2020_2025=h_stat["sortino"],
                    calmar_2020_2025=h_stat["calmar"],
                    max_dd_2020_2025=h_stat["drawdown"],
                    max_dd_2024=y24_stat["drawdown"],
                    annual_2024=y24_stat["annual"],
                    net_2026_seen=n_stat["net"],
                    cash_yield_boost_bps=hist_cash_boost_bps,
                    full_sample_cash_boost_bps=c_stats["cash_yield_boost_bps"],
                    mean_free_cash_share=c_stats["mean_free_cash_share"],
                    mean_annualized_rf=c_stats["mean_annualized_rf"],
                    mean_margin_util=diag_doc["mean_margin_utilization"],
                    peak_margin_util=diag_doc["peak_margin_utilization"],
                    mean_short_lots=diag_doc["mean_short_lots"],
                    rmse_exposure_gap=diag_doc["rmse_exposure_gap"],
                    mean_monthly_cross_band_turnover=diag_doc["mean_monthly_cross_band_turnover"],
                )
            )

        pd.DataFrame(summary_rows).to_csv(run.dir / "neutral_summary.csv", index=False)

        monthly_df = pd.DataFrame(
            {
                k: (1.0 + v["returns"].iloc[1:]).groupby(v.index[1:].to_period("M")).prod() - 1.0
                for k, v in ledgers.items()
            }
        )
        monthly_df.index = monthly_df.index.to_timestamp(how="end").normalize()

        ch3_rows = []
        for name in ledgers:
            reg = ch3_regression(monthly_df[name].loc["2020":"2025"], ds.ch3)
            reg["strategy"] = name
            ch3_rows.append(reg)
        pd.DataFrame(ch3_rows).to_csv(run.dir / "ch3_attribution.csv", index=False)

        hist_m = monthly_df.loc["2020":"2025"]
        audit_cols = list(ledgers.keys())
        family_inf = evaluate_matrix(hist_m[audit_cols].to_numpy(dtype=float))
        family_inf["names"] = audit_cols
        save_json(run.dir / "tests.json", family_inf)

        mt_rows = []
        for col_name, st_doc in zip(audit_cols, family_inf["columns"]):  # type: ignore[arg-type]
            ci = st_doc["bootstrap_ci95"]
            mt_rows.append(
                dict(
                    strategy=col_name,
                    mean_month_return=st_doc["mean"],
                    sharpe_month=st_doc["sharpe_per_period"],
                    psr=st_doc["psr"],
                    dsr=st_doc["dsr"],
                    hac_p=st_doc["hac_p"],
                    fdr_by=st_doc["fdr_by"],
                    ci95_low=ci[0],
                    ci95_high=ci[1],
                    family_pbo=family_inf["pbo"],
                )
            )
        pd.DataFrame(mt_rows).to_csv(run.dir / "multiple_testing_audit.csv", index=False)

        daily_frames = [
            v.rename_axis("date").reset_index().assign(strategy=k)
            for k, v in ledgers.items()
        ]
        pd.concat(daily_frames, ignore_index=True).to_parquet(run.dir / "daily.parquet", index=False)
        return run.dir
