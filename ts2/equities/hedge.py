"""Causal dynamic-beta index futures hedging, style-fracture diagnostics, and asymmetric downside overlay."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import DEFAULT_EQUITY_CAPITAL, HEDGE_BETA_FRACTURE_WARN, HEDGE_CORR_FRACTURE_WARN


def estimate_rolling_beta(
    port_returns: pd.Series,
    index_returns: pd.Series,
    lookback: int = 60,
    min_beta: float = 0.50,
    max_beta: float = 1.30,
) -> float:
    """Estimate strictly causal OLS beta of portfolio returns against index returns."""
    n = min(len(port_returns), len(index_returns))
    if n < 20:
        return 1.0
    y = port_returns.iloc[-lookback:].to_numpy(dtype=float)
    x = index_returns.iloc[-lookback:].to_numpy(dtype=float)
    mask = np.isfinite(y) & np.isfinite(x)
    if int(mask.sum()) < 20:
        return 1.0
    xm, ym = x[mask], y[mask]
    var_x = float(np.var(xm, ddof=1))
    if var_x <= 1e-12:
        return 1.0
    cov_xy = float(np.cov(ym, xm, ddof=1)[0, 1])
    return float(np.clip(cov_xy / var_x, min_beta, max_beta))


def diagnose_hedge_fracture(
    port_returns: pd.Series,
    index_close: pd.Series,
    *,
    lookback: int = 60,
    corr_warn: float = HEDGE_CORR_FRACTURE_WARN,
    beta_warn: float = HEDGE_BETA_FRACTURE_WARN,
) -> pd.DataFrame:
    """Compute causal trailing 60-day correlation, unclipped realized beta, and style-fracture alert flags.

    Implements the V2.2 drawdown-anatomy early-warning metric: alerts when `rolling_corr < 0.65`
    or `realized_beta < 0.50` (indicating long-short style basis decoupling against the hedge index).
    """
    idx = port_returns.index
    idx_ret = index_close.pct_change(fill_method=None).reindex(idx).fillna(0.0)
    rp = port_returns.to_numpy(dtype=float)
    rm = idx_ret.to_numpy(dtype=float)

    corrs = np.full(len(idx), np.nan, dtype=float)
    betas = np.full(len(idx), np.nan, dtype=float)
    fracture = np.zeros(len(idx), dtype=bool)

    for i in range(lookback, len(idx)):
        yp = rp[i - lookback : i]
        xm = rm[i - lookback : i]
        ok = np.isfinite(yp) & np.isfinite(xm)
        if int(ok.sum()) >= 20:
            y_s, x_s = yp[ok], xm[ok]
            vx = float(np.var(x_s, ddof=1))
            vy = float(np.var(y_s, ddof=1))
            if vx > 1e-12 and vy > 1e-12:
                cov = float(np.cov(y_s, x_s, ddof=1)[0, 1])
                corrs[i] = cov / np.sqrt(vx * vy)
                betas[i] = cov / vx
                fracture[i] = bool((corrs[i] < corr_warn) and (betas[i] < beta_warn))

    return pd.DataFrame(
        {
            "rolling_corr_60": corrs,
            "realized_beta_60": betas,
            "fracture_alert": fracture,
        },
        index=idx,
    )


def replay_index_hedged(
    long_returns: pd.Series,
    index_close: pd.Series,
    *,
    hedge_mode: str = "dyn_beta",
    equity_alloc: float = 0.80,
    annual_basis_cost: float = 0.06,
    hedge_fee_bps: float = 5.0,
    lookback: int = 60,
    beta_deadband: float = 0.08,
    fracture_guard: bool = False,
    fracture_delever: float = 0.75,
    stock_rebal_fee_bps: float = 15.0,
    capital: float = DEFAULT_EQUITY_CAPITAL,
) -> pd.DataFrame:
    """Simulate causal stock-long + index-futures-short market-neutral portfolio.

    If `fracture_guard=True`, when causal trailing 60-day correlation < 0.65 and unclipped beta < 0.50
    at month start, reduces gross stock exposure by `1 - fracture_delever` (default 25%) and caps short
    hedge ratio to `clip(unclipped_beta, 0.25, 0.50)` to prevent basis squeeze during style decoupling.
    """
    if hedge_mode not in ("fixed1", "dyn_beta"):
        raise ValueError(f"unsupported hedge_mode: {hedge_mode}")
    if not 0.1 <= equity_alloc <= 1.0 or annual_basis_cost < 0 or hedge_fee_bps < 0:
        raise ValueError("invalid hedge parameters")

    idx = long_returns.index
    idx_ret = index_close.pct_change(fill_method=None).reindex(idx).fillna(0.0)
    r_long = long_returns.to_numpy(dtype=float)
    r_idx = idx_ret.to_numpy(dtype=float)
    months = idx.to_period("M")
    diag = diagnose_hedge_fracture(long_returns, index_close, lookback=lookback)

    eq = peak = float(capital)
    cur_alloc = float(equity_alloc)
    hedge_ratio = 1.0
    rows = []

    for i in range(len(idx)):
        rebal_delta = 0.0
        stock_delta = 0.0
        if i > 0 and hedge_mode == "dyn_beta" and months[i] != months[i - 1]:
            est = estimate_rolling_beta(long_returns.iloc[:i], idx_ret.iloc[:i], lookback=lookback)
            is_frac = fracture_guard and bool(diag["fracture_alert"].iloc[i])
            target_alloc = float(equity_alloc * fracture_delever) if is_frac else float(equity_alloc)
            if is_frac:
                raw_b = float(diag["realized_beta_60"].iloc[i])
                est = float(np.clip(raw_b if np.isfinite(raw_b) else 0.35, 0.25, 0.50))
            prev_short = cur_alloc * hedge_ratio
            if abs(target_alloc - cur_alloc) > 1e-9:
                stock_delta = abs(target_alloc - cur_alloc)
                cur_alloc = target_alloc
            if abs(est - hedge_ratio) >= beta_deadband or stock_delta > 0:
                hedge_ratio = est
                rebal_delta = abs(cur_alloc * hedge_ratio - prev_short)

        if i == 0:
            net_ret = basis_drag = rebal_cost = 0.0
        else:
            long_pnl = cur_alloc * r_long[i]
            short_pnl = -cur_alloc * hedge_ratio * r_idx[i]
            basis_drag = cur_alloc * hedge_ratio * (annual_basis_cost / 252.0)
            rebal_cost = rebal_delta * (hedge_fee_bps / 10_000.0) + stock_delta * (stock_rebal_fee_bps / 10_000.0)
            net_ret = long_pnl + short_pnl - basis_drag - rebal_cost

        eq *= 1.0 + net_ret
        peak = max(peak, eq)
        rows.append(
            (
                eq,
                net_ret,
                eq / peak - 1.0,
                1.0 - cur_alloc,
                cur_alloc,
                cur_alloc * hedge_ratio,
                hedge_ratio,
                rebal_delta + stock_delta,
                (basis_drag + rebal_cost) * eq,
                bool(diag["fracture_alert"].iloc[i]),
            )
        )

    return pd.DataFrame(
        rows,
        index=idx,
        columns=[
            "equity",
            "returns",
            "drawdown",
            "cash_ratio",
            "long_exposure",
            "short_exposure",
            "hedge_ratio",
            "turnover",
            "hedge_costs",
            "fracture_alert",
        ],
    )


def replay_dual_index_hedged(
    small_mid_returns: pd.Series,
    mid_large_returns: pd.Series,
    im_index_close: pd.Series,
    ic_index_close: pd.Series,
    *,
    small_mid_weight: float = 0.50,
    equity_alloc: float = 0.80,
    im_basis_cost: float = 0.06,
    ic_basis_cost: float = 0.045,
    fracture_guard: bool = True,
    capital: float = DEFAULT_EQUITY_CAPITAL,
) -> pd.DataFrame:
    """Size-matched Dual-Index Dynamic Beta Hedging (Small-Mid vs CSI1000 IM + Mid-Large vs CSI500 IC).

    Matches each size tier to its native futures contract to reduce style-fracture basis risk while
    isolating cross-tier deleveraging only to the leg experiencing basis decoupling.
    """
    if not 0.0 < small_mid_weight < 1.0:
        raise ValueError("small_mid_weight must be in (0, 1)")
    leg_sm = replay_index_hedged(
        small_mid_returns,
        im_index_close,
        equity_alloc=equity_alloc,
        annual_basis_cost=im_basis_cost,
        fracture_guard=fracture_guard,
        capital=capital * small_mid_weight,
    )
    w_ml = 1.0 - small_mid_weight
    leg_ml = replay_index_hedged(
        mid_large_returns,
        ic_index_close,
        equity_alloc=equity_alloc,
        annual_basis_cost=ic_basis_cost,
        fracture_guard=fracture_guard,
        capital=capital * w_ml,
    )

    comb_ret = small_mid_weight * leg_sm["returns"] + w_ml * leg_ml["returns"]
    comb_ret.iloc[0] = 0.0
    eq = float(capital) * (1.0 + comb_ret).cumprod()
    dd = eq / eq.cummax() - 1.0
    long_exp = small_mid_weight * leg_sm["long_exposure"] + w_ml * leg_ml["long_exposure"]
    short_exp = small_mid_weight * leg_sm["short_exposure"] + w_ml * leg_ml["short_exposure"]
    return pd.DataFrame(
        {
            "equity": eq,
            "returns": comb_ret,
            "drawdown": dd,
            "cash_ratio": 1.0 - long_exp,
            "long_exposure": long_exp,
            "short_exposure": short_exp,
            "hedge_ratio": short_exp / long_exp.clip(lower=1e-9),
            "turnover": small_mid_weight * leg_sm["turnover"] + w_ml * leg_ml["turnover"],
            "hedge_costs": leg_sm["hedge_costs"] + leg_ml["hedge_costs"],
            "fracture_alert": leg_sm["fracture_alert"] | leg_ml["fracture_alert"],
        },
        index=comb_ret.index,
    )


def apply_asymmetric_overlay(
    base_returns: pd.Series,
    trend_index_close: pd.Series,
    *,
    trend_ma_window: int = 60,
    target_down_vol: float = 0.10,
    dd_warn: float = -0.12,
    dd_warn_exit: float = -0.07,
    dd_hard: float = -0.18,
    dd_hard_exit: float = -0.12,
    deadband: float = 0.05,
    overlay_fee_bps: float = 15.0,
    capital: float = DEFAULT_EQUITY_CAPITAL,
) -> pd.DataFrame:
    """Asymmetric downside-only risk overlay (never penalizes uptrend high-volatility rallies)."""
    idx = base_returns.index
    r_arr = base_returns.to_numpy(dtype=float)

    lag_px = trend_index_close.shift(1)
    lag_ma = lag_px.rolling(trend_ma_window).mean()
    bear_flag = (lag_px < lag_ma).reindex(idx).fillna(False).to_numpy(dtype=bool)

    eq = peak = float(capital)
    gross = 1.0
    dd_state = 0
    rows = []

    for i in range(len(idx)):
        if i >= 20:
            w20 = np.minimum(r_arr[i - 20 : i], 0.0)
            w60 = np.minimum(r_arr[max(0, i - 60) : i], 0.0)
            d20 = float(np.sqrt(np.mean(w20 * w20)) * np.sqrt(252.0))
            d60 = float(np.sqrt(np.mean(w60 * w60)) * np.sqrt(252.0))
            down_vol = max(d20, d60)
        else:
            down_vol = np.nan

        dd_prev = eq / peak - 1.0
        if dd_state == 0:
            if dd_prev <= dd_hard:
                dd_state = 2
            elif dd_prev <= dd_warn:
                dd_state = 1
        elif dd_state == 1:
            if dd_prev <= dd_hard:
                dd_state = 2
            elif dd_prev > dd_warn_exit:
                dd_state = 0
        else:
            if dd_prev > dd_hard_exit:
                dd_state = 1 if dd_prev <= dd_warn_exit else 0

        if bear_flag[i]:
            vol_scale = min(1.0, target_down_vol / max(down_vol, 1e-6)) if np.isfinite(down_vol) else 1.0
            dd_cap = {0: 1.0, 1: 0.60, 2: 0.30}[dd_state]
            desired = min(vol_scale, dd_cap)
        else:
            desired = 0.60 if dd_state == 2 else 1.0

        if i == 0:
            new_gross = desired
            delta = 0.0
        elif abs(desired - gross) >= deadband or (bear_flag[i] and desired < gross):
            new_gross = desired
            delta = abs(new_gross - gross)
        else:
            new_gross = gross
            delta = 0.0

        fee_rate = delta * (overlay_fee_bps / 10_000.0)
        net_ret = new_gross * r_arr[i] - fee_rate
        eq *= 1.0 + net_ret
        peak = max(peak, eq)
        gross = new_gross

        rows.append((eq, net_ret, eq / peak - 1.0, 1.0 - gross, gross, delta, fee_rate * eq))

    return pd.DataFrame(
        rows,
        index=idx,
        columns=["equity", "returns", "drawdown", "cash_ratio", "long_exposure", "turnover", "overlay_costs"],
    )
