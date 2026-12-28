"""Unified Portfolio Hard Risk Gate (`RiskGuard`) across A-share and Intraday sleeves."""
from __future__ import annotations

from math import sqrt
import numpy as np
import pandas as pd

from ..config import (
    RISK_CORR_CLUSTER_CAP,
    RISK_CORR_CLUSTER_THRESHOLD,
    RISK_DAILY_LOSS_LIMIT,
    RISK_MAX_DRAWDOWN_STOP,
    RISK_MAX_HOURLY_CVAR975,
    RISK_MAX_SLEEVE_WEIGHT,
    RISK_TARGET_ANNUAL_VOL,
)
from .allocator import allocate_sleeves


def apply_hard_risk_guard(
    history: pd.DataFrame,
    proposed_weights: pd.Series,
    *,
    equity: float,
    peak_equity: float,
    day_start_equity: float,
    periods_per_year: float = 252.0,
    max_sleeve_weight: float = RISK_MAX_SLEEVE_WEIGHT,
    corr_threshold: float = RISK_CORR_CLUSTER_THRESHOLD,
    corr_cluster_cap: float = RISK_CORR_CLUSTER_CAP,
    target_annual_vol: float = RISK_TARGET_ANNUAL_VOL,
    max_tail_cvar: float = RISK_MAX_HOURLY_CVAR975,
    daily_loss_limit: float = RISK_DAILY_LOSS_LIMIT,
    max_drawdown_stop: float = RISK_MAX_DRAWDOWN_STOP,
    event_risk_multiplier: float = 1.0,
    sleeve_event_multipliers: pd.Series | dict[str, float] | None = None,
) -> tuple[pd.Series, dict[str, object]]:
    """Enforce hard portfolio risk limits strictly from lagged return history (`t-1` and earlier).

    Checks in order:
    1. Daily loss circuit breaker (`equity <= day_start_equity * (1 - daily_loss_limit)`).
    2. Peak drawdown hard stop (`equity <= peak_equity * (1 - max_drawdown_stop)`).
    3. Optional causal event risk overlay circuit break / per-sleeve scaling.
    4. Per-sleeve concentration ceiling (`max_sleeve_weight`) and gross leverage <= 1.0.
    5. Correlation cluster cap (`|corr| >= corr_threshold` neighborhood capped at `corr_cluster_cap`).
    6. Empirical annualized volatility (`<= target_annual_vol`), worst-2.5% Tail-CVaR (`<= max_tail_cvar`),
       and 10%-crash stress ceiling (`<= 8%`).
    """
    empty = pd.Series(0.0, index=proposed_weights.index, dtype=float)
    blocked = dict(gross=0.0, var=0.0, cvar=0.0, stress=0.0, annual_vol=0.0)

    if (
        history.empty
        or len(history) < 20
        or proposed_weights.empty
        or not history.columns.is_unique
        or set(history.columns) != set(proposed_weights.index)
    ):
        return empty, dict(blocked, reasons=["insufficient_or_unaligned_history"], event_risk_multiplier=1.0)

    if (
        not np.isfinite(event_risk_multiplier)
        or event_risk_multiplier < 0.0
        or event_risk_multiplier > 1.0
    ):
        return empty, dict(blocked, reasons=["invalid_input"], event_risk_multiplier=0.0)

    x = history.to_numpy(dtype=float)
    w = proposed_weights.reindex(history.columns).to_numpy(dtype=float, copy=True)
    state_vals = np.array([equity, peak_equity, day_start_equity], dtype=float)

    if (
        not np.isfinite(x).all()
        or not np.isfinite(w).all()
        or not np.isfinite(state_vals).all()
        or state_vals.min() <= 0
        or peak_equity < max(equity, day_start_equity) - 1e-9
        or w.min() < -1e-12
    ):
        return empty, dict(blocked, reasons=["invalid_input"], event_risk_multiplier=float(event_risk_multiplier))

    w = np.maximum(w, 0.0)
    reasons: list[str] = []
    if equity <= day_start_equity * (1.0 - daily_loss_limit):
        reasons.append("daily_loss")
    if equity <= peak_equity * (1.0 - max_drawdown_stop):
        reasons.append("drawdown")
    if reasons:
        return empty, dict(blocked, reasons=reasons, event_risk_multiplier=float(event_risk_multiplier))

    if event_risk_multiplier <= 1e-12:
        return empty, dict(blocked, reasons=["event_circuit_break"], event_risk_multiplier=0.0)

    if sleeve_event_multipliers is not None:
        sm_map = (
            sleeve_event_multipliers.to_dict()
            if isinstance(sleeve_event_multipliers, pd.Series)
            else dict(sleeve_event_multipliers)
        )
        sm_arr = np.ones(len(history.columns), dtype=float)
        for j, col in enumerate(history.columns):
            if col in sm_map:
                mv = float(sm_map[col])
                if not np.isfinite(mv) or mv < 0.0 or mv > 1.0:
                    return empty, dict(
                        blocked,
                        reasons=["invalid_input"],
                        event_risk_multiplier=float(event_risk_multiplier),
                    )
                sm_arr[j] = mv
        if np.any(sm_arr < 1.0 - 1e-12):
            w *= sm_arr
            reasons.append("event_sleeve_cap")
        if w.sum() <= 1e-12:
            return empty, dict(blocked, reasons=reasons, event_risk_multiplier=float(event_risk_multiplier))

    if w.max() > max_sleeve_weight:
        w = np.minimum(w, max_sleeve_weight)
        reasons.append("concentration")
    if w.sum() > 1.0:
        w /= w.sum()
        reasons.append("gross")
    if w.sum() <= 1e-12:
        return empty, dict(blocked, reasons=reasons)

    centered = x - x.mean(axis=0)
    norm = np.linalg.norm(centered, axis=0)
    if np.any((norm == 0) & (w > 0)):
        w[norm == 0] = 0.0
        reasons.append("constant")
    if w.sum() <= 1e-12:
        return empty, dict(blocked, reasons=reasons)

    normalized = centered / np.where(norm > 0, norm, 1.0)
    cluster = float(((np.abs(normalized.T @ normalized) >= corr_threshold) @ w).max())
    if cluster > corr_cluster_cap:
        w *= corr_cluster_cap / cluster
        reasons.append("correlation")

    losses = np.sort(-(x @ w))[::-1]
    count, fraction = divmod(len(losses) / 40.0, 1.0)
    k = int(count)
    var = float(max(0.0, losses[min(k, len(losses) - 1)]))
    cvar = float(
        max(
            0.0,
            (losses[:k].sum() + losses[min(k, len(losses) - 1)] * fraction) / max(k + fraction, 1e-9),
        )
    )
    vol = float(losses.std(ddof=1) * sqrt(periods_per_year))
    stress = float(0.10 * w.sum())

    scale = 1.0
    for metric, limit, tag in (
        (vol, target_annual_vol, "volatility"),
        (cvar, max_tail_cvar, "tail"),
        (stress, 0.08, "stress"),
    ):
        if metric > limit and metric > 0:
            scale = min(scale, limit / metric)
            reasons.append(tag)

    eff_scale = float(scale * event_risk_multiplier)
    if event_risk_multiplier < 1.0 - 1e-12:
        reasons.append("event_risk_overlay")

    safe = pd.Series(w * eff_scale, index=history.columns, dtype=float).reindex(proposed_weights.index)
    return safe, dict(
        reasons=reasons,
        gross=float(safe.sum()),
        var=float(var * eff_scale),
        cvar=float(cvar * eff_scale),
        stress=float(stress * eff_scale),
        annual_vol=float(vol * eff_scale),
        event_risk_multiplier=float(event_risk_multiplier),
    )


def replay_guarded_portfolio(
    sleeve_returns: pd.DataFrame,
    *,
    method: str = "kelly",
    lookback: int = 60,
    rebalance_every: int = 20,
    periods_per_year: float = 252.0,
    max_sleeve_weight: float = 0.35,
    max_tail_cvar: float = 0.025,
    max_drawdown_stop: float = 0.15,
    transfer_fee_bps: float = 2.0,
    capital: float = 1_000_000.0,
    event_risk_multipliers: pd.Series | None = None,
    sleeve_event_multipliers: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Causal multi-sleeve allocation replay gated at every step by `apply_hard_risk_guard`."""
    if sleeve_returns.empty or len(sleeve_returns) <= lookback + 2:
        raise ValueError("insufficient sleeve_returns length for guarded replay")

    idx = sleeve_returns.index
    k = sleeve_returns.shape[1]
    arr = sleeve_returns.to_numpy(dtype=float)

    equity = peak = day_start = float(capital)
    prev_w = np.zeros(k, dtype=float)
    proposed = pd.Series(0.0, index=sleeve_returns.columns, dtype=float)

    is_dt = isinstance(idx, pd.DatetimeIndex)
    ledger_rows: list[tuple] = []
    weight_rows: list[np.ndarray] = []
    halted = False

    for i in range(len(idx)):
        if is_dt and i > 0 and idx[i].date() != idx[i - 1].date():
            day_start = equity

        if i < lookback:
            ledger_rows.append((equity, 0.0, 0.0, equity, 0.0, 0.0, ""))
            weight_rows.append(np.zeros(k, dtype=float))
            continue

        # Leave current return `i` strictly unseen; use trailing `[i - lookback : i]`
        hist = sleeve_returns.iloc[i - lookback : i]
        if (i - lookback) % rebalance_every == 0:
            proposed = allocate_sleeves(hist, method=method, cap=max_sleeve_weight)

        ev_mult = 1.0
        if event_risk_multipliers is not None and idx[i] in event_risk_multipliers.index:
            raw_mv = event_risk_multipliers.loc[idx[i]]
            ev_mult = float(raw_mv) if np.isfinite(raw_mv) else 1.0
        sl_ev = None
        if sleeve_event_multipliers is not None and idx[i] in sleeve_event_multipliers.index:
            sl_ev = sleeve_event_multipliers.loc[idx[i]]

        safe, state = apply_hard_risk_guard(
            hist,
            proposed,
            equity=equity,
            peak_equity=peak,
            day_start_equity=day_start,
            periods_per_year=periods_per_year,
            max_sleeve_weight=max_sleeve_weight,
            max_tail_cvar=max_tail_cvar,
            max_drawdown_stop=max_drawdown_stop,
            event_risk_multiplier=ev_mult,
            sleeve_event_multipliers=sl_ev,
        )
        if "drawdown" in state["reasons"]:
            halted = True
        if halted:
            safe[:] = 0.0

        w = safe.to_numpy(dtype=float)
        turnover = float(np.abs(w - prev_w).sum())
        fee_rate = turnover * (transfer_fee_bps / 10_000.0)
        gross_ret = float(w @ arr[i])
        net_ret = gross_ret - fee_rate
        prev_eq = equity
        equity *= 1.0 + net_ret
        peak = max(peak, equity)

        # Drift invested sleeve weights to end of step
        grown = w * (1.0 + arr[i])
        prev_w = grown / (1.0 + net_ret) if (1.0 + net_ret) > 1e-9 else np.zeros(k, dtype=float)

        cash_amt = max(0.0, equity * (1.0 - float(w.sum())))
        ledger_rows.append(
            (
                equity,
                equity / prev_eq - 1.0,
                equity / peak - 1.0,
                cash_amt,
                turnover,
                fee_rate * prev_eq,
                "|".join(state["reasons"]),
            )
        )
        weight_rows.append(w.copy())

    ledger = pd.DataFrame(
        ledger_rows,
        index=idx,
        columns=["equity", "returns", "drawdown", "cash", "turnover", "costs", "guard_reasons"],
    )
    weights_df = pd.DataFrame(weight_rows, index=idx, columns=sleeve_returns.columns)
    return ledger, weights_df
