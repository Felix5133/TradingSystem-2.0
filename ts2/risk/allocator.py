"""5%-diagonal-shrunk covariance cross-sleeve allocators (including cash-permissive Kelly & Mean-Variance)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform

ALLOCATION_METHODS: tuple[str, ...] = (
    "equal",
    "inverse_vol",
    "risk_parity",
    "hrp",
    "mean_variance",
    "kelly",
)


def shrunk_covariance(returns_matrix: np.ndarray, shrinkage: float = 0.05) -> np.ndarray:
    """Shrink sample covariance matrix toward its diagonal (`0.95 * S + 0.05 * diag(S)`)."""
    sample = np.atleast_2d(np.cov(returns_matrix.T))
    diag = np.diag(np.diag(sample))
    return (1.0 - shrinkage) * sample + shrinkage * diag


def _capped_normalize(raw: np.ndarray, cap: float) -> np.ndarray:
    res = np.zeros(len(raw), dtype=float)
    free = raw > 0
    while free.any():
        rem = 1.0 - res[~free].sum()
        if rem <= 1e-12:
            break
        res[free] = raw[free] / raw[free].sum() * rem
        over = free & (res > cap + 1e-12)
        if not over.any():
            break
        res[over] = cap
        free[over] = False
    return res


def _hrp_weights(cov: np.ndarray) -> np.ndarray:
    vol = np.sqrt(np.maximum(np.diag(cov), 1e-15))
    corr = np.clip(cov / np.outer(vol, vol), -1.0, 1.0)
    dist = np.sqrt(np.clip((1.0 - corr) / 2.0, 0.0, 1.0))
    np.fill_diagonal(dist, 0.0)
    order = leaves_list(linkage(squareform(dist), method="single"))
    weights = np.ones(len(cov), dtype=float)

    def _cluster_var(ids: np.ndarray) -> float:
        inv = 1.0 / np.maximum(np.diag(cov)[ids], 1e-15)
        w = inv / inv.sum()
        return float(w @ cov[np.ix_(ids, ids)] @ w)

    def _bisect(ids: np.ndarray) -> None:
        if len(ids) < 2:
            return
        left, right = np.split(ids, [len(ids) // 2])
        v_l, v_r = _cluster_var(left), _cluster_var(right)
        denom = max(v_l + v_r, 1e-18)
        weights[left] *= v_r / denom
        weights[right] *= v_l / denom
        _bisect(left)
        _bisect(right)

    _bisect(order)
    return weights


def allocate_sleeves(
    history: pd.DataFrame,
    method: str = "kelly",
    *,
    cap: float = 0.35,
    risk_aversion: float = 5.0,
) -> pd.Series:
    """Compute strictly causal long-only sleeve weights from trailing net sleeve returns.

    `kelly` and `mean_variance` are cash-permissive (`sum(w) <= 1.0`, allowing idle cash when
    expected returns do not compensate variance); `equal`, `inverse_vol`, `risk_parity`, `hrp`
    invest up to `min(1.0, k * cap)`.
    """
    if method not in ALLOCATION_METHODS:
        raise ValueError(f"unsupported allocation method: {method}")
    if history.empty or len(history) < 20 or not (0.0 < cap <= 1.0):
        raise ValueError("require >= 20 trailing observations and 0 < cap <= 1")
    arr_all = history.to_numpy(dtype=float)
    if not np.isfinite(arr_all).all() or (arr_all <= -1.0).any():
        raise ValueError("non-finite or <= -100% return in sleeve history")

    active = history.std(ddof=1) > 1e-12
    result = pd.Series(0.0, index=history.columns, dtype=float)
    x = history.loc[:, active].to_numpy(dtype=float)
    k = x.shape[1]
    if k == 0:
        return result

    cash_permissive = method in ("kelly", "mean_variance")
    if k * cap <= 1.0 and not cash_permissive:
        result[active] = cap
        return result

    cov = shrunk_covariance(x, shrinkage=0.05)
    vol = np.sqrt(np.maximum(np.diag(cov), 1e-15))

    if method == "equal":
        w = _capped_normalize(np.ones(k, dtype=float), cap)
    elif method == "inverse_vol":
        w = _capped_normalize(1.0 / vol, cap)
    elif method == "hrp":
        w = _capped_normalize(_hrp_weights(cov), cap)
    else:
        target = np.full(k, 1.0 / k, dtype=float)
        mu = x.mean(axis=0)

        def _objective(weights: np.ndarray) -> float:
            var = float(weights @ cov @ weights)
            if method == "risk_parity":
                if var <= 1e-18:
                    return 1e6
                err = weights * (cov @ weights) / var - target
                return float(err @ err)
            if method == "mean_variance":
                return float((risk_aversion * var - float(weights @ mu)) / max(float(vol.mean()), 1e-12))
            # Kelly: maximize E[ln(1 + r'w)]
            port = x @ weights
            if np.any(port <= -0.9999):
                return 1e6
            return float(-np.log1p(port).mean() / max(float(vol.mean()), 1e-12))

        init = (
            np.zeros(k, dtype=float)
            if cash_permissive and np.all(mu <= 0)
            else _capped_normalize(1.0 / vol, min(cap, 0.5 / k))
        )
        constraint = {
            "type": "ineq" if cash_permissive else "eq",
            "fun": lambda v: float(1.0 - np.sum(v)),
        }
        opt = minimize(
            _objective,
            init,
            method="SLSQP",
            bounds=[(0.0, cap)] * k,
            constraints=constraint,
            options={"maxiter": 300, "ftol": 1e-11},
        )
        w = np.clip(opt.x, 0.0, cap) if opt.success and np.isfinite(opt.x).all() else init

    s = float(w.sum())
    if s > 1.0:
        w = w / s
    result[active] = w
    return result
