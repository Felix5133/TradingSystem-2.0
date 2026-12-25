"""Statistical inference: Bartlett HAC, Block Bootstrap, BY FDR, PSR/DSR, PBO, CH-3, and VIF."""
from __future__ import annotations

from itertools import combinations
from math import erfc, exp, sqrt
from statistics import NormalDist

import numpy as np
import pandas as pd


def hac_se(x: np.ndarray, lags: int) -> float:
    """Bartlett Newey-West standard error of the sample mean."""
    arr = np.asarray(x, dtype=float)
    if not 0 <= lags < len(arr):
        raise ValueError("invalid HAC lag")
    resid = arr - arr.mean()
    total = float(resid @ resid)
    for k in range(1, lags + 1):
        total += 2.0 * (1.0 - k / (lags + 1.0)) * float(resid[k:] @ resid[:-k])
    return sqrt(max(total, 0.0)) / len(arr)


def _moving_block_bootstrap(x: np.ndarray, length: int, draws: int, seed: int) -> np.ndarray:
    n = len(x)
    blocks, tail = divmod(n, length)
    rng = np.random.default_rng(seed)
    starts = rng.integers(n - length + 1, size=(draws, blocks + bool(tail)))
    cumulative = np.vstack([np.zeros(x.shape[1]), x.cumsum(axis=0)])
    ends = starts + length
    if tail:
        ends[:, -1] = starts[:, -1] + tail
    means = np.zeros((draws, x.shape[1]))
    for start, end in zip(starts.T, ends.T):
        means += cumulative[end] - cumulative[start]
    return np.quantile(means / n, [0.025, 0.975], axis=0).T


def _sharpe_cols(x: np.ndarray) -> np.ndarray:
    sd = x.std(axis=0, ddof=1)
    return np.divide(
        x.mean(axis=0),
        sd,
        out=np.full(x.shape[1], np.nan),
        where=(np.ptp(x, axis=0) > 0) & (sd > 0),
    )


def _cscv_pbo(x: np.ndarray) -> float | None:
    if x.shape[1] < 2 or len(x) < 24:
        return None
    blocks = np.array_split(np.arange(len(x)), 6)
    failures = []
    for subset in combinations(range(6), 3):
        train = np.zeros(len(x), dtype=bool)
        train[np.concatenate([blocks[i] for i in subset])] = True
        inside, outside = _sharpe_cols(x[train]), _sharpe_cols(x[~train])
        if not np.isfinite([inside, outside]).all() or np.ptp(inside) == 0 or np.ptp(outside) == 0:
            return None
        winners = outside[inside == inside.max()]
        midranks = [1 + (outside < w).sum() + ((outside == w).sum() - 1) / 2 for w in winners]
        failures.append(float(np.mean(np.asarray(midranks) <= (len(outside) + 1) / 2)))
    return float(np.mean(failures))


def _dsr_threshold(sharpes: np.ndarray) -> float | None:
    m = len(sharpes)
    if m < 2 or not np.isfinite(sharpes).all() or np.ptp(sharpes) == 0:
        return None
    gamma = 0.5772156649015329
    q = NormalDist().inv_cdf
    mult = (1.0 - gamma) * q(1.0 - 1.0 / m) + gamma * q(1.0 - exp(-1.0) / m)
    return float(sharpes.std(ddof=1) * mult)


def benjamini_yekutieli(pvalues: list[float | None]) -> list[float | None]:
    """Benjamini-Yekutieli adjusted q-values under arbitrary dependence."""
    m = len(pvalues)
    if m == 0:
        return []
    scale = m * sum(1.0 / i for i in range(1, m + 1))
    adjusted: list[float | None] = [None] * m
    bound = 1.0
    order = sorted(range(m), key=lambda i: 1.0 if pvalues[i] is None else pvalues[i])
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        if pvalues[i] is not None:
            bound = min(bound, scale * pvalues[i] / rank)
            adjusted[i] = bound
    return adjusted


def evaluate_matrix(returns: np.ndarray, seed: int = 1729, draws: int = 1000) -> dict[str, object]:
    """Compute HAC p-values, BY q-values, block bootstrap 95% CI, PSR, DSR, and CSCV PBO."""
    x = np.asarray(returns, dtype=float)
    if x.ndim != 2 or len(x) < 4 or x.shape[1] < 1 or not np.isfinite(x).all():
        raise ValueError("require finite T x N matrix with T >= 4 and N >= 1")
    n, m = x.shape
    lags = int(4 * (n / 100.0) ** (2.0 / 9.0))
    block_len = max(1, round(n ** (1.0 / 3.0)))
    intervals = _moving_block_bootstrap(x, block_len, draws, seed)
    sharpes = _sharpe_cols(x)
    threshold = _dsr_threshold(sharpes)
    pbo = _cscv_pbo(x)

    columns = []
    for col_data, sr, ci in zip(x.T, sharpes, intervals):
        row = dict(
            mean=float(col_data.mean()),
            sharpe_per_period=None,
            psr=None,
            dsr=None,
            hac_se=None,
            hac_p=None,
            bootstrap_ci95=ci.tolist(),
        )
        columns.append(row)
        if not np.isfinite(sr):
            continue
        se = hac_se(col_data, lags)
        row.update(
            sharpe_per_period=float(sr),
            hac_se=se,
            hac_p=float(erfc(abs(col_data.mean()) / (sqrt(2.0) * se))) if se > 0 else None,
        )
        z = (col_data - col_data.mean()) / col_data.std()
        var_sr = 1.0 - float(np.mean(z**3)) * sr + (float(np.mean(z**4)) - 1.0) * sr * sr / 4.0
        if var_sr > 0:
            scale = sqrt((n - 1) / var_sr)
            row["psr"] = float(NormalDist().cdf(sr * scale))
            if threshold is not None:
                row["dsr"] = float(NormalDist().cdf((sr - threshold) * scale))

    for row, q in zip(columns, benjamini_yekutieli([r["hac_p"] for r in columns])):
        row["fdr_by"] = q

    return dict(
        observations=n,
        trials=m,
        columns=columns,
        hac_lags=lags,
        bootstrap_block=block_len,
        bootstrap_draws=draws,
        seed=seed,
        pbo=pbo,
        dsr_threshold=threshold,
    )


def _newey_west_cov(x: np.ndarray, resid: np.ndarray, lags: int) -> np.ndarray:
    n, k = x.shape
    xtx_inv = np.linalg.inv(x.T @ x)
    scores = x * resid[:, None]
    meat = scores.T @ scores
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1.0)
        gamma = scores[lag:].T @ scores[:-lag]
        meat += weight * (gamma + gamma.T)
    scale = n / max(n - k, 1)
    return scale * (xtx_inv @ meat @ xtx_inv)


def ch3_regression(monthly_returns: pd.Series, ch3: pd.DataFrame) -> dict[str, float]:
    """Run CH-3 three-factor regression with Newey-West HAC standard errors."""
    r_p = pd.Series(monthly_returns.to_numpy(dtype=float), index=monthly_returns.index.to_period("M"))
    fac = ch3.copy()
    fac.index = fac.index.to_period("M")
    aligned = pd.concat([r_p.rename("ret"), fac], axis=1, join="inner").dropna()
    n = len(aligned)
    if n < 12:
        raise ValueError(f"insufficient overlapping months ({n}) for CH-3 regression")

    y = (aligned["ret"] - aligned["rf_mon"]).to_numpy(dtype=float)
    x = np.column_stack(
        [
            np.ones(n, dtype=float),
            aligned["mktrf"].to_numpy(dtype=float),
            aligned["SMB"].to_numpy(dtype=float),
            aligned["VMG"].to_numpy(dtype=float),
        ]
    )
    coef, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank != x.shape[1]:
        raise ValueError("collinear CH-3 design matrix")

    resid = y - x @ coef
    lags = max(1, int(4 * (n / 100.0) ** (2.0 / 9.0)))
    cov = _newey_west_cov(x, resid, lags)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    t_stats = coef / se
    p_vals = [float(erfc(abs(float(t)) / sqrt(2.0))) for t in t_stats]

    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1.0 - float(resid @ resid) / ss_tot) if ss_tot > 0 else np.nan
    info_ratio = float(coef[0] / resid.std(ddof=4) * sqrt(12.0)) if resid.std(ddof=4) > 0 else np.nan

    return dict(
        months=n,
        alpha_month=float(coef[0]),
        alpha_annual=float(coef[0] * 12.0),
        alpha_se=float(se[0]),
        alpha_t=float(t_stats[0]),
        alpha_p=float(p_vals[0]),
        beta_mkt=float(coef[1]),
        beta_mkt_t=float(t_stats[1]),
        beta_smb=float(coef[2]),
        beta_smb_t=float(t_stats[2]),
        beta_vmg=float(coef[3]),
        beta_vmg_t=float(t_stats[3]),
        r_squared=r2,
        appraisal_ratio=info_ratio,
        hac_lags=lags,
    )


def compute_vif_table(
    scored: pd.DataFrame,
    recipes: dict[str, list[str]],
    group_cols: tuple[str, ...] = ("date", "band"),
) -> pd.DataFrame:
    """Compute average cross-sectional Spearman VIF across `(date, band)` slices."""
    rows = []
    for rname, cols in recipes.items():
        corrs = []
        for _, g in scored.groupby(list(group_cols), observed=True):
            sub = g[cols].dropna()
            if len(sub) >= max(20, len(cols) + 5):
                cmat = sub.corr(method="spearman").to_numpy(dtype=float)
                if np.isfinite(cmat).all():
                    corrs.append(cmat)
        if not corrs:
            continue
        rmat = np.mean(corrs, axis=0)
        inv = np.linalg.inv(rmat)
        for i, col in enumerate(cols):
            off = np.delete(np.abs(rmat[i]), i)
            rows.append(
                dict(
                    recipe=rname,
                    factor=col,
                    vif=round(float(inv[i, i]), 3),
                    max_abs_corr=round(float(off.max()) if len(off) else 0.0, 3),
                )
            )
    return pd.DataFrame(rows)
