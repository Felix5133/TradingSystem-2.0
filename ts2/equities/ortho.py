"""Cross-sectional percentile ranking and zero-leakage OLS orthogonalization."""
from __future__ import annotations

import numpy as np
import pandas as pd


def group_pct_rank(
    df: pd.DataFrame,
    series: pd.Series,
    group_cols: tuple[str, ...] = ("date", "band", "industry"),
) -> pd.Series:
    """Compute within-group cross-sectional percentile rank in (0, 1]."""
    return series.groupby([df[k] for k in group_cols], observed=True).rank(pct=True)


def cross_sectional_orthogonalize(
    df: pd.DataFrame,
    target_col: str,
    control_cols: tuple[str, ...],
    slice_cols: tuple[str, ...] = ("date", "band"),
) -> pd.Series:
    """Residualize `target_col` against `control_cols` independently within each `(date, band)` slice.

    Strictly cross-sectional: date t residuals never read any observation from date t' != t.
    """
    result = pd.Series(np.nan, index=df.index, dtype=float)
    for _, grp in df.groupby(list(slice_cols), observed=True):
        cols = [target_col, *control_cols]
        sub = grp[cols].dropna()
        if len(sub) < len(control_cols) + 5:
            continue
        y = sub[target_col].to_numpy(dtype=float)
        x = np.column_stack([np.ones(len(sub), dtype=float), sub[list(control_cols)].to_numpy(dtype=float)])
        coef, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
        result.loc[sub.index] = y - x @ coef
    return result


def orthogonalize_and_rank(
    df: pd.DataFrame,
    target_col: str,
    control_cols: tuple[str, ...],
    *,
    slice_cols: tuple[str, ...] = ("date", "band"),
    rank_cols: tuple[str, ...] = ("date", "band", "industry"),
) -> pd.Series:
    """Orthogonalize `target_col` against `control_cols` and re-rank within `(date, band, industry)`."""
    resid = cross_sectional_orthogonalize(df, target_col, control_cols, slice_cols=slice_cols)
    return group_pct_rank(df, resid, group_cols=rank_cols)
