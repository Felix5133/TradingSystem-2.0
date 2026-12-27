"""Track A Tier-1 orthogonal factor VIF drift & pairwise Spearman correlation stability audit (`ts2.cli factor-corr-audit`)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun, save_json
from ..config import ALL_BANDS, DataPaths
from ..data.store import CausalStore
from .factors import TS2_RECIPES, build_ts2_equity_panel


def compute_slice_vif(df: pd.DataFrame, cols: list[str]) -> dict[str, float]:
    """Compute cross-sectional OLS VIF for each column in `cols` within one slice."""
    present = [c for c in cols if c in df.columns]
    if len(present) < 2:
        return {c: 1.0 for c in present}
    sub = df[present].dropna()
    if len(sub) < len(present) + 5:
        return {}
    mat = sub.to_numpy(dtype=float)
    n = mat.shape[0]
    ones = np.ones((n, 1), dtype=float)
    out: dict[str, float] = {}
    for j, col in enumerate(present):
        y = mat[:, j]
        tss = float(np.sum((y - np.mean(y)) ** 2))
        if tss <= 1e-18:
            out[col] = 1.0
            continue
        other_idx = [k for k in range(len(present)) if k != j]
        x = np.hstack([ones, mat[:, other_idx]])
        coef, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
        rss = float(np.sum((y - x @ coef) ** 2))
        r2 = float(np.clip(1.0 - rss / tss, 0.0, 0.999999))
        out[col] = float(1.0 / (1.0 - r2))
    return out


def compute_yearly_vif_drift(
    scored: pd.DataFrame,
    recipes: dict[str, list[str]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-(year, band, recipe) VIF drift and overall peak summary."""
    rec_map = recipes or TS2_RECIPES
    work = scored.copy()
    work["date"] = pd.to_datetime(work["date"]).dt.normalize()
    work["year"] = work["date"].dt.year

    month_rows: list[dict[str, object]] = []
    for (dt, band), grp in work.groupby(["date", "band"], sort=True):
        yr = int(pd.Timestamp(dt).year)
        n_stk = int(len(grp))
        for rec_name, cols in sorted(rec_map.items()):
            vifs = compute_slice_vif(grp, list(cols))
            if not vifs:
                continue
            worst_col, max_v = max(vifs.items(), key=lambda x: x[1])
            mean_v = float(np.mean(list(vifs.values())))
            month_rows.append(
                dict(
                    date=dt,
                    year=yr,
                    band=str(band),
                    recipe=str(rec_name),
                    n_stocks=n_stk,
                    max_factor_vif=float(max_v),
                    worst_factor=str(worst_col),
                    mean_factor_vif=mean_v,
                    breach_1p5=bool(max_v >= 1.5),
                )
            )

    mdf = pd.DataFrame(month_rows)
    if mdf.empty:
        return pd.DataFrame(), pd.DataFrame()

    yr_rows: list[dict[str, object]] = []
    for (yr, band, rec_name), g in mdf.groupby(["year", "band", "recipe"], sort=True):
        peak_i = g["max_factor_vif"].idxmax()
        peak_row = g.loc[peak_i]
        breach_n = int(g["breach_1p5"].sum())
        n_m = int(len(g))
        yr_rows.append(
            dict(
                year=int(yr),
                band=str(band),
                recipe=str(rec_name),
                months=n_m,
                mean_n_stocks=float(g["n_stocks"].mean()),
                max_factor_vif=float(peak_row["max_factor_vif"]),
                worst_factor=str(peak_row["worst_factor"]),
                mean_factor_vif=float(g["mean_factor_vif"].mean()),
                breach_1p5_months=breach_n,
                pass_1p5_rate=float((n_m - breach_n) / max(n_m, 1)),
            )
        )
    yearly_df = pd.DataFrame(yr_rows)

    sum_rows: list[dict[str, object]] = []
    for (rec_name, band), g in mdf.groupby(["recipe", "band"], sort=True):
        peak_i = g["max_factor_vif"].idxmax()
        peak_row = g.loc[peak_i]
        breach_n = int(g["breach_1p5"].sum())
        n_m = int(len(g))
        sum_rows.append(
            dict(
                recipe=str(rec_name),
                band=str(band),
                total_months=n_m,
                overall_mean_max_vif=float(g["max_factor_vif"].mean()),
                overall_peak_vif=float(peak_row["max_factor_vif"]),
                peak_year=int(peak_row["year"]),
                worst_factor_at_peak=str(peak_row["worst_factor"]),
                breach_1p5_months=breach_n,
                breach_1p5_rate=float(breach_n / max(n_m, 1)),
            )
        )
    summary_df = pd.DataFrame(sum_rows)
    return yearly_df, summary_df


def compute_pairwise_factor_corr_stability(
    scored: pd.DataFrame,
    factor_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Audit cross-sectional pairwise Spearman correlations and 2026 vs 2020-2025 drift."""
    if factor_cols is None:
        uniq: set[str] = set()
        for cols in TS2_RECIPES.values():
            uniq.update(cols)
        fcols = sorted(c for c in uniq if c in scored.columns)
    else:
        fcols = [c for c in factor_cols if c in scored.columns]

    work = scored.copy()
    work["date"] = pd.to_datetime(work["date"]).dt.normalize()

    pair_records: dict[tuple[str, str], list[tuple[pd.Timestamp, float]]] = {}
    for dt, grp in work.groupby("date", sort=True):
        if len(grp) < 20:
            continue
        cmat = grp[fcols].corr(method="spearman")
        for i in range(len(fcols)):
            for j in range(i + 1, len(fcols)):
                f1, f2 = fcols[i], fcols[j]
                val = float(cmat.iloc[i, j])
                if np.isfinite(val):
                    pair_records.setdefault((f1, f2), []).append((pd.Timestamp(dt), val))

    rows: list[dict[str, object]] = []
    for (f1, f2), items in pair_records.items():
        vals = np.array([v for _, v in items], dtype=float)
        hist = np.array([v for d, v in items if pd.Timestamp("2020-01-01") <= d <= pd.Timestamp("2025-12-31")], dtype=float)
        ext = np.array([v for d, v in items if d >= pd.Timestamp("2026-01-01")], dtype=float)
        m_hist = float(np.mean(hist)) if len(hist) else float("nan")
        m_ext = float(np.mean(ext)) if len(ext) else float("nan")
        drift = float(m_ext - m_hist) if (np.isfinite(m_hist) and np.isfinite(m_ext)) else float("nan")
        rows.append(
            dict(
                pair=f"{f1}__vs__{f2}",
                f1=f1,
                f2=f2,
                obs_months=int(len(vals)),
                mean_corr_full=float(np.mean(vals)),
                std_corr_full=float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                min_corr=float(np.min(vals)),
                max_corr=float(np.max(vals)),
                max_abs_corr=float(np.max(np.abs(vals))),
                mean_corr_hist_2020_2025=m_hist,
                mean_corr_ext_2026=m_ext,
                corr_drift_2026_vs_hist=drift,
            )
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("max_abs_corr", ascending=False).reset_index(drop=True)


def compute_yearly_factor_coverage(
    scored: pd.DataFrame,
    factor_cols: list[str],
) -> pd.DataFrame:
    """Compute per-(year, band) non-null factor coverage and identify the weakest-covered factor."""
    fcols = [c for c in factor_cols if c in scored.columns]
    work = scored.copy()
    work["date"] = pd.to_datetime(work["date"]).dt.normalize()
    work["year"] = work["date"].dt.year

    rows: list[dict[str, object]] = []
    for (yr, band), grp in work.groupby(["year", "band"], sort=True):
        n_rows = len(grp)
        n_m = int(grp["date"].nunique())
        covs: dict[str, float] = {}
        row: dict[str, object] = {
            "year": int(yr),
            "band": str(band),
            "obs_rows": int(n_rows),
            "months": n_m,
            "mean_stocks_per_month": float(n_rows / max(n_m, 1)),
        }
        for c in fcols:
            rate = float(grp[c].notna().mean())
            covs[c] = rate
            row[f"cov_{c}"] = rate
        min_f, min_r = min(covs.items(), key=lambda x: x[1]) if covs else ("—", 0.0)
        row["min_cov_factor"] = min_f
        row["min_coverage_rate"] = float(min_r)
        rows.append(row)
    return pd.DataFrame(rows)


def run_factor_corr_audit_study(paths: DataPaths | None = None) -> Path:
    """Execute sealed TS2 v2.26 Track A factor VIF drift & correlation stability audit."""
    store = CausalStore(paths)
    ds = store.load_ashare()
    ends = ds.calendar[~ds.calendar.to_period("M").duplicated(keep="last")]
    monthly_signals = ends[:-1]

    all_factors = sorted({c for cols in TS2_RECIPES.values() for c in cols})
    protocol: dict[str, object] = {
        "track": "equities_factor_corr_stability_2_26",
        "bands": list(ALL_BANDS),
        "recipes": sorted(TS2_RECIPES.keys()),
        "factors": all_factors,
    }

    with ExperimentRun("ts2_factor_corr_audit_v226", protocol, paths=store.paths) as run:
        _, scored = build_ts2_equity_panel(store, monthly_signals, bands=ALL_BANDS)
        yearly_vif_df, recipe_sum_df = compute_yearly_vif_drift(scored)
        pair_corr_df = compute_pairwise_factor_corr_stability(scored, factor_cols=all_factors)
        cov_df = compute_yearly_factor_coverage(scored, factor_cols=all_factors)

        yearly_vif_df.to_csv(run.dir / "yearly_vif_drift.csv", index=False)
        recipe_sum_df.to_csv(run.dir / "recipe_vif_summary.csv", index=False)
        pair_corr_df.to_csv(run.dir / "factor_pairwise_corr_stability.csv", index=False)
        cov_df.to_csv(run.dir / "yearly_factor_coverage.csv", index=False)

        peak_vif = float(recipe_sum_df["overall_peak_vif"].max()) if not recipe_sum_df.empty else 0.0
        total_breaches = int(recipe_sum_df["breach_1p5_months"].sum()) if not recipe_sum_df.empty else 0
        max_abs_c = float(pair_corr_df["max_abs_corr"].max()) if not pair_corr_df.empty else 0.0
        min_cov = float(cov_df["min_coverage_rate"].min()) if not cov_df.empty else 0.0

        save_json(
            run.dir / "tests.json",
            {
                "months_audited": int(len(monthly_signals)),
                "overall_peak_vif": peak_vif,
                "total_breach_1p5_recipe_band_months": total_breaches,
                "max_pairwise_abs_corr": max_abs_c,
                "min_factor_coverage_rate": min_cov,
            },
        )
        return run.dir
