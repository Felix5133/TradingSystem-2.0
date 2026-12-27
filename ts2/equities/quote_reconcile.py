"""A-share monthly-boundary independent quote reconciliation & portfolio impact audit (`ts2.cli quote-reconcile-audit`).

Cross-verifies TS2's main execution panel (`history.parquet`) against the independent SHA256-verified
ModelScope/LightGBM monthly-boundary unadjusted OHLCV snapshots (`boundary/*.parquet`, 144 sessions
covering month-end signal and month-start execution dates in 2020-2025).

Quantifies:
1. Per-session and overall open/close quote discrepancy (bps), exact 1-bp agreement rate, and amount unit parity
2. Outlier stock-days exceeding `tol_bps` (default 50 bps)
3. Exact post-tax portfolio impact when substituting independent third-party open/close quotes on all
   matched tradable monthly boundaries across all 4 market-cap bands, `all4_long`, and `neutral_dual_20m`.
"""
from __future__ import annotations

from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun, save_json
from ..audit.stats import evaluate_matrix
from ..config import ALL_BANDS, DataPaths
from ..data.ashare import load_boundary_snapshots, load_cash_dividends
from ..data.store import CausalStore
from .execution import audit_holdings, replay
from .factors import build_ts2_equity_panel
from .hedging_reality import audit_fifo_dividend_withholding_tax, replay_dual_discrete_futures_hedged
from .neutral_allocator import apply_free_margin_cash_yield
from .portfolio import build_targets
from .study import BAND_FLAGSHIP_SCORE


def reconcile_panel_vs_boundary(
    panel: pd.DataFrame,
    boundary_df: pd.DataFrame,
    *,
    tol_bps: float = 50.0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Compare main execution panel unadjusted open/close/amount against independent boundary snapshots."""
    if panel.index.names != ["date", "code"]:
        raise ValueError("panel must have MultiIndex (date, code)")

    b_dates = pd.DatetimeIndex(sorted(pd.to_datetime(boundary_df["date"]).dt.normalize().unique()))
    p_dates = panel.index.unique("date").sort_values()
    common_dates = b_dates.intersection(p_dates)
    if common_dates.empty:
        empty_sum = pd.DataFrame(
            columns=[
                "date",
                "boundary_role",
                "matched_stocks",
                "open_exact_1bp_pct",
                "close_exact_1bp_pct",
                "open_median_bps",
                "open_p99_bps",
                "close_median_bps",
                "close_p99_bps",
                "open_exceed_tol",
                "close_exceed_tol",
                "median_amount_ratio",
            ]
        )
        empty_out = pd.DataFrame(
            columns=[
                "date",
                "code",
                "open_panel",
                "open_bnd",
                "open_diff_bps",
                "close_panel",
                "close_bnd",
                "close_diff_bps",
                "amount_panel",
                "amount_cny",
            ]
        )
        return empty_sum, empty_out, dict(boundary_dates_matched=0, total_stock_days_matched=0)

    # Determine month_start_exec vs month_end_signal role
    role_map: dict[pd.Timestamp, str] = {}
    d_ser = pd.Series(common_dates)
    for _, grp in d_ser.groupby(d_ser.dt.to_period("M"), sort=True):
        if len(grp) == 1:
            role_map[pd.Timestamp(grp.iloc[0])] = "single_boundary"
        else:
            role_map[pd.Timestamp(grp.min())] = "month_start_exec"
            role_map[pd.Timestamp(grp.max())] = "month_end_signal"
            for mid_dt in grp.iloc[1:-1]:
                role_map[pd.Timestamp(mid_dt)] = "intra_month"

    p_sub = (
        panel.loc[(common_dates, slice(None)), ["open", "close", "amount", "tradable"]]
        .reset_index()
        .rename(columns={"open": "open_panel", "close": "close_panel", "amount": "amount_panel"})
    )
    b_sub = boundary_df.loc[
        boundary_df["date"].isin(common_dates),
        ["date", "code", "open", "close", "amount_cny"],
    ].rename(columns={"open": "open_bnd", "close": "close_bnd"})

    merged = p_sub.merge(b_sub, on=["date", "code"], how="inner")
    valid = (
        merged["tradable"].astype(bool)
        & (merged["open_panel"] > 0.0)
        & (merged["close_panel"] > 0.0)
        & (merged["open_bnd"] > 0.0)
        & (merged["close_bnd"] > 0.0)
    )
    merged = merged.loc[valid].copy()
    merged["open_diff_bps"] = np.abs(merged["open_bnd"] / merged["open_panel"] - 1.0) * 10_000.0
    merged["close_diff_bps"] = np.abs(merged["close_bnd"] / merged["close_panel"] - 1.0) * 10_000.0
    with np.errstate(divide="ignore", invalid="ignore"):
        merged["amount_ratio"] = np.where(
            (merged["amount_panel"] > 0.0) & (merged["amount_cny"] > 0.0),
            merged["amount_cny"] / merged["amount_panel"],
            np.nan,
        )

    summary_rows: list[dict[str, object]] = []
    for dt_val, grp in merged.groupby("date", sort=True):
        ts = pd.Timestamp(dt_val)
        amt_r = grp["amount_ratio"].dropna()
        summary_rows.append(
            dict(
                date=str(ts.date()),
                boundary_role=role_map.get(ts, "boundary"),
                matched_stocks=int(len(grp)),
                open_exact_1bp_pct=float((grp["open_diff_bps"] <= 1.0).mean()),
                close_exact_1bp_pct=float((grp["close_diff_bps"] <= 1.0).mean()),
                open_median_bps=float(grp["open_diff_bps"].median()),
                open_p99_bps=float(grp["open_diff_bps"].quantile(0.99)),
                close_median_bps=float(grp["close_diff_bps"].median()),
                close_p99_bps=float(grp["close_diff_bps"].quantile(0.99)),
                open_exceed_tol=int((grp["open_diff_bps"] > tol_bps).sum()),
                close_exceed_tol=int((grp["close_diff_bps"] > tol_bps).sum()),
                median_amount_ratio=float(amt_r.median()) if len(amt_r) > 0 else float("nan"),
            )
        )
    date_summary_df = pd.DataFrame(summary_rows)

    outliers_mask = (merged["open_diff_bps"] > tol_bps) | (merged["close_diff_bps"] > tol_bps)
    outliers_df = (
        merged.loc[
            outliers_mask,
            [
                "date",
                "code",
                "open_panel",
                "open_bnd",
                "open_diff_bps",
                "close_panel",
                "close_bnd",
                "close_diff_bps",
                "amount_panel",
                "amount_cny",
            ],
        ]
        .sort_values(["date", "code"])
        .reset_index(drop=True)
    )
    if not outliers_df.empty:
        outliers_df["date"] = pd.to_datetime(outliers_df["date"]).dt.strftime("%Y-%m-%d")

    amt_all = merged["amount_ratio"].dropna()
    overall_stats: dict[str, object] = dict(
        boundary_dates_matched=int(len(date_summary_df)),
        total_stock_days_matched=int(len(merged)),
        open_exact_1bp_pct=float((merged["open_diff_bps"] <= 1.0).mean()) if not merged.empty else 0.0,
        close_exact_1bp_pct=float((merged["close_diff_bps"] <= 1.0).mean()) if not merged.empty else 0.0,
        open_p99_bps=float(merged["open_diff_bps"].quantile(0.99)) if not merged.empty else 0.0,
        close_p99_bps=float(merged["close_diff_bps"].quantile(0.99)) if not merged.empty else 0.0,
        outlier_stock_days=int(len(outliers_df)),
        median_amount_ratio=float(amt_all.median()) if len(amt_all) > 0 else float("nan"),
    )
    return date_summary_df, outliers_df, overall_stats


def build_boundary_substituted_panel(
    panel: pd.DataFrame,
    boundary_df: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    """Return a copy of `panel` substituting independent boundary `open`/`close` strictly on matched tradable rows."""
    sub_panel = panel.copy()
    if boundary_df.empty:
        return sub_panel, 0

    b_idx = pd.MultiIndex.from_arrays(
        [
            pd.to_datetime(boundary_df["date"]).dt.normalize().astype("datetime64[ns]"),
            boundary_df["code"].astype(str),
        ],
        names=["date", "code"],
    )
    b_open = pd.Series(boundary_df["open"].to_numpy(dtype=float), index=b_idx)
    b_close = pd.Series(boundary_df["close"].to_numpy(dtype=float), index=b_idx)

    aligned_open = b_open.reindex(sub_panel.index)
    aligned_close = b_close.reindex(sub_panel.index)
    replace_mask = (
        sub_panel["tradable"].astype(bool)
        & aligned_open.notna()
        & aligned_close.notna()
        & (aligned_open > 0.0)
        & (aligned_close > 0.0)
    )
    replaced_count = int(replace_mask.sum())
    if replaced_count > 0:
        sub_panel.loc[replace_mask, "open"] = aligned_open.loc[replace_mask].to_numpy(dtype=float)
        sub_panel.loc[replace_mask, "close"] = aligned_close.loc[replace_mask].to_numpy(dtype=float)
    return sub_panel, replaced_count


def _summarize_2020_2025(led: pd.DataFrame) -> dict[str, float]:
    sub = led.loc["2020-01-01":"2025-12-31"]
    r = sub["returns"].astype(float)
    wealth = (1.0 + r).cumprod()
    n_years = len(r) / 242.0
    annual = float(wealth.iloc[-1] ** (1.0 / n_years) - 1.0) if n_years >= 1.0 else float(wealth.iloc[-1] - 1.0)
    sd = float(r.std(ddof=1))
    sharpe = float(r.mean() / sd * sqrt(242.0)) if sd > 1e-12 else 0.0
    max_dd = float((wealth / wealth.cummax().clip(lower=1.0) - 1.0).min())
    return dict(annual=annual, sharpe=sharpe, max_dd=max_dd)


def run_quote_reconcile_audit_study(
    paths: DataPaths | None = None,
    *,
    capital: float = 20_000_000.0,
) -> Path:
    """Run sealed TS2 v2.10 A-share monthly-boundary independent quote reconciliation & portfolio impact audit."""
    store = CausalStore(paths)
    ds = store.load_ashare()
    boundary_df = load_boundary_snapshots(store.paths, start_date="2020-01-01", end_date="2025-12-31")
    dividends = load_cash_dividends(store.paths)

    ends = ds.calendar[~ds.calendar.to_period("M").duplicated(keep="last")]
    monthly_signals = ends[(ends >= pd.Timestamp("2019-12-31")) & (ends <= pd.Timestamp("2025-11-30"))]
    panel_slice = ds.panel.loc["2019-12-31":"2025-12-31"]

    date_summary_df, outliers_df, overall_stats = reconcile_panel_vs_boundary(panel_slice, boundary_df, tol_bps=50.0)
    panel_bnd_sub, replaced_rows = build_boundary_substituted_panel(panel_slice, boundary_df)

    protocol = {
        "track": "equities_quote_reconcile_2_10",
        "capital_cny": float(capital),
        "window_start": "2019-12-31",
        "window_end": "2025-12-31",
        "signal_months": int(len(monthly_signals)),
        "boundary_rows_loaded": int(len(boundary_df)),
        "replaced_tradable_rows": int(replaced_rows),
        "tol_bps": 50.0,
        "overall_stats": overall_stats,
    }

    with ExperimentRun("ts2_quote_reconcile_v210", protocol, paths=store.paths) as run:
        date_summary_df.to_csv(run.dir / "quote_reconcile_by_date.csv", index=False)
        outliers_df.to_csv(run.dir / "quote_reconcile_outliers.csv", index=False)

        _, scored = build_ts2_equity_panel(store, monthly_signals, bands=ALL_BANDS)
        plan_by_band: dict[str, dict[pd.Timestamp, dict[str, float]]] = {}
        for band in ALL_BANDS:
            is_small = band == "20-50"
            plan_by_band[band] = build_targets(
                scored[scored["band"] == band],
                BAND_FLAGSHIP_SCORE[band],
                monthly_signals,
                industry_neutral=True,
                buffer_mult=2 if is_small else 3,
                holding_bonus=0.0 if is_small else 0.06,
                entry_gap_exclude_fraction=0.20,
                weighting="equal" if is_small else "score_invvol",
            )

        im_close = ds.indices["000852"]["close"].reindex(panel_slice.index.unique("date")).ffill()
        ic_close = ds.indices["000905"]["close"].reindex(panel_slice.index.unique("date")).ffill()

        ledgers: dict[tuple[str, str], pd.DataFrame] = {}
        for mode, use_panel in (("panel_native", panel_slice), ("boundary_sub", panel_bnd_sub)):
            for band in ALL_BANDS:
                led_pre, ords = replay(use_panel, plan_by_band[band], capital=float(capital), cost_mult=1.0)
                audit_holdings(use_panel, led_pre, ords)
                led_post, _ = audit_fifo_dividend_withholding_tax(use_panel, led_pre, ords, dividends)
                ledgers[(band, mode)] = led_post

            # Equal-weight all-4 post-tax long
            l_ret = pd.concat([ledgers[(b, mode)]["returns"] for b in ALL_BANDS], axis=1).mean(axis=1)
            l_ret.iloc[0] = 0.0
            l_eq = float(capital) * (1.0 + l_ret).cumprod()
            l_dd = l_eq / l_eq.cummax().clip(lower=float(capital)) - 1.0
            ledgers[("all4_long", mode)] = pd.DataFrame(
                {"equity": l_eq, "returns": l_ret, "drawdown": l_dd, "cash": 0.0, "turnover": 0.0, "costs": 0.0},
                index=l_ret.index,
            )

            # 20M CNY post-tax discrete IC/IM neutral + lagged CH-3 RF cash
            sm_ret = 0.5 * (ledgers[("20-50", mode)]["returns"] + ledgers[("50-100", mode)]["returns"])
            ml_ret = 0.5 * (ledgers[("100-200", mode)]["returns"] + ledgers[("200-500", mode)]["returns"])
            n_led, _ = replay_dual_discrete_futures_hedged(
                sm_ret,
                ml_ret,
                im_close.reindex(sm_ret.index).ffill(),
                ic_close.reindex(ml_ret.index).ffill(),
                capital=float(capital),
                small_mid_weight=0.50,
                equity_alloc=0.80,
                fracture_guard=True,
            )
            n_rf_led, _ = apply_free_margin_cash_yield(n_led, ds.ch3)
            n_rf_led = n_rf_led.copy()
            n_rf_led.iloc[0, n_rf_led.columns.get_loc("returns")] = 0.0
            n_rf_led["equity"] = float(capital) * (1.0 + n_rf_led["returns"]).cumprod()
            n_rf_led["drawdown"] = n_rf_led["equity"] / n_rf_led["equity"].cummax().clip(lower=float(capital)) - 1.0
            n_rf_led["cash"] = n_rf_led["cash"].clip(lower=0.0)
            ledgers[("neutral_dual_20m", mode)] = n_rf_led

        impact_rows: list[dict[str, object]] = []
        for line in (*ALL_BANDS, "all4_long", "neutral_dual_20m"):
            l_nat = ledgers[(line, "panel_native")]
            l_sub = ledgers[(line, "boundary_sub")]
            st_n = _summarize_2020_2025(l_nat)
            st_s = _summarize_2020_2025(l_sub)
            r_n = l_nat["returns"].loc["2020-01-01":"2025-12-31"]
            r_s = l_sub["returns"].loc["2020-01-01":"2025-12-31"]
            corr = float(r_n.corr(r_s)) if len(r_n) >= 5 else float("nan")
            max_diff_bps = float((r_s - r_n).abs().max() * 10_000.0)
            sr_ret = float(st_s["sharpe"] / st_n["sharpe"]) if abs(st_n["sharpe"]) > 1e-9 else float("nan")
            impact_rows.append(
                dict(
                    portfolio_line=line,
                    native_annual=st_n["annual"],
                    bnd_sub_annual=st_s["annual"],
                    annual_diff_bps=(st_s["annual"] - st_n["annual"]) * 10_000.0,
                    native_sharpe=st_n["sharpe"],
                    bnd_sub_sharpe=st_s["sharpe"],
                    sharpe_retention=sr_ret,
                    native_max_dd=st_n["max_dd"],
                    bnd_sub_max_dd=st_s["max_dd"],
                    daily_return_corr=corr,
                    max_abs_daily_ret_diff_bps=max_diff_bps,
                )
            )
        pd.DataFrame(impact_rows).to_csv(run.dir / "quote_reconcile_portfolio_impact.csv", index=False)

        daily_frames: list[pd.DataFrame] = []
        eval_returns: dict[str, np.ndarray] = {}
        for line in ("all4_long", "neutral_dual_20m"):
            for mode in ("panel_native", "boundary_sub"):
                key = f"{line}/{mode}"
                led = ledgers[(line, mode)]
                daily_frames.append(
                    led[["equity", "returns", "drawdown", "cash", "turnover", "costs"]]
                    .assign(strategy=key)
                    .reset_index()
                    .rename(columns={"index": "date"})
                )
                eval_returns[key] = led["returns"].loc["2020-01-01":"2025-12-31"].to_numpy(dtype=float)

        keys = sorted(eval_returns.keys())
        mat = np.column_stack([eval_returns[k] for k in keys])
        inf = evaluate_matrix(mat)
        inf["names"] = keys
        save_json(run.dir / "tests.json", inf)
        mt_rows = [
            dict(
                strategy=nm,
                mean_day_return=doc["mean"],
                sharpe_day=doc["sharpe_per_period"],
                psr=doc["psr"],
                dsr=doc["dsr"],
                hac_p=doc["hac_p"],
                fdr_by=doc["fdr_by"],
                family_pbo=inf["pbo"],
            )
            for nm, doc in zip(keys, inf["columns"])  # type: ignore[arg-type]
        ]
        pd.DataFrame(mt_rows).to_csv(run.dir / "multiple_testing_audit.csv", index=False)

        pd.concat(daily_frames, ignore_index=True).to_parquet(run.dir / "daily.parquet", index=False)
        return run.dir


__all__ = [
    "build_boundary_substituted_panel",
    "reconcile_panel_vs_boundary",
    "run_quote_reconcile_audit_study",
]
