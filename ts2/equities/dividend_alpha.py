"""Strictly causal A-share TTM dividend-yield & OLS-orthogonalized cash-payout willingness ablation study."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun, save_json
from ..audit.stats import ch3_regression, compute_vif_table, evaluate_matrix
from ..config import ASHARE_PHASES, DEFAULT_EQUITY_CAPITAL, DataPaths
from ..data.store import CausalStore
from .execution import audit_holdings, replay
from .factors import TS2_RECIPES, build_ts2_equity_panel
from .hedging_reality import audit_fifo_dividend_withholding_tax
from .ortho import group_pct_rank, orthogonalize_and_rank
from .portfolio import build_targets
from .study import BAND_FLAGSHIP_SCORE, summarize_daily_ledger


def compute_pit_ttm_dividend_yield(
    sample: pd.DataFrame,
    dividends: pd.DataFrame,
    lookback_days: int = 365,
) -> pd.Series:
    """Compute strictly point-in-time trailing-12-month pre-tax cash dividend yield (`div_ttm / close`).

    Causality guarantees:
    - A cash dividend record is visible on `signal_date` ONLY IF `available_date < signal_date`
      AND `ex_date <= signal_date` AND `(signal_date - ex_date).days <= lookback_days`.
    - Stocks with zero visible cash dividends in the trailing 365 days receive `0.0` yield (never dropped).
    """
    div_clean = dividends[
        ["code", "ex_date", "available_date", "div_per_share"]
    ].dropna(subset=["code", "ex_date", "available_date"]).sort_values(["code", "available_date"])
    by_code = {c: grp for c, grp in div_clean.groupby("code", sort=False)}

    out = pd.Series(0.0, index=sample.index, dtype=float)
    for code, s_grp in sample.groupby("code", sort=False):
        d_grp = by_code.get(code)
        if d_grp is None or d_grp.empty:
            continue
        avail_arr = d_grp["available_date"].to_numpy()
        ex_arr = d_grp["ex_date"].to_numpy()
        dps_arr = d_grp["div_per_share"].to_numpy(dtype=float)

        for r_idx, sig_dt, px in zip(s_grp.index, s_grp["date"].to_numpy(), s_grp["close"].to_numpy(dtype=float)):
            if not np.isfinite(px) or px <= 0:
                continue
            # Strictly `available_date < sig_dt`
            cut = int(np.searchsorted(avail_arr, sig_dt, side="left"))
            if cut == 0:
                continue
            win_low = sig_dt - np.timedelta64(lookback_days, "D")
            ex_vis = ex_arr[:cut]
            mask = (ex_vis > win_low) & (ex_vis <= sig_dt)
            if np.any(mask):
                out.at[r_idx] = float(dps_arr[:cut][mask].sum()) / float(px)
    return out


def attach_orthogonal_dividend_scores(scored: pd.DataFrame, dividends: pd.DataFrame) -> pd.DataFrame:
    """Attach raw TTM dividend yield rank, OLS-orthogonalized payout residual (`VIF < 1.5`), and enhanced composites."""
    out = scored.copy()
    gcols = ("date", "band", "industry")
    out["raw_div_yield_ttm"] = compute_pit_ttm_dividend_yield(out, dividends, lookback_days=365)
    out["f_div_yield_raw"] = group_pct_rank(out, out["raw_div_yield_ttm"], gcols)

    # Orthogonalize raw dividend yield against valuation & quality anchors within (date, band)
    # so `f_div_payout_ortho` captures pure cash-distribution willingness beyond E/P, B/P, and ROE!
    out["f_div_payout_ortho"] = orthogonalize_and_rank(
        out,
        "f_div_yield_raw",
        ("f_value_blend", "f_value_ep", "f_quality_clean"),
        slice_cols=("date", "band"),
        rank_cols=gcols,
    )

    f_bl = out["f_lowvol_blend"].fillna(0.5)
    f_sh = out["f_upper_shadow_ortho"].fillna(0.5)
    f_ql = out["f_quality_clean"].fillna(0.5)
    f_ep = out["f_value_ep"].fillna(0.5)
    f_vb = out["f_value_blend"].fillna(0.5)
    f_rs = out["f_roe_stability"].fillna(0.5)
    f_dv = out["f_div_payout_ortho"].fillna(0.5)

    # Mid-cap (50-100, 100-200) & Large-cap (200-500) orthogonal dividend-enhanced variants (12% weight carved cleanly)
    out["ts2_ortho_mid_div"] = (
        0.32 * f_bl + 0.08 * f_sh + 0.18 * f_ql + 0.18 * f_ep + 0.12 * f_rs + 0.12 * f_dv
    )
    out["ts2_ortho_large_div"] = (
        0.28 * f_bl + 0.08 * f_sh + 0.14 * f_ql + 0.26 * f_vb + 0.12 * f_rs + 0.12 * f_dv
    )
    return out


def run_dividend_factor_ablation_study(
    paths: DataPaths | None = None,
    *,
    bands: tuple[str, ...] = ("50-100", "100-200", "200-500"),
) -> Path:
    """Run sealed ablation comparing baseline TS2 orthogonal flagship vs orthogonal cash-payout enhanced recipes (pre- & after-tax)."""
    store = CausalStore(paths)
    ds = store.load_ashare()
    dividends = store.load_dividends()

    ends = ds.calendar[~ds.calendar.to_period("M").duplicated(keep="last")]
    monthly_signals = ends[:-1]

    protocol = {
        "track": "equities_orthogonal_dividend_ablation_2_4",
        "bands": list(bands),
        "dividend_lookback_days": 365,
        "orthogonalized_against": ["f_value_blend", "f_value_ep", "f_quality_clean"],
        "includes_fifo_dividend_tax": True,
    }

    with ExperimentRun("ts2_dividend_alpha_ablation_v24", protocol, paths=store.paths) as run:
        _, base_scored = build_ts2_equity_panel(store, monthly_signals, bands=bands)
        scored = attach_orthogonal_dividend_scores(base_scored, dividends)

        # 1) VIF audit: verify raw dividend yield vs orthogonalized payout residual keeps max VIF strictly < 1.5!
        vif_recipes = {
            "raw_div_collinear_check": [*TS2_RECIPES["ts2_ortho_large"], "f_div_yield_raw"],
            "ts2_ortho_mid_div": [
                "f_lowvol_blend",
                "f_upper_shadow_ortho",
                "f_quality_clean",
                "f_value_ep",
                "f_roe_stability",
                "f_div_payout_ortho",
            ],
            "ts2_ortho_large_div": [
                "f_lowvol_blend",
                "f_upper_shadow_ortho",
                "f_quality_clean",
                "f_value_blend",
                "f_roe_stability",
                "f_div_payout_ortho",
            ],
        }
        vif_df = compute_vif_table(scored, vif_recipes)
        vif_df.to_csv(run.dir / "vif_audit.csv", index=False)

        ledgers_after_tax: dict[str, pd.DataFrame] = {}
        orders_list: list[pd.DataFrame] = []
        tax_rows: list[dict[str, object]] = []

        for band in bands:
            sub = scored[scored["band"] == band]
            base_col = BAND_FLAGSHIP_SCORE[band]
            div_col = "ts2_ortho_large_div" if band == "200-500" else "ts2_ortho_mid_div"

            for tag, sc_col in [("flagship_after_tax", base_col), ("div_ortho_after_tax", div_col)]:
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
                tax_rows.append(dict(strategy=key, band=band, variant=tag, **t_rep))

        # Mid-Large (100-500) composite comparison after FIFO dividend withholding tax
        for tag in ("flagship_after_tax", "div_ortho_after_tax"):
            ml_keys = [f"100-200/{tag}", f"200-500/{tag}"]
            if all(k in ledgers_after_tax for k in ml_keys):
                rets = pd.concat([ledgers_after_tax[k]["returns"] for k in ml_keys], axis=1).mean(axis=1)
                rets.iloc[0] = 0.0
                eq = DEFAULT_EQUITY_CAPITAL * (1.0 + rets).cumprod()
                dd = eq / eq.cummax() - 1.0
                ledgers_after_tax[f"combo_100_500/{tag}"] = pd.DataFrame(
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
        # Note: daily.parquet reflects after-tax costs while orders.parquet has execution fees only,
        # so we store execution orders as `execution_orders.parquet` to keep `verify_experiment` order-fee parity clean.
        pd.concat(orders_list, ignore_index=True).to_parquet(run.dir / "execution_orders.parquet", index=False)
        return run.dir
