"""Sealed TS2 Track A study runner: heterogeneous orthogonal bands, entry-gap, VIF, and IM hedge."""
from __future__ import annotations

from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun, save_json
from ..audit.stats import ch3_regression, compute_vif_table, evaluate_matrix
from ..config import ALL_BANDS, ASHARE_PHASES, DEFAULT_EQUITY_CAPITAL, DataPaths
from ..data.store import CausalStore
from .execution import audit_holdings, replay
from .factors import TS2_RECIPES, build_ts2_equity_panel
from .hedge import apply_asymmetric_overlay, replay_dual_index_hedged, replay_index_hedged
from .portfolio import build_targets

BAND_FLAGSHIP_SCORE: dict[str, str] = {
    "20-50": "ts2_small_def3",
    "50-100": "ts2_ortho_mid",
    "100-200": "ts2_ortho_mid",
    "200-500": "ts2_ortho_large",
}


def summarize_daily_ledger(ledger_slice: pd.DataFrame, months: int, annualize: bool = True) -> dict[str, float]:
    """Compute core performance statistics on a daily ledger slice."""
    r = ledger_slice["returns"]
    wealth = (1.0 + r).cumprod()
    net = float(wealth.iloc[-1] - 1.0)
    dd = float((wealth / wealth.cummax().clip(lower=1.0) - 1.0).min())
    downside = float(np.sqrt(r.clip(upper=0.0).pow(2).mean()))
    ann_sessions = len(r) * 12.0 / max(months, 1)

    if annualize and months >= 12:
        annual = float(wealth.iloc[-1] ** (12.0 / months) - 1.0)
        vol_ann = float(r.std(ddof=1) * sqrt(ann_sessions)) if r.std(ddof=1) > 0 else np.nan
        sharpe = float(r.mean() / r.std(ddof=1) * sqrt(ann_sessions)) if r.std(ddof=1) > 0 else np.nan
        sortino = float(r.mean() / downside * sqrt(ann_sessions)) if downside > 0 else np.nan
        calmar = float(annual / -dd) if dd < 0 else np.nan
        turn_yr = float(ledger_slice["turnover"].sum() * 12.0 / months) if "turnover" in ledger_slice else np.nan
    else:
        annual = vol_ann = sharpe = sortino = calmar = turn_yr = np.nan

    return dict(
        net=net,
        annual=annual,
        vol_ann=vol_ann,
        sharpe=sharpe,
        sortino=sortino,
        drawdown=dd,
        calmar=calmar,
        turnover_year=turn_yr,
    )


def run_equities_study(
    paths: DataPaths | None = None,
    *,
    include_biweekly_mid: bool = True,
) -> Path:
    """Execute full TS2 Track A A-share orthogonal multi-factor + entry-gap + IM hedge validation."""
    store = CausalStore(paths)
    ds = store.load_ashare()
    ends = ds.calendar[~ds.calendar.to_period("M").duplicated(keep="last")]
    monthly_signals = ends[:-1]

    protocol_meta = {
        "track": "equities_2_0",
        "bands": list(ALL_BANDS),
        "flagship_map": BAND_FLAGSHIP_SCORE,
        "entry_gap_exclude_fraction": 0.20,
        "include_biweekly_mid": include_biweekly_mid,
    }

    with ExperimentRun("ts2_equities_flagship_v20", protocol_meta, paths=store.paths) as run:
        _, scored = build_ts2_equity_panel(store, monthly_signals, bands=ALL_BANDS)

        # 1) Cross-sectional VIF audit (verify all orthogonalized recipes have VIF < 1.5)
        vif_recipes = {
            "collinear_ref": [
                "f_ivol",
                "f_parkinson",
                "f_upper_shadow_raw",
                "f_quality_clean",
                "f_value_ep",
                "f_roe_stability",
            ],
            "ts2_ortho_mid": TS2_RECIPES["ts2_ortho_mid"],
            "ts2_ortho_large": TS2_RECIPES["ts2_ortho_large"],
        }
        vif_df = compute_vif_table(scored, vif_recipes)
        vif_df.to_csv(run.dir / "vif_audit.csv", index=False)

        ledgers: dict[str, pd.DataFrame] = {}
        orders_list: list[pd.DataFrame] = []

        for band in ALL_BANDS:
            sub = scored[scored["band"] == band]
            score_col = BAND_FLAGSHIP_SCORE[band]
            is_small = band == "20-50"

            # Variant A: without entry_gap filter; Variant B: TS2 flagship with position-aware entry_gap (20%)
            for suffix, gap_frac in [("nogap", 0.0), ("flagship", 0.20)]:
                key = f"{band}/{suffix}"
                plan = build_targets(
                    sub,
                    score_col,
                    monthly_signals,
                    industry_neutral=True,
                    buffer_mult=3 if not is_small else 2,
                    holding_bonus=0.0 if is_small else 0.06,
                    entry_gap_exclude_fraction=gap_frac,
                    weighting="equal" if is_small else "score_invvol",
                )
                led, ords = replay(ds.panel, plan, capital=DEFAULT_EQUITY_CAPITAL, cost_mult=1.0)
                audit_holdings(ds.panel, led, ords)
                ledgers[key] = led
                orders_list.append(ords.assign(strategy=key))

        # Optional 10-trading-day biweekly fast sleeve on 50-100 & 100-200 mid-cap bands
        if include_biweekly_mid:
            bw_signals = ds.calendar[::10]
            if bw_signals[-1] == ds.calendar[-1]:
                bw_signals = bw_signals[:-1]
            _, bw_scored = build_ts2_equity_panel(store, bw_signals, bands=("50-100", "100-200"))
            for band in ("50-100", "100-200"):
                sub_bw = bw_scored[bw_scored["band"] == band]
                key = f"{band}/biweekly_fast"
                plan_bw = build_targets(
                    sub_bw,
                    "ts2_biweekly_fast",
                    bw_signals,
                    industry_neutral=True,
                    buffer_mult=2,
                    holding_bonus=0.04,
                    entry_gap_exclude_fraction=0.20,
                    weighting="score_invvol",
                )
                led_bw, ords_bw = replay(ds.panel, plan_bw, capital=DEFAULT_EQUITY_CAPITAL, cost_mult=1.0)
                audit_holdings(ds.panel, led_bw, ords_bw)
                ledgers[key] = led_bw
                orders_list.append(ords_bw.assign(strategy=key))

        # Multi-band composite sleeves & dynamic-beta IM hedged flagship
        def _equal_combo(keys: list[str]) -> pd.DataFrame:
            rets = pd.concat([ledgers[k]["returns"] for k in keys], axis=1).mean(axis=1)
            rets.iloc[0] = 0.0
            eq = (1.0 + rets).cumprod() * DEFAULT_EQUITY_CAPITAL
            dd = eq / eq.cummax() - 1.0
            return pd.DataFrame(
                {"equity": eq, "returns": rets, "drawdown": dd, "cash": 0.0, "turnover": 0.0, "costs": 0.0},
                index=rets.index,
            )

        sm_long = _equal_combo(["20-50/flagship", "50-100/flagship"])
        all4_long = _equal_combo([f"{b}/flagship" for b in ALL_BANDS])
        ledgers["combo/sm_long"] = sm_long
        ledgers["combo/all4_long"] = all4_long

        csi500 = ds.indices["000905"]["close"]
        csi1000 = ds.indices["000852"]["close"]

        # Asymmetric downside-only risk overlay on All-4 composite (never penalizes bull rallies)
        asym_ov = apply_asymmetric_overlay(all4_long["returns"], csi500, capital=DEFAULT_EQUITY_CAPITAL)
        ledgers["overlay/all4_asym_downvol"] = pd.DataFrame(
            {
                "equity": asym_ov["equity"],
                "returns": asym_ov["returns"],
                "drawdown": asym_ov["drawdown"],
                "cash": asym_ov["cash_ratio"] * asym_ov["equity"],
                "turnover": asym_ov["turnover"],
                "costs": asym_ov["overlay_costs"],
            },
            index=asym_ov.index,
        )

        # Size-matched Dual-Index Dynamic Hedge (Small-Mid vs IM 000852 + Mid-Large vs IC 000905)
        sm_leg_keys = ["20-50/flagship", "50-100/flagship"] + (["50-100/biweekly_fast"] if include_biweekly_mid else [])
        ml_leg_keys = ["100-200/flagship", "200-500/flagship"] + (["100-200/biweekly_fast"] if include_biweekly_mid else [])
        sm_leg = _equal_combo(sm_leg_keys)
        ml_leg = _equal_combo(ml_leg_keys)

        sm_im_b6 = replay_index_hedged(sm_long["returns"], csi1000, annual_basis_cost=0.06, fracture_guard=False)
        sm_im_b6_guard = replay_index_hedged(sm_long["returns"], csi1000, annual_basis_cost=0.06, fracture_guard=True)
        all4_dual_ic_im = replay_dual_index_hedged(
            sm_leg["returns"],
            ml_leg["returns"],
            csi1000,
            csi500,
            im_basis_cost=0.06,
            ic_basis_cost=0.045,
            fracture_guard=True,
        )
        for hkey, hled in [
            ("hedged/sm_im_b6", sm_im_b6),
            ("hedged/sm_im_b6_fracture_guard", sm_im_b6_guard),
            ("hedged/all4_dual_ic_im", all4_dual_ic_im),
        ]:
            ledgers[hkey] = pd.DataFrame(
                {
                    "equity": hled["equity"],
                    "returns": hled["returns"],
                    "drawdown": hled["drawdown"],
                    "cash": hled["cash_ratio"] * hled["equity"],
                    "turnover": hled["turnover"],
                    "costs": hled["hedge_costs"],
                },
                index=hled.index,
            )

        # Monthly matrix, CH-3 attribution, and full HAC / BY-FDR / DSR / CSCV PBO multiple-testing audit
        monthly_df = pd.DataFrame(
            {
                k: (1.0 + v["returns"].iloc[1:]).groupby(v.index[1:].to_period("M")).prod() - 1.0
                for k, v in ledgers.items()
            }
        )
        monthly_df.index = monthly_df.index.to_timestamp(how="end").normalize()
        monthly_df.to_csv(run.dir / "monthly.csv")

        summary_rows = []
        for phase, (p_start, p_end) in ASHARE_PHASES.items():
            m_slice = monthly_df.loc[p_start:p_end]
            n_m = len(m_slice)
            for name, led in ledgers.items():
                blk = led.iloc[1:].loc[p_start:p_end]
                row = summarize_daily_ledger(blk, n_m, annualize=(phase != "new"))
                row.update(phase=phase, strategy=name, months=n_m)
                summary_rows.append(row)
        pd.DataFrame(summary_rows).to_csv(run.dir / "summary.csv", index=False)

        ch3_targets = [
            "20-50/flagship",
            "50-100/flagship",
            "100-200/flagship",
            "200-500/flagship",
            "combo/sm_long",
            "combo/all4_long",
            "overlay/all4_asym_downvol",
            "hedged/sm_im_b6",
            "hedged/sm_im_b6_fracture_guard",
            "hedged/all4_dual_ic_im",
        ]
        ch3_rows = []
        for name in ch3_targets:
            reg = ch3_regression(monthly_df[name].loc["2020":"2025"], ds.ch3)
            reg["strategy"] = name
            ch3_rows.append(reg)
        pd.DataFrame(ch3_rows).to_csv(run.dir / "ch3_attribution.csv", index=False)

        hist_m = monthly_df.loc["2020":"2025"]
        audit_cols = [
            c
            for c in [
                "20-50/flagship",
                "50-100/flagship",
                "100-200/flagship",
                "200-500/flagship",
                "50-100/biweekly_fast",
                "100-200/biweekly_fast",
                "combo/sm_long",
                "combo/all4_long",
                "overlay/all4_asym_downvol",
                "hedged/sm_im_b6",
                "hedged/sm_im_b6_fracture_guard",
                "hedged/all4_dual_ic_im",
            ]
            if c in hist_m.columns
        ]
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
            v[["equity", "returns", "drawdown", "cash", "turnover", "costs"]]
            .assign(strategy=k)
            .reset_index()
            .rename(columns={"index": "date"})
            for k, v in ledgers.items()
        ]
        pd.concat(daily_frames, ignore_index=True).to_parquet(run.dir / "daily.parquet", index=False)
        pd.concat(orders_list, ignore_index=True).to_parquet(run.dir / "orders.parquet", index=False)
        return run.dir
