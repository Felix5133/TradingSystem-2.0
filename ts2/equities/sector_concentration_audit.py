"""A-share Leave-One-Sector-Out (LOSO) robustness & holding-concentration audit (`ts2.cli sector-concentration-audit`).

Quantifies:
1. Monthly effective number of holdings (`1 / HHI`), HHI, top-1 / top-10 stock weight, top-1 / top-3 sector weight.
2. Strictly causal single-stock PnL attribution (Top-10 contributors / Top-10 detractors, ex-Top-5 retention ratio).
3. Leave-One-Sector-Out (LOSO) stress tests removing each of the Top-8 Shenwan sector groups individually
   across both `all4_long` (post-tax FIFO) and `neutral_dual_20m` (20M CNY post-tax discrete IC/IM + RF cash).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun
from ..config import ALL_BANDS, DataPaths
from ..data.ashare import load_cash_dividends
from ..data.store import CausalStore
from .execution import audit_holdings, replay
from .factors import build_ts2_equity_panel
from .hedging_reality import audit_fifo_dividend_withholding_tax, replay_dual_discrete_futures_hedged
from .neutral_allocator import apply_free_margin_cash_yield
from .portfolio import build_targets
from .study import BAND_FLAGSHIP_SCORE
from .turnover_frontier import summarize_frontier_curve

TOP_LOSO_SECTORS: int = 8


def _combine_equal_band_weights(
    plan_by_band: dict[str, dict[pd.Timestamp, dict[str, float]]],
    band_scale: float = 0.25,
) -> dict[pd.Timestamp, dict[str, float]]:
    combined: dict[pd.Timestamp, dict[str, float]] = {}
    all_dates = sorted({dt for mp in plan_by_band.values() for dt in mp})
    for dt in all_dates:
        agg: dict[str, float] = {}
        for band, mp in plan_by_band.items():
            w_map = mp.get(dt)
            if not w_map:
                continue
            for code, w in w_map.items():
                if float(w) > 0.0:
                    agg[str(code)] = agg.get(str(code), 0.0) + float(w) * float(band_scale)
        if agg:
            tot = sum(agg.values())
            if tot > 1e-12:
                combined[dt] = {k: v / tot for k, v in agg.items()}
    return combined


def compute_portfolio_concentration_metrics(
    plan_by_band: dict[str, dict[pd.Timestamp, dict[str, float]]],
    scored: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute monthly concentration stats (`effective_n`, `hhi`, top weights) and sector exposure summary."""
    combined = _combine_equal_band_weights(plan_by_band)
    if not combined:
        empty_m = pd.DataFrame(
            columns=[
                "date", "n_holdings", "effective_n", "hhi",
                "top1_stock_weight", "top10_stock_weight",
                "n_sectors", "top1_sector", "top1_sector_weight", "top3_sector_weight",
            ]
        )
        empty_s = pd.DataFrame(columns=["industry", "mean_weight", "max_weight", "min_weight", "active_months"])
        return empty_m, empty_s

    ind_df = scored[["date", "code", "industry"]].copy()
    ind_df["date"] = pd.to_datetime(ind_df["date"]).dt.normalize()
    ind_df["code"] = ind_df["code"].astype(str)
    ind_df["industry"] = ind_df["industry"].astype("object").fillna("未知").astype(str)
    ind_lookup: dict[tuple[pd.Timestamp, str], str] = {
        (pd.Timestamp(d), str(c)): str(ind)
        for d, c, ind in zip(ind_df["date"], ind_df["code"], ind_df["industry"])
    }

    monthly_rows: list[dict[str, object]] = []
    sec_by_month: list[dict[str, float]] = []
    all_sectors: set[str] = set()

    for dt in sorted(combined.keys()):
        dt_norm = pd.Timestamp(dt).normalize()
        w_map = combined[dt]
        w_vals = np.array(sorted(w_map.values(), reverse=True), dtype=float)
        hhi = float(np.sum(np.square(w_vals)))
        eff_n = float(1.0 / hhi) if hhi > 1e-12 else 0.0
        top1_s = float(w_vals[0]) if len(w_vals) else 0.0
        top10_s = float(np.sum(w_vals[:10])) if len(w_vals) else 0.0

        sec_agg: dict[str, float] = {}
        for code, w in w_map.items():
            sec = ind_lookup.get((dt_norm, code), "未知")
            sec_agg[sec] = sec_agg.get(sec, 0.0) + float(w)
            all_sectors.add(sec)
        sec_by_month.append(sec_agg)

        sec_sorted = sorted(sec_agg.items(), key=lambda kv: (-kv[1], kv[0]))
        monthly_rows.append(
            dict(
                date=dt_norm,
                n_holdings=int(len(w_map)),
                effective_n=eff_n,
                hhi=hhi,
                top1_stock_weight=top1_s,
                top10_stock_weight=top10_s,
                n_sectors=int(len(sec_agg)),
                top1_sector=str(sec_sorted[0][0]) if sec_sorted else "未知",
                top1_sector_weight=float(sec_sorted[0][1]) if sec_sorted else 0.0,
                top3_sector_weight=float(sum(v for _, v in sec_sorted[:3])),
            )
        )

    monthly_conc_df = pd.DataFrame(monthly_rows)

    sec_rows: list[dict[str, object]] = []
    for sec in sorted(all_sectors):
        ws = np.array([m.get(sec, 0.0) for m in sec_by_month], dtype=float)
        sec_rows.append(
            dict(
                industry=sec,
                mean_weight=float(np.mean(ws)),
                max_weight=float(np.max(ws)),
                min_weight=float(np.min(ws)),
                active_months=int(np.sum(ws > 1e-12)),
            )
        )
    sector_exposure_df = (
        pd.DataFrame(sec_rows)
        .sort_values(["mean_weight", "industry"], ascending=[False, True])
        .reset_index(drop=True)
    )
    return monthly_conc_df, sector_exposure_df


def compute_stock_pnl_attribution(
    plan_by_band: dict[str, dict[pd.Timestamp, dict[str, float]]],
    warmup_adj: pd.DataFrame,
    signal_dates: pd.DatetimeIndex,
    *,
    end_date: str = "2025-12-31",
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compute strictly causal single-stock weighted return attribution across consecutive signal month-ends."""
    combined = _combine_equal_band_weights(plan_by_band)
    sig_idx = pd.DatetimeIndex(signal_dates).sort_values()
    end_ts = pd.Timestamp(end_date)

    stock_contrib: dict[str, float] = {}
    stock_months: dict[str, int] = {}

    for k in range(len(sig_idx) - 1):
        dt0 = sig_idx[k]
        dt1 = sig_idx[k + 1]
        if dt1 > end_ts:
            break
        w_map = combined.get(dt0)
        if not w_map or dt0 not in warmup_adj.index or dt1 not in warmup_adj.index:
            continue
        p0 = warmup_adj.loc[dt0]
        p1 = warmup_adj.loc[dt1]
        for code, w in w_map.items():
            if code in p0.index and code in p1.index:
                v0 = float(p0.at[code])
                v1 = float(p1.at[code])
                if np.isfinite(v0) and np.isfinite(v1) and v0 > 0.0:
                    c = float(w) * (v1 / v0 - 1.0)
                    stock_contrib[code] = stock_contrib.get(code, 0.0) + c
                    stock_months[code] = stock_months.get(code, 0) + 1

    if not stock_contrib:
        empty_df = pd.DataFrame(columns=["role", "rank", "code", "months_held", "total_contrib", "share_of_total_net_contrib"])
        return empty_df, dict(
            unique_stocks_held=0.0,
            total_sum_contrib=0.0,
            top1_stock_contrib=0.0,
            top5_stocks_contrib=0.0,
            top10_stocks_contrib=0.0,
            ex_top5_contrib_retention=0.0,
        )

    tot_sum = float(sum(stock_contrib.values()))
    denom = tot_sum if abs(tot_sum) > 1e-12 else 1.0
    sorted_desc = sorted(stock_contrib.items(), key=lambda kv: (-kv[1], kv[0]))
    sorted_asc = sorted(stock_contrib.items(), key=lambda kv: (kv[1], kv[0]))

    top1 = float(sorted_desc[0][1])
    top5 = float(sum(v for _, v in sorted_desc[:5]))
    top10 = float(sum(v for _, v in sorted_desc[:10]))
    ex_top5_ret = float((tot_sum - top5) / tot_sum) if abs(tot_sum) > 1e-12 else 0.0

    rows: list[dict[str, object]] = []
    for r_i, (code, val) in enumerate(sorted_desc[:10], start=1):
        rows.append(
            dict(
                role="top_contributor",
                rank=r_i,
                code=code,
                months_held=int(stock_months.get(code, 0)),
                total_contrib=float(val),
                share_of_total_net_contrib=float(val / denom),
            )
        )
    for r_i, (code, val) in enumerate(sorted_asc[:10], start=1):
        rows.append(
            dict(
                role="top_detractor",
                rank=r_i,
                code=code,
                months_held=int(stock_months.get(code, 0)),
                total_contrib=float(val),
                share_of_total_net_contrib=float(val / denom),
            )
        )

    attr_summary = dict(
        unique_stocks_held=float(len(stock_contrib)),
        total_sum_contrib=tot_sum,
        top1_stock_contrib=top1,
        top5_stocks_contrib=top5,
        top10_stocks_contrib=top10,
        ex_top5_contrib_retention=ex_top5_ret,
    )
    return pd.DataFrame(rows), attr_summary


def _eval_portfolio_lines_from_scored(
    ds_panel: pd.DataFrame,
    scored_sub: pd.DataFrame,
    monthly_signals: pd.DatetimeIndex,
    dividends: pd.DataFrame,
    im_close: pd.Series,
    ic_close: pd.Series,
    ch3: pd.DataFrame,
    capital: float,
) -> tuple[dict[str, dict[pd.Timestamp, dict[str, float]]], pd.DataFrame, pd.DataFrame]:
    plan_by_band: dict[str, dict[pd.Timestamp, dict[str, float]]] = {}
    band_leds: dict[str, pd.DataFrame] = {}
    for band in ALL_BANDS:
        is_small = band == "20-50"
        plan = build_targets(
            scored_sub[scored_sub["band"] == band],
            BAND_FLAGSHIP_SCORE[band],
            monthly_signals,
            industry_neutral=True,
            target_n=30,
            buffer_mult=3,
            holding_bonus=0.0 if is_small else 0.06,
            entry_gap_exclude_fraction=0.20,
            weighting="equal" if is_small else "score_invvol",
            max_weight=0.05,
        )
        plan_by_band[band] = plan
        led_pre, ords = replay(ds_panel, plan, capital=float(capital), cost_mult=1.0)
        audit_holdings(ds_panel, led_pre, ords)
        led_post, _ = audit_fifo_dividend_withholding_tax(ds_panel, led_pre, ords, dividends)
        band_leds[band] = led_post

    l_ret = pd.concat([band_leds[b]["returns"] for b in ALL_BANDS], axis=1).mean(axis=1)
    l_ret.iloc[0] = 0.0
    l_eq = float(capital) * (1.0 + l_ret).cumprod()
    l_dd = l_eq / l_eq.cummax().clip(lower=float(capital)) - 1.0
    l_to = pd.concat([band_leds[b]["turnover"] for b in ALL_BANDS], axis=1).mean(axis=1)
    l_cost = sum(band_leds[b]["costs"] for b in ALL_BANDS)
    l_led = pd.DataFrame(
        {"equity": l_eq, "returns": l_ret, "drawdown": l_dd, "cash": 0.0, "turnover": l_to, "costs": l_cost},
        index=l_ret.index,
    )

    sm_ret = 0.5 * (band_leds["20-50"]["returns"] + band_leds["50-100"]["returns"])
    ml_ret = 0.5 * (band_leds["100-200"]["returns"] + band_leds["200-500"]["returns"])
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
    n_rf_led, _ = apply_free_margin_cash_yield(n_led, ch3)
    n_rf_led = n_rf_led.copy()
    n_rf_led.iloc[0, n_rf_led.columns.get_loc("returns")] = 0.0
    n_rf_led["equity"] = float(capital) * (1.0 + n_rf_led["returns"]).cumprod()
    n_rf_led["drawdown"] = n_rf_led["equity"] / n_rf_led["equity"].cummax().clip(lower=float(capital)) - 1.0
    n_rf_led["cash"] = n_rf_led["cash"].clip(lower=0.0)
    n_rf_led["turnover"] = l_to.reindex(n_rf_led.index).fillna(0.0) * 0.80
    n_rf_led["costs"] = n_led["costs"]

    return plan_by_band, l_led, n_rf_led[["equity", "returns", "drawdown", "cash", "turnover", "costs"]]


def run_sector_concentration_audit_study(
    paths: DataPaths | None = None,
    *,
    capital: float = 20_000_000.0,
    top_k_sectors: int = TOP_LOSO_SECTORS,
) -> Path:
    """Execute sealed TS2 v2.15 Leave-One-Sector-Out & concentration/PnL-attribution audit."""
    store = CausalStore(paths)
    ds = store.load_ashare()
    dividends = load_cash_dividends(store.paths)
    ends = ds.calendar[~ds.calendar.to_period("M").duplicated(keep="last")]
    monthly_signals = ends[:-1]

    protocol = {
        "track": "equities_sector_concentration_2_15",
        "capital_cny": float(capital),
        "top_k_loso_sectors": int(top_k_sectors),
        "signal_months": int(len(monthly_signals)),
    }

    with ExperimentRun("ts2_sector_concentration_v215", protocol, paths=store.paths) as run:
        _, scored = build_ts2_equity_panel(store, monthly_signals, bands=ALL_BANDS)
        im_close = ds.indices["000852"]["close"].reindex(ds.calendar).ffill()
        ic_close = ds.indices["000905"]["close"].reindex(ds.calendar).ffill()

        base_plan, base_long, base_neu = _eval_portfolio_lines_from_scored(
            ds.panel, scored, monthly_signals, dividends, im_close, ic_close, ds.ch3, float(capital)
        )
        monthly_conc_df, sec_exp_df = compute_portfolio_concentration_metrics(base_plan, scored)
        top_movers_df, attr_summary = compute_stock_pnl_attribution(base_plan, ds.warmup_adj, ends, end_date="2025-12-31")

        conc_summary_row = dict(
            mean_n_holdings=float(monthly_conc_df["n_holdings"].mean()),
            mean_effective_n=float(monthly_conc_df["effective_n"].mean()),
            mean_hhi=float(monthly_conc_df["hhi"].mean()),
            mean_top1_stock_weight=float(monthly_conc_df["top1_stock_weight"].mean()),
            mean_top10_stock_weight=float(monthly_conc_df["top10_stock_weight"].mean()),
            mean_n_sectors=float(monthly_conc_df["n_sectors"].mean()),
            mean_top1_sector_weight=float(monthly_conc_df["top1_sector_weight"].mean()),
            mean_top3_sector_weight=float(monthly_conc_df["top3_sector_weight"].mean()),
            **attr_summary,
        )
        pd.DataFrame([conc_summary_row]).to_csv(run.dir / "concentration_summary.csv", index=False)
        sec_exp_df.to_csv(run.dir / "sector_exposure_summary.csv", index=False)
        top_movers_df.to_csv(run.dir / "stock_pnl_top20.csv", index=False)

        b_l_25 = summarize_frontier_curve(base_long, window_start="2020-01-01", window_end="2025-12-31")
        b_l_26 = summarize_frontier_curve(base_long, window_start="2026-01-01", window_end="2026-09-30")
        b_n_25 = summarize_frontier_curve(base_neu, window_start="2020-01-01", window_end="2025-12-31")
        b_n_26 = summarize_frontier_curve(base_neu, window_start="2026-01-01", window_end="2026-09-30")

        loso_rows: list[dict[str, object]] = [
            dict(
                portfolio_line="all4_long",
                excluded_sector="NONE_BASELINE",
                sector_baseline_mean_weight=0.0,
                annual_2020_2025=b_l_25["annual"],
                sharpe_2020_2025=b_l_25["sharpe"],
                max_dd_2020_2025=b_l_25["max_drawdown"],
                annual_diff_bps_vs_base=0.0,
                sharpe_retention_vs_base=1.0,
                daily_corr_vs_base=1.0,
                net_2026=b_l_26["net"],
            ),
            dict(
                portfolio_line="neutral_dual_20m",
                excluded_sector="NONE_BASELINE",
                sector_baseline_mean_weight=0.0,
                annual_2020_2025=b_n_25["annual"],
                sharpe_2020_2025=b_n_25["sharpe"],
                max_dd_2020_2025=b_n_25["max_drawdown"],
                annual_diff_bps_vs_base=0.0,
                sharpe_retention_vs_base=1.0,
                daily_corr_vs_base=1.0,
                net_2026=b_n_26["net"],
            ),
        ]

        daily_frames: list[pd.DataFrame] = [
            base_long.assign(strategy="all4_long/baseline").reset_index().rename(columns={"index": "date"}),
            base_neu.assign(strategy="neutral_dual_20m/baseline").reset_index().rename(columns={"index": "date"}),
        ]

        top_sectors = sec_exp_df.head(int(top_k_sectors))
        bl_ret_25 = base_long["returns"].loc["2020-01-01":"2025-12-31"]
        bn_ret_25 = base_neu["returns"].loc["2020-01-01":"2025-12-31"]

        for _, s_row in top_sectors.iterrows():
            sec_name = str(s_row["industry"])
            sec_w = float(s_row["mean_weight"])
            scored_ex = scored[scored["industry"].astype(str) != sec_name]
            _, ex_long, ex_neu = _eval_portfolio_lines_from_scored(
                ds.panel, scored_ex, monthly_signals, dividends, im_close, ic_close, ds.ch3, float(capital)
            )
            sl_25 = summarize_frontier_curve(ex_long, window_start="2020-01-01", window_end="2025-12-31")
            sl_26 = summarize_frontier_curve(ex_long, window_start="2026-01-01", window_end="2026-09-30")
            sn_25 = summarize_frontier_curve(ex_neu, window_start="2020-01-01", window_end="2025-12-31")
            sn_26 = summarize_frontier_curve(ex_neu, window_start="2026-01-01", window_end="2026-09-30")

            corr_l = float(bl_ret_25.corr(ex_long["returns"].loc["2020-01-01":"2025-12-31"]))
            corr_n = float(bn_ret_25.corr(ex_neu["returns"].loc["2020-01-01":"2025-12-31"]))

            loso_rows.append(
                dict(
                    portfolio_line="all4_long",
                    excluded_sector=sec_name,
                    sector_baseline_mean_weight=sec_w,
                    annual_2020_2025=sl_25["annual"],
                    sharpe_2020_2025=sl_25["sharpe"],
                    max_dd_2020_2025=sl_25["max_drawdown"],
                    annual_diff_bps_vs_base=(sl_25["annual"] - b_l_25["annual"]) * 10_000.0,
                    sharpe_retention_vs_base=float(sl_25["sharpe"] / b_l_25["sharpe"]) if abs(b_l_25["sharpe"]) > 1e-9 else 0.0,
                    daily_corr_vs_base=corr_l,
                    net_2026=sl_26["net"],
                )
            )
            loso_rows.append(
                dict(
                    portfolio_line="neutral_dual_20m",
                    excluded_sector=sec_name,
                    sector_baseline_mean_weight=sec_w,
                    annual_2020_2025=sn_25["annual"],
                    sharpe_2020_2025=sn_25["sharpe"],
                    max_dd_2020_2025=sn_25["max_drawdown"],
                    annual_diff_bps_vs_base=(sn_25["annual"] - b_n_25["annual"]) * 10_000.0,
                    sharpe_retention_vs_base=float(sn_25["sharpe"] / b_n_25["sharpe"]) if abs(b_n_25["sharpe"]) > 1e-9 else 0.0,
                    daily_corr_vs_base=corr_n,
                    net_2026=sn_26["net"],
                )
            )
            daily_frames.append(
                ex_neu.assign(strategy=f"neutral_dual_20m/ex_{sec_name}").reset_index().rename(columns={"index": "date"})
            )

        pd.DataFrame(loso_rows).to_csv(run.dir / "loso_sector_impact.csv", index=False)
        pd.concat(daily_frames, ignore_index=True).to_parquet(run.dir / "daily.parquet", index=False)
        return run.dir


__all__ = [
    "TOP_LOSO_SECTORS",
    "compute_portfolio_concentration_metrics",
    "compute_stock_pnl_attribution",
    "run_sector_concentration_audit_study",
]
