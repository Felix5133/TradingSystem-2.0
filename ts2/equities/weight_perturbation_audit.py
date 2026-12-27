"""A-share Leave-One-Factor-Out (LOFO), naive equal-weight & +-20% weight-perturbation audit (`ts2.cli weight-perturbation-audit`).

Strictly mirrors `ts2/equities/factors.py` composite recipes across all 4 cap bands without modifying them:
- 1 `baseline_flagship`
- 1 `naive_equal_weight` (zero-parameter equal weight within each band)
- 5 LOFO drops (`lowvol`, `quality`, `value`, `roe_stability`, `upper_shadow_ortho`)
- 10 symmetric deterministic +-20% pillar perturbations (`up20` / `dn20` per pillar, re-normalized)
Total: 17 deterministic variants evaluated under FIFO dividend withholding tax and 20M discrete IC/IM neutral replay.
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
from .turnover_frontier import summarize_frontier_curve

BASE_BAND_WEIGHTS: dict[str, dict[str, float]] = {
    "20-50": {"f_ivol": 0.45, "f_quality_clean": 0.25, "f_value_ep": 0.30},
    "50-100": {
        "f_lowvol_blend": 0.35,
        "f_upper_shadow_ortho": 0.10,
        "f_quality_clean": 0.20,
        "f_value_ep": 0.20,
        "f_roe_stability": 0.15,
    },
    "100-200": {
        "f_lowvol_blend": 0.35,
        "f_upper_shadow_ortho": 0.10,
        "f_quality_clean": 0.20,
        "f_value_ep": 0.20,
        "f_roe_stability": 0.15,
    },
    "200-500": {
        "f_lowvol_blend": 0.30,
        "f_upper_shadow_ortho": 0.10,
        "f_quality_clean": 0.15,
        "f_value_blend": 0.30,
        "f_roe_stability": 0.15,
    },
}

PILLAR_FACTORS: dict[str, tuple[str, ...]] = {
    "lowvol": ("f_ivol", "f_lowvol_blend"),
    "quality": ("f_quality_clean",),
    "value": ("f_value_ep", "f_value_blend"),
    "roe_stability": ("f_roe_stability",),
    "upper_shadow_ortho": ("f_upper_shadow_ortho",),
}


def _normalize(w_map: dict[str, float]) -> dict[str, float]:
    pos = {k: max(0.0, float(v)) for k, v in w_map.items()}
    tot = float(sum(pos.values()))
    if tot <= 1e-12:
        raise ValueError(f"cannot normalize zero-sum weights: {w_map}")
    return {k: v / tot for k, v in pos.items()}


def build_variant_weight_maps() -> dict[str, tuple[str, dict[str, dict[str, float]]]]:
    """Build all 17 deterministic band-weight maps (baseline, equal-weight, 5 LOFO, 10 +-20% perturbations)."""
    variants: dict[str, tuple[str, dict[str, dict[str, float]]]] = {}

    variants["baseline_flagship"] = (
        "baseline",
        {b: _normalize(dict(wm)) for b, wm in BASE_BAND_WEIGHTS.items()},
    )
    variants["naive_equal_weight"] = (
        "equal_weight",
        {b: {f: 1.0 / len(wm) for f in wm} for b, wm in BASE_BAND_WEIGHTS.items()},
    )

    for pillar, f_names in PILLAR_FACTORS.items():
        drop_set = set(f_names)
        lofo_map: dict[str, dict[str, float]] = {}
        for b, wm in BASE_BAND_WEIGHTS.items():
            adj = {f: (0.0 if f in drop_set else w) for f, w in wm.items()}
            if sum(adj.values()) <= 1e-12:
                lofo_map[b] = _normalize(dict(wm))
            else:
                lofo_map[b] = _normalize(adj)
        variants[f"lofo_drop_{pillar}"] = ("lofo", lofo_map)

    for pillar, f_names in PILLAR_FACTORS.items():
        p_set = set(f_names)
        for tag, mult in (("up20", 1.20), ("dn20", 0.80)):
            p_map: dict[str, dict[str, float]] = {}
            for b, wm in BASE_BAND_WEIGHTS.items():
                adj = {f: (w * mult if f in p_set else w) for f, w in wm.items()}
                p_map[b] = _normalize(adj)
            variants[f"perturb_{pillar}_{tag}"] = ("perturb_20pct", p_map)

    return variants


def score_panel_with_band_weights(
    scored: pd.DataFrame,
    band_weights: dict[str, dict[str, float]],
    out_col: str = "custom_score",
) -> pd.DataFrame:
    """Compute per-band weighted composite score on a shallow copy (missing factors default to 0.5)."""
    out = scored.copy()
    arr = np.zeros(len(out), dtype=float)
    bands_ser = out["band"].astype(str)
    for band, wm in band_weights.items():
        mask = (bands_ser == band).to_numpy()
        if not np.any(mask):
            continue
        acc = np.zeros(int(np.sum(mask)), dtype=float)
        for fac, w in wm.items():
            if abs(float(w)) <= 1e-15:
                continue
            vals = out.loc[mask, fac].astype(float).fillna(0.5).to_numpy(dtype=float)
            acc = acc + float(w) * vals
        arr[mask] = acc
    out[out_col] = arr
    return out


def _eval_variant_lines(
    ds_panel: pd.DataFrame,
    scored_v: pd.DataFrame,
    monthly_signals: pd.DatetimeIndex,
    dividends: pd.DataFrame,
    im_close: pd.Series,
    ic_close: pd.Series,
    ch3: pd.DataFrame,
    capital: float,
    score_col: str = "custom_score",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    band_leds: dict[str, pd.DataFrame] = {}
    for band in ALL_BANDS:
        is_small = band == "20-50"
        plan = build_targets(
            scored_v[scored_v["band"] == band],
            score_col,
            monthly_signals,
            industry_neutral=True,
            target_n=30,
            buffer_mult=3,
            holding_bonus=0.0 if is_small else 0.06,
            entry_gap_exclude_fraction=0.20,
            weighting="equal" if is_small else "score_invvol",
            max_weight=0.05,
        )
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
    return l_led, n_rf_led[["equity", "returns", "drawdown", "cash", "turnover", "costs"]]


def run_weight_perturbation_audit_study(
    paths: DataPaths | None = None,
    *,
    capital: float = 20_000_000.0,
) -> Path:
    """Execute sealed TS2 v2.18 A-share LOFO, equal-weight & +-20% weight-perturbation audit."""
    store = CausalStore(paths)
    ds = store.load_ashare()
    dividends = load_cash_dividends(store.paths)
    ends = ds.calendar[~ds.calendar.to_period("M").duplicated(keep="last")]
    monthly_signals = ends[:-1]
    variants = build_variant_weight_maps()

    protocol = {
        "track": "equities_weight_perturbation_2_18",
        "capital_cny": float(capital),
        "variants": list(variants.keys()),
        "pillars": list(PILLAR_FACTORS.keys()),
        "signal_months": int(len(monthly_signals)),
    }

    with ExperimentRun("ts2_weight_perturbation_v218", protocol, paths=store.paths) as run:
        _, scored = build_ts2_equity_panel(store, monthly_signals, bands=ALL_BANDS)
        im_close = ds.indices["000852"]["close"].reindex(ds.calendar).ffill()
        ic_close = ds.indices["000905"]["close"].reindex(ds.calendar).ffill()

        matrix_rows: list[dict[str, object]] = []
        daily_frames: list[pd.DataFrame] = []
        base_stats: dict[str, dict[str, float]] = {}
        base_rets: dict[str, pd.Series] = {}

        for v_name, (cat, bw_map) in variants.items():
            scored_v = score_panel_with_band_weights(scored, bw_map, out_col="custom_score")
            l_led, n_led = _eval_variant_lines(
                ds.panel, scored_v, monthly_signals, dividends, im_close, ic_close, ds.ch3, float(capital)
            )
            for p_line, led in (("all4_long", l_led), ("neutral_dual_20m", n_led)):
                s25 = summarize_frontier_curve(led, window_start="2020-01-01", window_end="2025-12-31")
                s26 = summarize_frontier_curve(led, window_start="2026-01-01", window_end="2026-09-30")
                r25 = led["returns"].loc["2020-01-01":"2025-12-31"]
                if v_name == "baseline_flagship":
                    base_stats[p_line] = s25
                    base_rets[p_line] = r25
                bs = base_stats[p_line]
                sr_ret = float(s25["sharpe"] / bs["sharpe"]) if abs(bs["sharpe"]) > 1e-9 else float("nan")
                corr_v = float(base_rets[p_line].corr(r25))
                matrix_rows.append(
                    dict(
                        portfolio_line=p_line,
                        variant=v_name,
                        category=cat,
                        annual_2020_2025=s25["annual"],
                        sharpe_2020_2025=s25["sharpe"],
                        max_dd_2020_2025=s25["max_drawdown"],
                        annual_diff_bps_vs_base=(s25["annual"] - bs["annual"]) * 10_000.0,
                        sharpe_retention_vs_base=sr_ret,
                        daily_corr_vs_base=corr_v,
                        net_2026=s26["net"],
                    )
                )
                if cat in ("baseline", "equal_weight", "lofo"):
                    daily_frames.append(
                        led.assign(strategy=f"{p_line}/{v_name}").reset_index().rename(columns={"index": "date"})
                    )

        mat_df = pd.DataFrame(matrix_rows)
        mat_df.to_csv(run.dir / "weight_perturbation_matrix.csv", index=False)

        env_rows: list[dict[str, object]] = []
        for p_line in ("all4_long", "neutral_dual_20m"):
            sub_b = mat_df[(mat_df["portfolio_line"] == p_line) & (mat_df["category"] == "baseline")].iloc[0]
            sub_p = mat_df[(mat_df["portfolio_line"] == p_line) & (mat_df["category"] == "perturb_20pct")]
            sub_e = mat_df[(mat_df["portfolio_line"] == p_line) & (mat_df["category"] == "equal_weight")].iloc[0]
            env_rows.append(
                dict(
                    portfolio_line=p_line,
                    n_perturbations=int(len(sub_p)),
                    base_sharpe=float(sub_b["sharpe_2020_2025"]),
                    min_sharpe=float(sub_p["sharpe_2020_2025"].min()),
                    median_sharpe=float(sub_p["sharpe_2020_2025"].median()),
                    max_sharpe=float(sub_p["sharpe_2020_2025"].max()),
                    min_retention=float(sub_p["sharpe_retention_vs_base"].min()),
                    max_retention=float(sub_p["sharpe_retention_vs_base"].max()),
                    equal_weight_sharpe=float(sub_e["sharpe_2020_2025"]),
                    equal_weight_retention=float(sub_e["sharpe_retention_vs_base"]),
                )
            )
        pd.DataFrame(env_rows).to_csv(run.dir / "perturbation_envelope_summary.csv", index=False)
        pd.concat(daily_frames, ignore_index=True).to_parquet(run.dir / "daily.parquet", index=False)
        return run.dir


__all__ = [
    "BASE_BAND_WEIGHTS",
    "PILLAR_FACTORS",
    "build_variant_weight_maps",
    "run_weight_perturbation_audit_study",
    "score_panel_with_band_weights",
]
