"""Cross-track rebalance frequency, drift-band & transfer-settlement delay stress audit (`ts2.cli joint-rebal-audit`)."""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun, save_json
from ..config import DataPaths
from .allocator import allocate_sleeves
from .guard import apply_hard_risk_guard
from .production_gate import (
    _discover_latest_run_by_version,
    _empirical_var_cvar_loss,
    build_production_sleeve_matrices,
)


@dataclass(frozen=True)
class CrossTrackRebalScenario:
    name: str
    rebalance_every: int  # 0 => buy-and-hold after initial allocation
    drift_band: float = 0.0
    intra_fee_bps: float = 3.0
    cross_transfer_fee_bps: float = 5.0
    settlement_delay_days: int = 0


CROSS_TRACK_REBAL_SCENARIOS: tuple[CrossTrackRebalScenario, ...] = (
    CrossTrackRebalScenario("monthly_21d_base", rebalance_every=21),
    CrossTrackRebalScenario("quarterly_63d", rebalance_every=63),
    CrossTrackRebalScenario("semiannual_126d", rebalance_every=126),
    CrossTrackRebalScenario("buy_and_hold", rebalance_every=0),
    CrossTrackRebalScenario("drift_band_5pct", rebalance_every=5, drift_band=0.05),
    CrossTrackRebalScenario("drift_band_10pct", rebalance_every=5, drift_band=0.10),
    CrossTrackRebalScenario("drift_band_15pct", rebalance_every=5, drift_band=0.15),
    CrossTrackRebalScenario("cross_cost_25bps", rebalance_every=21, cross_transfer_fee_bps=25.0),
    CrossTrackRebalScenario("cross_cost_50bps", rebalance_every=21, cross_transfer_fee_bps=50.0),
    CrossTrackRebalScenario(
        "delay_3d_cost_25bps",
        rebalance_every=21,
        cross_transfer_fee_bps=25.0,
        settlement_delay_days=3,
    ),
)


def replay_cross_track_rebalance_policy(
    sleeve_returns: pd.DataFrame,
    *,
    method: str,
    scenario: CrossTrackRebalScenario,
    lookback: int = 60,
    periods_per_year: float = 242.0,
    initial_capital: float = 1.0,
    max_sleeve_weight: float = 0.35,
    max_tail_cvar: float = 0.015,
    max_drawdown_stop: float = 0.12,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Replay a strictly causal cross-track rebalance policy with explicit transfer cost and settlement delay."""
    cols = list(sleeve_returns.columns)
    k = len(cols)
    if k == 0 or len(sleeve_returns) <= lookback + 5:
        raise ValueError(f"insufficient rows ({len(sleeve_returns)}) for lookback={lookback}")

    eq_mask = np.array([str(c).startswith("eq_") for c in cols], dtype=bool)
    has_both_channels = bool(np.any(eq_mask) and np.any(~eq_mask))

    idx = sleeve_returns.index
    arr = sleeve_returns.to_numpy(dtype=float)

    equity = peak = float(initial_capital)
    prev_w = np.zeros(k, dtype=float)
    halted = False
    init_done = False

    # Each element: [remaining_days, pending_weight_vec]
    in_transit_queue: list[list[object]] = []

    rebalance_count = 0
    cross_transfer_count = 0
    total_turn_sum = 0.0
    cross_turn_sum = 0.0
    total_fee_rate_sum = 0.0
    in_transit_pcts: list[float] = []
    ledger_rows: list[tuple] = []

    for i in range(len(sleeve_returns)):
        if i < lookback:
            ledger_rows.append((equity, 0.0, 0.0, equity, 0.0, 0.0, 0.0, "warmup"))
            continue

        # Advance in-transit settlement timers
        if in_transit_queue:
            next_q: list[list[object]] = []
            for rem_days, p_vec in in_transit_queue:
                rem_next = int(rem_days) - 1
                if rem_next > 0:
                    next_q.append([rem_next, p_vec])
            in_transit_queue = next_q

        hist = sleeve_returns.iloc[i - lookback : i]
        day_start = equity

        is_check_day = (not init_done) or (
            scenario.rebalance_every > 0 and (i - lookback) % scenario.rebalance_every == 0
        )

        did_rebalance = False
        if is_check_day:
            raw_w = allocate_sleeves(hist, method=method)
            safe_cand, state = apply_hard_risk_guard(
                hist,
                raw_w,
                equity=equity,
                peak_equity=peak,
                day_start_equity=day_start,
                periods_per_year=periods_per_year,
                max_sleeve_weight=max_sleeve_weight,
                corr_cluster_cap=0.75,
                max_tail_cvar=max_tail_cvar,
                max_drawdown_stop=max_drawdown_stop,
            )
            if "drawdown" in state["reasons"]:
                halted = True
            cand_w = np.zeros(k, dtype=float) if halted else safe_cand.to_numpy(dtype=float, copy=True)

            if (not init_done) or halted or scenario.drift_band <= 0.0:
                w_target = cand_w
                did_rebalance = True
            else:
                max_drift = float(np.max(np.abs(cand_w - prev_w)))
                if max_drift >= scenario.drift_band:
                    w_target = cand_w
                    did_rebalance = True
                else:
                    w_target = prev_w.copy()
            init_done = True
            reasons_list = list(state["reasons"])
        else:
            prop_keep = pd.Series(prev_w, index=cols, dtype=float)
            safe_keep, state = apply_hard_risk_guard(
                hist,
                prop_keep,
                equity=equity,
                peak_equity=peak,
                day_start_equity=day_start,
                periods_per_year=periods_per_year,
                max_sleeve_weight=max_sleeve_weight,
                corr_cluster_cap=0.75,
                max_tail_cvar=max_tail_cvar,
                max_drawdown_stop=max_drawdown_stop,
            )
            if "drawdown" in state["reasons"]:
                halted = True
            w_target = np.zeros(k, dtype=float) if halted else safe_keep.to_numpy(dtype=float, copy=True)
            reasons_list = list(state["reasons"])

        w_diff = w_target - prev_w
        total_turn = float(np.abs(w_diff).sum())
        cross_flow = float(abs(w_target[eq_mask].sum() - prev_w[eq_mask].sum())) if has_both_channels else 0.0

        fee_rate = (
            total_turn * (float(scenario.intra_fee_bps) / 10_000.0)
            + cross_flow * (float(scenario.cross_transfer_fee_bps) / 10_000.0)
        )

        if did_rebalance and total_turn > 1e-6:
            rebalance_count += 1
        if cross_flow > 1e-6:
            cross_transfer_count += 1
            if scenario.settlement_delay_days > 0:
                eq_delta = float(w_target[eq_mask].sum() - prev_w[eq_mask].sum())
                recv_mask = eq_mask if eq_delta > 0.0 else (~eq_mask)
                pos_inc = np.where(recv_mask, np.maximum(w_diff, 0.0), 0.0)
                inc_sum = float(pos_inc.sum())
                if inc_sum > 1e-9:
                    scaled = pos_inc * min(1.0, cross_flow / inc_sum)
                    in_transit_queue.append([int(scenario.settlement_delay_days), scaled])

        if in_transit_queue:
            pending_total = np.sum([np.asarray(item[1], dtype=float) for item in in_transit_queue], axis=0)
        else:
            pending_total = np.zeros(k, dtype=float)

        w_invested = np.maximum(0.0, w_target - pending_total)
        in_transit_pct = float(np.maximum(0.0, w_target - w_invested).sum())
        in_transit_pcts.append(in_transit_pct)

        total_turn_sum += total_turn
        cross_turn_sum += cross_flow
        total_fee_rate_sum += fee_rate

        gross_ret = float(w_invested @ arr[i])
        net_ret = gross_ret - fee_rate
        prev_eq = equity
        equity *= 1.0 + net_ret
        peak = max(peak, equity)

        # Drift target book weights (in-transit cash also stays parked at zero return until settled)
        grown_inv = w_invested * (1.0 + arr[i])
        grown_pend = np.maximum(0.0, w_target - w_invested)
        if (1.0 + net_ret) > 1e-9:
            prev_w = (grown_inv + grown_pend) / (1.0 + net_ret)
        else:
            prev_w = np.zeros(k, dtype=float)

        cash_amt = max(0.0, equity * (1.0 - float(w_invested.sum())))
        ledger_rows.append(
            (
                equity,
                equity / prev_eq - 1.0,
                equity / peak - 1.0,
                cash_amt,
                total_turn,
                cross_flow,
                fee_rate * prev_eq,
                "|".join(reasons_list),
            )
        )

    ledger = pd.DataFrame(
        ledger_rows,
        index=idx,
        columns=["equity", "returns", "drawdown", "cash", "turnover", "cross_flow", "costs", "guard_reasons"],
    )

    active = ledger.iloc[lookback:]
    r_act = active["returns"].to_numpy(dtype=float)
    n_act = len(r_act)
    n_yr = max(n_act / float(periods_per_year), 1e-9)
    wealth = float(active["equity"].iloc[-1] / initial_capital)
    annual = float(wealth ** (1.0 / n_yr) - 1.0) if wealth > 0.0 else -1.0
    sd = float(np.std(r_act, ddof=1)) if n_act > 1 else 0.0
    vol = float(sd * sqrt(float(periods_per_year)))
    sharpe = float(np.mean(r_act) / sd * sqrt(float(periods_per_year))) if sd > 1e-12 else 0.0
    max_dd = float(active["drawdown"].min())
    _, cvar99 = _empirical_var_cvar_loss(r_act, 0.01)

    metrics: dict[str, object] = {
        "method": method,
        "scenario": scenario.name,
        "rebalance_every": int(scenario.rebalance_every),
        "drift_band": float(scenario.drift_band),
        "intra_fee_bps": float(scenario.intra_fee_bps),
        "cross_transfer_fee_bps": float(scenario.cross_transfer_fee_bps),
        "settlement_delay_days": int(scenario.settlement_delay_days),
        "active_days": int(n_act),
        "annual": annual,
        "vol": vol,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "cvar_99": float(cvar99),
        "rebalance_count": int(rebalance_count),
        "cross_transfer_count": int(cross_transfer_count),
        "ann_turnover": float(total_turn_sum / n_yr),
        "ann_cross_turnover": float(cross_turn_sum / n_yr),
        "total_fee_bps": float(total_fee_rate_sum * 10_000.0),
        "mean_in_transit_cash_pct": float(np.mean(in_transit_pcts)) if in_transit_pcts else 0.0,
    }
    return ledger, metrics


def run_joint_rebal_audit_study(
    paths: DataPaths | None = None,
    *,
    methods: tuple[str, ...] = ("hrp", "inverse_vol"),
    neutral_exp_dir: Path | None = None,
    equities_exp_dir: Path | None = None,
    robustness_exp_dir: Path | None = None,
) -> Path:
    """Execute sealed TS2 v2.25 cross-track rebalance frequency, drift-band & settlement-delay audit."""
    paths = paths or DataPaths()
    neu_dir = neutral_exp_dir or _discover_latest_run_by_version(paths.experiments_root, "ts2_neutral_enhancement_v25")
    eq_dir = equities_exp_dir or _discover_latest_run_by_version(paths.experiments_root, "ts2_equities_flagship_v20")
    rob_dir = robustness_exp_dir or _discover_latest_run_by_version(paths.experiments_root, "ts2_intraday_robustness_v23")

    protocol: dict[str, object] = {
        "track": "cross_track_rebal_friction_2_25",
        "methods": list(methods),
        "scenarios": [s.name for s in CROSS_TRACK_REBAL_SCENARIOS],
        "neutral_exp_id": neu_dir.name,
        "equities_exp_id": eq_dir.name,
        "robustness_exp_id": rob_dir.name,
    }

    with ExperimentRun("ts2_joint_rebal_audit_v225", protocol, paths=paths) as run:
        mat_1x, _ = build_production_sleeve_matrices(neu_dir, eq_dir, rob_dir)

        all_rows: list[dict[str, object]] = []
        daily_frames: list[pd.DataFrame] = []
        keep_daily = {
            ("hrp", "monthly_21d_base"),
            ("hrp", "quarterly_63d"),
            ("hrp", "buy_and_hold"),
            ("hrp", "drift_band_10pct"),
            ("hrp", "delay_3d_cost_25bps"),
            ("inverse_vol", "monthly_21d_base"),
        }

        for method in methods:
            method_rows: list[dict[str, object]] = []
            for sc in CROSS_TRACK_REBAL_SCENARIOS:
                led, m = replay_cross_track_rebalance_policy(mat_1x, method=method, scenario=sc)
                method_rows.append(m)
                if (method, sc.name) in keep_daily:
                    df_l = led.reset_index().rename(columns={"index": "date"})
                    if "date" not in df_l.columns:
                        df_l = df_l.rename(columns={df_l.columns[0]: "date"})
                    df_l["strategy"] = f"{method}/{sc.name}"
                    daily_frames.append(df_l[["date", "equity", "returns", "drawdown", "cash", "turnover", "costs", "strategy"]])

            base = next(r for r in method_rows if r["scenario"] == "monthly_21d_base")
            base_sr = float(base["sharpe"])
            base_ann = float(base["annual"])
            for r in method_rows:
                r["sharpe_retention_vs_monthly"] = float(r["sharpe"]) / base_sr if abs(base_sr) > 1e-12 else 1.0
                r["annual_drag_bps"] = (float(r["annual"]) - base_ann) * 10_000.0
            all_rows.extend(method_rows)

        summary_df = pd.DataFrame(all_rows)
        daily_out = pd.concat(daily_frames, ignore_index=True)

        rec_rows: list[dict[str, object]] = []
        for method in methods:
            sub = summary_df[summary_df["method"] == method]
            elig = sub[sub["sharpe_retention_vs_monthly"] >= 0.95].sort_values(
                ["cross_transfer_count", "total_fee_bps", "sharpe"],
                ascending=[True, True, False],
            )
            best = elig.iloc[0] if not elig.empty else sub.sort_values("sharpe", ascending=False).iloc[0]
            base_r = sub[sub["scenario"] == "monthly_21d_base"].iloc[0]
            delay_r = sub[sub["scenario"] == "delay_3d_cost_25bps"].iloc[0]
            rec_rows.append(
                dict(
                    method=method,
                    base_sharpe=float(base_r["sharpe"]),
                    base_cross_transfers=int(base_r["cross_transfer_count"]),
                    recommended_policy=str(best["scenario"]),
                    rec_sharpe=float(best["sharpe"]),
                    rec_sharpe_retention=float(best["sharpe_retention_vs_monthly"]),
                    rec_cross_transfers=int(best["cross_transfer_count"]),
                    transfer_reduction_count=int(base_r["cross_transfer_count"]) - int(best["cross_transfer_count"]),
                    delay_3d_25bps_sharpe=float(delay_r["sharpe"]),
                    delay_3d_25bps_retention=float(delay_r["sharpe_retention_vs_monthly"]),
                    delay_3d_25bps_transit_pct=float(delay_r["mean_in_transit_cash_pct"]),
                )
            )
        rec_df = pd.DataFrame(rec_rows)

        hrp_rec = rec_df[rec_df["method"] == "hrp"].iloc[0] if (rec_df["method"] == "hrp").any() else rec_df.iloc[0]
        daily_out.to_parquet(run.dir / "daily.parquet", index=False)
        summary_df.to_csv(run.dir / "joint_rebal_summary.csv", index=False)
        rec_df.to_csv(run.dir / "rebal_policy_recommendation.csv", index=False)
        save_json(
            run.dir / "tests.json",
            {
                "hrp_base_sharpe": float(hrp_rec["base_sharpe"]),
                "hrp_recommended_policy": str(hrp_rec["recommended_policy"]),
                "hrp_rec_sharpe_retention": float(hrp_rec["rec_sharpe_retention"]),
                "hrp_transfer_reduction": int(hrp_rec["transfer_reduction_count"]),
                "hrp_delay_3d_25bps_retention": float(hrp_rec["delay_3d_25bps_retention"]),
            },
        )
        return run.dir
