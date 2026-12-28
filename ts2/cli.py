"""Unified CLI for Trading System 2.0 (Track A Equities, Track B Intraday Ablation, Risk Gate, Audit & Paper Desk)."""
from __future__ import annotations

import argparse
import json
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from .audit.bundle_export import export_audit_bundle, verify_audit_bundle
from .audit.calendar_report import export_monthly_calendar_report
from .audit.config_lock import run_config_lock_check
from .audit.holdout_eval import run_crypto_holdout_evaluation
from .audit.status_summary import collect_system_status_summary
from .audit.dossier import export_executive_dossier
from .audit.drawdown_anatomy import run_drawdown_anatomy_study
from .audit.ledger_audit import run_global_experiment_audit
from .audit.registry import ExperimentRun, save_json
from .audit.stats import evaluate_matrix
from .audit.verify import verify_experiment
from .config import DEPLOYABLE, HOLDOUT_PROMOTED, DataPaths, INTRADAY_TF_PAIR
from .data.ashare import (
    load_baostock_st_daily,
    load_broad_etfs,
    load_cash_dividends,
    load_ch3_factors,
    load_indices,
    load_industry,
    load_qlib_st_intervals,
    sha256_file,
    verify_experiment_file,
    verify_gap_archive_manifest,
)
from .data.binance_sync import (
    DEFAULT_CRYPTO_UNIVERSE_MONTHS,
    DEFAULT_CRYPTO_UNIVERSE_SYMBOLS,
    sync_binance_holdout_archives,
    sync_binance_universe_archives,
)
from .data.ingest_contract import run_ingest_readiness_check
from .desk.briefing import generate_cross_track_briefing
from .desk.crypto_board import generate_crypto_signal_board
from .desk.ops_pipeline import run_daily_ops_pipeline
from .desk.paper_reconcile import run_paper_reconciliation
from .desk.paper import (
    TS2_PAPER_PRESETS,
    init_paper_book,
    load_paper_book,
    mark_paper_book,
    preview_intraday_signal,
    run_paper_plan,
)
from .desk.crypto_paper import roll_crypto_paper_book
from .desk.joint_paper import roll_joint_paper_book
from .desk.portal import build_experiment_dashboard, build_research_portal, discover_audited_runs
from .desk.shadow_book import append_shadow_step, build_shadow_report, init_shadow_book
from .desk.walkforward import build_paper_book_dashboard, roll_paper_book_walkforward
from .equities.capacity import DEFAULT_SLEEVE_CAPITALS, run_capacity_stress_study
from .equities.band_attribution_audit import run_band_attribution_audit_study
from .equities.basis_stress_audit import run_basis_stress_audit_study
from .equities.dividend_alpha import run_dividend_factor_ablation_study
from .equities.execution_stress_audit import run_ashare_exec_stress_study
from .equities.factor_correlation_stability import run_factor_corr_audit_study
from .equities.factor_decay import run_factor_decay_audit_study
from .equities.factor_expansion import run_factor_expansion_study
from .equities.hedging_reality import DEFAULT_HEDGE_CAPITALS, run_hedging_reality_study
from .equities.intraday_exec_audit import DEFAULT_EXEC_AUDIT_CAPITAL, run_ashare_5m_execution_audit
from .equities.neutral_allocator import run_neutral_enhancement_study
from .equities.neutral_risk_overlay import run_neutral_overlay_audit_study
from .equities.pillar2_alpha import run_pillar2_alpha_study
from .equities.quote_reconcile import run_quote_reconcile_audit_study
from .equities.rebalance_timing_audit import run_rebalance_timing_audit_study
from .equities.regime_diagnostics import run_regime_diagnostics_study
from .equities.reversal_cooling_audit import run_reversal_cooling_study
from .equities.sector_concentration_audit import run_sector_concentration_audit_study
from .equities.st_delist_audit import run_st_delist_audit_study
from .equities.structural_invariance import run_structural_invariance_study
from .equities.study import run_equities_study
from .equities.turnover_frontier import run_turnover_frontier_study
from .equities.weight_perturbation_audit import run_weight_perturbation_audit_study
from .execution.tca import run_execution_tca_audit_study
from .intraday.ablation import run_intraday_ablation
from .intraday.blend_sensitivity import run_intraday_blend_sensitivity_study
from .intraday.carry_stress import run_intraday_carry_stress_study
from .intraday.cross_section import run_crypto_universe_study
from .intraday.exec_stress import run_intraday_exec_stress_study
from .intraday.funding_seasonality_audit import run_intraday_seasonality_audit_study
from .intraday.maker_reversal import run_15m_maker_reversal_study
from .intraday.mtf_exec import run_mtf_execution_study
from .intraday.robustness import run_intraday_robustness_study
from .intraday.trade_diagnostics import run_intraday_trade_diagnostics_study
from .intraday.ts_momentum import run_intraday_ts_momentum_study
from .risk.allocator import ALLOCATION_METHODS
from .risk.drift_monitor import run_drift_monitor_study
from .risk.event_radar_audit import run_event_radar_audit_study
from .risk.guard import replay_guarded_portfolio
from .risk.joint_scale_audit import JOINT_SCALE_CAPITALS, run_joint_scale_audit_study
from .risk.joint_stress import run_joint_stress_audit_study
from .risk.production_gate import run_production_gate_study
from .risk.rebalance_friction_audit import run_joint_rebal_audit_study


def _seal_dashboard(exp_dir: Path) -> Path:
    """Build `dashboard.html` and add its SHA256 into `complete.json`."""
    dash = build_experiment_dashboard(exp_dir)
    comp_path = exp_dir / "complete.json"
    hashes = json.loads(comp_path.read_text(encoding="utf8"))
    hashes[dash.name] = sha256_file(dash)
    save_json(comp_path, hashes)
    return dash


def _align_24x7_to_trading_calendar(crypto_daily_ret: pd.Series, trading_dates: pd.DatetimeIndex) -> pd.Series:
    """Compound 24/7 weekend/holiday crypto returns onto the immediately following trading session."""
    c_ret = crypto_daily_ret.sort_index()
    pos = trading_dates.searchsorted(c_ret.index, side="left")
    valid = pos < len(trading_dates)
    if not np.any(valid):
        return pd.Series(dtype=float)
    mapped_dates = trading_dates[pos[valid]]
    compounded = (1.0 + c_ret.iloc[valid]).groupby(mapped_dates).prod() - 1.0
    return compounded


def run_portfolio_gate_study(
    equities_exp_dir: Path,
    *,
    intraday_exp_dir: Path | None = None,
    paths: DataPaths | None = None,
) -> Path:
    """Run Cross-Track Shrunk-Covariance Allocation + RiskGuard comparison across verified sleeve ledgers."""
    paths = paths or DataPaths()
    eq_daily = pd.read_parquet(verify_experiment_file(equities_exp_dir, "daily.parquet"))
    eq_piv = eq_daily.pivot(index="date", columns="strategy", values="returns").sort_index()
    eq_piv.index = pd.to_datetime(eq_piv.index).normalize()

    candidate_cols = [
        c
        for c in [
            "hedged/all4_dual_ic_im",
            "hedged/sm_im_b6_fracture_guard",
            "overlay/all4_asym_downvol",
            "50-100/flagship",
            "100-200/flagship",
            "200-500/flagship",
            "50-100/biweekly_fast",
        ]
        if c in eq_piv.columns
    ]
    sleeve_df = eq_piv[candidate_cols].copy()

    # Join Track B 24/7 sleeves (compounding weekend PnL onto next session & slicing to true overlap window)
    joined_intraday = False
    if intraday_exp_dir is not None:
        in_daily = pd.read_parquet(verify_experiment_file(intraday_exp_dir, "daily.parquet"))
        in_daily["date"] = pd.to_datetime(in_daily["time"], unit="s", utc=True).dt.tz_localize(None).dt.normalize()
        in_start = in_daily["date"].min()
        in_end = in_daily["date"].max()
        overlap_idx = sleeve_df.loc[in_start:in_end].index

        if len(overlap_idx) >= 90:
            sleeve_df = sleeve_df.loc[overlap_idx].copy()
            for strat_name in sorted(in_daily["strategy"].unique()):
                for suffix, tag in [
                    ("/vol_adaptive_core/cost_1x", "vol_adaptive_core"),
                    ("/funding_carry_8h/cost_1x", "carry_8h"),
                    ("/combo_trend_carry/cost_1x", "trend_carry_combo"),
                    ("/trend_4h_micro/cost_1x", "trend_micro"),
                    ("/combo_pa_carry/cost_1x", "pa_carry_combo"),
                    ("/ts2_intraday_full/cost_1x", "pa_full"),
                ]:
                    if strat_name.endswith(suffix):
                        sym = strat_name.split("/")[0]
                        g = in_daily[in_daily["strategy"] == strat_name]
                        d_ret = (1.0 + g["returns"]).groupby(g["date"]).prod() - 1.0
                        aligned = _align_24x7_to_trading_calendar(d_ret, overlap_idx)
                        sleeve_df[f"crypto/{sym}_{tag}"] = aligned.reindex(overlap_idx).fillna(0.0)
                        joined_intraday = True

    sleeve_df = sleeve_df.fillna(0.0)

    protocol = {
        "track": "portfolio_risk_gate_2_0",
        "parent_equities": equities_exp_dir.name,
        "parent_intraday": intraday_exp_dir.name if intraday_exp_dir else None,
        "cross_asset_overlap_joined": joined_intraday,
        "window_start": str(sleeve_df.index[0].date()),
        "window_end": str(sleeve_df.index[-1].date()),
        "trading_days": len(sleeve_df),
        "sleeves": list(sleeve_df.columns),
        "methods": list(ALLOCATION_METHODS),
    }
    with ExperimentRun("ts2_portfolio_gate_v20", protocol, paths=paths) as run:
        daily_frames = []
        summary_rows = []
        eval_returns: dict[str, np.ndarray] = {}
        for method in ALLOCATION_METHODS:
            led, w_df = replay_guarded_portfolio(
                sleeve_df,
                method=method,
                lookback=60,
                rebalance_every=20,
                max_sleeve_weight=0.35,
                max_drawdown_stop=0.15,
            )
            w_df.to_csv(run.dir / f"weights_{method}.csv")
            key = f"gate/{method}"
            daily_frames.append(
                led[["equity", "returns", "drawdown", "cash", "turnover", "costs"]]
                .assign(strategy=key)
                .reset_index()
                .rename(columns={"index": "date"})
            )
            r = led["returns"].iloc[60:]
            eval_returns[method] = r.to_numpy(dtype=float)
            wealth = (1.0 + r).cumprod()
            n_years = len(r) / 242.0
            ann = float(wealth.iloc[-1] ** (1.0 / n_years) - 1.0) if n_years >= 1.0 else float(wealth.iloc[-1] - 1.0)
            sd = float(r.std(ddof=1))
            sr = float(r.mean() / sd * sqrt(242.0)) if sd > 1e-12 else 0.0
            dd = float((wealth / wealth.cummax().clip(lower=1.0) - 1.0).min())
            summary_rows.append(
                dict(
                    method=method,
                    net_return=float(wealth.iloc[-1] - 1.0),
                    annual_return=ann,
                    sharpe=sr,
                    max_drawdown=dd,
                    mean_invested=float(w_df.iloc[60:].sum(axis=1).mean()),
                    total_turnover=float(led["turnover"].sum()),
                )
            )
        pd.DataFrame(summary_rows).to_csv(run.dir / "gate_summary.csv", index=False)

        if len(next(iter(eval_returns.values()))) >= 30:
            m_names = list(eval_returns.keys())
            mat = np.column_stack([eval_returns[m] for m in m_names])
            inf = evaluate_matrix(mat)
            inf["names"] = m_names
            save_json(run.dir / "tests.json", inf)
            mt_rows = [
                dict(
                    strategy=f"gate/{m}",
                    mean_day_return=doc["mean"],
                    sharpe_day=doc["sharpe_per_period"],
                    psr=doc["psr"],
                    dsr=doc["dsr"],
                    hac_p=doc["hac_p"],
                    fdr_by=doc["fdr_by"],
                    family_pbo=inf["pbo"],
                )
                for m, doc in zip(m_names, inf["columns"])  # type: ignore[arg-type]
            ]
            pd.DataFrame(mt_rows).to_csv(run.dir / "multiple_testing_audit.csv", index=False)

        pd.concat(daily_frames, ignore_index=True).to_parquet(run.dir / "daily.parquet", index=False)
        return run.dir


def run_system_doctor(paths: DataPaths | None = None) -> dict[str, object]:
    """Run comprehensive read-only integrity, SHA256 checksum, experiment, and offline safety audit."""
    paths = paths or DataPaths()
    if DEPLOYABLE is not False or HOLDOUT_PROMOTED is not False:
        raise ValueError("offline safety invariants violated (DEPLOYABLE or HOLDOUT_PROMOTED is not False)")

    # 1) Verify core read-only A-share archives
    idx_map = load_indices(paths)
    ch3_df = load_ch3_factors(paths)
    ind_df = load_industry(paths)
    verify_experiment_file(paths.panel_source, "history.parquet")
    ext_manifest = json.loads((paths.extension_dir / "manifest.json").read_bytes())
    ext_2026 = paths.extension_dir / "2026.parquet"
    if sha256_file(ext_2026) != ext_manifest["files"]["2026.parquet"]:
        raise ValueError("2026.parquet SHA256 mismatch")
    etf_map = load_broad_etfs(paths)
    div_df = load_cash_dividends(paths)
    r5_dir = paths.ashare_root / "r5_bars"
    r5_count = len(list(r5_dir.glob("*.csv"))) if r5_dir.exists() else 0

    r3_fil_dir = paths.ashare_root / "r3_filings"
    r3_filings_ok = False
    if (r3_fil_dir / "manifest.json").exists() and (r3_fil_dir / "filings.parquet").exists():
        r3_m = json.loads((r3_fil_dir / "manifest.json").read_bytes())
        if sha256_file(r3_fil_dir / "filings.parquet") != r3_m["sha256"]:
            raise ValueError("r3_filings/filings.parquet SHA256 mismatch")
        r3_filings_ok = True

    r3_sec_dir = paths.ashare_root / "r3_sector"
    r3_sector_verified = 0
    if (r3_sec_dir / "manifest.json").exists():
        sec_m = json.loads((r3_sec_dir / "manifest.json").read_bytes())
        for csv_p in sorted(r3_sec_dir.glob("*.csv")):
            stem = csv_p.stem
            if stem in sec_m.get("dates", {}):
                if sha256_file(csv_p) != sec_m["dates"][stem]["sha256"]:
                    raise ValueError(f"r3_sector snapshot SHA256 mismatch: {csv_p}")
                r3_sector_verified += 1

    qlib_st_verified = 0
    if (paths.gap_hf_dir / "st.zip.range").exists():
        qlib_st_verified = len(load_qlib_st_intervals(paths))

    baostock_st_verified = 0
    if (paths.st_dir / "manifest.json").exists():
        bs_manifest = json.loads((paths.st_dir / "manifest.json").read_bytes())
        for key, meta in sorted(bs_manifest.get("files", {}).items()):
            code_6 = str(key).split(".")[-1]
            fpath = paths.st_dir / f"{code_6}.csv"
            if not fpath.exists() or sha256_file(fpath) != str(meta["sha256"]):
                raise ValueError(f"Baostock ST SHA256 mismatch: {fpath}")
            baostock_st_verified += 1

    boundary_verified = 0
    if (paths.boundary_dir / "manifest.json").exists():
        b_manifest = json.loads((paths.boundary_dir / "manifest.json").read_bytes())
        for key, meta in sorted(b_manifest.items()):
            pq_p = paths.boundary_dir / f"{key}.parquet"
            if not pq_p.exists() or sha256_file(pq_p) != str(meta["sha256"]):
                raise ValueError(f"boundary snapshot SHA256 mismatch: {pq_p}")
            boundary_verified += 1

    gap_verified = 0
    if (paths.gap_dir / "manifest.json").exists():
        gap_verified = verify_gap_archive_manifest(paths)

    # 2) Verify all Binance Vision raw zip `.CHECKSUM` pairs
    binance_zips = sorted(paths.crypto_raw_root.glob("*.zip"))
    for zp in binance_zips:
        chk = paths.crypto_raw_root / f"{zp.name}.CHECKSUM"
        if not chk.exists():
            raise FileNotFoundError(f"missing checksum file for {zp}")
        expected = chk.read_text(encoding="ascii").strip().split()[0]
        if sha256_file(zp) != expected:
            raise ValueError(f"Binance raw archive SHA256 mismatch: {zp}")

    # 3) Verify every sealed local experiment directory
    runs = discover_audited_runs(paths.experiments_root)
    verified_runs = 0
    total_strategies = 0
    for r in runs:
        rep = verify_experiment(Path(str(r["path"])))
        verified_runs += 1
        total_strategies += int(rep["strategies_verified"])  # type: ignore[arg-type]

    # 4) Verify local offline paper books (Track A, Track B & Joint Cross-Track)
    paper_books_checked = 0
    crypto_paper_books_checked = 0
    joint_paper_books_checked = 0
    if paths.paper_root.exists():
        for bp in sorted(paths.paper_root.glob("*/paper_book.json")):
            bdoc = load_paper_book(bp.parent)
            if bdoc.get("mode") != "OFFLINE_PAPER_ONLY" or float(bdoc.get("cash", -1.0)) < 0:
                raise ValueError(f"invalid paper book state in {bp}")
            paper_books_checked += 1
        for cp in sorted(paths.paper_root.glob("*/crypto_book.json")):
            cdoc = json.loads(cp.read_text(encoding="utf8"))
            if cdoc.get("mode") != "OFFLINE_PAPER_ONLY" or float(cdoc.get("ending_equity", -1.0)) <= 0:
                raise ValueError(f"invalid crypto paper book state in {cp}")
            crypto_paper_books_checked += 1
        for jp in sorted(paths.paper_root.glob("*/joint_book.json")):
            jdoc = json.loads(jp.read_text(encoding="utf8"))
            if jdoc.get("mode") != "OFFLINE_PAPER_ONLY" or float(jdoc.get("ending_equity", -1.0)) <= 0:
                raise ValueError(f"invalid joint paper book state in {jp}")
            joint_paper_books_checked += 1

    return {
        "status": "healthy",
        "deployable": DEPLOYABLE,
        "holdout_promoted": HOLDOUT_PROMOTED,
        "ashare_indices_verified": len(idx_map),
        "broad_etfs_verified": len(etf_map),
        "cash_dividend_events_verified": len(div_df),
        "r5_5m_bar_files_verified": r5_count,
        "r3_filings_verified": r3_filings_ok,
        "r3_sector_snapshots_verified": r3_sector_verified,
        "qlib_st_intervals_verified": qlib_st_verified,
        "baostock_st_files_verified": baostock_st_verified,
        "boundary_snapshots_verified": boundary_verified,
        "gap_patch_files_verified": gap_verified,
        "ch3_months_verified": len(ch3_df),
        "industry_rows_verified": len(ind_df),
        "binance_raw_zips_verified": len(binance_zips),
        "sealed_experiments_verified": verified_runs,
        "total_experiment_strategies_verified": total_strategies,
        "paper_books_verified": paper_books_checked,
        "crypto_paper_books_verified": crypto_paper_books_checked,
        "joint_paper_books_verified": joint_paper_books_checked,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ts2", description="Trading System 2.0 Unified CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_eq = sub.add_parser("equities-study", help="Run Track A A-share orthogonal multi-factor 2.0 study")
    p_eq.add_argument("--no-biweekly", action="store_true")

    p_cp = sub.add_parser("capacity-stress", help="Run A-share multi-scale capital capacity & 1% ADV queuing stress study")
    p_cp.add_argument("--capitals", nargs="*", type=float, default=None, help="Per-sleeve capitals in CNY")

    p_hr = sub.add_parser("hedge-reality", help="Run A-share FIFO dividend tax & discrete 200-CNY/pt IC/IM vs ETF hedging study")
    p_hr.add_argument("--capitals", nargs="*", type=float, default=None, help="Account capitals in CNY")

    sub.add_parser("dividend-ablate", help="Run A-share PIT TTM dividend yield & OLS-orthogonalized payout ablation study")

    sub.add_parser("factor-expand", help="Run A-share v2.7 PIT net buyback, VWAP cost-support & abnormal turnover RankIC/ablation study")

    p_e5 = sub.add_parser("ashare-5m-exec", help="Run A-share 2026 T+1 rebalance-day 5m intraday order-splitting slippage audit")
    p_e5.add_argument("--capital", type=float, default=DEFAULT_EXEC_AUDIT_CAPITAL)

    p_si = sub.add_parser("structural-invariance", help="Run A-share 2x2 filing-source x CSRC/SW sector structural invariance audit")
    p_si.add_argument("--capital", type=float, default=20_000_000.0)

    p_st = sub.add_parser("st-delist-audit", help="Run A-share ST blindspot cross-audit & delisting writeoff stress study")
    p_st.add_argument("--capital", type=float, default=20_000_000.0)

    p_qr = sub.add_parser("quote-reconcile-audit", help="Run A-share monthly-boundary independent quote reconciliation audit")
    p_qr.add_argument("--capital", type=float, default=20_000_000.0)

    sub.add_parser("factor-decay-audit", help="Run A-share multi-horizon (1m/2m/3m/6m) factor decay & yearly RankIC audit")

    p_tf = sub.add_parser("turnover-frontier", help="Run A-share 9-config after-tax turnover-cost Pareto frontier audit")
    p_tf.add_argument("--capital", type=float, default=20_000_000.0)

    p_rd = sub.add_parser("regime-diagnostics", help="Run A-share causal macro/style regime & 2026 CH-3 decoupling audit")
    p_rd.add_argument("--equities-exp", type=Path, default=None)
    p_rd.add_argument("--neutral-exp", type=Path, default=None)

    p_ba = sub.add_parser("band-attribution-audit", help="Run Track A cross-cap-band risk decomposition & dual-leg hedge attribution")
    p_ba.add_argument("--equities-exp", type=Path, default=None)
    p_ba.add_argument("--neutral-exp", type=Path, default=None)
    p_ba.add_argument("--replica", action="store_true", help="Run paired independent replica and verify byte-level match")

    p_td = sub.add_parser("intraday-trade-diagnostics", help="Run Track B trade-level distribution, outlier survival & Monte Carlo shuffle stress")
    p_td.add_argument("--robustness-exp", type=Path, default=None)
    p_td.add_argument("--n-sims", type=int, default=2000)
    p_td.add_argument("--seed", type=int, default=20260401)
    p_td.add_argument("--replica", action="store_true", help="Run paired independent replica and verify byte-level match")

    p_fc = sub.add_parser("factor-corr-audit", help="Run Track A yearly VIF drift, pairwise Spearman corr stability & coverage audit")
    p_fc.add_argument("--replica", action="store_true", help="Run paired independent replica and verify byte-level match")

    p_p2 = sub.add_parser("pillar2-alpha-audit", help="Run TS 3.0 Track A Pillar 2 orthogonal Alpha & dual-pillar neutral study")
    p_p2.add_argument("--capital", type=float, default=20_000_000.0)
    p_p2.add_argument("--replica", action="store_true", help="Run paired independent replica and verify byte-level match")

    p_rc = sub.add_parser("reversal-cooling-audit", help="Run TS 3.0 v3.3 standalone A-share residual reversal + money-flow cooling hypothesis test")
    p_rc.add_argument("--capital", type=float, default=20_000_000.0)
    p_rc.add_argument("--replica", action="store_true", help="Run paired independent replica and verify byte-level match")

    p_is = sub.add_parser("intraday-seasonality-audit", help="Run Track B 24/7 UTC 4H slot, weekday/weekend & entry-session quality audit")
    p_is.add_argument("--robustness-exp", type=Path, default=None)
    p_is.add_argument("--replica", action="store_true", help="Run paired independent replica and verify byte-level match")

    p_ne = sub.add_parser("neutral-enhance", help="Run after-tax discrete IC/IM dynamic band residual-downvol & RF cash study")
    p_ne.add_argument("--capital", type=float, default=20_000_000.0)

    p_no = sub.add_parser("neutral-overlay-audit", help="Run A-share market-neutral 6-policy causal risk-overlay ablation study")
    p_no.add_argument("--neutral-exp", type=Path, default=None)
    p_no.add_argument("--equities-exp", type=Path, default=None)

    p_sc = sub.add_parser("sector-concentration-audit", help="Run A-share LOSO sector robustness & holding concentration audit")
    p_sc.add_argument("--capital", type=float, default=20_000_000.0)
    p_sc.add_argument("--top-k-sectors", type=int, default=8)

    p_rt = sub.add_parser("rebalance-timing-audit", help="Run A-share 4-tranche timing-luck & T+1..T+5 lag decay audit")
    p_rt.add_argument("--capital", type=float, default=20_000_000.0)

    p_wp = sub.add_parser("weight-perturbation-audit", help="Run A-share LOFO, naive equal-weight & +-20% perturbation audit")
    p_wp.add_argument("--capital", type=float, default=20_000_000.0)

    p_aes = sub.add_parser("ashare-exec-stress", help="Run A-share 7-scenario extreme liquidity/slippage/limit stress audit")
    p_aes.add_argument("--capital", type=float, default=20_000_000.0)

    p_bsa = sub.add_parser("basis-stress-audit", help="Run A-share futures basis breakeven & margin-rate hike stress audit")
    p_bsa.add_argument("--capital", type=float, default=20_000_000.0)

    p_clk = sub.add_parser("check-config-lock", help="Verify canonical strategy config & risk limits against locked SHA256 snapshot")
    p_clk.add_argument("--baseline", type=Path, default=None)
    p_clk.add_argument("--output-dir", type=Path, default=None)

    p_prec = sub.add_parser("paper-reconcile", help="Reconcile offline paper books against SHA256-sealed research ledgers")
    p_prec.add_argument("--output-dir", type=Path, default=None)

    p_in = sub.add_parser("intraday-ablate", help="Run Track B intraday Price Action & Microstructure ablation")
    p_in.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    p_in.add_argument("--interval", default="15m", choices=["15m", "1h", "4h"])
    p_in.add_argument("--months", nargs="*", default=None)
    p_in.add_argument("--include-carry", action="store_true", help="Include 8h delta-neutral funding carry & combo sleeves")
    p_in.add_argument("--include-trend", action="store_true", help="Include uncapped 4H trend + Chandelier stop & micro gate")

    p_ir = sub.add_parser("intraday-robustness", help="Run 16m 4H parameter-plateau grid, regime breakdown & multi-crypto core")
    p_ir.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    p_ir.add_argument("--months", nargs="*", default=None)

    p_cs = sub.add_parser("intraday-carry-stress", help="Run 16m 8H funding-rate carry plateau & basis/negative-rate/ADL stress audit")
    p_cs.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    p_cs.add_argument("--months", nargs="*", default=None)

    p_es = sub.add_parser("intraday-exec-stress", help="Run 16m 4H trend & multi-crypto execution-degradation/wick-slippage stress audit")
    p_es.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    p_es.add_argument("--months", nargs="*", default=None)

    p_bs = sub.add_parser("intraday-blend-sensitivity", help="Run 16m Track B cross-symbol vol-adaptive blend 48-point plateau & benchmark audit")
    p_bs.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    p_bs.add_argument("--months", nargs="*", default=None)

    p_ir_chk = sub.add_parser("check-ingest-readiness", help="Run read-only Sealed Holdout ingest contract & anti-overlap check")
    p_ir_chk.add_argument("--asset-class", default="all", choices=["all", "ashare", "crypto", "mt5"])
    p_ir_chk.add_argument("--candidate-dir", type=Path, default=None)
    p_ir_chk.add_argument("--interval", default="1h")
    p_ir_chk.add_argument("--output-dir", type=Path, default=None)

    p_mtf = sub.add_parser("intraday-mtf-exec", help="Run 16m 4H-Signal + 1H-Micro pullback Maker / Hybrid execution study")
    p_mtf.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    p_mtf.add_argument("--months", nargs="*", default=None)

    p_m15 = sub.add_parser("intraday-15m-maker", help="Run 15m Frozen-VA boundary rejection Maker vs Taker reversal ablation")
    p_m15.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    p_m15.add_argument("--months", nargs="*", default=["2025-01"])

    p_tsm = sub.add_parser("intraday-ts-momentum", help="Run 16m 1H rolling-quantile multi-scale TS-momentum, vol-breakout & Tri-Pillar study")
    p_tsm.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    p_tsm.add_argument("--months", nargs="*", default=None)

    p_gt = sub.add_parser("portfolio-gate", help="Run Cross-Track Shrunk-Covariance & RiskGuard study")
    p_gt.add_argument("--equities-exp", type=Path, required=True)
    p_gt.add_argument("--intraday-exp", type=Path, default=None)

    p_pg = sub.add_parser("production-gate", help="Run Cross-Track Post-Tax Production Risk Gate & Block-Bootstrap Tail-Risk study")
    p_pg.add_argument("--neutral-exp", type=Path, default=None)
    p_pg.add_argument("--equities-exp", type=Path, default=None)
    p_pg.add_argument("--robustness-exp", type=Path, default=None)
    p_pg.add_argument("--n-boot", type=int, default=2000)

    p_js = sub.add_parser("joint-stress-audit", help="Run Cross-Track correlation->1 & tail-sync stress audit for RiskGuard")
    p_js.add_argument("--neutral-exp", type=Path, default=None)
    p_js.add_argument("--equities-exp", type=Path, default=None)
    p_js.add_argument("--robustness-exp", type=Path, default=None)

    p_jsa = sub.add_parser("joint-scale-audit", help="Run Cross-Track multi-scale (2M..50M CNY) futures vs ETF-short feasibility audit")
    p_jsa.add_argument("--capitals", nargs="+", type=float, default=list(JOINT_SCALE_CAPITALS))
    p_jsa.add_argument("--robustness-exp", type=Path, default=None)
    p_jsa.add_argument("--equities-exp", type=Path, default=None)
    p_jsa.add_argument("--n-boot", type=int, default=2000)

    p_jra = sub.add_parser("joint-rebal-audit", help="Run Cross-Track rebalance frequency, drift-band & settlement-delay stress audit")
    p_jra.add_argument("--methods", nargs="+", default=["hrp", "inverse_vol"])
    p_jra.add_argument("--neutral-exp", type=Path, default=None)
    p_jra.add_argument("--equities-exp", type=Path, default=None)
    p_jra.add_argument("--robustness-exp", type=Path, default=None)
    p_jra.add_argument("--replica", action="store_true", help="Run paired independent replica and verify byte-level match")

    p_ss = sub.add_parser("status-summary", help="Read-only unified system health & observability dashboard")
    p_ss.add_argument("--output-dir", type=Path, default=None)
    p_ss.add_argument("--strict", action="store_true", help="Exit with code 1 if overall_status != ALL_GREEN")

    p_sch = sub.add_parser("sync-crypto-holdout", help="Safely download & SHA256-verify incremental Binance Vision holdout archives")
    p_sch.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    p_sch.add_argument("--months", nargs="+", required=True, help="Holdout months strictly > 2025-04 (YYYY-MM)")
    p_sch.add_argument("--interval", default="1h")
    p_sch.add_argument("--no-funding", action="store_true")
    p_sch.add_argument("--target-dir", type=Path, default=None)
    p_sch.add_argument("--dry-run", action="store_true")

    p_ech = sub.add_parser("eval-crypto-holdout", help="One-shot locked Sealed Holdout evaluation for Track B crypto")
    p_ech.add_argument("holdout_dir", type=Path)
    p_ech.add_argument("--lock-baseline", type=Path, default=None)
    p_ech.add_argument("--warmup-months", nargs="*", default=["2025-03", "2025-04"])
    p_ech.add_argument("--allow-replay-audit", action="store_true")
    p_ech.add_argument("--replica", action="store_true", help="Verify byte-level parity without double-consuming ledger")

    p_sh_i = sub.add_parser("shadow-init", help="Initialize append-only SHA256 hash-chained forward shadow book")
    p_sh_i.add_argument("book_dir", type=Path)
    p_sh_i.add_argument("--strategy", default="MULTI/4h/vol_adaptive_core")
    p_sh_i.add_argument("--capital", type=float, default=1_000_000.0)
    p_sh_i.add_argument("--cost-mult", type=float, default=1.0)
    p_sh_i.add_argument("--overwrite", action="store_true")

    p_sh_s = sub.add_parser("shadow-step", help="Append one immutable forward observation to a shadow book")
    p_sh_s.add_argument("book_dir", type=Path)
    p_sh_s.add_argument("--date", required=True)
    p_sh_s.add_argument("--ret", type=float, required=True)
    p_sh_s.add_argument("--weights-json", default="{}")
    p_sh_s.add_argument("--data-sha256", required=True)
    p_sh_s.add_argument("--turnover", type=float, default=0.0)
    p_sh_s.add_argument("--costs-bps", type=float, default=0.0)
    p_sh_s.add_argument("--note", default="")

    p_sh_r = sub.add_parser("shadow-report", help="Verify shadow hash chain and render JSON/MD/HTML dashboard")
    p_sh_r.add_argument("book_dir", type=Path)

    p_su = sub.add_parser("sync-crypto-universe", help="Concurrently sync multi-coin Binance Vision archives with SHA256 reuse")
    p_su.add_argument("--symbols", nargs="+", default=list(DEFAULT_CRYPTO_UNIVERSE_SYMBOLS))
    p_su.add_argument("--months", nargs="+", default=list(DEFAULT_CRYPTO_UNIVERSE_MONTHS))
    p_su.add_argument("--interval", default="1h")
    p_su.add_argument("--no-funding", action="store_true")
    p_su.add_argument("--target-dir", type=Path, default=None)
    p_su.add_argument("--max-workers", type=int, default=6)
    p_su.add_argument("--dry-run", action="store_true")

    p_cu = sub.add_parser("crypto-universe-audit", help="Run TS 3.0 Stage 3 multi-coin carry/trend cross-section & LOCO audit")
    p_cu.add_argument("--symbols", nargs="+", default=list(DEFAULT_CRYPTO_UNIVERSE_SYMBOLS))
    p_cu.add_argument("--months", nargs="+", default=list(DEFAULT_CRYPTO_UNIVERSE_MONTHS))
    p_cu.add_argument("--universe-dir", type=Path, default=None)
    p_cu.add_argument("--holdout-dir", type=Path, default=None)
    p_cu.add_argument("--replica", action="store_true", help="Run paired independent replica and verify byte-level match")

    p_et = sub.add_parser("exec-tca-audit", help="Run TS 3.0 Stage 4 offline OMS/EMS/TCA closed-loop slippage audit")
    p_et.add_argument("--ashare-capital", type=float, default=20_000_000.0)
    p_et.add_argument("--replica", action="store_true", help="Run paired independent replica and verify byte-level match")

    p_er = sub.add_parser("event-radar-audit", help="Run TS 3.0 Stage 5 (v3.4) offline event risk radar counterfactual audit")
    p_er.add_argument("--ashare-capital", type=float, default=20_000_000.0)
    p_er.add_argument("--replica", action="store_true", help="Run paired independent replica and verify byte-level match")

    p_cal = sub.add_parser("calendar-report", help="Export 4-flagship monthly return heatmap calendar & underwater recovery report")
    p_cal.add_argument("--output-dir", type=Path, default=None)

    p_dm = sub.add_parser("drift-monitor", help="Run Cross-Track causal rolling drift & downside CUSUM decay monitor")
    p_dm.add_argument("--neutral-exp", type=Path, default=None)
    p_dm.add_argument("--equities-exp", type=Path, default=None)
    p_dm.add_argument("--robustness-exp", type=Path, default=None)
    p_dm.add_argument("--prod-gate-exp", type=Path, default=None)

    p_eab = sub.add_parser("export-audit-bundle", help="Export SHA256-sealed offline compliance audit bundle zip")
    p_eab.add_argument("--output-dir", type=Path, default=None)
    p_eab.add_argument("--tag", default=None)

    p_vab = sub.add_parser("verify-audit-bundle", help="Independently verify a compliance audit bundle zip in memory")
    p_vab.add_argument("bundle_zip", type=Path)

    p_da = sub.add_parser("drawdown-anatomy", help="Run Cross-Track Top-5 Drawdown 4-Factor Carino Anatomy & Crisis Stress study")
    p_da.add_argument("--equities-exp", type=Path, required=True)
    p_da.add_argument("--intraday-exp", type=Path, default=None)
    p_da.add_argument("--gate-exp", type=Path, default=None)

    p_vf = sub.add_parser("verify", help="Independently audit an experiment directory and optional replica")
    p_vf.add_argument("experiment_dir", type=Path)
    p_vf.add_argument("--replica", type=Path, default=None)

    p_aa = sub.add_parser("audit-all", help="Independently audit every sealed experiment & paired replica group")
    p_aa.add_argument("--output-dir", type=Path, default=None)

    sub.add_parser("doctor", help="Run global read-only upstream SHA256, experiment, and offline safety audit")
    sub.add_parser("portal", help="Rebuild unified offline HTML research portal")

    p_pi = sub.add_parser("paper-init", help="Initialize local offline paper-trading book")
    p_pi.add_argument("book_dir", type=Path)
    p_pi.add_argument("--preset", default="ts2_sm_hedged_im", choices=sorted(TS2_PAPER_PRESETS))
    p_pi.add_argument("--capital", type=float, default=1_000_000.0)
    p_pi.add_argument("--overwrite", action="store_true")

    p_pp = sub.add_parser("paper-plan", help="Generate offline A-share board-lot rebalance sheet")
    p_pp.add_argument("book_dir", type=Path)
    p_pp.add_argument("--date", default=None)
    p_pp.add_argument("--apply-fills", action="store_true")

    p_pm = sub.add_parser("paper-mark", help="Mark offline paper book (stocks + IC/IM futures shorts) to archived close")
    p_pm.add_argument("book_dir", type=Path)
    p_pm.add_argument("--date", default=None)

    p_pr = sub.add_parser("paper-roll", help="Run multi-period continuous offline paper rebalance & daily mark-to-market walkforward")
    p_pr.add_argument("book_dir", type=Path)
    p_pr.add_argument("--start", default="2026-01-01")
    p_pr.add_argument("--end", default="2026-09-30")
    p_pr.add_argument("--preset", default="ts2_all4_dual_hedged_ic_im", choices=sorted(TS2_PAPER_PRESETS))
    p_pr.add_argument("--capital", type=float, default=20_000_000.0)
    p_pr.add_argument("--accrue-rf-cash", action="store_true", help="Accrue lagged CH-3 risk-free interest on free margin cash")
    p_pr.add_argument("--no-overwrite", action="store_true")

    p_prep = sub.add_parser("paper-report", help="Rebuild zero-external-link dark HTML dashboard for a local paper book")
    p_prep.add_argument("book_dir", type=Path)

    p_cpr = sub.add_parser("crypto-paper-roll", help="Run offline Track B MULTI/4h/vol_adaptive_core crypto paper replay & dashboard")
    p_cpr.add_argument("book_dir", type=Path)
    p_cpr.add_argument("--start", default=None)
    p_cpr.add_argument("--end", default=None)
    p_cpr.add_argument("--capital", type=float, default=100_000.0)
    p_cpr.add_argument("--cost-mult", type=float, default=1.0)
    p_cpr.add_argument("--no-overwrite", action="store_true")

    p_jpr = sub.add_parser("joint-paper-roll", help="Run cross-track unified offline joint paper book via RiskGuard")
    p_jpr.add_argument("book_dir", type=Path)
    p_jpr.add_argument("--method", default="hrp")
    p_jpr.add_argument("--capital", type=float, default=20_000_000.0)
    p_jpr.add_argument("--cost-mult", type=float, default=1.0)
    p_jpr.add_argument("--no-overwrite", action="store_true")

    p_ip = sub.add_parser("intraday-preview", help="Preview causal intraday PA + Microstructure diagnostic card")
    p_ip.add_argument("--symbol", default="BTCUSDT")
    p_ip.add_argument("--interval", default="15m", choices=["15m", "1h", "4h"])
    p_ip.add_argument("--months", nargs="*", default=None)

    p_csb = sub.add_parser("crypto-signal-board", help="Generate Track B 15m/1h/4h read-only microstructure signal board")
    p_csb.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    p_csb.add_argument("--months", nargs="*", default=None)
    p_csb.add_argument("--as-of-close-time", type=int, default=None)
    p_csb.add_argument("--output-dir", type=Path, default=None)

    p_bf = sub.add_parser("briefing", help="Generate unified cross-track causal Markdown & JSON research/risk briefing")
    p_bf.add_argument("--date", default=None, help="A-share trading date (YYYY-MM-DD)")
    p_bf.add_argument("--book-dir", type=Path, default=None)
    p_bf.add_argument("--gate-exp", type=Path, default=None)

    p_ed = sub.add_parser("export-dossier", help="Export one-page institutional due-diligence dossier (JSON/MD/HTML)")
    p_ed.add_argument("--output-dir", type=Path, default=None)
    p_ed.add_argument("--skip-doctor", action="store_true")

    p_ops = sub.add_parser("daily-ops", help="Run 5-step read-only EOD operations pipeline (doctor/briefing/board/dossier/portal)")
    p_ops.add_argument("--date", default=None, help="A-share trading date (YYYY-MM-DD)")
    p_ops.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    p_ops.add_argument("--output-dir", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.cmd == "equities-study":
        out = run_equities_study(include_biweekly_mid=not args.no_biweekly)
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "capacity-stress":
        caps = tuple(args.capitals) if args.capitals else DEFAULT_SLEEVE_CAPITALS
        out = run_capacity_stress_study(sleeve_capitals=caps)
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "hedge-reality":
        caps = tuple(args.capitals) if args.capitals else DEFAULT_HEDGE_CAPITALS
        out = run_hedging_reality_study(capitals=caps)
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "dividend-ablate":
        out = run_dividend_factor_ablation_study()
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "factor-expand":
        out = run_factor_expansion_study()
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "ashare-5m-exec":
        out = run_ashare_5m_execution_audit(capital=args.capital)
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "structural-invariance":
        out = run_structural_invariance_study(capital=args.capital)
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "st-delist-audit":
        out = run_st_delist_audit_study(capital=args.capital)
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "quote-reconcile-audit":
        out = run_quote_reconcile_audit_study(capital=args.capital)
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "factor-decay-audit":
        out = run_factor_decay_audit_study()
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "factor-corr-audit":
        out1 = run_factor_corr_audit_study()
        _seal_dashboard(out1)
        payload_fc: dict[str, object] = {"status": "ok", "experiment_dir": str(out1)}
        if args.replica:
            out2 = run_factor_corr_audit_study()
            _seal_dashboard(out2)
            vrep = verify_experiment(out1, replica_dir=out2)
            payload_fc["replica_dir"] = str(out2)
            payload_fc["replica_matched"] = bool(vrep.get("replica_matched", False))
            payload_fc["verify"] = vrep
        build_research_portal()
        print(json.dumps(payload_fc, indent=2, ensure_ascii=False))
        if args.replica and not payload_fc["replica_matched"]:
            return 1
    elif args.cmd == "intraday-seasonality-audit":
        out1 = run_intraday_seasonality_audit_study(robustness_exp_dir=args.robustness_exp)
        _seal_dashboard(out1)
        payload_is: dict[str, object] = {"status": "ok", "experiment_dir": str(out1)}
        if args.replica:
            out2 = run_intraday_seasonality_audit_study(robustness_exp_dir=args.robustness_exp)
            _seal_dashboard(out2)
            vrep = verify_experiment(out1, replica_dir=out2)
            payload_is["replica_dir"] = str(out2)
            payload_is["replica_matched"] = bool(vrep.get("replica_matched", False))
            payload_is["verify"] = vrep
        build_research_portal()
        print(json.dumps(payload_is, indent=2, ensure_ascii=False))
        if args.replica and not payload_is["replica_matched"]:
            return 1
    elif args.cmd == "turnover-frontier":
        out = run_turnover_frontier_study(capital=args.capital)
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "regime-diagnostics":
        out = run_regime_diagnostics_study(
            equities_exp_dir=args.equities_exp,
            neutral_exp_dir=args.neutral_exp,
        )
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "neutral-enhance":
        out = run_neutral_enhancement_study(capital=args.capital)
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "neutral-overlay-audit":
        out = run_neutral_overlay_audit_study(
            neutral_exp_dir=args.neutral_exp,
            equities_exp_dir=args.equities_exp,
        )
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "sector-concentration-audit":
        out = run_sector_concentration_audit_study(
            capital=args.capital,
            top_k_sectors=args.top_k_sectors,
        )
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "rebalance-timing-audit":
        out = run_rebalance_timing_audit_study(capital=args.capital)
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "weight-perturbation-audit":
        out = run_weight_perturbation_audit_study(capital=args.capital)
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "ashare-exec-stress":
        out = run_ashare_exec_stress_study(capital=args.capital)
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "basis-stress-audit":
        out = run_basis_stress_audit_study(capital=args.capital)
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "band-attribution-audit":
        out1 = run_band_attribution_audit_study(
            equities_exp_dir=args.equities_exp,
            neutral_exp_dir=args.neutral_exp,
        )
        _seal_dashboard(out1)
        payload: dict[str, object] = {"status": "ok", "experiment_dir": str(out1)}
        if args.replica:
            out2 = run_band_attribution_audit_study(
                equities_exp_dir=args.equities_exp,
                neutral_exp_dir=args.neutral_exp,
            )
            _seal_dashboard(out2)
            vrep = verify_experiment(out1, replica_dir=out2)
            payload["replica_dir"] = str(out2)
            payload["replica_matched"] = bool(vrep.get("replica_matched", False))
            payload["verify"] = vrep
        build_research_portal()
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        if args.replica and not payload["replica_matched"]:
            return 1
    elif args.cmd == "pillar2-alpha-audit":
        out1 = run_pillar2_alpha_study(capital=args.capital)
        _seal_dashboard(out1)
        payload_p2: dict[str, object] = {"status": "ok", "experiment_dir": str(out1)}
        if args.replica:
            out2 = run_pillar2_alpha_study(capital=args.capital)
            _seal_dashboard(out2)
            vrep = verify_experiment(out1, replica_dir=out2)
            payload_p2["replica_dir"] = str(out2)
            payload_p2["replica_matched"] = bool(vrep.get("replica_matched", False))
            payload_p2["verify"] = vrep
        build_research_portal()
        print(json.dumps(payload_p2, indent=2, ensure_ascii=False))
        if args.replica and not payload_p2["replica_matched"]:
            return 1
    elif args.cmd == "reversal-cooling-audit":
        out1 = run_reversal_cooling_study(capital=args.capital)
        _seal_dashboard(out1)
        payload_rc: dict[str, object] = {"status": "ok", "experiment_dir": str(out1)}
        if args.replica:
            out2 = run_reversal_cooling_study(capital=args.capital)
            _seal_dashboard(out2)
            vrep = verify_experiment(out1, replica_dir=out2)
            payload_rc["replica_dir"] = str(out2)
            payload_rc["replica_matched"] = bool(vrep.get("replica_matched", False))
            payload_rc["verify"] = vrep
        build_research_portal()
        print(json.dumps(payload_rc, indent=2, ensure_ascii=False))
        if args.replica and not payload_rc["replica_matched"]:
            return 1
    elif args.cmd == "intraday-trade-diagnostics":
        out1 = run_intraday_trade_diagnostics_study(
            robustness_exp_dir=args.robustness_exp,
            n_sims=args.n_sims,
            seed=args.seed,
        )
        _seal_dashboard(out1)
        payload_td: dict[str, object] = {"status": "ok", "experiment_dir": str(out1)}
        if args.replica:
            out2 = run_intraday_trade_diagnostics_study(
                robustness_exp_dir=args.robustness_exp,
                n_sims=args.n_sims,
                seed=args.seed,
            )
            _seal_dashboard(out2)
            vrep = verify_experiment(out1, replica_dir=out2)
            payload_td["replica_dir"] = str(out2)
            payload_td["replica_matched"] = bool(vrep.get("replica_matched", False))
            payload_td["verify"] = vrep
        build_research_portal()
        print(json.dumps(payload_td, indent=2, ensure_ascii=False))
        if args.replica and not payload_td["replica_matched"]:
            return 1
    elif args.cmd == "check-config-lock":
        sp, mp, rep = run_config_lock_check(baseline_path=args.baseline, output_dir=args.output_dir)
        print(
            json.dumps(
                {
                    "snapshot": str(sp),
                    "markdown": str(mp),
                    "status": rep["status"],
                    "actual_sha256": rep["actual_sha256"],
                    "diff_count": rep["diff_count"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        if rep["status"] == "DRIFT_DETECTED":
            return 1
    elif args.cmd == "paper-reconcile":
        jp, mp, rep = run_paper_reconciliation(output_dir=args.output_dir)
        build_research_portal()
        print(
            json.dumps(
                {
                    "json": str(jp),
                    "markdown": str(mp),
                    "books_reconciled": rep["books_reconciled"],
                    "exact_matches": rep["exact_matches"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    elif args.cmd == "intraday-ablate":
        high_tf = INTRADAY_TF_PAIR[args.interval]
        months = tuple(args.months) if args.months else None
        out = run_intraday_ablation(
            symbols=tuple(args.symbols),
            base_interval=args.interval,
            high_interval=high_tf,
            months=months,
            include_funding_carry=args.include_carry,
            include_trend_4h=args.include_trend,
        )
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "intraday-robustness":
        months = tuple(args.months) if args.months else None
        out = run_intraday_robustness_study(symbols=tuple(args.symbols), months=months)
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "intraday-carry-stress":
        months = tuple(args.months) if args.months else None
        out = run_intraday_carry_stress_study(symbols=tuple(args.symbols), months=months)
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "intraday-exec-stress":
        months = tuple(args.months) if args.months else None
        out = run_intraday_exec_stress_study(symbols=tuple(args.symbols), months=months)
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "intraday-mtf-exec":
        months = tuple(args.months) if args.months else None
        out = run_mtf_execution_study(symbols=tuple(args.symbols), months=months)
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "intraday-15m-maker":
        months = tuple(args.months) if args.months else None
        out = run_15m_maker_reversal_study(symbols=tuple(args.symbols), months=months)
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "intraday-blend-sensitivity":
        months = tuple(args.months) if args.months else None
        out = run_intraday_blend_sensitivity_study(symbols=tuple(args.symbols), months=months)
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "check-ingest-readiness":
        jp, mp, rep = run_ingest_readiness_check(
            asset_class=args.asset_class,
            candidate_dir=args.candidate_dir,
            interval=args.interval,
            output_dir=args.output_dir,
        )
        print(
            json.dumps(
                {
                    "json": str(jp),
                    "markdown": str(mp),
                    "overall_verdict": rep["overall_verdict"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        if str(rep["overall_verdict"]).startswith("REJECTED_"):
            return 1
    elif args.cmd == "intraday-ts-momentum":
        months = tuple(args.months) if args.months else None
        out = run_intraday_ts_momentum_study(symbols=tuple(args.symbols), months=months)
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "portfolio-gate":
        out = run_portfolio_gate_study(args.equities_exp, intraday_exp_dir=args.intraday_exp)
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "production-gate":
        out = run_production_gate_study(
            neutral_exp_dir=args.neutral_exp,
            equities_exp_dir=args.equities_exp,
            robustness_exp_dir=args.robustness_exp,
            n_boot=args.n_boot,
        )
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "joint-stress-audit":
        out = run_joint_stress_audit_study(
            neutral_exp_dir=args.neutral_exp,
            equities_exp_dir=args.equities_exp,
            robustness_exp_dir=args.robustness_exp,
        )
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "joint-scale-audit":
        out = run_joint_scale_audit_study(
            capitals=tuple(args.capitals),
            robustness_exp_dir=args.robustness_exp,
            equities_exp_dir=args.equities_exp,
            n_boot=args.n_boot,
        )
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "joint-rebal-audit":
        out1 = run_joint_rebal_audit_study(
            methods=tuple(args.methods),
            neutral_exp_dir=args.neutral_exp,
            equities_exp_dir=args.equities_exp,
            robustness_exp_dir=args.robustness_exp,
        )
        _seal_dashboard(out1)
        payload_jr: dict[str, object] = {"status": "ok", "experiment_dir": str(out1)}
        if args.replica:
            out2 = run_joint_rebal_audit_study(
                methods=tuple(args.methods),
                neutral_exp_dir=args.neutral_exp,
                equities_exp_dir=args.equities_exp,
                robustness_exp_dir=args.robustness_exp,
            )
            _seal_dashboard(out2)
            vrep = verify_experiment(out1, replica_dir=out2)
            payload_jr["replica_dir"] = str(out2)
            payload_jr["replica_matched"] = bool(vrep.get("replica_matched", False))
            payload_jr["verify"] = vrep
        build_research_portal()
        print(json.dumps(payload_jr, indent=2, ensure_ascii=False))
        if args.replica and not payload_jr["replica_matched"]:
            return 1
    elif args.cmd == "status-summary":
        jp, mp, rep = collect_system_status_summary(output_dir=args.output_dir)
        print(
            json.dumps(
                {
                    "json": str(jp),
                    "markdown": str(mp),
                    "overall_status": rep["overall_status"],
                    "checks": rep["checks"],
                    "key_metrics": rep["key_metrics"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        if args.strict and rep["overall_status"] != "ALL_GREEN":
            return 1
    elif args.cmd == "calendar-report":
        jp, mp, hp, rep = export_monthly_calendar_report(output_dir=args.output_dir)
        build_research_portal()
        print(
            json.dumps(
                {
                    "json": str(jp),
                    "markdown": str(mp),
                    "html": str(hp),
                    "strategies_included": rep["strategies_included"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    elif args.cmd == "drift-monitor":
        out = run_drift_monitor_study(
            neutral_exp_dir=args.neutral_exp,
            equities_exp_dir=args.equities_exp,
            robustness_exp_dir=args.robustness_exp,
            prod_gate_exp_dir=args.prod_gate_exp,
        )
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "export-audit-bundle":
        zp, mp, man = export_audit_bundle(output_dir=args.output_dir, bundle_tag=args.tag)
        print(
            json.dumps(
                {
                    "zip": str(zp),
                    "manifest": str(mp),
                    "file_count": man["file_count"],
                    "sealed_experiments_count": man["sealed_experiments_count"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    elif args.cmd == "sync-crypto-holdout":
        res = sync_binance_holdout_archives(
            symbols=tuple(args.symbols),
            months=tuple(args.months),
            interval=args.interval,
            include_funding=not args.no_funding,
            target_dir=args.target_dir,
            dry_run=args.dry_run,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "sync-crypto-universe":
        res = sync_binance_universe_archives(
            symbols=tuple(args.symbols),
            months=tuple(args.months),
            interval=args.interval,
            include_funding=not args.no_funding,
            target_dir=args.target_dir,
            max_workers=args.max_workers,
            dry_run=args.dry_run,
        )
        compact = {k: v for k, v in res.items() if k != "results"}
        print(json.dumps(compact, indent=2, ensure_ascii=False))
    elif args.cmd == "crypto-universe-audit":
        out1 = run_crypto_universe_study(
            symbols=tuple(args.symbols),
            months=tuple(args.months),
            universe_dir=args.universe_dir,
            holdout_dir=args.holdout_dir,
        )
        _seal_dashboard(out1)
        payload_cu: dict[str, object] = {"status": "ok", "experiment_dir": str(out1)}
        if args.replica:
            out2 = run_crypto_universe_study(
                symbols=tuple(args.symbols),
                months=tuple(args.months),
                universe_dir=args.universe_dir,
                holdout_dir=args.holdout_dir,
            )
            _seal_dashboard(out2)
            vrep = verify_experiment(out1, replica_dir=out2)
            payload_cu["replica_dir"] = str(out2)
            payload_cu["replica_matched"] = bool(vrep.get("replica_matched", False))
            payload_cu["verify"] = vrep
        build_research_portal()
        print(json.dumps(payload_cu, indent=2, ensure_ascii=False))
        if args.replica and not payload_cu["replica_matched"]:
            return 1
    elif args.cmd == "exec-tca-audit":
        out1 = run_execution_tca_audit_study(ashare_capital=args.ashare_capital)
        _seal_dashboard(out1)
        payload_et: dict[str, object] = {"status": "ok", "experiment_dir": str(out1)}
        if args.replica:
            out2 = run_execution_tca_audit_study(ashare_capital=args.ashare_capital)
            _seal_dashboard(out2)
            vrep = verify_experiment(out1, replica_dir=out2)
            payload_et["replica_dir"] = str(out2)
            payload_et["replica_matched"] = bool(vrep.get("replica_matched", False))
            payload_et["verify"] = vrep
        build_research_portal()
        print(json.dumps(payload_et, indent=2, ensure_ascii=False))
        if args.replica and not payload_et["replica_matched"]:
            return 1
    elif args.cmd == "event-radar-audit":
        out1 = run_event_radar_audit_study(ashare_capital=args.ashare_capital)
        _seal_dashboard(out1)
        payload_er: dict[str, object] = {"status": "ok", "experiment_dir": str(out1)}
        if args.replica:
            out2 = run_event_radar_audit_study(ashare_capital=args.ashare_capital)
            _seal_dashboard(out2)
            vrep = verify_experiment(out1, replica_dir=out2)
            payload_er["replica_dir"] = str(out2)
            payload_er["replica_matched"] = bool(vrep.get("replica_matched", False))
            payload_er["verify"] = vrep
        build_research_portal()
        print(json.dumps(payload_er, indent=2, ensure_ascii=False))
        if args.replica and not payload_er["replica_matched"]:
            return 1
    elif args.cmd == "eval-crypto-holdout":
        wm = tuple(args.warmup_months) if args.warmup_months else ()
        out1 = run_crypto_holdout_evaluation(
            args.holdout_dir,
            lock_baseline_path=args.lock_baseline,
            warmup_months=wm,
            allow_replay_audit=args.allow_replay_audit,
        )
        _seal_dashboard(out1)
        payload_hc: dict[str, object] = {"status": "ok", "experiment_dir": str(out1)}
        if args.replica:
            out2 = run_crypto_holdout_evaluation(
                args.holdout_dir,
                lock_baseline_path=args.lock_baseline,
                warmup_months=wm,
                allow_replay_audit=True,
                record_consumption=False,
            )
            _seal_dashboard(out2)
            vrep = verify_experiment(out1, replica_dir=out2)
            payload_hc["replica_dir"] = str(out2)
            payload_hc["replica_matched"] = bool(vrep.get("replica_matched", False))
            payload_hc["verify"] = vrep
        build_research_portal()
        print(json.dumps(payload_hc, indent=2, ensure_ascii=False))
        if args.replica and not payload_hc["replica_matched"]:
            return 1
    elif args.cmd == "shadow-init":
        mp = init_shadow_book(
            args.book_dir,
            strategy_name=args.strategy,
            initial_capital=args.capital,
            cost_mult=args.cost_mult,
            overwrite=args.overwrite,
        )
        print(json.dumps({"shadow_meta": str(mp)}, ensure_ascii=False))
    elif args.cmd == "shadow-step":
        w_map = json.loads(args.weights_json)
        entry = append_shadow_step(
            args.book_dir,
            as_of_date=args.date,
            period_return=args.ret,
            weights=w_map,
            data_sha256=args.data_sha256,
            turnover=args.turnover,
            costs_bps=args.costs_bps,
            note=args.note,
        )
        print(json.dumps(entry, indent=2, ensure_ascii=False))
    elif args.cmd == "shadow-report":
        jp, mp, hp, rep = build_shadow_report(args.book_dir)
        print(json.dumps({"json": str(jp), "markdown": str(mp), "html": str(hp), "report": rep}, indent=2, ensure_ascii=False))
        if not rep["chain_valid"]:
            return 1
    elif args.cmd == "verify-audit-bundle":
        rep = verify_audit_bundle(args.bundle_zip)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        if not rep["valid"]:
            return 1
    elif args.cmd == "drawdown-anatomy":
        out = run_drawdown_anatomy_study(
            args.equities_exp,
            intraday_exp_dir=args.intraday_exp,
            gate_exp_dir=args.gate_exp,
        )
        _seal_dashboard(out)
        build_research_portal()
        print(json.dumps({"status": "ok", "experiment_dir": str(out)}, ensure_ascii=False))
    elif args.cmd == "verify":
        rep = verify_experiment(args.experiment_dir, replica_dir=args.replica)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    elif args.cmd == "audit-all":
        jp, mp, rep = run_global_experiment_audit(output_dir=args.output_dir)
        print(
            json.dumps(
                {
                    "json": str(jp),
                    "markdown": str(mp),
                    "all_passed": rep["all_passed"],
                    "total_experiments": rep["total_experiments"],
                    "failed_experiments": rep["failed_experiments"],
                    "paired_groups": rep["paired_groups"],
                    "replica_matched_groups": rep["replica_matched_groups"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        if not rep["all_passed"]:
            return 1
    elif args.cmd == "doctor":
        rep = run_system_doctor()
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    elif args.cmd == "portal":
        p = build_research_portal()
        print(json.dumps({"portal": str(p)}, ensure_ascii=False))
    elif args.cmd == "paper-init":
        bp = init_paper_book(args.book_dir, preset=args.preset, capital=args.capital, overwrite=args.overwrite)
        print(json.dumps({"paper_book": str(bp)}, ensure_ascii=False))
    elif args.cmd == "paper-plan":
        csv_p, md_p, summ = run_paper_plan(args.book_dir, signal_date_str=args.date, apply_fills=args.apply_fills)
        print(json.dumps({"csv": str(csv_p), "markdown": str(md_p), "summary": summ}, indent=2, ensure_ascii=False))
    elif args.cmd == "paper-mark":
        nav_p, md_p, snap = mark_paper_book(args.book_dir, mark_date_str=args.date)
        print(json.dumps({"nav_csv": str(nav_p), "markdown": str(md_p), "snapshot": snap}, indent=2, ensure_ascii=False))
    elif args.cmd == "paper-roll":
        nav_p, md_p, summ = roll_paper_book_walkforward(
            args.book_dir,
            start_date=args.start,
            end_date=args.end,
            preset=args.preset,
            capital=args.capital,
            accrue_rf_cash=args.accrue_rf_cash,
            overwrite=not args.no_overwrite,
        )
        print(json.dumps({"nav_csv": str(nav_p), "markdown": str(md_p), "summary": summ}, indent=2, ensure_ascii=False))
    elif args.cmd == "paper-report":
        dp = build_paper_book_dashboard(args.book_dir)
        print(json.dumps({"paper_dashboard": str(dp)}, ensure_ascii=False))
    elif args.cmd == "crypto-paper-roll":
        nav_p, md_p, summ = roll_crypto_paper_book(
            args.book_dir,
            start_date=args.start,
            end_date=args.end,
            capital=args.capital,
            cost_mult=args.cost_mult,
            overwrite=not args.no_overwrite,
        )
        print(json.dumps({"nav_csv": str(nav_p), "markdown": str(md_p), "summary": summ}, indent=2, ensure_ascii=False))
    elif args.cmd == "joint-paper-roll":
        nav_p, md_p, summ = roll_joint_paper_book(
            args.book_dir,
            method=args.method,
            capital=args.capital,
            cost_mult=args.cost_mult,
            overwrite=not args.no_overwrite,
        )
        print(json.dumps({"nav_csv": str(nav_p), "markdown": str(md_p), "summary": summ}, indent=2, ensure_ascii=False))
    elif args.cmd == "intraday-preview":
        m_tup = tuple(args.months) if args.months else None
        card = preview_intraday_signal(args.symbol, args.interval, months=m_tup)
        print(json.dumps(card, indent=2, ensure_ascii=False))
    elif args.cmd == "crypto-signal-board":
        m_tup = tuple(args.months) if args.months else None
        jp, mp, hp, board = generate_crypto_signal_board(
            symbols=tuple(args.symbols),
            months=m_tup,
            as_of_close_time=args.as_of_close_time,
            output_dir=args.output_dir,
        )
        build_research_portal()
        regimes = {s: str(d["confluence"]["actionable_regime"]) for s, d in dict(board["symbols"]).items()}
        print(json.dumps({"json": str(jp), "markdown": str(mp), "html": str(hp), "regimes": regimes}, indent=2, ensure_ascii=False))
    elif args.cmd == "briefing":
        jp, mp, rep = generate_cross_track_briefing(
            as_of_equity_date=args.date,
            paper_book_dir=args.book_dir,
            gate_exp_dir=args.gate_exp,
        )
        print(json.dumps({"json": str(jp), "markdown": str(mp), "ashare_as_of_date": rep["ashare_as_of_date"]}, indent=2, ensure_ascii=False))
    elif args.cmd == "export-dossier":
        doc_rep = None if args.skip_doctor else run_system_doctor()
        jp, mp, hp, dos = export_executive_dossier(output_dir=args.output_dir, doctor_report=doc_rep)
        build_research_portal()
        print(
            json.dumps(
                {
                    "json": str(jp),
                    "markdown": str(mp),
                    "html": str(hp),
                    "sealed_experiments": dos["sealed_experiments"],
                    "doctor_status": dos["doctor_status"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    elif args.cmd == "daily-ops":
        jp, mp, rep = run_daily_ops_pipeline(
            as_of_equity_date=args.date,
            crypto_symbols=tuple(args.symbols),
            output_dir=args.output_dir,
            doctor_fn=run_system_doctor,
        )
        print(
            json.dumps(
                {
                    "json": str(jp),
                    "markdown": str(mp),
                    "overall_status": rep["overall_status"],
                    "total_elapsed_sec": rep["total_elapsed_sec"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
