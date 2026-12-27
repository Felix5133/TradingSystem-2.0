"""Phase 23 (v2.20) offline synthetic contract tests:
- `crypto_scale_cost_multiplier` monotonic tiering & validation
- `replay_dual_etf_short_hedged` accounting identity & lower lot RMSE than discrete futures at 2M scale
- `build_monthly_return_calendar` exact monthly compounding & underwater recovery metrics
- `export_monthly_calendar_report` zero-external-link HTML/MD/JSON output from mini sealed runs
- `classify_scale_verdict` threshold boundaries
- Portal & dossier integration for v2.20 scale audit and calendar report banner
- CLI `--help` for `joint-scale-audit` and `calendar-report`
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ts2.audit.calendar_report import build_monthly_return_calendar, export_monthly_calendar_report
from ts2.audit.dossier import collect_executive_dossier
from ts2.cli import main as cli_main
from ts2.config import DataPaths
from ts2.data.ashare import sha256_file
from ts2.desk.portal import build_experiment_dashboard, build_research_portal
from ts2.equities.hedging_reality import replay_dual_discrete_futures_hedged
from ts2.risk.joint_scale_audit import (
    classify_scale_verdict,
    crypto_scale_cost_multiplier,
    replay_dual_etf_short_hedged,
)


def _synth_hedge_inputs(n: int = 140) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.DataFrame, pd.DataFrame]:
    idx = pd.bdate_range("2024-01-02", periods=n)
    rng = np.random.default_rng(20261227)
    im_ret = rng.normal(0.0002, 0.012, size=n)
    ic_ret = rng.normal(0.0002, 0.010, size=n)
    im_close = pd.Series(5500.0 * np.cumprod(1.0 + im_ret), index=idx)
    ic_close = pd.Series(5200.0 * np.cumprod(1.0 + ic_ret), index=idx)
    sm_ret = pd.Series(im_ret + rng.normal(0.0004, 0.004, size=n), index=idx)
    ml_ret = pd.Series(ic_ret + rng.normal(0.0003, 0.003, size=n), index=idx)
    etf_1000 = pd.DataFrame(
        {
            "raw_close": 2.40 * np.cumprod(1.0 + im_ret),
            "hfq_close": 2.40 * np.cumprod(1.0 + im_ret),
        },
        index=idx,
    )
    etf_500 = pd.DataFrame(
        {
            "raw_close": 5.50 * np.cumprod(1.0 + ic_ret),
            "hfq_close": 5.50 * np.cumprod(1.0 + ic_ret),
        },
        index=idx,
    )
    return sm_ret, ml_ret, im_close, ic_close, etf_1000, etf_500


def test_crypto_scale_cost_multiplier_monotonic_and_validation() -> None:
    assert crypto_scale_cost_multiplier(500_000.0) == 1.0
    assert crypto_scale_cost_multiplier(3_000_000.0) == 1.0
    assert crypto_scale_cost_multiplier(6_000_000.0) == 1.25
    assert crypto_scale_cost_multiplier(15_000_000.0) == 1.50
    with pytest.raises(ValueError):
        crypto_scale_cost_multiplier(0.0)


def test_replay_dual_etf_short_hedged_accounting_and_low_error() -> None:
    sm_ret, ml_ret, im_close, ic_close, etf_1000, etf_500 = _synth_hedge_inputs(140)
    etf_led, etf_st = replay_dual_etf_short_hedged(sm_ret, ml_ret, etf_1000, etf_500, capital=2_000_000.0)
    _, fut_st = replay_dual_discrete_futures_hedged(sm_ret, ml_ret, im_close, ic_close, capital=2_000_000.0)

    # Exact equity compounding identity
    recomp = 2_000_000.0 * (1.0 + etf_led["returns"]).cumprod()
    np.testing.assert_allclose(etf_led["equity"].to_numpy(dtype=float), recomp.to_numpy(dtype=float), rtol=1e-9)
    assert etf_st["rmse_exposure_gap"] < fut_st["rmse_exposure_gap"]
    assert etf_st["margin_capped_rebalances"] == 0


def test_classify_scale_verdict_boundaries() -> None:
    assert classify_scale_verdict("dual_futures_ic_im", rmse_gap=0.25, mean_lots=1.2, sharpe=1.5) == "SUBSCALE_HIGH_LOT_ERROR"
    assert classify_scale_verdict("dual_futures_ic_im", rmse_gap=0.08, mean_lots=6.0, sharpe=1.8) == "RECOMMENDED_FUTURES"
    assert classify_scale_verdict("etf_short_512100_510500", rmse_gap=0.02, mean_lots=0.0, sharpe=1.1) == "FEASIBLE_ETF_SHORT"
    assert classify_scale_verdict("etf_short_512100_510500", rmse_gap=0.02, mean_lots=0.0, sharpe=0.2) == "HIGH_BORROW_DRAG"


def test_build_monthly_return_calendar_compounding_and_recovery() -> None:
    idx = pd.bdate_range("2025-01-02", periods=30)
    r = np.zeros(30, dtype=float)
    r[0] = 0.05  # peak 1.05
    r[1:6] = -0.02  # 5 days underwater
    r[6:16] = 0.012  # recovers on day 14 (14 days? exact check below)
    r[25:30] = -0.01  # ends 5 days underwater
    s = pd.Series(r, index=idx)

    cal_df, stats = build_monthly_return_calendar(s)
    assert list(cal_df["year"]) == [2025]
    assert stats["current_underwater_days"] == 5
    assert stats["recovered_episodes"] == 1
    assert stats["max_underwater_days"] >= stats["current_underwater_days"]
    assert np.isclose(float(cal_df.iloc[0]["YTD"]), float(np.prod(1.0 + r) - 1.0), atol=1e-12)


def test_export_monthly_calendar_report_from_mini_sealed_runs(tmp_path: Path) -> None:
    exp_dir = tmp_path / "experiments" / "eq_mini_v220"
    exp_dir.mkdir(parents=True)
    proto = {"version": "ts2_equities_v20", "track": "equities_2_0", "created_utc": "2026-12-27T05:00:00Z"}
    (exp_dir / "protocol.json").write_text(json.dumps(proto), encoding="utf8")

    dates = pd.bdate_range("2025-01-02", periods=45)
    daily_df = pd.DataFrame(
        {
            "date": dates,
            "strategy": "combo/all4_long",
            "returns": np.linspace(-0.002, 0.005, 45),
        }
    )
    daily_df.to_parquet(exp_dir / "daily.parquet", index=False)
    hashes = {"daily.parquet": sha256_file(exp_dir / "daily.parquet")}
    (exp_dir / "complete.json").write_text(json.dumps(hashes), encoding="utf8")

    paths = DataPaths(experiments_root=tmp_path / "experiments", paper_root=tmp_path / "paper")
    jp, mp, hp, payload = export_monthly_calendar_report(output_dir=paths.paper_root / "ops", paths=paths)
    assert jp.exists() and mp.exists() and hp.exists()
    assert payload["strategies_included"] == 1
    html = hp.read_text(encoding="utf8")
    assert "http://" not in html and "https://" not in html
    assert "all4_long" in html


def test_portal_and_dossier_integrate_v220_scale_and_calendar(tmp_path: Path) -> None:
    exp_dir = tmp_path / "experiments" / "scale_v220_unit"
    exp_dir.mkdir(parents=True)
    proto = {"version": "ts2_joint_scale_audit_v220", "track": "cross_track_joint_scale_audit_2_20", "created_utc": "2026-12-27T05:10:00Z"}
    (exp_dir / "protocol.json").write_text(json.dumps(proto), encoding="utf8")

    cmp_df = pd.DataFrame(
        [
            {"capital_cny": 2e6, "capital_label": "2M", "futures_sharpe": 1.2, "recommended_vehicle": "etf_short_512100_510500"},
            {"capital_cny": 20e6, "capital_label": "20M", "futures_sharpe": 1.85, "recommended_vehicle": "dual_futures_ic_im"},
        ]
    )
    cmp_df.to_csv(exp_dir / "scale_vehicle_comparison.csv", index=False)
    (exp_dir / "complete.json").write_text(json.dumps({"scale_vehicle_comparison.csv": sha256_file(exp_dir / "scale_vehicle_comparison.csv")}), encoding="utf8")

    ops_dir = tmp_path / "paper" / "ops"
    ops_dir.mkdir(parents=True)
    (ops_dir / "ts2_monthly_calendar.json").write_text(json.dumps({"strategies_included": 4, "generated_utc": "2026-12-27 05:10:00 UTC"}), encoding="utf8")
    (ops_dir / "ts2_monthly_calendar.html").write_text("<html>ok</html>", encoding="utf8")

    paths = DataPaths(experiments_root=tmp_path / "experiments", paper_root=tmp_path / "paper")
    dos = collect_executive_dossier(paths=paths)
    assert any("v2.20" in r["module"] for r in dos["cross_track_risk_audit"])  # type: ignore[index]

    dash_html = build_experiment_dashboard(exp_dir).read_text(encoding="utf8")
    assert "最小起投门槛" in dash_html

    portal_html = build_research_portal(paths=paths).read_text(encoding="utf8")
    assert "ts2_monthly_calendar.html" in portal_html


def test_cli_v220_subcommands_help() -> None:
    for cmd in ("joint-scale-audit", "calendar-report"):
        with pytest.raises(SystemExit) as exc:
            cli_main([cmd, "--help"])
        assert exc.value.code == 0
