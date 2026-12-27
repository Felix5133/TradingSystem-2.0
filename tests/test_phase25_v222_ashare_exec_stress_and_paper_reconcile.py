"""Phase 25 (v2.22) offline synthetic contract tests:
- `replay` `extra_slip_bps` & `limit_buffer_bps` backward compatibility & validation
- `extra_slip_bps=25.0` strictly reduces equity, raises costs & passes `audit_holdings`
- `limit_buffer_bps=100.0` blocks near-limit-up open fills while `0.0` fills normally
- `reconcile_return_series` verdict boundaries (`EXACT_MATCH` / `WITHIN_TOLERANCE` / `EXPLAINED_VARIANCE`)
- `run_paper_reconciliation` roundtrip on mini joint book + sealed experiment
- Portal & dossier integration for `equities_exec_stress_2_22` & reconcile banner
- CLI `--help` for `ashare-exec-stress` and `paper-reconcile`
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ts2.audit.dossier import collect_executive_dossier
from ts2.cli import main as cli_main
from ts2.config import DataPaths
from ts2.data.ashare import sha256_file
from ts2.desk.paper_reconcile import reconcile_return_series, run_paper_reconciliation
from ts2.desk.portal import build_experiment_dashboard, build_research_portal
from ts2.equities.execution import audit_holdings, replay


def _synth_ashare_panel(*, near_limit_open: bool = False) -> tuple[pd.DataFrame, dict[pd.Timestamp, dict[str, float]]]:
    dates = pd.bdate_range("2025-01-02", periods=6)
    rows = []
    for i, d in enumerate(dates):
        pre = 10.0 if i == 0 else float(rows[-1]["close"])
        op = pre * (1.095 if (near_limit_open and i == 1) else 1.0)
        cl = op * (1.01 if i >= 1 else 1.0)
        rows.append(
            {
                "date": d,
                "code": "000001",
                "open": op,
                "high": max(op, cl) * 1.005,
                "low": min(op, cl) * 0.995,
                "close": cl,
                "pre_close": pre,
                "limit_up": round(pre * 1.10, 2),
                "limit_down": round(pre * 0.90, 2),
                "amount": 100_000_000.0,
                "factor": 1.0,
                "tradable": 1,
                "st": 0,
                "delisted": 0,
            }
        )
    panel = pd.DataFrame(rows).set_index(["date", "code"])
    targets = {dates[0]: {"000001": 0.50}}
    return panel, targets


def test_replay_extra_slip_and_limit_buffer_backward_compatible() -> None:
    panel, targets = _synth_ashare_panel()
    l1, o1 = replay(panel, targets, capital=1_000_000.0)
    l2, o2 = replay(panel, targets, capital=1_000_000.0, extra_slip_bps=0.0, limit_buffer_bps=0.0)
    pd.testing.assert_frame_equal(l1, l2)
    pd.testing.assert_frame_equal(o1, o2)

    with pytest.raises(ValueError):
        replay(panel, targets, extra_slip_bps=-1.0)
    with pytest.raises(ValueError):
        replay(panel, targets, limit_buffer_bps=-5.0)


def test_replay_extra_slip_reduces_equity_and_passes_audit_holdings() -> None:
    panel, targets = _synth_ashare_panel()
    l0, o0 = replay(panel, targets, capital=1_000_000.0, extra_slip_bps=0.0)
    l25, o25 = replay(panel, targets, capital=1_000_000.0, extra_slip_bps=25.0)
    audit_holdings(panel, l25, o25)
    assert float(l25["equity"].iloc[-1]) < float(l0["equity"].iloc[-1])
    assert float(l25["costs"].sum()) > float(l0["costs"].sum())


def test_replay_limit_buffer_blocks_near_limit_open_fills() -> None:
    panel, targets = _synth_ashare_panel(near_limit_open=True)
    _, o0 = replay(panel, targets, capital=1_000_000.0, limit_buffer_bps=0.0)
    _, o100 = replay(panel, targets, capital=1_000_000.0, limit_buffer_bps=100.0)
    assert o0.loc[o0["date"] == panel.index.levels[0][1], "status"].iloc[0] == "filled"
    assert o100.loc[o100["date"] == panel.index.levels[0][1], "status"].iloc[0] == "limit_up"


def test_reconcile_return_series_exact_and_tolerance_verdicts() -> None:
    idx = pd.bdate_range("2025-01-02", periods=30)
    rng = np.random.default_rng(123)
    base = pd.Series(rng.normal(0.0005, 0.01, size=30), index=idx)

    assert reconcile_return_series(base, base, book_name="b", benchmark_label="r")["verdict"] == "EXACT_MATCH"
    noisy = base + rng.normal(0.0, 0.001, size=30)
    assert reconcile_return_series(noisy, base, book_name="b", benchmark_label="r")["verdict"] == "WITHIN_TOLERANCE"
    diff = pd.Series(rng.normal(0.0, 0.01, size=30), index=idx)
    assert reconcile_return_series(diff, base, book_name="b", benchmark_label="r")["verdict"] == "EXPLAINED_VARIANCE"


def test_run_paper_reconciliation_from_mini_books_and_sealed_runs(tmp_path: Path) -> None:
    dates = pd.bdate_range("2025-01-02", periods=20)
    rets = np.linspace(-0.001, 0.002, 20)

    j_dir = tmp_path / "paper_desk" / "ts2_joint_hrp_2000w"
    j_dir.mkdir(parents=True)
    pd.DataFrame({"mark_date": dates.strftime("%Y-%m-%d"), "daily_return": rets}).to_csv(j_dir / "nav_history.csv", index=False)

    pg_dir = tmp_path / "experiments" / "pg_mini"
    pg_dir.mkdir(parents=True)
    (pg_dir / "protocol.json").write_text(json.dumps({"version": "ts2_production_gate_v28", "track": "t", "created_utc": "2026-12-27T05:00:00Z"}), encoding="utf8")
    pd.DataFrame({"date": dates, "strategy": "prod_gate/hrp/cost_1x", "returns": rets}).to_parquet(pg_dir / "daily.parquet", index=False)
    (pg_dir / "complete.json").write_text(json.dumps({"daily.parquet": sha256_file(pg_dir / "daily.parquet")}), encoding="utf8")

    paths = DataPaths(experiments_root=tmp_path / "experiments", paper_root=tmp_path / "paper_desk")
    jp, mp, rep = run_paper_reconciliation(output_dir=paths.paper_root / "ops", paths=paths)
    assert jp.exists() and mp.exists()
    assert rep["books_reconciled"] == 1
    assert rep["exact_matches"] == 1


def test_portal_and_dossier_integrate_v222_exec_stress_and_reconcile(tmp_path: Path) -> None:
    exp_dir = tmp_path / "experiments" / "exec_v222_unit"
    exp_dir.mkdir(parents=True)
    (exp_dir / "protocol.json").write_text(json.dumps({"version": "ts2_ashare_exec_stress_v222", "track": "equities_exec_stress_2_22", "created_utc": "2026-12-27T06:00:00Z"}), encoding="utf8")
    df = pd.DataFrame(
        [
            {"scenario": "combined_ashare_exec_swan", "portfolio_line": "all4_long", "sharpe_retention_vs_base": 0.85},
            {"scenario": "combined_ashare_exec_swan", "portfolio_line": "neutral_dual_20m", "sharpe_retention_vs_base": 0.72},
        ]
    )
    df.to_csv(exp_dir / "ashare_exec_stress_summary.csv", index=False)
    (exp_dir / "complete.json").write_text(json.dumps({"ashare_exec_stress_summary.csv": sha256_file(exp_dir / "ashare_exec_stress_summary.csv")}), encoding="utf8")

    ops_dir = tmp_path / "paper" / "ops"
    ops_dir.mkdir(parents=True)
    (ops_dir / "latest_paper_reconcile.json").write_text(
        json.dumps({"books_reconciled": 1, "exact_matches": 1, "items": [{"book_name": "joint", "verdict": "EXACT_MATCH"}]}),
        encoding="utf8",
    )

    paths = DataPaths(experiments_root=tmp_path / "experiments", paper_root=tmp_path / "paper")
    dos = collect_executive_dossier(paths=paths)
    assert any("v2.22" in r["module"] for r in dos["track_a_audit"])  # type: ignore[index]

    dash_html = build_experiment_dashboard(exp_dir).read_text(encoding="utf8")
    assert "极端流动性与非线性冲击执行压力矩阵" in dash_html

    portal_html = build_research_portal(paths=paths).read_text(encoding="utf8")
    assert "模拟盘 vs 封印研究回测逐日对账状态" in portal_html


def test_cli_v222_subcommands_help() -> None:
    for cmd in ("ashare-exec-stress", "paper-reconcile"):
        with pytest.raises(SystemExit) as exc:
            cli_main([cmd, "--help"])
        assert exc.value.code == 0
