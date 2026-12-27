"""Phase 20 (v2.17) offline synthetic contract tests:
- Monthly staggered tranche date selection (`m_end / d05 / d10 / d15`)
- Signal-date forward shifting (`extra_lag`) bounds & collision guard
- Equal-weight 4-tranche blend volatility reduction & zero day-0 return
- `run_daily_ops_pipeline` 5-step sequencing, doctor reuse, audit persistence & fail-fast abort
- CLI --help, portal rendering & dossier indexing for v2.17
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
from ts2.desk.ops_pipeline import run_daily_ops_pipeline
from ts2.desk.portal import build_experiment_dashboard
from ts2.equities.rebalance_timing_audit import (
    blend_tranche_ledgers,
    select_monthly_tranche_dates,
    shift_plan_signal_dates,
)


def test_select_monthly_tranche_dates_distinct_and_valid() -> None:
    cal = pd.bdate_range("2024-01-01", "2024-04-30")
    d_end = select_monthly_tranche_dates(cal, -1)
    d05 = select_monthly_tranche_dates(cal, 4)
    d10 = select_monthly_tranche_dates(cal, 9)
    d15 = select_monthly_tranche_dates(cal, 14)

    assert len(d05) == len(d10) == len(d15) == 4
    # Last calendar date (2024-04-30) has no T+1 fill day, so April month-end is excluded
    assert cal[-1] not in d_end
    assert len(d_end) == 3
    for i in range(3):
        assert d05[i] < d10[i] < d15[i] < d_end[i]


def test_shift_plan_signal_dates_strict_lag_and_bounds() -> None:
    cal = pd.bdate_range("2024-01-02", periods=10)
    plan = {cal[1]: {"000001": 1.0}, cal[7]: {"000002": 1.0}}

    same = shift_plan_signal_dates(plan, cal, 0)
    assert same == plan

    # cal[7] + 2 = cal[9] which is last session (no T+1 fill) -> dropped
    s2 = shift_plan_signal_dates(plan, cal, 2)
    assert list(s2.keys()) == [cal[3]]
    assert s2[cal[3]] == {"000001": 1.0}

    # Collision check when two consecutive dates map to the same shifted date? Use equal check:
    plan_dup = {cal[1]: {"000001": 1.0}, cal[2]: {"000002": 1.0}}
    s1 = shift_plan_signal_dates(plan_dup, cal, 1)
    assert list(s1.keys()) == [cal[2], cal[3]]


def test_blend_tranche_ledgers_reduces_vol() -> None:
    rng = np.random.default_rng(77)
    idx = pd.bdate_range("2024-01-02", periods=120)
    ledgers = []
    vols = []
    for _ in range(4):
        r = rng.normal(0.0005, 0.012, len(idx))
        r[0] = 0.0
        eq = 1_000_000.0 * np.cumprod(1.0 + r)
        ledgers.append(
            pd.DataFrame(
                {"equity": eq, "returns": r, "drawdown": 0.0, "cash": 0.0, "turnover": 0.05, "costs": 50.0},
                index=idx,
            )
        )
        vols.append(float(np.std(r, ddof=1)))
    blend = blend_tranche_ledgers(ledgers, 1_000_000.0)
    assert float(blend["returns"].iloc[0]) == 0.0
    assert float(blend["returns"].std(ddof=1)) < float(np.mean(vols))


def test_daily_ops_pipeline_runs_all_5_steps_and_persists_audit(tmp_path: Path) -> None:
    calls: list[str] = []
    seen_doc: list[object] = []

    def mock_doctor() -> dict[str, object]:
        calls.append("doctor")
        return {"status": "healthy", "sealed_experiments_verified": 72}

    def mock_briefing(**kw):
        calls.append("briefing")
        return tmp_path / "b.json", tmp_path / "b.md", {"ashare_as_of_date": "2026-09-30"}

    def mock_board(**kw):
        calls.append("board")
        return tmp_path / "cb.json", tmp_path / "cb.md", tmp_path / "cb.html", {"board_tag": "latest"}

    def mock_dossier(**kw):
        calls.append("dossier")
        seen_doc.append(kw.get("doctor_report"))
        return tmp_path / "d.json", tmp_path / "d.md", tmp_path / "d.html", {"sealed_experiments": 72}

    def mock_portal(**kw):
        calls.append("portal")
        return tmp_path / "portal.html"

    paths = DataPaths(experiments_root=tmp_path / "exp", paper_root=tmp_path / "paper")
    jp, mp, rep = run_daily_ops_pipeline(
        as_of_equity_date="2026-09-30",
        paths=paths,
        doctor_fn=mock_doctor,
        briefing_fn=mock_briefing,
        board_fn=mock_board,
        dossier_fn=mock_dossier,
        portal_fn=mock_portal,
    )
    assert calls == ["doctor", "briefing", "board", "dossier", "portal"]
    assert seen_doc[0] == {"status": "healthy", "sealed_experiments_verified": 72}
    assert rep["overall_status"] == "HEALTHY_COMPLETE"
    assert jp.exists() and mp.exists()
    assert (paths.paper_root / "ops" / "latest_ops.json").exists()
    assert "HEALTHY_COMPLETE" in mp.read_text(encoding="utf8")


def test_daily_ops_aborts_on_unhealthy_doctor(tmp_path: Path) -> None:
    calls: list[str] = []

    def bad_doctor() -> dict[str, object]:
        calls.append("doctor")
        return {"status": "degraded"}

    def never_called(**kw):
        calls.append("should_not_run")
        raise AssertionError("downstream step must not run when doctor fails")

    paths = DataPaths(experiments_root=tmp_path / "exp", paper_root=tmp_path / "paper")
    with pytest.raises(RuntimeError, match="degraded"):
        run_daily_ops_pipeline(
            as_of_equity_date="2026-09-30",
            paths=paths,
            doctor_fn=bad_doctor,
            briefing_fn=never_called,
            board_fn=never_called,
            dossier_fn=never_called,
            portal_fn=never_called,
        )
    assert calls == ["doctor"]
    latest = json.loads((paths.paper_root / "ops" / "latest_ops.json").read_text(encoding="utf8"))
    assert latest["overall_status"] == "ABORTED_UNHEALTHY"


def test_v217_cli_portal_and_dossier_registration(tmp_path: Path) -> None:
    for cmd in ("rebalance-timing-audit", "daily-ops"):
        with pytest.raises(SystemExit) as exc:
            cli_main([cmd, "--help"])
        assert exc.value.code == 0

    exp_root = tmp_path / "experiments"
    ed = exp_root / f"{'a' * 32}"
    ed.mkdir(parents=True)
    (ed / "protocol.json").write_text(
        json.dumps({"version": "ts2_rebalance_timing_v217", "track": "equities_rebalance_timing_2_17", "created_utc": "2026-12-27T04:50:00Z"}),
        encoding="utf8",
    )
    pd.DataFrame([{"portfolio_line": "all4_long", "tranche": "tranche_d05", "sharpe_retention_vs_mend": 0.96}]).to_csv(
        ed / "rebalance_tranche_timing.csv", index=False
    )
    pd.DataFrame([{"portfolio_line": "all4_long", "total_exec_delay_label": "T+5", "sharpe_retention_vs_t1": 0.92}]).to_csv(
        ed / "execution_lag_decay.csv", index=False
    )
    hashes = {fn: sha256_file(ed / fn) for fn in ("protocol.json", "rebalance_tranche_timing.csv", "execution_lag_decay.csv")}
    (ed / "complete.json").write_text(json.dumps(hashes), encoding="utf8")

    dash = build_experiment_dashboard(ed)
    html = dash.read_text(encoding="utf8")
    assert "月内四相位" in html and "执行延迟衰减" in html
    assert "http://" not in html and "https://" not in html

    dos = collect_executive_dossier(paths=DataPaths(experiments_root=exp_root, paper_root=tmp_path / "paper"))
    assert any("调仓运气" in r["module"] for r in list(dos["track_a_audit"]))
