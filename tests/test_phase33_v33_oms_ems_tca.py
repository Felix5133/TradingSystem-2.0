"""Offline synthetic unit tests for TS 3.0 Stage 4 (v3.3): OMS / EMS decoupling & TCA feedback."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from ts2.audit.config_lock import build_canonical_config_snapshot
from ts2.audit.dossier import collect_executive_dossier
from ts2.audit.registry import ExperimentRun, save_json
from ts2.config import DataPaths
from ts2.execution import (
    AShareOfflineEMSAdapter,
    CryptoOfflineEMSAdapter,
    ExecutionRouter,
    OfflineOMS,
    OrderIntent,
    OrderState,
    PreTradeRiskGate,
    PreTradeRiskLimits,
    analyze_order_tca,
    verify_oms_audit_chain,
)


def _sample_ashare_intent(cid: str = "A1", symbol: str = "600519", qty: float = 550.0, px: float = 100.0, order_type: str = "VWAP") -> OrderIntent:
    return OrderIntent(
        client_order_id=cid,
        symbol=symbol,
        market="ashare",
        side="BUY",
        quantity=qty,
        arrival_price=px,
        order_type=order_type,
        adv_notional=100_000_000.0,
        signal_timestamp="2026-09-01",
        strategy_tag="test",
        backtest_assumed_bps=8.0,
    )


def test_oms_idempotency_and_hash_chain_tamper_detection(tmp_path: Path) -> None:
    oms = OfflineOMS(audit_dir=tmp_path)
    router = ExecutionRouter()
    router.register("ashare", AShareOfflineEMSAdapter())

    it = _sample_ashare_intent(qty=500.0)
    r1 = oms.submit_intent(it)
    r2 = oms.submit_intent(it)  # duplicate must be strictly idempotent
    assert r1 is r2
    assert r1.state == OrderState.RISK_APPROVED

    oms.route_and_execute("A1", router, {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "trade_date": "2026-09-02"})
    assert r1.state == OrderState.FILLED
    assert r1.filled_qty == 500.0
    assert oms.verify_audit_chain()["valid"] is True

    # Tamper persisted JSONL audit chain
    chain_p = tmp_path / "oms_audit_chain.jsonl"
    lines = chain_p.read_text(encoding="utf8").splitlines()
    obj = json.loads(lines[1])
    obj["payload"]["state"] = "TAMPERED"
    lines[1] = json.dumps(obj, sort_keys=True)
    chain_p.write_text("\n".join(lines) + "\n", encoding="utf8")
    v_bad = verify_oms_audit_chain(chain_p)
    assert v_bad["valid"] is False
    assert any("tamper" in e for e in v_bad["errors"])


def test_oms_cannot_cancel_terminal_order() -> None:
    oms = OfflineOMS(PreTradeRiskGate(PreTradeRiskLimits(kill_switch=True)))
    rec = oms.submit_intent(_sample_ashare_intent("K1"))
    assert rec.state == OrderState.RISK_REJECTED
    assert "kill_switch_active" in rec.reject_reason
    with pytest.raises(ValueError, match="cannot cancel terminal"):
        oms.cancel_order("K1")


def test_pretrade_risk_gate_enforces_notional_nav_adv_and_deviation() -> None:
    gate = PreTradeRiskGate(
        PreTradeRiskLimits(
            portfolio_nav=1_000_000.0,
            max_order_notional=100_000.0,
            max_order_pct_nav=0.10,
            max_daily_turnover_pct=0.20,
            max_adv_participation_ashare=0.01,
            max_limit_deviation_pct=0.05,
        )
    )
    bad = OrderIntent(
        client_order_id="B1",
        symbol="000001",
        market="ashare",
        side="BUY",
        quantity=20_000.0,
        arrival_price=10.0,  # 200k > 100k & > 10% NAV
        order_type="LIMIT_MAKER",
        limit_price=8.0,  # 20% deviation > 5%
        adv_notional=5_000_000.0,  # 4% > 1%
    )
    ok, reasons = gate.check(bad)
    assert ok is False
    assert "max_order_notional_exceeded" in reasons
    assert "max_order_pct_nav_exceeded" in reasons
    assert "max_adv_participation_exceeded" in reasons
    assert "max_limit_deviation_exceeded" in reasons


def test_execution_router_rejects_non_offline_adapter() -> None:
    class FakeLiveAdapter:
        IS_OFFLINE_SIMULATOR = False
        venue_name = "LIVE_DANGER"

        def execute(self, intent: OrderIntent, market_snapshot: dict[str, object]) -> list:
            return []

    router = ExecutionRouter()
    with pytest.raises(PermissionError, match="non-offline"):
        router.register("crypto", FakeLiveAdapter())


def test_ashare_ems_board_lot_star_market_and_limit_bounds() -> None:
    ad = AShareOfflineEMSAdapter()
    # Regular board rounds 550 -> 500
    f_reg = ad.execute(_sample_ashare_intent("R1", symbol="600519", qty=550.0), {"open": 100.0, "close": 100.0, "trade_date": "2026-09-02"})
    assert sum(f.filled_qty for f in f_reg) == 500.0

    # STAR market (688) rounds 550 -> 400
    f_star = ad.execute(_sample_ashare_intent("S1", symbol="688001", qty=550.0), {"open": 100.0, "close": 100.0, "trade_date": "2026-09-02"})
    assert sum(f.filled_qty for f in f_star) == 400.0

    # Limit up rejects BUY
    assert ad.execute(_sample_ashare_intent("LU", symbol="600519", qty=500.0), {"is_limit_up": True}) == []


def test_ashare_ems_stamp_duty_regime_switch() -> None:
    ad = AShareOfflineEMSAdapter()
    sell_it = OrderIntent(client_order_id="SD", symbol="600519", market="ashare", side="SELL", quantity=1000.0, arrival_price=100.0, order_type="OPEN")
    f_old = ad.execute(sell_it, {"open": 100.0, "trade_date": "2023-08-25"})
    f_new = ad.execute(sell_it, {"open": 100.0, "trade_date": "2023-08-28"})
    # Post-cut stamp duty is 5 bps lower -> roughly 50 CNY less on 100k notional
    assert f_old[0].fee_amount - f_new[0].fee_amount > 40.0


def test_crypto_ems_maker_touch_vs_expire() -> None:
    ad = CryptoOfflineEMSAdapter(cost_mult=1.0)
    it = OrderIntent(
        client_order_id="M1",
        symbol="BTCUSDT",
        market="crypto",
        side="BUY",
        quantity=1.0,
        arrival_price=50_000.0,
        order_type="LIMIT_MAKER",
        limit_price=49_950.0,
    )
    assert ad.execute(it, {"bar_high": 50_200.0, "bar_low": 49_980.0}) == []
    fills = ad.execute(it, {"bar_high": 50_100.0, "bar_low": 49_900.0})
    assert len(fills) == 1
    assert fills[0].liquidity_role == "MAKER"
    assert fills[0].fill_price == pytest.approx(49_950.0)


def test_tca_perold_implementation_shortfall_exact_identity() -> None:
    oms = OfflineOMS()
    router = ExecutionRouter()
    router.register("crypto", CryptoOfflineEMSAdapter(cost_mult=1.0))

    # Case 1: filled taker
    it_t = OrderIntent(
        client_order_id="T1",
        symbol="BTCUSDT",
        market="crypto",
        side="BUY",
        quantity=1.0,
        arrival_price=50_000.0,
        order_type="MARKET",
        backtest_assumed_bps=10.5,
    )
    r_t = oms.submit_intent(it_t)
    oms.route_and_execute("T1", router, {})
    tca_t = analyze_order_tca(r_t, mark_close_price=50_250.0)
    assert tca_t["total_is_bps"] == pytest.approx(
        float(tca_t["explicit_fee_bps"]) + float(tca_t["slippage_impact_bps"]) + float(tca_t["opportunity_cost_bps"]),
        abs=1e-12,
    )
    assert tca_t["opportunity_cost_bps"] == 0.0

    # Case 2: expired maker (all cost is opportunity cost)
    it_m = OrderIntent(
        client_order_id="M2",
        symbol="BTCUSDT",
        market="crypto",
        side="BUY",
        quantity=1.0,
        arrival_price=50_000.0,
        order_type="LIMIT_MAKER",
        limit_price=49_900.0,
        backtest_assumed_bps=2.0,
    )
    r_m = oms.submit_intent(it_m)
    oms.route_and_execute("M2", router, {"bar_high": 50_500.0, "bar_low": 50_000.0})
    tca_m = analyze_order_tca(r_m, mark_close_price=50_500.0)
    assert r_m.state == OrderState.EXPIRED
    assert tca_m["explicit_fee_bps"] == 0.0
    assert tca_m["slippage_impact_bps"] == 0.0
    assert tca_m["opportunity_cost_bps"] == pytest.approx(100.0, abs=1e-9)
    assert tca_m["total_is_bps"] == pytest.approx(100.0, abs=1e-9)


def test_cli_v33_exec_tca_help_and_dossier(tmp_path: Path) -> None:
    proc = subprocess.run([sys.executable, "-m", "ts2.cli", "exec-tca-audit", "--help"], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "--replica" in proc.stdout

    paths = DataPaths(experiments_root=tmp_path / "experiments", paper_root=tmp_path / "paper_desk")
    paths.experiments_root.mkdir(parents=True)
    paths.paper_root.mkdir(parents=True)
    with ExperimentRun("ts3_exec_tca_audit_v33", {"track": "execution_oms_ems_tca_3_3"}, paths=paths) as r:
        save_json(
            r.dir / "tests.json",
            {
                "all_oms_chains_valid": True,
                "total_orders_submitted": 1200,
                "maker_0bp_fill_rate": 0.85,
                "effective_hybrid_1x_bps": 3.2,
            },
        )
    dos = collect_executive_dossier(paths=paths)
    assert any("OMS/EMS" in row["module"] for row in dos["cross_track_risk_audit"])


def test_config_lock_unchanged_after_v33_import() -> None:
    snap = build_canonical_config_snapshot()
    assert snap["snapshot_sha256"] == "bec86fb14b9987623e4aa6633f4d08ce7482fd8bae0260612cec6bdd4d1e0352"
