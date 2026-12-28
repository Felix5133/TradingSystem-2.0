"""Offline unit tests for TS 3.0 Stage 5 (v3.4): EventRiskRadar, RiskGuard overlay, OMS gate & portfolio block."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import ts2.risk.event_radar as er_mod
from ts2.equities.portfolio import build_targets
from ts2.execution.oms import (
    OfflineOMS,
    OrderIntent,
    OrderState,
    PreTradeRiskGate,
    PreTradeRiskLimits,
    verify_oms_audit_chain,
)
from ts2.risk.event_radar import (
    DeterministicLexiconEventClassifier,
    EventCategory,
    EventRiskRadar,
    EventRiskSignal,
    EventScope,
    RawAnnouncement,
    RiskEvent,
    build_event_radar_hash_chain,
    verify_event_radar_hash_chain,
    verify_signal_causality,
)
from ts2.risk.guard import apply_hard_risk_guard, replay_guarded_portfolio


def _make_sleeve_history(n: int = 80, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2025-01-01", periods=n)
    return pd.DataFrame(
        {
            "eq_a": rng.normal(0.0005, 0.006, n),
            "crypto_b": rng.normal(0.0008, 0.008, n),
            "carry_c": rng.normal(0.0003, 0.002, n),
        },
        index=idx,
    )


def test_chinese_announcement_classification() -> None:
    clf = DeterministicLexiconEventClassifier()
    cases = [
        ("公司收到证监会立案调查通知书", EventCategory.REGULATORY_INVESTIGATION, True),
        ("公司股票被实施ST退市风险警示", EventCategory.DELISTING_ST_WARNING, True),
        ("归母净资产为负存在资不抵债风险", EventCategory.INSOLVENCY_NEGATIVE_BOOK, True),
        ("业绩大幅亏损且经营现金流为负", EventCategory.CASHFLOW_DISTRESS, False),
        ("前期会计差错更正及财务报告重述", EventCategory.GOVERNANCE_AUDIT_RISK, False),
    ]
    for i, (title, expected_cat, expected_block) in enumerate(cases):
        ev = clf.classify(RawAnnouncement(f"zh_{i}", "2025-03-01", "ashare", "000001", title))
        assert ev.category == expected_cat
        assert ev.hard_block is expected_block
        assert ev.scope == EventScope.SINGLE_ASSET
        assert len(ev.matched_rules) >= 1


def test_english_crypto_announcement_classification() -> None:
    clf = DeterministicLexiconEventClassifier()
    ev_ex = clf.classify(RawAnnouncement("c1", "2025-03-01", "crypto", "FTTUSDT", "Exchange insolvency and halted withdrawals"))
    assert ev_ex.category == EventCategory.EXCHANGE_INSOLVENCY_HACK
    assert ev_ex.hard_block is True

    ev_dp = clf.classify(RawAnnouncement("c2", "2025-03-02", "crypto", "USDC", "Major stablecoin depeg event observed"))
    assert ev_dp.category == EventCategory.STABLECOIN_DEPEG
    assert ev_dp.hard_block is True

    ev_reg = clf.classify(RawAnnouncement("c3", "2025-03-03", "crypto", "XRPUSDT", "SEC sues foundation over unregistered securities"))
    assert ev_reg.category == EventCategory.CRYPTO_REGULATORY_SHOCK
    assert ev_reg.hard_block is False

    ev_sys = clf.classify(RawAnnouncement("c4", "2025-03-04", "crypto", "*", "Market-wide liquidation cascade crash"))
    assert ev_sys.category == EventCategory.LIQUIDITY_CASCADE_CRASH
    assert ev_sys.scope == EventScope.MARKET_SYSTEMIC


def test_negation_and_clearance_guard_prevents_false_positives() -> None:
    clf = DeterministicLexiconEventClassifier()
    anns = [
        RawAnnouncement("n1", "2025-04-01", "ashare", "000002", "关于撤销退市风险警示并摘帽的公告"),
        RawAnnouncement("n2", "2025-04-02", "ashare", "000003", "立案调查结案且无重大违规处罚"),
        RawAnnouncement("n3", "2025-04-03", "crypto", "USDC", "Stablecoin depeg false rumor resolved and re-pegged"),
    ]
    for a in anns:
        ev = clf.classify(a)
        assert ev.category == EventCategory.BENIGN_OR_UNCLASSIFIED
        assert ev.severity == 0.0
        assert ev.hard_block is False
        assert "negation_guard_cleared" in ev.matched_rules


def test_strict_causality_no_same_day_or_future_leakage() -> None:
    radar = EventRiskRadar()
    evs = radar.ingest_announcements(
        [
            RawAnnouncement("e_past", "2025-05-09", "ashare", "000001", "公司被实施ST退市风险警示"),
            RawAnnouncement("e_same", "2025-05-10", "ashare", "000002", "公司收到证监会立案调查通知书"),
            RawAnnouncement("e_future", "2025-05-11", "ashare", "000003", "归母净资产为负资不抵债"),
        ]
    )
    sig_strict = radar.evaluate("2025-05-10", market="ashare", strict_before=True)
    assert "000001" in sig_strict.blocked_symbols
    assert "000002" not in sig_strict.blocked_symbols
    assert "000003" not in sig_strict.blocked_symbols
    assert verify_signal_causality(evs, "2025-05-10", sig_strict, strict_before=True) is True

    sig_incl = radar.evaluate("2025-05-10", market="ashare", strict_before=False)
    assert "000002" in sig_incl.blocked_symbols
    assert "000003" not in sig_incl.blocked_symbols


def test_exponential_half_life_decay_and_lookback_expiry() -> None:
    radar = EventRiskRadar(max_lookback_days=60.0)
    radar.ingest_events(
        [
            RiskEvent(
                event_id="dec_1",
                published_ts="2025-01-01",
                market="ashare",
                symbol="600001",
                sector="",
                category=EventCategory.EARNINGS_SHOCK,
                scope=EventScope.SINGLE_ASSET,
                severity=0.80,
                confidence=1.0,
                half_life_days=10.0,
                hard_block=False,
                matched_rules=("unit",),
                source="unit",
                title="shock",
            )
        ]
    )
    s0 = radar.evaluate("2025-01-02", market="ashare")
    s1 = radar.evaluate("2025-01-11", market="ashare")  # age = 10d = 1 half-life
    s_exp = radar.evaluate("2025-03-05", market="ashare")  # age = 63d > max_lookback_days

    assert s0.asset_weight_multipliers["600001"] < s1.asset_weight_multipliers["600001"] < 1.0
    assert np.isclose(s1.asset_weight_multipliers["600001"], 1.0 - 0.75 * 0.40, atol=1e-6)
    assert "600001" not in s_exp.asset_weight_multipliers
    assert s_exp.active_events_count == 0


def test_idempotency_and_multiplicative_downweight_floor() -> None:
    radar = EventRiskRadar(min_asset_multiplier=0.25)
    ann = RawAnnouncement("dup_1", "2025-02-01", "ashare", "000010", "业绩大幅亏损且经营现金流为负")
    radar.ingest_announcements([ann, ann, ann])
    assert len(radar.events) == 1

    for i in range(5):
        radar.ingest_announcements(
            [RawAnnouncement(f"multi_{i}", "2025-02-01", "ashare", "000011", "业绩大幅亏损且经营现金流为负")]
        )
    sig = radar.evaluate("2025-02-02", market="ashare")
    assert np.isclose(sig.asset_weight_multipliers["000011"], 0.25, atol=1e-9)


def test_pluggable_classifier_seam() -> None:
    class StubClassifier:
        def classify(self, ann: RawAnnouncement) -> RiskEvent:
            return RiskEvent(
                event_id=ann.event_id,
                published_ts=ann.published_ts,
                market=ann.market,
                symbol=ann.symbol,
                sector=ann.sector,
                category=EventCategory.REGULATORY_INVESTIGATION,
                scope=EventScope.SINGLE_ASSET,
                severity=0.90,
                confidence=1.0,
                half_life_days=30.0,
                hard_block=True,
                matched_rules=("stub",),
                source="stub",
                title=ann.title,
            )

    radar = EventRiskRadar(classifier=StubClassifier())
    radar.ingest_announcements([RawAnnouncement("s1", "2025-06-01", "ashare", "300001", "ordinary benign headline")])
    sig = radar.evaluate("2025-06-02", market="ashare")
    assert "300001" in sig.blocked_symbols


def test_risk_guard_backward_compat_and_event_overlay() -> None:
    hist = _make_sleeve_history()
    prop = pd.Series({"eq_a": 0.30, "crypto_b": 0.30, "carry_c": 0.40})

    base_w, base_st = apply_hard_risk_guard(
        hist, prop, equity=1_000_000.0, peak_equity=1_000_000.0, day_start_equity=1_000_000.0, max_sleeve_weight=0.50
    )
    def_w, def_st = apply_hard_risk_guard(
        hist,
        prop,
        equity=1_000_000.0,
        peak_equity=1_000_000.0,
        day_start_equity=1_000_000.0,
        max_sleeve_weight=0.50,
        event_risk_multiplier=1.0,
    )
    pd.testing.assert_series_equal(base_w, def_w)
    assert def_st["event_risk_multiplier"] == 1.0

    # Half overlay scales gross/vol/cvar/stress cleanly by 0.5
    half_w, half_st = apply_hard_risk_guard(
        hist,
        prop,
        equity=1_000_000.0,
        peak_equity=1_000_000.0,
        day_start_equity=1_000_000.0,
        max_sleeve_weight=0.50,
        event_risk_multiplier=0.5,
    )
    assert "event_risk_overlay" in half_st["reasons"]
    pd.testing.assert_series_equal(half_w, base_w * 0.5)
    assert np.isclose(half_st["gross"], base_st["gross"] * 0.5)
    assert np.isclose(half_st["annual_vol"], base_st["annual_vol"] * 0.5)
    assert np.isclose(half_st["cvar"], base_st["cvar"] * 0.5)
    assert np.isclose(half_st["stress"], base_st["stress"] * 0.5)

    # Zero overlay triggers circuit break
    cb_w, cb_st = apply_hard_risk_guard(
        hist, prop, equity=1_000_000.0, peak_equity=1_000_000.0, day_start_equity=1_000_000.0, event_risk_multiplier=0.0
    )
    assert float(cb_w.sum()) == 0.0
    assert "event_circuit_break" in cb_st["reasons"]

    # Invalid multipliers rejected
    for bad in (-0.1, 1.5, float("nan")):
        bw, bst = apply_hard_risk_guard(
            hist, prop, equity=1_000_000.0, peak_equity=1_000_000.0, day_start_equity=1_000_000.0, event_risk_multiplier=bad
        )
        assert float(bw.sum()) == 0.0
        assert "invalid_input" in bst["reasons"]

    # Per-sleeve cap zeroes only the targeted sleeve
    sl_w, sl_st = apply_hard_risk_guard(
        hist,
        prop,
        equity=1_000_000.0,
        peak_equity=1_000_000.0,
        day_start_equity=1_000_000.0,
        max_sleeve_weight=0.50,
        sleeve_event_multipliers={"crypto_b": 0.0},
    )
    assert "event_sleeve_cap" in sl_st["reasons"]
    assert sl_w["crypto_b"] == 0.0
    assert sl_w["eq_a"] > 0.0


def test_replay_guarded_portfolio_with_event_multipliers() -> None:
    hist = _make_sleeve_history(n=90, seed=7)
    ev_m = pd.Series(1.0, index=hist.index)
    ev_m.iloc[50:60] = 0.0

    led, w_df = replay_guarded_portfolio(
        hist,
        method="risk_parity",
        lookback=40,
        rebalance_every=10,
        event_risk_multipliers=ev_m,
    )
    assert float(w_df.iloc[50:60].sum(axis=1).max()) == 0.0
    assert led["guard_reasons"].iloc[50:60].str.contains("event_circuit_break", regex=False).all()
    assert (led["equity"] > 0.0).all()
    rebuilt = 1_000_000.0 * (1.0 + led["returns"]).cumprod()
    assert np.allclose(led["equity"].to_numpy(), rebuilt.to_numpy(), rtol=1e-9, atol=1e-6)


def test_oms_event_gate_blocks_buys_allows_sell_exits(tmp_path) -> None:
    sig_blk = EventRiskSignal(
        as_of_ts="2025-07-01",
        market="ashare",
        blocked_symbols=frozenset({"000001"}),
        asset_weight_multipliers={"000001": 0.0, "000002": 0.40},
        sector_multipliers={},
        portfolio_risk_multiplier=1.0,
        systemic_alert_level="NORMAL",
        active_events_count=2,
        active_event_ids=("e1", "e2"),
    )
    sig_cb = EventRiskSignal(
        as_of_ts="2025-07-02",
        market="crypto",
        blocked_symbols=frozenset(),
        asset_weight_multipliers={},
        sector_multipliers={},
        portfolio_risk_multiplier=0.0,
        systemic_alert_level="CIRCUIT_BREAK",
        active_events_count=1,
        active_event_ids=("cb1",),
    )

    gate = PreTradeRiskGate(PreTradeRiskLimits(portfolio_nav=10_000_000.0, max_order_notional=1_000_000.0, max_order_pct_nav=0.10))
    oms = OfflineOMS(gate, audit_dir=tmp_path / "oms")

    r_blk_buy = oms.submit_intent(OrderIntent("o1", "000001", "ashare", "BUY", 1000, 10.0), event_signal=sig_blk)
    r_blk_sell = oms.submit_intent(OrderIntent("o2", "000001", "ashare", "SELL", 1000, 10.0), event_signal=sig_blk)
    r_dw_over = oms.submit_intent(OrderIntent("o3", "000002", "ashare", "BUY", 60_000, 10.0), event_signal=sig_blk)  # 600k > 400k cap
    r_dw_ok = oms.submit_intent(OrderIntent("o4", "000002", "ashare", "BUY", 30_000, 10.0), event_signal=sig_blk)  # 300k <= 400k cap
    r_cb_buy = oms.submit_intent(OrderIntent("o5", "BTCUSDT", "crypto", "BUY", 1.0, 50_000.0), event_signal=sig_cb)
    r_cb_sell = oms.submit_intent(OrderIntent("o6", "BTCUSDT", "crypto", "SELL", 1.0, 50_000.0), event_signal=sig_cb)

    assert r_blk_buy.state == OrderState.RISK_REJECTED and "event_symbol_blocked" in r_blk_buy.reject_reason
    assert r_blk_sell.state == OrderState.RISK_APPROVED
    assert r_dw_over.state == OrderState.RISK_REJECTED and "event_scaled_limit_exceeded" in r_dw_over.reject_reason
    assert r_dw_ok.state == OrderState.RISK_APPROVED
    assert r_cb_buy.state == OrderState.RISK_REJECTED and "event_systemic_circuit_break" in r_cb_buy.reject_reason
    assert r_cb_sell.state == OrderState.RISK_APPROVED

    chain_res = verify_oms_audit_chain(tmp_path / "oms" / "oms_audit_chain.jsonl")
    assert chain_res["valid"] is True
    assert chain_res["entries"] == 12


def test_build_targets_event_blocked_exits_held_positions() -> None:
    d1 = pd.Timestamp("2025-01-31")
    d2 = pd.Timestamp("2025-02-28")
    rows = []
    for dt in (d1, d2):
        for i in range(40):
            ind = f"IND_{i % 4}"
            rows.append(
                dict(
                    date=dt,
                    band="50-100",
                    code=f"{i:06d}",
                    industry=ind,
                    score=1.0 - i * 0.01,
                    ivol_clean=0.02,
                    max_gap_20d=0.01,
                )
            )
    sample = pd.DataFrame(rows)
    dates = pd.DatetimeIndex([d1, d2])
    base = build_targets(sample, "score", dates, industry_neutral=True, target_n=20, entry_gap_exclude_fraction=0.0)
    held_top = sorted(base[d1].keys())[0]
    ev_plan = build_targets(
        sample,
        "score",
        dates,
        industry_neutral=True,
        target_n=20,
        entry_gap_exclude_fraction=0.0,
        event_blocked_by_date={d2: {held_top}},
    )
    assert held_top in base[d1]
    assert held_top not in ev_plan[d2]
    assert np.isclose(sum(ev_plan[d2].values()), 1.0)


def test_event_radar_hash_chain_and_offline_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    radar = EventRiskRadar()
    radar.ingest_announcements([RawAnnouncement("hc1", "2025-01-01", "crypto", "*", "Market-wide liquidation cascade crash")])
    sigs = [radar.evaluate("2025-01-02", market="crypto"), radar.evaluate("2025-01-05", market="crypto")]
    chain = build_event_radar_hash_chain(sigs)
    assert verify_event_radar_hash_chain(chain)["valid"] is True

    tampered = [dict(chain[0]), dict(chain[1])]
    tampered[0]["portfolio_risk_multiplier"] = 0.999999
    assert verify_event_radar_hash_chain(tampered)["valid"] is False

    monkeypatch.setattr(er_mod, "DEPLOYABLE", True)
    with pytest.raises(PermissionError):
        EventRiskRadar()
