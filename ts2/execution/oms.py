"""Strictly offline Order Management System (OMS) with pre-trade hard risk gate & SHA256 audit chain.

Safety invariants:
- Hard-locks `DEPLOYABLE is False and HOLDOUT_PROMOTED is False` at construction and risk-check time.
- Strictly idempotent on `client_order_id`.
- Every lifecycle transition appends a SHA256 hash-chained JSON record (`prev_sha256 -> entry_sha256`).
- Zero live broker/exchange keys, zero signing, zero outbound network I/O.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

from ..config import DEPLOYABLE, HOLDOUT_PROMOTED

GENESIS_HASH = "0" * 64


class OrderState(str, Enum):
    NEW = "NEW"
    RISK_APPROVED = "RISK_APPROVED"
    RISK_REJECTED = "RISK_REJECTED"
    ROUTED = "ROUTED"
    PARTIAL_FILLED = "PARTIAL_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    EXPIRED = "EXPIRED"


_TERMINAL_STATES = frozenset(
    {OrderState.RISK_REJECTED, OrderState.FILLED, OrderState.CANCELLED, OrderState.EXPIRED}
)

_ALLOWED_TRANSITIONS: dict[OrderState, frozenset[OrderState]] = {
    OrderState.NEW: frozenset({OrderState.RISK_APPROVED, OrderState.RISK_REJECTED, OrderState.CANCELLED}),
    OrderState.RISK_APPROVED: frozenset({OrderState.ROUTED, OrderState.CANCELLED}),
    OrderState.ROUTED: frozenset({OrderState.FILLED, OrderState.PARTIAL_FILLED, OrderState.EXPIRED, OrderState.CANCELLED}),
    OrderState.PARTIAL_FILLED: frozenset({OrderState.FILLED, OrderState.PARTIAL_FILLED, OrderState.EXPIRED, OrderState.CANCELLED}),
    OrderState.RISK_REJECTED: frozenset(),
    OrderState.FILLED: frozenset(),
    OrderState.CANCELLED: frozenset(),
    OrderState.EXPIRED: frozenset(),
}


def _assert_offline_only() -> None:
    if DEPLOYABLE is not False or HOLDOUT_PROMOTED is not False:
        raise PermissionError("offline execution safety invariants violated (DEPLOYABLE/HOLDOUT_PROMOTED must be False)")


@dataclass(frozen=True)
class OrderIntent:
    client_order_id: str
    symbol: str
    market: str  # "ashare" | "crypto"
    side: str  # "BUY" | "SELL"
    quantity: float
    arrival_price: float
    order_type: str = "MARKET"  # "MARKET" | "LIMIT_MAKER" | "TWAP" | "VWAP"
    limit_price: float | None = None
    adv_notional: float = 0.0
    signal_timestamp: str = ""
    strategy_tag: str = ""
    backtest_assumed_bps: float = 0.0


@dataclass(frozen=True)
class FillEvent:
    fill_id: str
    client_order_id: str
    symbol: str
    side: str
    filled_qty: float
    fill_price: float
    fee_amount: float
    liquidity_role: str  # "MAKER" | "TAKER"
    fill_timestamp: str
    venue: str


@dataclass
class OrderRecord:
    intent: OrderIntent
    state: OrderState = OrderState.NEW
    filled_qty: float = 0.0
    avg_fill_price: float = 0.0
    total_fee: float = 0.0
    reject_reason: str = ""
    fills: list[FillEvent] = field(default_factory=list)


@dataclass(frozen=True)
class PreTradeRiskLimits:
    kill_switch: bool = False
    portfolio_nav: float = 20_000_000.0
    max_order_notional: float = 5_000_000.0
    max_order_pct_nav: float = 0.15
    max_daily_turnover_pct: float = 1.50
    max_adv_participation_ashare: float = 0.015
    max_adv_participation_crypto: float = 0.05
    max_limit_deviation_pct: float = 0.10
    block_sells_on_event_circuit_break: bool = False


class PreTradeRiskGate:
    """Deterministic pre-trade hard risk gate invoked on every OMS order intent."""

    def __init__(self, limits: PreTradeRiskLimits | None = None, *, event_signal: Any | None = None) -> None:
        _assert_offline_only()
        self.limits = limits or PreTradeRiskLimits()
        self.event_signal = event_signal

    def set_event_signal(self, event_signal: Any | None) -> None:
        _assert_offline_only()
        self.event_signal = event_signal

    def check(
        self,
        intent: OrderIntent,
        *,
        daily_notional_used: float = 0.0,
        event_signal: Any | None = None,
    ) -> tuple[bool, list[str]]:
        _assert_offline_only()
        reasons: list[str] = []
        lim = self.limits
        sig = event_signal if event_signal is not None else self.event_signal

        if lim.kill_switch:
            reasons.append("kill_switch_active")
        if intent.market not in ("ashare", "crypto"):
            reasons.append(f"unsupported_market:{intent.market}")
        if intent.side not in ("BUY", "SELL"):
            reasons.append(f"invalid_side:{intent.side}")
        if intent.order_type not in ("MARKET", "LIMIT_MAKER", "TWAP", "VWAP"):
            reasons.append(f"invalid_order_type:{intent.order_type}")
        if intent.quantity <= 0.0 or not (intent.quantity < float("inf")):
            reasons.append("invalid_quantity")
        if intent.arrival_price <= 0.0 or not (intent.arrival_price < float("inf")):
            reasons.append("invalid_arrival_price")
        if reasons:
            return False, reasons

        notional = float(intent.quantity * intent.arrival_price)
        if sig is not None:
            sys_mult = float(getattr(sig, "portfolio_risk_multiplier", 1.0))
            alert_lvl = str(getattr(sig, "systemic_alert_level", "NORMAL"))
            blocked_syms = getattr(sig, "blocked_symbols", frozenset())
            asset_mults = getattr(sig, "asset_weight_multipliers", {})

            if sys_mult <= 1e-12 or alert_lvl == "CIRCUIT_BREAK":
                if intent.side == "BUY" or lim.block_sells_on_event_circuit_break:
                    reasons.append("event_systemic_circuit_break")
            if intent.side == "BUY" and intent.symbol in blocked_syms:
                reasons.append("event_symbol_blocked")
            elif intent.side == "BUY":
                a_mult = float(asset_mults.get(intent.symbol, 1.0))
                eff_mult = max(0.0, min(1.0, a_mult * max(0.0, min(1.0, sys_mult))))
                if 0.0 < eff_mult < 1.0 - 1e-12:
                    if notional > lim.max_order_notional * eff_mult:
                        reasons.append("event_scaled_limit_exceeded")
                    elif lim.portfolio_nav > 0.0 and (notional / lim.portfolio_nav > lim.max_order_pct_nav * eff_mult):
                        reasons.append("event_scaled_limit_exceeded")

        if notional > lim.max_order_notional:
            reasons.append("max_order_notional_exceeded")
        if lim.portfolio_nav > 0.0:
            if notional / lim.portfolio_nav > lim.max_order_pct_nav:
                reasons.append("max_order_pct_nav_exceeded")
            if (daily_notional_used + notional) / lim.portfolio_nav > lim.max_daily_turnover_pct:
                reasons.append("max_daily_turnover_pct_exceeded")

        if intent.adv_notional > 0.0:
            cap = lim.max_adv_participation_ashare if intent.market == "ashare" else lim.max_adv_participation_crypto
            if notional / intent.adv_notional > cap:
                reasons.append("max_adv_participation_exceeded")

        if intent.order_type == "LIMIT_MAKER":
            if intent.limit_price is None or intent.limit_price <= 0.0:
                reasons.append("missing_limit_price")
            else:
                dev = abs(intent.limit_price / intent.arrival_price - 1.0)
                if dev > lim.max_limit_deviation_pct:
                    reasons.append("max_limit_deviation_exceeded")

        return (len(reasons) == 0), reasons


def _hash_entry(payload_without_digest: dict[str, Any]) -> str:
    canon = json.dumps(payload_without_digest, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return sha256(canon.encode("utf8")).hexdigest()


def verify_oms_audit_chain(source: Path | list[dict[str, Any]]) -> dict[str, object]:
    """Independently verify SHA256 integrity and monotonic sequencing of an OMS audit chain."""
    if isinstance(source, Path):
        if not source.exists():
            return {"valid": False, "entries": 0, "errors": [f"missing audit chain: {source}"]}
        raw_lines = [ln.strip() for ln in source.read_text(encoding="utf8").splitlines() if ln.strip()]
        entries = [json.loads(ln) for ln in raw_lines]
    else:
        entries = list(source)

    errors: list[str] = []
    prev_hash = GENESIS_HASH
    for idx, rec in enumerate(entries):
        if int(rec.get("seq", -1)) != idx:
            errors.append(f"seq mismatch at index {idx}: got {rec.get('seq')}")
        if str(rec.get("prev_sha256", "")) != prev_hash:
            errors.append(f"prev_sha256 broken at seq {idx}")
        body = {k: v for k, v in rec.items() if k != "entry_sha256"}
        expected = _hash_entry(body)
        actual = str(rec.get("entry_sha256", ""))
        if actual != expected:
            errors.append(f"entry_sha256 tamper detected at seq {idx}")
        prev_hash = actual

    return {
        "valid": len(errors) == 0,
        "entries": len(entries),
        "head_sha256": prev_hash,
        "errors": errors,
    }


class OfflineOMS:
    """Strictly offline OMS tracking order state machine, idempotency, risk gating & hash-chained audit."""

    def __init__(
        self,
        risk_gate: PreTradeRiskGate | None = None,
        *,
        audit_dir: Path | None = None,
    ) -> None:
        _assert_offline_only()
        self.risk_gate = risk_gate or PreTradeRiskGate()
        self.orders: dict[str, OrderRecord] = {}
        self.audit_entries: list[dict[str, Any]] = []
        self._daily_notional_used: dict[str, float] = {}
        self._prev_hash = GENESIS_HASH
        self.audit_path: Path | None = None
        if audit_dir is not None:
            audit_dir.mkdir(parents=True, exist_ok=True)
            self.audit_path = audit_dir / "oms_audit_chain.jsonl"
            self.audit_path.write_text("", encoding="utf8")

    def _append_event(self, event: str, client_order_id: str, payload: dict[str, Any]) -> None:
        body: dict[str, Any] = {
            "seq": len(self.audit_entries),
            "event": event,
            "client_order_id": client_order_id,
            "payload": payload,
            "prev_sha256": self._prev_hash,
        }
        digest = _hash_entry(body)
        entry = {**body, "entry_sha256": digest}
        self._prev_hash = digest
        self.audit_entries.append(entry)
        if self.audit_path is not None:
            with self.audit_path.open("a", encoding="utf8") as fh:
                fh.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")

    def _transition(self, record: OrderRecord, target: OrderState) -> None:
        allowed = _ALLOWED_TRANSITIONS[record.state]
        if target not in allowed:
            raise ValueError(f"illegal OMS transition {record.state.value} -> {target.value} for {record.intent.client_order_id}")
        record.state = target

    def submit_intent(self, intent: OrderIntent, *, event_signal: Any | None = None) -> OrderRecord:
        _assert_offline_only()
        cid = intent.client_order_id
        if cid in self.orders:
            # Strict idempotency: duplicate submission returns existing record untouched
            return self.orders[cid]

        day_key = (intent.signal_timestamp[:10] if intent.signal_timestamp else "default") + f":{intent.market}"
        used = self._daily_notional_used.get(day_key, 0.0)
        rec = OrderRecord(intent=intent, state=OrderState.NEW)
        self.orders[cid] = rec
        self._append_event("SUBMIT", cid, {"intent": asdict(intent), "state": rec.state.value})

        sig = event_signal if event_signal is not None else getattr(self.risk_gate, "event_signal", None)
        event_alert_level = str(getattr(sig, "systemic_alert_level", "NORMAL")) if sig is not None else "NONE"
        approved, reasons = self.risk_gate.check(intent, daily_notional_used=used, event_signal=event_signal)
        if approved:
            self._transition(rec, OrderState.RISK_APPROVED)
            self._daily_notional_used[day_key] = used + float(intent.quantity * intent.arrival_price)
            self._append_event("RISK_APPROVED", cid, {"state": rec.state.value, "event_alert_level": event_alert_level})
        else:
            rec.reject_reason = ";".join(reasons)
            self._transition(rec, OrderState.RISK_REJECTED)
            self._append_event(
                "RISK_REJECTED",
                cid,
                {"state": rec.state.value, "reasons": reasons, "event_alert_level": event_alert_level},
            )
        return rec

    def route_and_execute(
        self,
        client_order_id: str,
        router: Any,
        market_snapshot: dict[str, object],
    ) -> OrderRecord:
        _assert_offline_only()
        if client_order_id not in self.orders:
            raise KeyError(f"unknown client_order_id: {client_order_id}")
        rec = self.orders[client_order_id]
        if rec.state != OrderState.RISK_APPROVED:
            raise ValueError(f"cannot route order in state {rec.state.value}: {client_order_id}")

        self._transition(rec, OrderState.ROUTED)
        self._append_event("ROUTED", client_order_id, {"market": rec.intent.market, "order_type": rec.intent.order_type})

        fills: list[FillEvent] = list(router.route(rec.intent, market_snapshot))
        if not fills:
            self._transition(rec, OrderState.EXPIRED)
            self._append_event("EXPIRED", client_order_id, {"reason": "no_fill"})
            return rec

        tot_qty = 0.0
        tot_notional = 0.0
        tot_fee = 0.0
        for f in fills:
            if f.filled_qty <= 0.0 or f.fill_price <= 0.0 or f.fee_amount < 0.0:
                raise ValueError(f"invalid FillEvent payload for {client_order_id}")
            tot_qty += float(f.filled_qty)
            tot_notional += float(f.filled_qty * f.fill_price)
            tot_fee += float(f.fee_amount)
            rec.fills.append(f)

        rec.filled_qty = tot_qty
        rec.avg_fill_price = tot_notional / tot_qty if tot_qty > 0.0 else 0.0
        rec.total_fee = tot_fee
        if tot_qty >= rec.intent.quantity * (1.0 - 1e-6):
            self._transition(rec, OrderState.FILLED)
        else:
            self._transition(rec, OrderState.PARTIAL_FILLED)

        self._append_event(
            rec.state.value,
            client_order_id,
            {
                "fills_count": len(fills),
                "filled_qty": rec.filled_qty,
                "avg_fill_price": rec.avg_fill_price,
                "total_fee": rec.total_fee,
            },
        )
        return rec

    def cancel_order(self, client_order_id: str, reason: str = "manual_cancel") -> OrderRecord:
        if client_order_id not in self.orders:
            raise KeyError(f"unknown client_order_id: {client_order_id}")
        rec = self.orders[client_order_id]
        if rec.state in _TERMINAL_STATES:
            raise ValueError(f"cannot cancel terminal order {client_order_id} in state {rec.state.value}")
        self._transition(rec, OrderState.CANCELLED)
        self._append_event("CANCELLED", client_order_id, {"reason": reason})
        return rec

    def verify_audit_chain(self) -> dict[str, object]:
        return verify_oms_audit_chain(self.audit_entries)

    def reset_daily_counters(self) -> None:
        self._daily_notional_used.clear()
