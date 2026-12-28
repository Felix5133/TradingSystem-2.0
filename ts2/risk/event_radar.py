"""Strictly offline, zero-lookahead announcement & event risk radar (`ts2.risk.event_radar`).

Safety invariants:
- Hard-locks `DEPLOYABLE is False and HOLDOUT_PROMOTED is False`.
- Zero live broker/exchange keys, zero outbound network I/O, zero future-event leakage.
- Pluggable `EventClassifier` protocol with a deterministic bilingual lexicon + negation/clearance guard baseline.
- Exact exponential half-life decay across single-asset, sector, and market-systemic scopes.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
import json
from math import isfinite
from typing import Iterable, Protocol

import pandas as pd

from ..config import DEPLOYABLE, HOLDOUT_PROMOTED

GENESIS_HASH = "0" * 64


def _assert_offline_only() -> None:
    if DEPLOYABLE is not False or HOLDOUT_PROMOTED is not False:
        raise PermissionError(
            "offline event radar safety invariants violated (DEPLOYABLE/HOLDOUT_PROMOTED must be False)"
        )


def _norm_utc_ts(value: str | pd.Timestamp) -> pd.Timestamp:
    """Normalize a timestamp string or Timestamp into a tz-naive UTC pandas Timestamp."""
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError(f"invalid timestamp for event radar: {value!r}")
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


def _fmt_ts(ts: pd.Timestamp) -> str:
    norm = _norm_utc_ts(ts)
    if norm.hour == 0 and norm.minute == 0 and norm.second == 0 and norm.microsecond == 0:
        return norm.strftime("%Y-%m-%d")
    return norm.strftime("%Y-%m-%dT%H:%M:%S")


class EventScope(str, Enum):
    SINGLE_ASSET = "SINGLE_ASSET"
    SECTOR = "SECTOR"
    MARKET_SYSTEMIC = "MARKET_SYSTEMIC"


class EventCategory(str, Enum):
    REGULATORY_INVESTIGATION = "REGULATORY_INVESTIGATION"
    DELISTING_ST_WARNING = "DELISTING_ST_WARNING"
    INSOLVENCY_NEGATIVE_BOOK = "INSOLVENCY_NEGATIVE_BOOK"
    EARNINGS_SHOCK = "EARNINGS_SHOCK"
    CASHFLOW_DISTRESS = "CASHFLOW_DISTRESS"
    GOVERNANCE_AUDIT_RISK = "GOVERNANCE_AUDIT_RISK"
    EXCHANGE_INSOLVENCY_HACK = "EXCHANGE_INSOLVENCY_HACK"
    STABLECOIN_DEPEG = "STABLECOIN_DEPEG"
    CRYPTO_REGULATORY_SHOCK = "CRYPTO_REGULATORY_SHOCK"
    LIQUIDITY_CASCADE_CRASH = "LIQUIDITY_CASCADE_CRASH"
    BENIGN_OR_UNCLASSIFIED = "BENIGN_OR_UNCLASSIFIED"


@dataclass(frozen=True)
class RawAnnouncement:
    event_id: str
    published_ts: str
    market: str  # "ashare" | "crypto" | "cross"
    symbol: str  # "*" for market-wide systemic events
    title: str
    body: str = ""
    source: str = "offline_feed"
    sector: str = ""
    metadata: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class RiskEvent:
    event_id: str
    published_ts: str
    market: str
    symbol: str
    sector: str
    category: EventCategory
    scope: EventScope
    severity: float
    confidence: float
    half_life_days: float
    hard_block: bool
    matched_rules: tuple[str, ...]
    source: str
    title: str


@dataclass(frozen=True)
class EventRiskSignal:
    as_of_ts: str
    market: str
    blocked_symbols: frozenset[str]
    asset_weight_multipliers: dict[str, float]
    sector_multipliers: dict[str, float]
    portfolio_risk_multiplier: float
    systemic_alert_level: str  # "NORMAL" | "ELEVATED" | "SEVERE" | "CIRCUIT_BREAK"
    active_events_count: int
    active_event_ids: tuple[str, ...]


class EventClassifier(Protocol):
    def classify(self, ann: RawAnnouncement) -> RiskEvent: ...


@dataclass(frozen=True)
class _LexiconRule:
    name: str
    category: EventCategory
    keywords: tuple[str, ...]
    severity: float
    confidence: float
    half_life_days: float
    hard_block: bool
    force_systemic: bool = False


# Negation / clearance guard patterns preventing false positives on positive resolutions
_NEGATION_CLEARANCE_PATTERNS: tuple[str, ...] = (
    "撤销退市风险警示",
    "撤销其他风险警示",
    "摘帽",
    "不构成重大违法",
    "立案调查结案",
    "结案通知",
    "无重大违规",
    "解除风险警示",
    "终止退市风险",
    "false rumor",
    "resolved",
    "re-pegged",
    "repegged",
    "cleared of wrongdoing",
    "no material violation",
    "case dismissed",
)

# Ordered from highest to lowest severity for deterministic classification
_LEXICON_RULES: tuple[_LexiconRule, ...] = (
    _LexiconRule(
        name="zh_delisting_st",
        category=EventCategory.DELISTING_ST_WARNING,
        keywords=("退市风险警示", "实施st", "实施*st", "被实施st", "终止上市", "面值退市", "退市整理"),
        severity=0.95,
        confidence=0.95,
        half_life_days=60.0,
        hard_block=True,
    ),
    _LexiconRule(
        name="zh_regulatory_investigation",
        category=EventCategory.REGULATORY_INVESTIGATION,
        keywords=("立案调查", "证监会立案", "财务造假", "行政处罚事先告知书", "重大违法强制退市", "信披违法"),
        severity=0.90,
        confidence=0.92,
        half_life_days=45.0,
        hard_block=True,
    ),
    _LexiconRule(
        name="zh_insolvency_neg_book",
        category=EventCategory.INSOLVENCY_NEGATIVE_BOOK,
        keywords=("净资产为负", "资不抵债", "破产重整", "破产清算", "重大债务违约", "无法清偿到期债务"),
        severity=0.95,
        confidence=0.95,
        half_life_days=60.0,
        hard_block=True,
    ),
    _LexiconRule(
        name="en_exchange_insolvency_hack",
        category=EventCategory.EXCHANGE_INSOLVENCY_HACK,
        keywords=("exchange insolvency", "halted withdrawals", "bankruptcy filing", "chapter 11", "major hack", "protocol exploit", "insolvent exchange", "funds drained"),
        severity=0.95,
        confidence=0.90,
        half_life_days=30.0,
        hard_block=True,
    ),
    _LexiconRule(
        name="en_stablecoin_depeg",
        category=EventCategory.STABLECOIN_DEPEG,
        keywords=("stablecoin depeg", "depegged", "lost its peg", "usdc depeg", "usdt depeg", "ust collapse", "de-peg"),
        severity=0.92,
        confidence=0.90,
        half_life_days=20.0,
        hard_block=True,
    ),
    _LexiconRule(
        name="en_crypto_regulatory_shock",
        category=EventCategory.CRYPTO_REGULATORY_SHOCK,
        keywords=("sec sues", "sec lawsuit", "cftc charges", "doj indictment", "wells notice", "unregistered securities", "exchange ban"),
        severity=0.72,
        confidence=0.85,
        half_life_days=25.0,
        hard_block=False,
    ),
    _LexiconRule(
        name="en_liquidity_cascade",
        category=EventCategory.LIQUIDITY_CASCADE_CRASH,
        keywords=("liquidation cascade", "extreme negative funding", "deleveraging shock", "flash crash", "adl triggered", "market-wide crash", "连环清算", "极端负费率"),
        severity=0.70,
        confidence=0.90,
        half_life_days=6.0,
        hard_block=False,
        force_systemic=True,
    ),
    _LexiconRule(
        name="zh_governance_audit",
        category=EventCategory.GOVERNANCE_AUDIT_RISK,
        keywords=("无法表示意见", "否定意见", "保留意见", "实控人被留置", "实际控制人被逮捕", "会计差错更正", "财务报告重述"),
        severity=0.68,
        confidence=0.88,
        half_life_days=40.0,
        hard_block=False,
    ),
    _LexiconRule(
        name="zh_cashflow_distress",
        category=EventCategory.CASHFLOW_DISTRESS,
        keywords=("经营现金流为负", "双负", "现金流枯竭", "亏损且经营活动现金流", "业绩大幅亏损且经营现金流"),
        severity=0.62,
        confidence=0.85,
        half_life_days=30.0,
        hard_block=False,
    ),
    _LexiconRule(
        name="zh_earnings_shock",
        category=EventCategory.EARNINGS_SHOCK,
        keywords=("业绩大幅预亏", "重大亏损", "业绩变脸", "首次转亏", "大幅下修业绩", "计提大额减值"),
        severity=0.55,
        confidence=0.82,
        half_life_days=25.0,
        hard_block=False,
    ),
    _LexiconRule(
        name="zh_systemic_earnings_wave",
        category=EventCategory.LIQUIDITY_CASCADE_CRASH,
        keywords=("系统性暴雷广度激增", "全市场风险警示占比激增"),
        severity=0.45,
        confidence=0.85,
        half_life_days=10.0,
        hard_block=False,
        force_systemic=True,
    ),
)


class DeterministicLexiconEventClassifier:
    """Offline bilingual lexicon classifier with negation/clearance anti-false-positive guard."""

    def classify(self, ann: RawAnnouncement) -> RiskEvent:
        _assert_offline_only()
        text_raw = f"{ann.title} {ann.body}".strip()
        text_lc = text_raw.lower()
        norm_ts = _fmt_ts(_norm_utc_ts(ann.published_ts))

        # Clearance / negation guard first
        for pat in _NEGATION_CLEARANCE_PATTERNS:
            if pat in text_lc:
                scope = EventScope.MARKET_SYSTEMIC if ann.symbol == "*" else (
                    EventScope.SECTOR if ann.sector and not ann.symbol else EventScope.SINGLE_ASSET
                )
                return RiskEvent(
                    event_id=ann.event_id,
                    published_ts=norm_ts,
                    market=ann.market,
                    symbol=ann.symbol,
                    sector=ann.sector,
                    category=EventCategory.BENIGN_OR_UNCLASSIFIED,
                    scope=scope,
                    severity=0.0,
                    confidence=1.0,
                    half_life_days=1.0,
                    hard_block=False,
                    matched_rules=("negation_guard_cleared", pat),
                    source=ann.source,
                    title=ann.title,
                )

        matched: list[str] = []
        best_rule: _LexiconRule | None = None
        for rule in _LEXICON_RULES:
            hits = [kw for kw in rule.keywords if kw in text_lc]
            if hits:
                matched.extend(f"{rule.name}:{kw}" for kw in hits)
                if best_rule is None or (rule.severity > best_rule.severity) or (
                    rule.severity == best_rule.severity and rule.hard_block and not best_rule.hard_block
                ):
                    best_rule = rule

        if best_rule is None:
            scope = EventScope.MARKET_SYSTEMIC if ann.symbol == "*" else (
                EventScope.SECTOR if ann.sector and not ann.symbol else EventScope.SINGLE_ASSET
            )
            return RiskEvent(
                event_id=ann.event_id,
                published_ts=norm_ts,
                market=ann.market,
                symbol=ann.symbol,
                sector=ann.sector,
                category=EventCategory.BENIGN_OR_UNCLASSIFIED,
                scope=scope,
                severity=0.0,
                confidence=1.0,
                half_life_days=1.0,
                hard_block=False,
                matched_rules=(),
                source=ann.source,
                title=ann.title,
            )

        if ann.symbol == "*" or best_rule.force_systemic:
            scope = EventScope.MARKET_SYSTEMIC
        elif ann.sector and ann.symbol.startswith("SECTOR:"):
            scope = EventScope.SECTOR
        else:
            scope = EventScope.SINGLE_ASSET

        return RiskEvent(
            event_id=ann.event_id,
            published_ts=norm_ts,
            market=ann.market,
            symbol=ann.symbol,
            sector=ann.sector,
            category=best_rule.category,
            scope=scope,
            severity=float(best_rule.severity),
            confidence=float(best_rule.confidence),
            half_life_days=float(best_rule.half_life_days),
            hard_block=bool(best_rule.hard_block),
            matched_rules=tuple(sorted(set(matched))),
            source=ann.source,
            title=ann.title,
        )


def _alert_level_from_mult(mult: float, *, circuit_break: bool) -> str:
    if circuit_break or mult < 0.35:
        return "CIRCUIT_BREAK"
    if mult < 0.70:
        return "SEVERE"
    if mult < 0.90:
        return "ELEVATED"
    return "NORMAL"


def _hash_payload(payload_without_digest: dict[str, object]) -> str:
    canon = json.dumps(payload_without_digest, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return sha256(canon.encode("utf8")).hexdigest()


class EventRiskRadar:
    """Strictly causal exponential-decay event risk radar producing read-only overlay signals."""

    def __init__(
        self,
        classifier: EventClassifier | None = None,
        *,
        block_severity_threshold: float = 0.50,
        asset_downweight_alpha: float = 0.75,
        min_asset_multiplier: float = 0.25,
        systemic_alpha: float = 0.85,
        min_portfolio_multiplier: float = 0.25,
        circuit_break_threshold: float = 0.85,
        max_lookback_days: float = 120.0,
    ) -> None:
        _assert_offline_only()
        if not (0.0 <= block_severity_threshold <= 1.0):
            raise ValueError("block_severity_threshold must be in [0, 1]")
        if not (0.0 <= min_asset_multiplier <= 1.0 and 0.0 <= min_portfolio_multiplier <= 1.0):
            raise ValueError("minimum multipliers must be in [0, 1]")
        if max_lookback_days <= 0.0:
            raise ValueError("max_lookback_days must be positive")

        self.classifier: EventClassifier = classifier or DeterministicLexiconEventClassifier()
        self.block_severity_threshold = float(block_severity_threshold)
        self.asset_downweight_alpha = float(asset_downweight_alpha)
        self.min_asset_multiplier = float(min_asset_multiplier)
        self.systemic_alpha = float(systemic_alpha)
        self.min_portfolio_multiplier = float(min_portfolio_multiplier)
        self.circuit_break_threshold = float(circuit_break_threshold)
        self.max_lookback_days = float(max_lookback_days)

        self._events_by_id: dict[str, tuple[pd.Timestamp, RiskEvent]] = {}
        self._sorted_cache: list[tuple[pd.Timestamp, RiskEvent]] | None = None

    def _validate_event(self, ev: RiskEvent) -> pd.Timestamp:
        ts = _norm_utc_ts(ev.published_ts)
        if not (isfinite(ev.severity) and 0.0 <= ev.severity <= 1.0):
            raise ValueError(f"invalid event severity for {ev.event_id}: {ev.severity}")
        if not (isfinite(ev.confidence) and 0.0 <= ev.confidence <= 1.0):
            raise ValueError(f"invalid event confidence for {ev.event_id}: {ev.confidence}")
        if not (isfinite(ev.half_life_days) and ev.half_life_days > 0.0):
            raise ValueError(f"invalid half_life_days for {ev.event_id}: {ev.half_life_days}")
        return ts

    def ingest_events(self, events: Iterable[RiskEvent]) -> int:
        _assert_offline_only()
        added = 0
        for ev in events:
            if ev.event_id in self._events_by_id:
                continue  # Strict idempotency
            ts = self._validate_event(ev)
            self._events_by_id[ev.event_id] = (ts, ev)
            added += 1
        if added > 0:
            self._sorted_cache = None
        return added

    def ingest_announcements(self, announcements: Iterable[RawAnnouncement]) -> list[RiskEvent]:
        _assert_offline_only()
        emitted: list[RiskEvent] = []
        for ann in announcements:
            if ann.event_id in self._events_by_id:
                emitted.append(self._events_by_id[ann.event_id][1])
                continue
            ev = self.classifier.classify(ann)
            ts = self._validate_event(ev)
            self._events_by_id[ev.event_id] = (ts, ev)
            emitted.append(ev)
        if emitted:
            self._sorted_cache = None
        return emitted

    @property
    def events(self) -> list[RiskEvent]:
        if self._sorted_cache is None:
            self._sorted_cache = sorted(
                self._events_by_id.values(),
                key=lambda item: (item[0], item[1].event_id),
            )
        return [item[1] for item in self._sorted_cache]

    def evaluate(
        self,
        as_of_ts: str | pd.Timestamp,
        *,
        market: str | None = None,
        strict_before: bool = True,
    ) -> EventRiskSignal:
        _assert_offline_only()
        as_of = _norm_utc_ts(as_of_ts)
        if self._sorted_cache is None:
            self._sorted_cache = sorted(
                self._events_by_id.values(),
                key=lambda item: (item[0], item[1].event_id),
            )

        blocked: set[str] = set()
        asset_mults: dict[str, float] = {}
        sector_mults: dict[str, float] = {}
        sys_survival = 1.0
        circuit_break = False
        active_ids: list[str] = []

        for ev_ts, ev in self._sorted_cache:
            if strict_before:
                if ev_ts >= as_of:
                    break
            elif ev_ts > as_of:
                break

            if ev.category == EventCategory.BENIGN_OR_UNCLASSIFIED or ev.severity <= 0.0 or ev.confidence <= 0.0:
                continue
            if market is not None and ev.market not in (market, "cross"):
                continue

            age_days = (as_of - ev_ts).total_seconds() / 86400.0
            if age_days > self.max_lookback_days:
                continue

            eff = float(ev.severity * ev.confidence * (0.5 ** (age_days / ev.half_life_days)))
            if eff <= 1e-6:
                continue

            active_ids.append(ev.event_id)

            if ev.scope == EventScope.MARKET_SYSTEMIC:
                if ev.hard_block and eff >= self.circuit_break_threshold:
                    circuit_break = True
                else:
                    sys_survival *= max(0.0, 1.0 - min(1.0, eff))
            elif ev.scope == EventScope.SECTOR:
                sec_key = ev.sector or ev.symbol
                cur = sector_mults.get(sec_key, 1.0)
                if ev.hard_block and eff >= self.block_severity_threshold:
                    sector_mults[sec_key] = 0.0
                else:
                    step = max(self.min_asset_multiplier, 1.0 - self.asset_downweight_alpha * eff)
                    sector_mults[sec_key] = max(self.min_asset_multiplier, cur * step)
            else:
                sym = ev.symbol
                if ev.hard_block and eff >= self.block_severity_threshold:
                    blocked.add(sym)
                    asset_mults[sym] = 0.0
                elif sym not in blocked:
                    cur = asset_mults.get(sym, 1.0)
                    step = max(self.min_asset_multiplier, 1.0 - self.asset_downweight_alpha * eff)
                    asset_mults[sym] = max(self.min_asset_multiplier, cur * step)

        if circuit_break:
            port_mult = 0.0
        else:
            sys_eff = 1.0 - sys_survival
            if sys_eff <= 1e-9:
                port_mult = 1.0
            else:
                port_mult = max(self.min_portfolio_multiplier, 1.0 - self.systemic_alpha * sys_eff)

        alert_level = _alert_level_from_mult(port_mult, circuit_break=circuit_break)
        return EventRiskSignal(
            as_of_ts=_fmt_ts(as_of),
            market=market or "all",
            blocked_symbols=frozenset(sorted(blocked)),
            asset_weight_multipliers={k: float(asset_mults[k]) for k in sorted(asset_mults)},
            sector_multipliers={k: float(sector_mults[k]) for k in sorted(sector_mults)},
            portfolio_risk_multiplier=float(port_mult),
            systemic_alert_level=alert_level,
            active_events_count=len(active_ids),
            active_event_ids=tuple(active_ids),
        )


def verify_signal_causality(
    events: Iterable[RiskEvent],
    as_of_ts: str | pd.Timestamp,
    signal: EventRiskSignal,
    *,
    strict_before: bool = True,
) -> bool:
    """Independently verify that every event referenced by `signal` strictly respects causality."""
    as_of = _norm_utc_ts(as_of_ts)
    ts_map = {ev.event_id: _norm_utc_ts(ev.published_ts) for ev in events}
    for eid in signal.active_event_ids:
        if eid not in ts_map:
            return False
        ev_ts = ts_map[eid]
        if strict_before and ev_ts >= as_of:
            return False
        if not strict_before and ev_ts > as_of:
            return False
    return True


def build_event_radar_hash_chain(signals: Iterable[EventRiskSignal]) -> list[dict[str, object]]:
    """Build deterministic SHA256 hash chain entries for a sequence of evaluated EventRiskSignals."""
    prev_hash = GENESIS_HASH
    entries: list[dict[str, object]] = []
    for idx, sig in enumerate(signals):
        body: dict[str, object] = {
            "seq": idx,
            "as_of_ts": sig.as_of_ts,
            "market": sig.market,
            "blocked_symbols": sorted(sig.blocked_symbols),
            "asset_weight_multipliers": {k: round(sig.asset_weight_multipliers[k], 8) for k in sorted(sig.asset_weight_multipliers)},
            "sector_multipliers": {k: round(sig.sector_multipliers[k], 8) for k in sorted(sig.sector_multipliers)},
            "portfolio_risk_multiplier": round(sig.portfolio_risk_multiplier, 8),
            "systemic_alert_level": sig.systemic_alert_level,
            "active_events_count": sig.active_events_count,
            "active_event_ids": list(sig.active_event_ids),
            "prev_sha256": prev_hash,
        }
        digest = _hash_payload(body)
        entries.append({**body, "entry_sha256": digest})
        prev_hash = digest
    return entries


def verify_event_radar_hash_chain(entries: list[dict[str, object]]) -> dict[str, object]:
    """Verify monotonic sequence and SHA256 integrity of an event radar signal chain."""
    errors: list[str] = []
    prev_hash = GENESIS_HASH
    for idx, rec in enumerate(entries):
        if int(rec.get("seq", -1)) != idx:
            errors.append(f"seq mismatch at {idx}: got {rec.get('seq')}")
        if str(rec.get("prev_sha256", "")) != prev_hash:
            errors.append(f"prev_sha256 broken at seq {idx}")
        body = {k: v for k, v in rec.items() if k != "entry_sha256"}
        expected = _hash_payload(body)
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


__all__ = [
    "DeterministicLexiconEventClassifier",
    "EventCategory",
    "EventClassifier",
    "EventRiskRadar",
    "EventRiskSignal",
    "EventScope",
    "RawAnnouncement",
    "RiskEvent",
    "build_event_radar_hash_chain",
    "verify_event_radar_hash_chain",
    "verify_signal_causality",
]
