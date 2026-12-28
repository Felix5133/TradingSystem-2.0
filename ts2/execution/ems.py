"""Strictly offline Execution Management System (EMS) router & dual-track venue simulators.

Safety invariants:
- `ExecutionRouter.register()` strictly rejects any adapter lacking `IS_OFFLINE_SIMULATOR is True`.
- Zero real exchange REST/WS order endpoints, zero API keys, zero signatures.
"""
from __future__ import annotations

from math import sqrt
from typing import Protocol

from ..config import (
    DEFAULT_INTRADAY_FEE_BPS,
    DEFAULT_INTRADAY_HALF_SPREAD_BPS,
    DEFAULT_INTRADAY_MAKER_FEE_BPS,
    DEFAULT_INTRADAY_SLIPPAGE_BPS,
    DEPLOYABLE,
    HOLDOUT_PROMOTED,
)
from .oms import FillEvent, OrderIntent


class ExecutionVenueAdapter(Protocol):
    IS_OFFLINE_SIMULATOR: bool
    venue_name: str

    def execute(self, intent: OrderIntent, market_snapshot: dict[str, object]) -> list[FillEvent]: ...


def _round_ashare_board_lot(symbol: str, raw_qty: float) -> float:
    lot = 200.0 if str(symbol).startswith("688") else 100.0
    if raw_qty < lot:
        return 0.0
    return float(int(raw_qty // lot) * int(lot))


def _ashare_fee(notional: float, side: str, trade_date: str) -> float:
    comm = max(5.0, notional * 0.0003)
    transfer = notional * 0.00001
    if side == "SELL":
        stamp_rate = 0.0005 if str(trade_date) >= "2023-08-28" else 0.0010
        stamp = notional * stamp_rate
    else:
        stamp = 0.0
    return float(comm + transfer + stamp)


class AShareOfflineEMSAdapter:
    """Offline A-share board-lot / limit-bound / TWAP / VWAP square-root impact simulator."""

    IS_OFFLINE_SIMULATOR: bool = True
    venue_name: str = "OFFLINE_SIM_ASHARE"

    def __init__(self, *, impact_coef: float = 0.35, default_vol_bps: float = 220.0) -> None:
        self.impact_coef = float(impact_coef)
        self.default_vol_bps = float(default_vol_bps)

    def execute(self, intent: OrderIntent, market_snapshot: dict[str, object]) -> list[FillEvent]:
        if not bool(market_snapshot.get("tradable", True)):
            return []
        if intent.side == "BUY" and bool(market_snapshot.get("is_limit_up", False)):
            return []
        if intent.side == "SELL" and bool(market_snapshot.get("is_limit_down", False)):
            return []

        qty = _round_ashare_board_lot(intent.symbol, intent.quantity)
        if qty <= 0.0:
            return []

        algo = intent.order_type.upper()
        op = float(market_snapshot.get("open", intent.arrival_price))
        hi = float(market_snapshot.get("high", max(op, intent.arrival_price)))
        lo = float(market_snapshot.get("low", min(op, intent.arrival_price)))
        cl = float(market_snapshot.get("close", intent.arrival_price))
        vol_bps = float(market_snapshot.get("daily_vol_bps", self.default_vol_bps))
        adv_notional = float(market_snapshot.get("adv_notional", intent.adv_notional or 50_000_000.0))
        trade_date = str(market_snapshot.get("trade_date", intent.signal_timestamp[:10]))

        participation = min(0.25, max(0.0, (qty * intent.arrival_price) / max(adv_notional, 1.0)))
        if algo in ("MARKET", "OPEN"):
            ref_px = op
            algo_mult = 1.00
            n_slices = 1
        elif algo == "TWAP":
            ref_px = float(market_snapshot.get("twap_price", 0.5 * (op + cl)))
            algo_mult = 0.65
            n_slices = 4
        elif algo == "VWAP":
            ref_px = float(market_snapshot.get("vwap_price", 0.25 * (op + hi + lo + cl)))
            algo_mult = 0.50
            n_slices = 4
        else:
            ref_px = float(intent.limit_price or op)
            algo_mult = 0.30
            n_slices = 1

        side_sign = 1.0 if intent.side == "BUY" else -1.0
        impact_bps = self.impact_coef * algo_mult * vol_bps * sqrt(participation)
        exec_px = max(1e-6, ref_px * (1.0 + side_sign * impact_bps / 10_000.0))

        # Split deterministically into board-lot slices
        lot = 200.0 if str(intent.symbol).startswith("688") else 100.0
        tot_lots = int(qty // lot)
        n_slices = min(n_slices, max(1, tot_lots))
        base_lots = tot_lots // n_slices
        rem_lots = tot_lots % n_slices

        fills: list[FillEvent] = []
        tot_notional = qty * exec_px
        tot_fee = _ashare_fee(tot_notional, intent.side, trade_date)
        fee_left = tot_fee
        for s_idx in range(n_slices):
            s_lots = base_lots + (1 if s_idx < rem_lots else 0)
            if s_lots <= 0:
                continue
            s_qty = float(s_lots * lot)
            s_fee = fee_left if s_idx == n_slices - 1 else round(tot_fee * (s_qty / qty), 8)
            fee_left -= s_fee
            fills.append(
                FillEvent(
                    fill_id=f"{intent.client_order_id}-f{s_idx + 1}",
                    client_order_id=intent.client_order_id,
                    symbol=intent.symbol,
                    side=intent.side,
                    filled_qty=s_qty,
                    fill_price=exec_px,
                    fee_amount=max(0.0, s_fee),
                    liquidity_role="MAKER" if algo == "LIMIT_MAKER" else "TAKER",
                    fill_timestamp=trade_date,
                    venue=self.venue_name,
                )
            )
        return fills


class CryptoOfflineEMSAdapter:
    """Offline crypto perpetual simulator supporting Taker (1x/2x) & Post-Only Maker touch fills."""

    IS_OFFLINE_SIMULATOR: bool = True
    venue_name: str = "OFFLINE_SIM_CRYPTO"

    def __init__(
        self,
        *,
        cost_mult: float = 1.0,
        taker_fee_bps: float = DEFAULT_INTRADAY_FEE_BPS,
        maker_fee_bps: float = DEFAULT_INTRADAY_MAKER_FEE_BPS,
        half_spread_bps: float = DEFAULT_INTRADAY_HALF_SPREAD_BPS,
        slippage_bps: float = DEFAULT_INTRADAY_SLIPPAGE_BPS,
    ) -> None:
        self.cost_mult = float(cost_mult)
        self.taker_fee_bps = float(taker_fee_bps)
        self.maker_fee_bps = float(maker_fee_bps)
        self.half_spread_bps = float(half_spread_bps)
        self.slippage_bps = float(slippage_bps)

    def execute(self, intent: OrderIntent, market_snapshot: dict[str, object]) -> list[FillEvent]:
        side_sign = 1.0 if intent.side == "BUY" else -1.0
        ts_str = str(market_snapshot.get("fill_timestamp", intent.signal_timestamp))

        if intent.order_type == "LIMIT_MAKER":
            lim_px = float(intent.limit_price or intent.arrival_price)
            bar_hi = float(market_snapshot.get("bar_high", lim_px))
            bar_lo = float(market_snapshot.get("bar_low", lim_px))
            # Strict Post-Only touch check inside next bar range; no fill -> EXPIRED
            touched = (bar_lo <= lim_px) if intent.side == "BUY" else (bar_hi >= lim_px)
            if not touched:
                return []
            fee_rate = (self.maker_fee_bps * self.cost_mult) / 10_000.0
            notional = intent.quantity * lim_px
            return [
                FillEvent(
                    fill_id=f"{intent.client_order_id}-m1",
                    client_order_id=intent.client_order_id,
                    symbol=intent.symbol,
                    side=intent.side,
                    filled_qty=intent.quantity,
                    fill_price=lim_px,
                    fee_amount=notional * fee_rate,
                    liquidity_role="MAKER",
                    fill_timestamp=ts_str,
                    venue=self.venue_name,
                )
            ]

        # Taker (MARKET / TWAP / VWAP fallback)
        slip_bps = (self.half_spread_bps + self.slippage_bps) * self.cost_mult
        fill_px = max(1e-8, intent.arrival_price * (1.0 + side_sign * slip_bps / 10_000.0))
        fee_rate = (self.taker_fee_bps * self.cost_mult) / 10_000.0
        notional = intent.quantity * fill_px
        return [
            FillEvent(
                fill_id=f"{intent.client_order_id}-t1",
                client_order_id=intent.client_order_id,
                symbol=intent.symbol,
                side=intent.side,
                filled_qty=intent.quantity,
                fill_price=fill_px,
                fee_amount=notional * fee_rate,
                liquidity_role="TAKER",
                fill_timestamp=ts_str,
                venue=self.venue_name,
            )
        ]


class ExecutionRouter:
    """Market-keyed offline router refusing any non-offline adapter at registration time."""

    def __init__(self) -> None:
        if DEPLOYABLE is not False or HOLDOUT_PROMOTED is not False:
            raise PermissionError("offline execution safety invariants violated")
        self._adapters: dict[str, ExecutionVenueAdapter] = {}

    def register(self, market: str, adapter: ExecutionVenueAdapter) -> None:
        if DEPLOYABLE is not False or HOLDOUT_PROMOTED is not False:
            raise PermissionError("offline execution safety invariants violated")
        if getattr(adapter, "IS_OFFLINE_SIMULATOR", False) is not True:
            raise PermissionError(
                f"refusing to register non-offline adapter {adapter!r}; only IS_OFFLINE_SIMULATOR=True adapters are permitted"
            )
        self._adapters[str(market).lower()] = adapter

    def route(self, intent: OrderIntent, market_snapshot: dict[str, object]) -> list[FillEvent]:
        key = str(intent.market).lower()
        if key not in self._adapters:
            raise KeyError(f"no offline EMS adapter registered for market {key!r}")
        return self._adapters[key].execute(intent, market_snapshot)
