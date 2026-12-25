"""Deterministic Price Action + Microstructure Confluence Decider for scientific ablation."""
from __future__ import annotations

from dataclasses import dataclass
import pandas as pd

from ..config import MIN_TP1_ATR
from .aggregator import aggregate_orderflow_vote
from .engine import ActivePosition, PendingTicket
from .microstructure import (
    classify_price_action_structure,
    compute_dynamic_profile,
    compute_tradeflow_features,
)


@dataclass(frozen=True)
class AblationConfig:
    """Feature switches for isolating the marginal contribution of each microstructure pillar."""

    name: str
    use_frozen_vp: bool = False
    use_single_vote_flow: bool = False
    use_cvd_divergence_filter: bool = False
    use_funding_crowding_guard: bool = False


@dataclass(frozen=True)
class BarDecision:
    action: str
    side: str = ""
    entry: float = 0.0
    sl: float = 0.0
    tp1: float = 0.0
    tp2: float = 0.0
    reason: str = ""


class RulePADecider:
    """Deterministic Al Brooks Price Action + Microstructure decider sharing the exact Episode/Bar engine.

    Rules encoded directly from verified seed guides (`01_逐棒检查单`, `02_EMA20用法`, `03_微观结构与核心因子指南`):
    1. Higher-timeframe (`high_df`) closed EMA20 slope & price side determine macro bias.
    2. Barbwire (`span_20_atr < 3.0` or flat intertwined EMA20) skips new orders immediately.
    3. Trend cycles (`极速上涨/下跌`, `上涨/下跌通道`):
       - Require strong signal bar closing in top/bottom 35% of its range (`body_ratio >= 0.45`),
         aligned with H1 bias, placing a `place_stop` breakout order 1 tick beyond signal bar extreme,
         with `TP1 >= 3.2 ATR` and `TP2 >= 5.5 ATR` (even further if inside an LVN vacuum zone!).
       - When `use_frozen_vp=True`: blocks trend breakout chasing right into a `reject_above/below` fakeout,
         and requires `accept_above/below` or aligned POC/VA migration or 20-Gap-Bar pullback.
       - When `use_single_vote_flow=True`: requires single-vote active flow not strongly opposing (`>= -0.05` for buy, `<= +0.05` for sell).
       - When `use_cvd_divergence_filter=True`: cancels pending orders and blocks new trend chasing into active bearish/bullish 3-layer CVD divergence (except during extreme `极速` spikes without wick rejection).
    4. Trading range (`震荡区间`) with wide clear span (`>= 4.0 ATR`):
       - Never chases range breakouts; only places boundary fade `place_limit` when price rejects boundary
         (and when `use_frozen_vp` / `use_cvd_divergence_filter` confirm `reject_*` or CVD divergence).
    """

    def __init__(
        self,
        config: AblationConfig,
        base_interval: str = "15m",
        shared_cache: dict[tuple[int, str], dict[str, object]] | None = None,
    ) -> None:
        self.config = config
        self.base_interval = base_interval
        self._cache: dict[tuple[int, str], dict[str, object]] = shared_cache if shared_cache is not None else {}

    def _get_vp(self, base_view: pd.DataFrame, ts: int) -> dict[str, object]:
        key = (ts, "vp")
        if key not in self._cache:
            self._cache[key] = compute_dynamic_profile(base_view, self.base_interval)
        return self._cache[key]

    def _get_flow(self, base_view: pd.DataFrame, ts: int) -> dict[str, object]:
        key = (ts, "flow")
        if key not in self._cache:
            self._cache[key] = compute_tradeflow_features(base_view, self.base_interval)
        return self._cache[key]

    def _get_pa(self, base_view: pd.DataFrame, ts: int) -> dict[str, object]:
        key = (ts, "pa")
        if key not in self._cache:
            self._cache[key] = classify_price_action_structure(base_view)
        return self._cache[key]

    def __call__(
        self,
        base_view: pd.DataFrame,
        high_view: pd.DataFrame,
        pos: ActivePosition | None,
        pending: PendingTicket | None,
    ) -> dict[str, object]:
        ts = int(base_view["close_time"].iloc[-1])
        pa = self._get_pa(base_view, ts)
        if not pa.get("available"):
            return {"action": "hold"}

        atr = float(pa["atr"])
        cycle = str(pa["cycle"])
        last = base_view.iloc[-1]
        c_open, c_high, c_low, c_close = (
            float(last["open"]),
            float(last["high"]),
            float(last["low"]),
            float(last["close"]),
        )
        bar_rng = max(c_high - c_low, 1e-9)
        body_ratio = abs(c_close - c_open) / bar_rng
        close_pos = (c_close - c_low) / bar_rng  # 1.0 = high close, 0.0 = low close

        # Higher-timeframe direction (strictly closed H1/H4 bars)
        h_last = high_view.iloc[-1]
        h_prev = high_view.iloc[-6] if len(high_view) >= 6 else high_view.iloc[0]
        h_ema = float(h_last["ema20"]) if pd.notna(h_last["ema20"]) else float(h_last["close"])
        h_ema_prev = float(h_prev["ema20"]) if pd.notna(h_prev["ema20"]) else float(h_prev["close"])
        h_bull = float(h_last["close"]) >= h_ema and h_ema >= h_ema_prev
        h_bear = float(h_last["close"]) <= h_ema and h_ema <= h_ema_prev

        # Active position management: extend TP2 in strong trend + LVN vacuum; never move SL!
        if pos is not None:
            if pos.half_closed and self.config.use_frozen_vp:
                vp = self._get_vp(base_view, ts)
                if vp.get("available") and vp.get("in_lvn"):
                    if pos.side == "buy" and h_bull and c_close > pos.entry + 2.5 * atr:
                        cand_tp2 = max(pos.tp2, c_close + 2.5 * atr)
                        if cand_tp2 > pos.tp2 + 0.5 * atr:
                            return {"action": "modify", "tp2": cand_tp2}
                    elif pos.side == "sell" and h_bear and c_close < pos.entry - 2.5 * atr:
                        cand_tp2 = min(pos.tp2, c_close - 2.5 * atr)
                        if cand_tp2 < pos.tp2 - 0.5 * atr:
                            return {"action": "modify", "tp2": cand_tp2}
            return {"action": "hold"}

        vp = self._get_vp(base_view, ts) if self.config.use_frozen_vp else {"available": False}
        flow = (
            self._get_flow(base_view, ts)
            if (self.config.use_single_vote_flow or self.config.use_cvd_divergence_filter)
            else {"available": False}
        )
        vote_doc = aggregate_orderflow_vote(flow=flow) if self.config.use_single_vote_flow else {"available": False}
        flow_vote = float(vote_doc["flow_vote"]) if vote_doc.get("available") and vote_doc["flow_vote"] is not None else 0.0
        div = flow.get("divergence") if self.config.use_cvd_divergence_filter and flow.get("available") else None

        # Cancel stale opposing pending order if CVD divergence or frozen VA rejection invalidates setup
        if pending is not None:
            if self.config.use_cvd_divergence_filter:
                if (pending.side == "buy" and div == "bearish") or (pending.side == "sell" and div == "bullish"):
                    return {"action": "cancel"}
            if self.config.use_frozen_vp and vp.get("available"):
                if (pending.side == "buy" and vp.get("event") == "reject_above") or (
                    pending.side == "sell" and vp.get("event") == "reject_below"
                ):
                    return {"action": "cancel"}

        if bool(pa["is_barbwire"]):
            return {"action": "hold"}

        # Funding crowding guard (skip extreme crowded entries against adverse funding)
        recent_funding = 0.0
        if self.config.use_funding_crowding_guard and "funding" in base_view.columns:
            f_vals = base_view["funding"].tail(32).dropna()
            if len(f_vals) > 0:
                recent_funding = float(f_vals.iloc[-1])

        tp1_mult = max(MIN_TP1_ATR + 0.2, 3.2)
        tp2_mult = 6.0 if (vp.get("available") and vp.get("in_lvn")) else 5.2

        # 1) Bullish Trend Continuation / 20-Gap-Bar Pullback (`place_stop`)
        if cycle in ("极速上涨", "上涨通道") and h_bull:
            strong_bull_bar = (c_close > c_open and body_ratio >= 0.45 and close_pos >= 0.65) or bool(
                pa["is_20_gap_pullback_buy"]
            )
            if strong_bull_bar:
                if self.config.use_cvd_divergence_filter and div == "bearish" and cycle != "极速上涨":
                    return {"action": "hold"}
                if self.config.use_single_vote_flow and vote_doc.get("available") and flow_vote < -0.05:
                    return {"action": "hold"}
                if self.config.use_frozen_vp and vp.get("available"):
                    if vp.get("event") == "reject_above" or vp.get("poc_migration") == "down":
                        return {"action": "hold"}
                if self.config.use_funding_crowding_guard and recent_funding > 0.0006:
                    return {"action": "hold"}

                entry = c_high + 0.02 * atr
                sl = min(c_low - 0.25 * atr, entry - (tp1_mult / 1.4) * atr)
                tp1 = entry + tp1_mult * atr
                tp2 = entry + tp2_mult * atr
                return {
                    "action": "place_stop",
                    "side": "buy",
                    "entry": entry,
                    "sl": sl,
                    "tp1": tp1,
                    "tp2": tp2,
                    "ttl_bars": 4,
                }

        # 2) Bearish Trend Continuation / 20-Gap-Bar Pullback (`place_stop`)
        if cycle in ("极速下跌", "下跌通道") and h_bear:
            strong_bear_bar = (c_close < c_open and body_ratio >= 0.45 and close_pos <= 0.35) or bool(
                pa["is_20_gap_pullback_sell"]
            )
            if strong_bear_bar:
                if self.config.use_cvd_divergence_filter and div == "bullish" and cycle != "极速下跌":
                    return {"action": "hold"}
                if self.config.use_single_vote_flow and vote_doc.get("available") and flow_vote > 0.05:
                    return {"action": "hold"}
                if self.config.use_frozen_vp and vp.get("available"):
                    if vp.get("event") == "reject_below" or vp.get("poc_migration") == "up":
                        return {"action": "hold"}
                if self.config.use_funding_crowding_guard and recent_funding < -0.0006:
                    return {"action": "hold"}

                entry = c_low - 0.02 * atr
                sl = max(c_high + 0.25 * atr, entry + (tp1_mult / 1.4) * atr)
                tp1 = entry - tp1_mult * atr
                tp2 = entry - tp2_mult * atr
                return {
                    "action": "place_stop",
                    "side": "sell",
                    "entry": entry,
                    "sl": sl,
                    "tp1": tp1,
                    "tp2": tp2,
                    "ttl_bars": 4,
                }

        # 3) Wide Trading Range Boundary Rejection (`place_limit`)
        if cycle == "震荡区间" and float(pa["span_20_atr"]) >= 4.0:
            up20, lo20 = float(pa["upper_20"]), float(pa["lower_20"])
            # Fade upper boundary rejection
            if c_high >= up20 - 0.35 * atr and close_pos <= 0.40 and not h_bull:
                vp_ok = (not self.config.use_frozen_vp) or (
                    vp.get("available") and vp.get("event") in ("reject_above", "none")
                )
                div_ok = (not self.config.use_cvd_divergence_filter) or (div in ("bearish", None))
                if vp_ok and div_ok:
                    entry = c_close + 0.15 * atr
                    tp1 = entry - tp1_mult * atr
                    tp2 = max(lo20 + 0.3 * atr, entry - 4.2 * atr)
                    sl = entry + (tp1_mult / 1.3) * atr
                    return {
                        "action": "place_limit",
                        "side": "sell",
                        "entry": entry,
                        "sl": sl,
                        "tp1": min(tp1, tp2) if tp2 > tp1 else tp1,
                        "tp2": min(tp1, tp2),
                        "ttl_bars": 3,
                    }
            # Fade lower boundary rejection
            if c_low <= lo20 + 0.35 * atr and close_pos >= 0.60 and not h_bear:
                vp_ok = (not self.config.use_frozen_vp) or (
                    vp.get("available") and vp.get("event") in ("reject_below", "none")
                )
                div_ok = (not self.config.use_cvd_divergence_filter) or (div in ("bullish", None))
                if vp_ok and div_ok:
                    entry = c_close - 0.15 * atr
                    tp1 = entry + tp1_mult * atr
                    tp2 = min(up20 - 0.3 * atr, entry + 4.2 * atr)
                    sl = entry - (tp1_mult / 1.3) * atr
                    return {
                        "action": "place_limit",
                        "side": "buy",
                        "entry": entry,
                        "sl": sl,
                        "tp1": tp1,
                        "tp2": max(tp1, tp2),
                        "ttl_bars": 3,
                    }

        return {"action": "hold"}
