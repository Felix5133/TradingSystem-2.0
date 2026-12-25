"""Collinearity Single-Vote Orderflow Aggregator & 23-D Section-Macro-Averaged Card Retriever."""
from __future__ import annotations

import math


def aggregate_orderflow_vote(
    flow: dict[str, object] | None = None,
    book: dict[str, object] | None = None,
    futures: dict[str, object] | None = None,
) -> dict[str, object]:
    """Enforce the Single-Vote Collinearity Law across active buying/selling pressure metrics.

    `delta`, `imbalance`, `cvd_slope`, `ofi_1m`, and perpetual `taker_ratio` all measure the SAME
    active orderflow dimension. Instead of double-counting them as multiple independent votes,
    this function averages available sub-signals into ONE bounded directional vote in `[-1.0, +1.0]`.
    Missing dimensions are skipped cleanly (never imputed as 0).
    """
    components: list[float] = []
    fl = flow or {}
    if fl.get("available"):
        imb = fl.get("imbalance")
        if isinstance(imb, (int, float)) and math.isfinite(imb):
            # Scale +-15% bar active imbalance to +-1
            components.append(max(-1.0, min(1.0, float(imb) / 0.15)))
        dz = fl.get("delta_zscore")
        if isinstance(dz, (int, float)) and math.isfinite(dz):
            components.append(max(-1.0, min(1.0, float(dz) / 2.5)))

    bk = book or {}
    if bk.get("quality") == "live":
        ofi = bk.get("ofi_1m")
        bd = float(bk.get("bid_depth") or 0.0)
        ad = float(bk.get("ask_depth") or 0.0)
        denom = max(bd + ad, 1e-9)
        if isinstance(ofi, (int, float)) and math.isfinite(ofi):
            components.append(max(-1.0, min(1.0, float(ofi) / denom)))

    ft = futures or {}
    tr = ft.get("taker_ratio")
    if isinstance(tr, (int, float)) and math.isfinite(tr) and tr > 0:
        components.append(max(-1.0, min(1.0, (float(tr) - 1.0) / 0.25)))

    if not components:
        return {"available": False, "flow_vote": None, "active_submetrics": 0}

    vote = sum(components) / len(components)
    return {
        "available": True,
        "flow_vote": round(vote, 4),
        "direction": "bullish" if vote > 0.12 else "bearish" if vote < -0.12 else "neutral",
        "active_submetrics": len(components),
    }


_SCALES: dict[str, float] = {
    "atm_iv": 0.25,
    "rr25": 0.10,
    "hours_to_expiry": 168.0,
    "spread_bps": 10.0,
    "delta_zscore": 3.0,
    "oi_change_pct": 5.0,
}


def extract_card_features(context: dict[str, object] | None) -> dict[str, object]:
    """Extract 23 dimensionless decision-time features across 6 isolated sections."""
    ctx = context or {}
    result: dict[str, object] = {}

    def _take(prefix: str, data: dict[str, object], names: str) -> None:
        for name in names.split():
            val = data.get(name)
            if isinstance(val, str) and val:
                result[f"{prefix}.{name}"] = val[:60]
            elif isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
                result[f"{prefix}.{name}"] = float(val)

    flow = ctx.get("flow") if isinstance(ctx.get("flow"), dict) else {}
    if flow.get("available", True):
        _take("flow", flow, "imbalance divergence delta_zscore cvd_direction")
        for key in ("delta", "cvd_slope"):
            val = flow.get(key)
            if isinstance(val, (int, float)) and math.isfinite(val):
                result[f"flow.{key}_sign"] = "positive" if val > 0 else "negative" if val < 0 else "flat"

    profile = ctx.get("profile") if isinstance(ctx.get("profile"), dict) else {}
    if profile.get("available", True):
        _take(
            "profile",
            profile,
            "location poc_migration value_area_shift event distance_poc_atr distance_vah_atr distance_val_atr",
        )

    book = ctx.get("book") if isinstance(ctx.get("book"), dict) else {}
    if book.get("quality", "live") == "live":
        _take("book", book, "obi spread_bps")
        ofi = book.get("ofi_1m")
        if isinstance(ofi, (int, float)) and math.isfinite(ofi):
            result["book.ofi_sign"] = "positive" if ofi > 0 else "negative" if ofi < 0 else "flat"

    options = ctx.get("options") if isinstance(ctx.get("options"), dict) else {}
    _take("options", options, "atm_iv rr25 hours_to_expiry pcr_oi")

    futures = ctx.get("futures") if isinstance(ctx.get("futures"), dict) else {}
    _take("futures", futures, "oi_change_pct taker_ratio account_ratio")

    events = ctx.get("events") if isinstance(ctx.get("events"), list) else []
    for ev in events[:8]:
        if isinstance(ev, str) and ev:
            result[f"event.{ev[:60]}"] = True
    return result


def macro_similarity(query: dict[str, object], candidate: dict[str, object]) -> float:
    """Section-level macro-averaged similarity preventing multi-field modules from dominating retrieval."""
    groups: dict[str, list[float]] = {}
    for key, target in query.items():
        section, name = key.split(".", 1)
        other = candidate.get(key)
        score = float(target == other)
        if (
            isinstance(target, (int, float))
            and not isinstance(target, bool)
            and isinstance(other, (int, float))
            and not isinstance(other, bool)
        ):
            score = max(0.0, 1.0 - abs(float(target) - float(other)) / _SCALES.get(name, 1.0))
        groups.setdefault(section, []).append(score)
    if not groups:
        return 0.0
    return sum(sum(vals) / len(vals) for vals in groups.values()) / len(groups)
