"""Zero-leakage microstructure & price-action indicators: Frozen VP, 3-layer CVD, OFI/Absorption, Heat, Options."""
from __future__ import annotations

from collections import deque
from heapq import nlargest, nsmallest
import math
from statistics import mean, median

import numpy as np
import pandas as pd

from ..config import INTRADAY_TF_SECONDS

VP_MAX_ROWS = 120
HVN_MIN_RATIO = 1.5
LVN_MAX_RATIO = 0.30


# ---------------------------------------------------------------------------
# 1. Dynamic Volume Profile & Zero-Leakage Frozen Value Area
# ---------------------------------------------------------------------------

def nice_bin(price: float) -> float:
    """Adaptive price grid: ~0.025% of price snapped to 1/2/5 * 10^k."""
    t = max(float(price) * 0.00025, 1e-9)
    e = math.floor(math.log10(t))
    m = t / (10**e)
    step = 1 if m < 1.5 else 2 if m < 3.5 else 5 if m < 7.5 else 10
    return round(step * (10**e), 10)


def _bin_idx(price: float, step: float) -> int:
    return math.floor(price / step + 1e-9)


def compute_volume_profile(bars: list[tuple[float, float, float]], b0: float) -> dict[str, object] | None:
    """Compute POC, greedy 70% Value Area [VAL, VAH], HVN, and LVN from (high, low, volume) tuples."""
    valid = [(float(h), float(l), float(v)) for h, l, v, *_ in bars if v > 0 and h >= l > 0]
    if not valid:
        return None
    lo = min(r[1] for r in valid)
    hi = max(r[0] for r in valid)
    n0 = max(1, math.ceil((hi - lo) / b0))
    k = max(1, math.ceil(n0 / VP_MAX_ROWS))
    vb = round(b0 * k, 10)
    i0, i1 = _bin_idx(lo, vb), _bin_idx(hi, vb)
    n = i1 - i0 + 1
    vol = [0.0] * n

    for h, l, v in valid:
        a, c = _bin_idx(l, vb), _bin_idx(h, vb)
        if a == c or h - l <= 1e-12:
            vol[a - i0] += v
            continue
        span = h - l
        for i in range(a, c + 1):
            s_lo, s_hi = max(l, i * vb), min(h, (i + 1) * vb)
            if s_hi > s_lo:
                vol[i - i0] += v * (s_hi - s_lo) / span

    total = sum(vol)
    if total <= 0:
        return None

    poc = max(range(n), key=lambda j: vol[j])
    lo_j = hi_j = poc
    acc, target = vol[poc], 0.70 * total
    while acc < target:
        up = vol[hi_j + 1] if hi_j + 1 < n else -1.0
        dn = vol[lo_j - 1] if lo_j - 1 >= 0 else -1.0
        if up < 0 and dn < 0:
            break
        if up >= dn:
            hi_j += 1
            acc += up
        else:
            lo_j -= 1
            acc += dn

    nz = [x for x in vol if x > 0]
    mean_nz = sum(nz) / len(nz)
    hvn = [
        round((i0 + j + 0.5) * vb, 8)
        for j in range(n)
        if vol[j] >= HVN_MIN_RATIO * mean_nz
        and vol[j] >= (vol[j - 1] if j > 0 else 0.0)
        and vol[j] >= (vol[j + 1] if j + 1 < n else 0.0)
    ]

    # Low-volume vacuum zones (consecutive >= 2 bins with vol <= 30% mean_nz)
    lvn_zones: list[tuple[float, float]] = []
    cur: list[int] | None = None
    for j in range(n):
        if vol[j] <= LVN_MAX_RATIO * mean_nz:
            cur = [j, j] if cur is None else [cur[0], j]
        elif cur is not None:
            if cur[1] - cur[0] + 1 >= 2:
                lvn_zones.append((round((i0 + cur[0]) * vb, 8), round((i0 + cur[1] + 1) * vb, 8)))
            cur = None
    if cur is not None and cur[1] - cur[0] + 1 >= 2:
        lvn_zones.append((round((i0 + cur[0]) * vb, 8), round((i0 + cur[1] + 1) * vb, 8)))

    return {
        "bin": vb,
        "poc": round((i0 + poc + 0.5) * vb, 8),
        "val": round((i0 + lo_j) * vb, 8),
        "vah": round((i0 + hi_j + 1) * vb, 8),
        "total_volume": total,
        "hvn_levels": hvn[:5],
        "lvn_zones": lvn_zones[:4],
    }


def compute_dynamic_profile(df: pd.DataFrame, interval: str = "15m") -> dict[str, object]:
    """Compute Dynamic Volume Profile with zero-leakage Frozen Value Area accept/reject events.

    Strictly isolates `frozen = bars[-n-2:-2]` with `step = nice_bin(bars[-3].close)` so the latest
    two breakout/test bars cannot alter the reference [frozen_val, frozen_vah] even via bin sizing.
    """
    seconds = INTRADAY_TF_SECONDS.get(interval, 900)
    vol_col = "volume" if "volume" in df.columns else "tick_volume"
    if len(df) < 12 or any(c not in df.columns for c in ("high", "low", "close", vol_col)):
        return {"available": False}

    max_bars = max(54, (72 * 3600) // seconds)
    sub = df.tail(max_bars)
    bars = [
        (float(r.high), float(r.low), float(getattr(r, vol_col)), float(r.close))
        for r in sub[["high", "low", vol_col, "close"]].itertuples(index=False)
    ]
    n = min((len(bars) - 2) // 2, max(20, (24 * 3600) // seconds))
    if n < 4:
        return {"available": False}

    price = bars[-1][3]
    atr = float(sub["atr"].iloc[-1]) if "atr" in sub.columns and pd.notna(sub["atr"].iloc[-1]) else None
    atr = atr if (atr is not None and atr > 0) else None

    step = nice_bin(bars[-3][3])
    frozen = compute_volume_profile(bars[-n - 2 : -2], step)
    grid = compute_volume_profile(bars[-2 * n :], step)
    if not frozen or not grid:
        return {"available": False}

    prior = compute_volume_profile(bars[-2 * n : -n], float(grid["bin"]))
    current = compute_volume_profile(bars[-n:], float(grid["bin"]))
    if not prior or not current:
        return {"available": False}

    d_poc = float(current["poc"]) - float(prior["poc"])
    poc_mig = "up" if d_poc > 0 else "down" if d_poc < 0 else "flat"
    d_val = float(current["val"]) - float(prior["val"])
    d_vah = float(current["vah"]) - float(prior["vah"])
    va_shift = (
        "up"
        if min(d_val, d_vah) > 0
        else "down"
        if max(d_val, d_vah) < 0
        else "flat"
        if d_val == d_vah == 0
        else "mixed"
    )

    f_lo, f_hi = float(frozen["val"]), float(frozen["vah"])
    c_before, c_first, c_last = bars[-3][3], bars[-2][3], bars[-1][3]
    event = "none"
    if f_lo <= c_before <= f_hi:
        if c_first > f_hi:
            event = "accept_above" if c_last > f_hi else "reject_above" if c_last >= f_lo else "none"
        elif c_first < f_lo:
            event = "accept_below" if c_last < f_lo else "reject_below" if c_last <= f_hi else "none"

    c_val, c_vah, c_poc = float(current["val"]), float(current["vah"]), float(current["poc"])
    location = "above_vah" if price > c_vah else "below_val" if price < c_val else "inside_va"

    in_lvn = any(z_lo <= price <= z_hi for z_lo, z_hi in current["lvn_zones"])
    return {
        "available": True,
        "poc": c_poc,
        "vah": c_vah,
        "val": c_val,
        "frozen_val": f_lo,
        "frozen_vah": f_hi,
        "location": location,
        "poc_migration": poc_mig,
        "value_area_shift": va_shift,
        "event": event,
        "in_lvn": in_lvn,
        "hvn_levels": current["hvn_levels"],
        "lvn_zones": current["lvn_zones"],
        "distance_poc_atr": round((price - c_poc) / atr, 4) if atr else None,
        "distance_vah_atr": round((price - c_vah) / atr, 4) if atr else None,
        "distance_val_atr": round((price - c_val) / atr, 4) if atr else None,
    }


# ---------------------------------------------------------------------------
# 2. Active Tradeflow & 3-Layer CVD Divergence (Close + Wick + 1.0 ATR Swing)
# ---------------------------------------------------------------------------

def compute_atr_swing_cvd_divergence(df: pd.DataFrame, lookback_bars: int = 80) -> str | None:
    """Layer-3 CVD divergence anchored on 1.0-ATR swing pivots with unconfirmed tail compensation."""
    vol_col = "tick_volume" if "tick_volume" in df.columns else "volume"
    if len(df) < 12 or "taker_buy_volume" not in df.columns or vol_col not in df.columns:
        return None

    seg = df.tail(lookback_bars)
    n = len(seg)
    vols = pd.to_numeric(seg[vol_col], errors="coerce").to_numpy(dtype=float)
    buys = pd.to_numeric(seg["taker_buy_volume"], errors="coerce").to_numpy(dtype=float)
    if not (np.isfinite(vols).all() and np.isfinite(buys).all()):
        return None
    deltas = 2.0 * buys - vols
    cvds = np.cumsum(deltas)

    h = pd.to_numeric(seg["high"], errors="coerce").to_numpy(dtype=float)
    l = pd.to_numeric(seg["low"], errors="coerce").to_numpy(dtype=float)
    atr = (
        float(seg["atr"].dropna().iloc[-1])
        if "atr" in seg.columns and seg["atr"].notna().any()
        else float(np.mean(h - l))
    )
    if not (math.isfinite(atr) and atr > 0):
        return None

    thr = 1.0 * atr
    k = 2
    cand: list[tuple[int, str, float]] = []
    for i in range(k, n - k):
        if h[i] >= float(np.max(h[i - k : i + k + 1])):
            cand.append((i, "H", float(h[i])))
        if l[i] <= float(np.min(l[i - k : i + k + 1])):
            cand.append((i, "L", float(l[i])))

    kept: list[tuple[int, str, float]] = []
    for i, t, p in cand:
        if not kept:
            kept.append((i, t, p))
            continue
        _, lt, lp = kept[-1]
        if t == lt:
            if (t == "H" and p > lp) or (t == "L" and p < lp):
                kept[-1] = (i, t, p)
        elif abs(p - lp) >= thr:
            kept.append((i, t, p))

    lows = [(i, p) for i, t, p in kept if t == "L"]
    highs = [(i, p) for i, t, p in kept if t == "H"]

    # Unconfirmed tail compensation so newly formed Pin-Bar / sweep pivots are caught without 2-bar lag
    tail_start = max(0, n - k - 1)
    tail_lo_i = min(range(tail_start, n), key=lambda idx: l[idx])
    tail_hi_i = max(range(tail_start, n), key=lambda idx: h[idx])
    if lows:
        last_li, last_lp = lows[-1]
        if tail_lo_i > last_li and (
            l[tail_lo_i] < last_lp
            or (tail_lo_i - last_li >= 4 and float(np.max(h[last_li : tail_lo_i + 1])) - l[tail_lo_i] >= thr)
        ):
            lows.append((tail_lo_i, float(l[tail_lo_i])))
    if highs:
        last_hi, last_hp = highs[-1]
        if tail_hi_i > last_hi and (
            h[tail_hi_i] > last_hp
            or (tail_hi_i - last_hi >= 4 and h[tail_hi_i] - float(np.min(l[last_hi : tail_hi_i + 1])) >= thr)
        ):
            highs.append((tail_hi_i, float(h[tail_hi_i])))

    # Check most recent two swing extremes if the latest pivot occurred within the recent 5 bars
    if len(highs) >= 2:
        (i1, p1), (i2, p2) = highs[-2], highs[-1]
        if i2 >= n - 5 and p2 > p1 and cvds[i2] < cvds[i1]:
            return "bearish"
    if len(lows) >= 2:
        (i1, p1), (i2, p2) = lows[-2], lows[-1]
        if i2 >= n - 5 and p2 < p1 and cvds[i2] > cvds[i1]:
            return "bullish"
    return None


def compute_tradeflow_features(df: pd.DataFrame, interval: str = "15m") -> dict[str, object]:
    """Compute continuous-segment CVD, multi-window imbalance/efficiency, and 3-layer CVD divergence."""
    step = INTRADAY_TF_SECONDS.get(interval)
    vol_col = "tick_volume" if "tick_volume" in df.columns else "volume"
    req = {"time", "open", "close", vol_col, "taker_buy_volume"}
    if not step or df is None or df.empty or not req.issubset(df.columns):
        return {"available": False, "interval": interval}

    t = pd.to_numeric(df["time"], errors="coerce").to_numpy(dtype=float)
    op = pd.to_numeric(df["open"], errors="coerce").to_numpy(dtype=float)
    cl = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=float)
    vol = pd.to_numeric(df[vol_col], errors="coerce").to_numpy(dtype=float)
    buy = pd.to_numeric(df["taker_buy_volume"], errors="coerce").to_numpy(dtype=float)

    if len(t) < 2 or not np.isfinite(t).all() or (np.diff(t) <= 0).any():
        return {"available": False, "interval": interval}
    valid = (
        np.isfinite(op)
        & np.isfinite(cl)
        & np.isfinite(vol)
        & np.isfinite(buy)
        & (op > 0)
        & (cl > 0)
        & (buy >= 0)
        & (buy <= vol)
    )
    if not valid[-1]:
        return {"available": False, "interval": interval}

    # Reset CVD on any timestamp gap or invalid bar
    breaks = np.flatnonzero((np.diff(t) != step) | ~valid[:-1])
    start = int(breaks[-1] + 1) if breaks.size else 0
    delta = 2.0 * buy[start:] - vol[start:]
    cvd = np.cumsum(delta)

    divergence: str | None = None
    divergence_layer: str | None = None
    if len(cvd) >= 20:
        c_seg = cl[start:]
        # Layer 1: 20-bar close extreme divergence
        if c_seg[-1] > float(np.max(c_seg[-20:-1])) and cvd[-1] <= float(np.max(cvd[-20:-1])):
            divergence, divergence_layer = "bearish", "close_20"
        elif c_seg[-1] < float(np.min(c_seg[-20:-1])) and cvd[-1] >= float(np.min(cvd[-20:-1])):
            divergence, divergence_layer = "bullish", "close_20"
        # Layer 2: 40-bar wick sweep divergence (prior 37 vs recent 3)
        elif "high" in df.columns and "low" in df.columns:
            hi = pd.to_numeric(df["high"], errors="coerce").to_numpy(dtype=float)[start:]
            lo = pd.to_numeric(df["low"], errors="coerce").to_numpy(dtype=float)[start:]
            lookback = min(len(cvd), 40)
            if lookback >= 10 and np.isfinite(hi[-lookback:]).all() and np.isfinite(lo[-lookback:]).all():
                rec_n = 3
                base = len(cvd) - lookback
                prior_end = len(cvd) - rec_n
                p_lo = base + int(np.argmin(lo[base:prior_end]))
                r_lo = prior_end + int(np.argmin(lo[prior_end:]))
                p_hi = base + int(np.argmax(hi[base:prior_end]))
                r_hi = prior_end + int(np.argmax(hi[prior_end:]))
                if lo[r_lo] < lo[p_lo] and cvd[r_lo] > cvd[p_lo] and cvd[-1] >= cvd[r_lo]:
                    divergence, divergence_layer = "bullish", "wick_40"
                elif hi[r_hi] > hi[p_hi] and cvd[r_hi] < cvd[p_hi] and cvd[-1] <= cvd[r_hi]:
                    divergence, divergence_layer = "bearish", "wick_40"

        # Layer 3: 1.0 ATR swing pivot anchor divergence (with tail compensation)
        if divergence is None:
            sw_div = compute_atr_swing_cvd_divergence(df.iloc[start:])
            if sw_div is not None:
                divergence, divergence_layer = sw_div, "atr_swing"

    windows: dict[str, dict[str, float | None]] = {}
    for label in dict.fromkeys((interval, "15m", "1h", "4h", "1d")):
        sec = INTRADAY_TF_SECONDS.get(label)
        if not sec:
            continue
        n_bars, rem = divmod(sec, step)
        if rem or n_bars > len(delta):
            continue
        tot_v = float(vol[start:][-n_bars:].sum())
        net_d = float(delta[-n_bars:].sum())
        move = float(cl[-1] - op[start:][-n_bars])
        windows[label] = {
            "delta": net_d,
            "volume": tot_v,
            "imbalance": net_d / tot_v if tot_v > 0 else None,
            "price_change": move,
            "cvd_slope": net_d / (sec / 60.0),
            "efficiency": None if math.isclose(net_d, 0.0, abs_tol=1e-12 * max(tot_v, 1.0)) else move / abs(net_d),
        }

    # Delta z-score over last 20 bars
    if len(delta) >= 20 and float(np.std(delta[-20:], ddof=1)) > 1e-12:
        d_z = float((delta[-1] - np.mean(delta[-20:])) / np.std(delta[-20:], ddof=1))
    else:
        d_z = 0.0

    cur_win = windows.get(interval, {})
    return {
        "available": True,
        "interval": interval,
        "cvd": float(cvd[-1]),
        "delta": float(delta[-1]),
        "delta_zscore": d_z,
        "imbalance": cur_win.get("imbalance"),
        "cvd_slope": cur_win.get("cvd_slope"),
        "efficiency": cur_win.get("efficiency"),
        "cvd_direction": "up" if (cur_win.get("cvd_slope") or 0.0) > 0 else "down" if (cur_win.get("cvd_slope") or 0.0) < 0 else "flat",
        "divergence": divergence,
        "divergence_layer": divergence_layer,
        "windows": windows,
    }


# ---------------------------------------------------------------------------
# 3. OrderBook OFI, Depth Recovery, Passive Absorption & Anti-Spoofing Heat Walls
# ---------------------------------------------------------------------------

class OrderBookState:
    """Best-quote batched OFI, 5-level OBI, spread_bps, and 20%-drawdown depth recovery tracker."""

    def __init__(self, bids: list[tuple[float, float]], asks: list[tuple[float, float]]) -> None:
        self.bids = {float(p): float(q) for p, q in bids if float(p) > 0 and float(q) > 0}
        self.asks = {float(p): float(q) for p, q in asks if float(p) > 0 and float(q) > 0}
        self.top = self._compute_top()
        self.samples: deque[tuple[float, float, float, float]] = deque(maxlen=5000)

    def _compute_top(self) -> tuple[float, float, float, float, float, float]:
        if not self.bids or not self.asks:
            raise ValueError("empty orderbook side")
        b5 = nlargest(5, self.bids)
        a5 = nsmallest(5, self.asks)
        if b5[0] >= a5[0]:
            raise ValueError("crossed orderbook")
        return (
            b5[0],
            self.bids[b5[0]],
            a5[0],
            self.asks[a5[0]],
            sum(self.bids[p] for p in b5),
            sum(self.asks[p] for p in a5),
        )

    def apply_snapshot_update(
        self,
        ts: float,
        bids: list[tuple[float, float]],
        asks: list[tuple[float, float]],
    ) -> None:
        b0, qb0, a0, qa0, _, _ = self.top
        for p, q in bids:
            pf, qf = float(p), float(q)
            if qf > 0:
                self.bids[pf] = qf
            else:
                self.bids.pop(pf, None)
        for p, q in asks:
            pf, qf = float(p), float(q)
            if qf > 0:
                self.asks[pf] = qf
            else:
                self.asks.pop(pf, None)
        self.top = self._compute_top()
        b, qb, a, qa, bd, ad = self.top
        ofi = qb * (b >= b0) - qb0 * (b <= b0) - qa * (a <= a0) + qa0 * (a >= a0)
        self.samples.append((float(ts), float(ofi), float(bd), float(ad)))
        while self.samples and self.samples[0][0] < ts - 300.0:
            self.samples.popleft()

    def features(self, now: float) -> dict[str, object]:
        b, _, a, _, bd, ad = self.top
        recent = [s for s in self.samples if s[0] > now - 60.0]
        res: dict[str, object] = {
            "quality": "live",
            "bid": b,
            "ask": a,
            "spread_bps": (a - b) * 20000.0 / (a + b),
            "bid_depth": bd,
            "ask_depth": ad,
            "obi": (bd - ad) / (bd + ad) if (bd + ad) > 0 else 0.0,
            "ofi_1m": sum(s[1] for s in recent),
            "ofi_5m": sum(s[1] for s in self.samples if s[0] > now - 300.0),
        }
        for idx, side in ((2, "bid"), (3, "ask")):
            recovery = None
            if len(recent) >= 3:
                low_i = min(range(len(recent)), key=lambda j: recent[j][idx])
                low_v = recent[low_i][idx]
                peak_v = max(s[idx] for s in recent[: low_i + 1])
                if low_v <= 0.80 * peak_v and peak_v > low_v:
                    recovery = (recent[-1][idx] - low_v) / (peak_v - low_v)
            res[f"{side}_recovery"] = recovery
        return res


def detect_micro_events(
    trades: list[tuple[float, float, float]],
    book_features: dict[str, object],
    now: float,
) -> list[str]:
    """Detect frozen 4m+1m breakout confirmation/rejection and passive iceberg absorption candidates."""
    split = now - 60.0
    before = [p for ts, p, _ in trades if ts <= split]
    after = [(p, q) for ts, p, q in trades if ts > split]
    if len(before) < 10 or len(after) < 5:
        return []
    hi, lo = max(before), min(before)
    close = after[-1][0]
    spread = float(book_features["ask"]) - float(book_features["bid"])
    out: list[str] = []
    tot_abs_q = sum(abs(q) for _, q in after)
    imbalance = sum(q for _, q in after) / tot_abs_q if tot_abs_q > 0 else 0.0

    for side, sign, edge, rec_key in [
        ("BUY", 1, hi, "ask_recovery"),
        ("SELL", -1, lo, "bid_recovery"),
    ]:
        if any(sign * (p - edge) > 0 for p, _ in after):
            if all(sign * (p - edge) > 0 for p, _ in after[-3:]):
                out.append(f"{side}_BREAKOUT_CANDIDATE")
            elif sign * (close - edge) <= 0:
                out.append(f"{side}_BREAKOUT_REJECTION")
        progress = sign * (close - after[0][0])
        rec = float(book_features.get(rec_key) or 0.0)
        if sign * imbalance >= 0.40 and progress <= spread and rec >= 0.70:
            out.append(f"{side}_ABSORPTION_CANDIDATE")
    return out


def evaluate_persistent_heat_walls(
    minute_buckets: dict[int, dict[int, tuple[float, float, int]]],
    *,
    now_sec: float,
    price: float,
    bin_size: float,
    atr: float | None = None,
    wall_mult: float = 2.0,
) -> dict[str, object]:
    """Identify anti-spoofing resting liquidity walls (>= 2x median + persistence minutes) & +-1ATR ratio."""
    w_sec = 300
    lo_m = int((now_sec - w_sec) // 60) * 60
    mins = {m: row for m, row in minute_buckets.items() if m >= now_sec - 2400}
    recent_rows = [r for m, r in mins.items() if m >= lo_m]
    if not recent_rows:
        return {"available": False}

    agg: dict[int, list[float]] = {}
    for row in recent_rows:
        for i, (bq, aq, cnt) in row.items():
            if cnt <= 0:
                continue
            cell = agg.setdefault(i, [0.0, 0.0, 0.0])
            cell[0] += bq
            cell[1] += aq
            cell[2] += cnt
    avg = {i: (v[0] / v[2], v[1] / v[2]) for i, v in agg.items() if v[2] > 0}
    totals = [x + y for x, y in avg.values() if x + y > 0]
    if len(totals) < 6:
        return {"available": False}
    med = float(median(totals))
    if med <= 0:
        return {"available": False}

    med_by_m: dict[int, float] = {}
    for m, row in mins.items():
        ts_vals = [(bq + aq) / c for bq, aq, c in row.values() if c > 0 and (bq + aq) > 0]
        if len(ts_vals) >= 6:
            med_by_m[m] = float(median(ts_vals))
    order = sorted(mins, reverse=True)

    def _persist(bin_i: int, side_idx: int) -> int:
        n_cont = 0
        last_m: int | None = None
        for m in order:
            if last_m is not None and last_m - m > 120:
                break
            cell = mins[m].get(bin_i)
            mm = med_by_m.get(m)
            if not cell or not mm or cell[2] <= 0 or (cell[side_idx] / cell[2]) < wall_mult * mm:
                break
            n_cont += 1
            last_m = m
        return n_cont

    pi = _bin_idx(price, bin_size)
    bid_walls = []
    for bq, i in sorted(((v[0], i) for i, v in avg.items() if i < pi and v[0] >= wall_mult * med), reverse=True)[:2]:
        p_min = _persist(i, 0)
        bid_walls.append(
            {"price": round((i + 0.5) * bin_size, 8), "multiple": round(bq / med, 2), "persist_min": p_min}
        )
    ask_walls = []
    for aq, i in sorted(((v[1], i) for i, v in avg.items() if i > pi and v[1] >= wall_mult * med), reverse=True)[:2]:
        p_min = _persist(i, 1)
        ask_walls.append(
            {"price": round((i + 0.5) * bin_size, 8), "multiple": round(aq / med, 2), "persist_min": p_min}
        )

    local_ba_ratio = None
    if atr and atr > 0:
        lo_i, hi_i = _bin_idx(price - atr, bin_size), _bin_idx(price + atr, bin_size)
        b_sum = sum(avg[i][0] for i in range(lo_i, pi) if i in avg)
        a_sum = sum(avg[i][1] for i in range(pi + 1, hi_i + 1) if i in avg)
        if b_sum > 0 and a_sum > 0:
            local_ba_ratio = round(b_sum / a_sum, 4)

    return {
        "available": True,
        "bid_walls": bid_walls,
        "ask_walls": ask_walls,
        "local_1atr_bid_ask_ratio": local_ba_ratio,
    }


# ---------------------------------------------------------------------------
# 4. Options Volatility & Skew Metrics (Strict Dual-Sided ATM IV & Non-Extrapolated RR25)
# ---------------------------------------------------------------------------

def _interp_iv25(points: list[tuple[float, float]]) -> float | None:
    prev: tuple[float, float] | None = None
    for delta, iv in sorted(points):
        if delta == 0.25:
            return iv
        if delta > 0.25:
            if prev is not None:
                d0, v0 = prev
                return v0 + (iv - v0) * (0.25 - d0) / (delta - d0)
            return None
        prev = (delta, iv)
    return None


def compute_max_pain(call_oi: dict[float, float], put_oi: dict[float, float]) -> float | None:
    """Piecewise-linear slope crossing strike minimizing total intrinsic payout at expiry."""
    strikes = sorted(set(call_oi) | set(put_oi))
    if not strikes or (sum(call_oi.values()) + sum(put_oi.values())) <= 0:
        return None
    slope = -sum(put_oi.values())
    for k in strikes:
        slope += call_oi.get(k, 0.0) + put_oi.get(k, 0.0)
        if slope >= 0:
            return k
    return strikes[-1]


def compute_options_metrics(
    contracts: list[dict[str, float | str]],
    index_price: float,
    hours_to_expiry: float,
) -> dict[str, object]:
    """Compute dual-sided ATM IV, non-extrapolated RR25, Max Pain, PCR, and unsigned Gamma peak."""
    oi: dict[str, dict[float, float]] = {"C": {}, "P": {}}
    wings: dict[str, list[tuple[float, float]]] = {"C": [], "P": []}
    ivs: dict[float, dict[str, float]] = {}
    gamma: dict[float, float] = {}

    for item in contracts:
        side = str(item["side"])
        strike = float(item["strike"])
        if side not in ("C", "P") or strike <= 0:
            continue
        iv = item.get("iv")
        if isinstance(iv, (int, float)) and iv > 0:
            ivs.setdefault(strike, {})[side] = float(iv)
            if "delta" in item and item["delta"] is not None:
                d = float(item["delta"]) * (1.0 if side == "C" else -1.0)
                if 0.0 <= d <= 1.0:
                    wings[side].append((d, float(iv)))
        if "oi" in item and item["oi"] is not None and float(item["oi"]) >= 0:
            oi_v = float(item["oi"])
            oi[side][strike] = oi_v
            if oi_v > 0 and "gamma" in item and item["gamma"] is not None:
                gamma[strike] = gamma.get(strike, 0.0) + oi_v * float(item["gamma"])

    atm_strike = None
    if index_price > 0 and contracts:
        nearest = min({float(c["strike"]) for c in contracts}, key=lambda k: (abs(k - index_price), k))
        if len(ivs.get(nearest, {})) == 2:
            atm_strike = nearest

    c_iv25, p_iv25 = _interp_iv25(wings["C"]), _interp_iv25(wings["P"])
    gross_gamma = sum(gamma.values())
    peak_strike = max(gamma, key=gamma.get) if gross_gamma > 0 else None

    return {
        "hours_to_expiry": float(hours_to_expiry),
        "atm_strike": atm_strike,
        "atm_iv": float(mean(ivs[atm_strike].values())) if atm_strike is not None else None,
        "call_iv25": c_iv25,
        "put_iv25": p_iv25,
        "rr25": (c_iv25 - p_iv25) if (c_iv25 is not None and p_iv25 is not None) else None,
        "pcr_oi": sum(oi["P"].values()) / sum(oi["C"].values()) if sum(oi["C"].values()) > 0 else None,
        "max_pain": compute_max_pain(oi["C"], oi["P"]),
        "gamma_peak_strike": peak_strike,
        "gamma_peak_share": gamma[peak_strike] / gross_gamma if peak_strike is not None else None,
        "net_gex": None,
        "position_sign_known": False,
    }


# ---------------------------------------------------------------------------
# 5. Price Action Structure, EMA20 Dynamics & 5 Market Cycle Classifier
# ---------------------------------------------------------------------------

def classify_price_action_structure(df: pd.DataFrame, lookback: int = 30) -> dict[str, object]:
    """Quantify causal EMA20 slope, 20-Gap-Bar pullbacks, barbwire congestion, and 5 market cycles."""
    if len(df) < max(25, lookback) or any(c not in df.columns for c in ("open", "high", "low", "close", "ema20", "atr")):
        return {"available": False}

    sub = df.tail(lookback)
    atr = float(sub["atr"].iloc[-1])
    ema_now = float(sub["ema20"].iloc[-1])
    ema_prev = float(sub["ema20"].iloc[-10])
    if not (math.isfinite(atr) and atr > 0 and math.isfinite(ema_now) and math.isfinite(ema_prev)):
        return {"available": False}

    ema_slope_atr = (ema_now - ema_prev) / (10.0 * atr)
    closes = sub["close"].to_numpy(dtype=float)
    opens = sub["open"].to_numpy(dtype=float)
    highs = sub["high"].to_numpy(dtype=float)
    lows = sub["low"].to_numpy(dtype=float)
    emas = sub["ema20"].to_numpy(dtype=float)

    above_ratio = float(np.mean(closes[-20:] > emas[-20:]))
    below_ratio = float(np.mean(closes[-20:] < emas[-20:]))
    span_atr = (float(np.max(highs[-20:])) - float(np.min(lows[-20:]))) / atr

    # Count consecutive prior bars completely above or below EMA20 before current bar (20 Gap Bars setup)
    prior_above_gap = 0
    for j in range(len(sub) - 2, -1, -1):
        if lows[j] > emas[j]:
            prior_above_gap += 1
        else:
            break
    prior_below_gap = 0
    for j in range(len(sub) - 2, -1, -1):
        if highs[j] < emas[j]:
            prior_below_gap += 1
        else:
            break

    # Barbwire detection: narrow span (< 3 ATR) or flat EMA with heavy doji/overlap
    ranges = np.maximum(highs[-10:] - lows[-10:], 1e-12)
    body_ratios = np.abs(closes[-10:] - opens[-10:]) / ranges
    ema_crosses = int(np.sum((lows[-10:] <= emas[-10:]) & (highs[-10:] >= emas[-10:])))
    is_barbwire = bool(span_atr < 3.0 or (abs(ema_slope_atr) < 0.04 and ema_crosses >= 6 and np.mean(body_ratios) < 0.42))

    # Classify into the 5 Al Brooks cycles
    if ema_slope_atr >= 0.14 and above_ratio >= 0.85:
        cycle = "极速上涨"
    elif ema_slope_atr <= -0.14 and below_ratio >= 0.85:
        cycle = "极速下跌"
    elif ema_slope_atr >= 0.045 and above_ratio >= 0.65:
        cycle = "上涨通道"
    elif ema_slope_atr <= -0.045 and below_ratio >= 0.65:
        cycle = "下跌通道"
    else:
        cycle = "震荡区间"

    return {
        "available": True,
        "cycle": cycle,
        "atr": atr,
        "ema20": ema_now,
        "ema_slope_atr": round(ema_slope_atr, 4),
        "above_ema_ratio": round(above_ratio, 4),
        "span_20_atr": round(span_atr, 4),
        "prior_above_gap_bars": prior_above_gap,
        "prior_below_gap_bars": prior_below_gap,
        "is_20_gap_pullback_buy": bool(prior_above_gap >= 20 and lows[-1] <= emas[-1] and closes[-1] >= opens[-1]),
        "is_20_gap_pullback_sell": bool(prior_below_gap >= 20 and highs[-1] >= emas[-1] and closes[-1] <= opens[-1]),
        "is_barbwire": is_barbwire,
        "upper_20": float(np.max(highs[-20:])),
        "lower_20": float(np.min(lows[-20:])),
    }
