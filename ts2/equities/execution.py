"""Realistic offline A-share daily unadjusted execution & independent holdings reconciliation."""
from __future__ import annotations

from dataclasses import dataclass
from math import floor, isfinite

import numpy as np
import pandas as pd

from ..config import DEFAULT_EQUITY_CAPITAL


@dataclass
class _Position:
    close: float
    factor: float
    amount: float
    shares: int = 0
    pending: int = 0
    stale: int = 0


def calculate_fees(
    value: float, is_sell: bool, date_int: int, cost_mult: float
) -> tuple[float, float, float, float]:
    """Return (commission, transfer_fee, stamp_tax, impact_cost) in CNY."""
    commission = max(5.0, value * 0.0003) * cost_mult
    impact = value * 0.0005 * cost_mult
    transfer = value * (0.00001 if date_int >= 20220429 else 0.00002)
    stamp = value * (0.0005 if date_int >= 20230828 else 0.001) if is_sell else 0.0
    return commission, transfer, stamp, impact


def price_limit_band(code: str, date_int: int, is_st: bool) -> float:
    """Return daily price limit ratio for Shanghai/Shenzhen stocks."""
    digits = code.lower().removeprefix("sh").removeprefix("sz").lstrip(".")
    if digits.startswith("68") or (digits.startswith("30") and date_int >= 20200824):
        return 0.20
    return 0.05 if is_st and date_int < 20260706 else 0.10


def round_lot(code: str, qty: float) -> int:
    """Apply A-share board lot rules (STAR 688xxx >= 200 shares; main/ChiNext 100-share lots)."""
    is_star = code.lower().removeprefix("sh").lstrip(".").startswith("68")
    if is_star:
        return int(qty) if qty >= 200 else 0
    return int(qty // 100) * 100


def _validate_inputs(
    panel: pd.DataFrame, targets: dict[pd.Timestamp, dict[str, float]]
) -> pd.DatetimeIndex:
    idx = panel.index
    if (
        panel.empty
        or idx.names != ["date", "code"]
        or not idx.is_unique
        or any((level < 0).any() for level in idx.codes)
    ):
        raise ValueError("expected unique (date, code) MultiIndex panel")
    dates = idx.unique("date").sort_values()
    if not isinstance(dates, pd.DatetimeIndex) or dates.tz is not None or not dates.equals(dates.normalize()):
        raise ValueError("use tz-naive normalized local trading dates")
    for day, weights in targets.items():
        if (
            day not in dates
            or not isinstance(day, pd.Timestamp)
            or sum(weights.values()) > 1.000000001
            or any(
                not isinstance(c, str) or c not in idx.levels[1] or not isfinite(w) or w < 0
                for c, w in weights.items()
            )
        ):
            raise ValueError(f"invalid signal date or weights at {day}")
    return dates


def replay(
    panel: pd.DataFrame,
    targets: dict[pd.Timestamp, dict[str, float]],
    *,
    capital: float = DEFAULT_EQUITY_CAPITAL,
    cost_mult: float = 1.0,
    adv_cap_ratio: float = 0.01,
    extra_slip_bps: float = 0.0,
    limit_buffer_bps: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute long-only A-share targets on daily unadjusted quotes with strict T+1 open fills."""
    if (
        not isfinite(capital)
        or capital <= 0
        or not isfinite(cost_mult)
        or cost_mult < 0
        or not (0.0 < adv_cap_ratio <= 1.0)
        or not isfinite(extra_slip_bps)
        or extra_slip_bps < 0
        or not isfinite(limit_buffer_bps)
        or limit_buffer_bps < 0
    ):
        raise ValueError("invalid capital, cost multiplier, adv_cap_ratio, extra_slip_bps, or limit_buffer_bps")
    buf_frac = limit_buffer_bps / 10_000.0
    extra_slip_frac = extra_slip_bps / 10_000.0
    dates = _validate_inputs(panel, targets)
    if not panel.index.is_monotonic_increasing or not panel.index.levels[0].is_monotonic_increasing:
        panel = panel.sort_index()

    cols: dict[str, np.ndarray] = {}
    for key in (
        "open",
        "close",
        "amount",
        "factor",
        "limit_up",
        "limit_down",
        "pre_close",
        "tradable",
        "st",
        "delisted",
    ):
        if key in panel or key in ("open", "close", "amount", "factor"):
            vals = panel[key].to_numpy()
            cols[key] = vals if vals.dtype.kind in "biuf" else panel[key].to_numpy(dtype=float, na_value=np.nan)

    idx = panel.index
    date_ids, name_ids = idx.codes
    starts = np.searchsorted(date_ids, idx.levels[0].get_indexer(dates))
    names = {code: i for i, code in enumerate(idx.levels[1])}
    rows = np.empty(len(names), dtype=np.intp)

    cash = peak = previous = float(capital)
    book: dict[str, _Position] = {}
    ledger: list[tuple] = []
    orders: list[tuple] = []
    signal_day: pd.Timestamp | None = None

    for day, first, end in zip(dates, starts, [*starts[1:], len(panel)]):
        rows.fill(-1)
        rows[name_ids[first:end]] = np.arange(first, end)
        date_int = day.year * 10000 + day.month * 100 + day.day
        traded = fees = loss = 0.0
        instructions: list[tuple[bool, str, float, int, str]] = []
        observations: dict[str, tuple[int | None, bool]] = {}

        for code in sorted(book.keys() | targets.get(day, {}).keys()):
            i = int(rows[names[code]])
            gone = i >= 0 and "delisted" in cols and bool(cols["delisted"][i] == 1)
            if i < 0 or gone or ("tradable" in cols and cols["tradable"][i] != 1):
                i = None
            observations[code] = (i, gone)
            if code not in book:
                continue
            p = book[code]
            if i is not None:
                factor = float(cols["factor"][i])
                if not isfinite(factor) or factor <= 0:
                    raise ValueError(f"invalid adjustment factor {day} {code}")
                if factor != p.factor:
                    ratio = factor / p.factor
                    p.close /= ratio
                    p.factor = factor
                    target_sh = round((p.shares + p.pending) * ratio)
                    exact = p.shares * ratio
                    p.shares = floor(exact + 1e-9)
                    cash += max(0.0, exact - p.shares) * p.close
                    p.pending = target_sh - p.shares if p.pending else 0

            if not p.pending:
                continue
            price = float(cols["open"][i]) if i is not None else np.nan
            is_sell = p.pending < 0
            blocked = ""
            if not isfinite(price) or price <= 0:
                blocked = "halt"
            else:
                ref = float(cols["pre_close"][i]) if "pre_close" in cols else p.close
                if not isfinite(ref) or ref <= 0:
                    ref = p.close
                band = price_limit_band(code, date_int, "st" in cols and bool(cols["st"][i] == 1))
                lim_key = "limit_down" if is_sell else "limit_up"
                limit = float(cols[lim_key][i]) if lim_key in cols else np.nan
                if not isfinite(limit) or limit <= 0:
                    limit = floor(ref * (1.0 - band if is_sell else 1.0 + band) * 100.0 + 0.50000001) / 100.0
                if buf_frac > 0.0:
                    if (is_sell and price <= limit * (1.0 + buf_frac) + 1e-7) or (
                        not is_sell and price >= limit * (1.0 - buf_frac) - 1e-7
                    ):
                        blocked = lim_key
                elif (is_sell and price <= limit + 1e-7) or (not is_sell and price >= limit - 1e-7):
                    blocked = lim_key

            qty = 0
            if not blocked:
                cap = int(p.amount * adv_cap_ratio / price)
                desired = min(abs(p.pending), cap)
                qty = desired if is_sell and desired == p.shares else round_lot(code, desired)
                if not qty:
                    blocked = "capacity" if cap < abs(p.pending) else "lot"
                    if blocked == "lot":
                        p.pending = 0
            instructions.append((not is_sell, code, price, qty, blocked))

        def _fees_with_slip(val: float, sell_flag: bool) -> tuple[float, float, float, float]:
            cm, tf, st, imp = calculate_fees(val, sell_flag, date_int, cost_mult)
            if extra_slip_frac > 0.0:
                imp += val * extra_slip_frac
            return cm, tf, st, imp

        wanted = sum(
            q * px + sum(_fees_with_slip(q * px, False))
            for is_buy, _, px, q, _ in instructions
            if is_buy and q
        )
        for is_buy, code, price, qty, status in sorted(instructions):
            p = book[code]
            if is_buy and qty:
                value = qty * price
                scale = cash / wanted if wanted > cash else 1.0
                wanted -= value + sum(_fees_with_slip(value, False))
                if scale < 1.0:
                    qty = round_lot(code, qty * scale)
                if not qty:
                    status = "cash"
            breakdown = (0.0, 0.0, 0.0, 0.0)
            value = 0.0
            if qty:
                value = qty * price
                breakdown = _fees_with_slip(value, not is_buy)
                charge = sum(breakdown)
                delta_cash = (-value if is_buy else value) - charge
                if cash + delta_cash < 0:
                    qty, value, breakdown, status = 0, 0.0, (0.0, 0.0, 0.0, 0.0), "cash"
                else:
                    cash += delta_cash
                    fees += charge
                    traded += value
                    p.shares += qty if is_buy else -qty
                    p.pending -= qty if is_buy else -qty
                    status = "partial" if p.pending else "filled"
            orders.append(
                (
                    day,
                    signal_day,
                    code,
                    "buy" if is_buy else "sell",
                    qty,
                    price,
                    value,
                    *breakdown,
                    sum(breakdown),
                    status,
                )
            )

        for code, (i, gone) in observations.items():
            close = float(cols["close"][i]) if i is not None else np.nan
            p = book.get(code)
            if gone or not isfinite(close) or close <= 0:
                if p is not None:
                    p.stale += 1
                    if gone or p.stale > 60:
                        loss += p.shares * p.close
                        del book[code]
                continue
            amount = float(cols["amount"][i])
            factor = float(cols["factor"][i])
            if not isfinite(factor) or factor <= 0:
                raise ValueError(f"invalid close adjustment factor {day} {code}")
            if p is None:
                p = book[code] = _Position(close, factor, 0.0)
            p.close, p.stale = close, 0
            p.amount = amount if isfinite(amount) and amount > 0 else 0.0

        equity = cash + sum(p.shares * p.close for p in book.values())
        peak = max(peak, equity)
        ledger.append(
            (
                equity,
                equity / previous - 1.0 if previous else 0.0,
                equity / peak - 1.0,
                cash,
                sum(p.shares > 0 for p in book.values()),
                traded / previous if previous else 0.0,
                fees,
                sum(p.stale > 0 and p.shares > 0 for p in book.values()),
                loss,
            )
        )
        previous = equity

        if day in targets:
            signal_day = day
            for code, p in book.items():
                weight = targets[day].get(code, 0.0)
                goal = round_lot(code, equity * weight / p.close)
                p.pending = goal - p.shares
        book = {c: p for c, p in book.items() if p.shares or p.pending}

    ledger_df = pd.DataFrame(
        ledger,
        index=dates,
        columns=[
            "equity",
            "returns",
            "drawdown",
            "cash",
            "positions",
            "turnover",
            "costs",
            "stale",
            "writeoff",
        ],
    )
    orders_df = pd.DataFrame(
        orders,
        columns=[
            "date",
            "signal_date",
            "code",
            "side",
            "quantity",
            "price",
            "notional",
            "commission",
            "transfer",
            "stamp",
            "impact",
            "costs",
            "status",
        ],
    )
    return ledger_df, orders_df


def audit_holdings(
    panel: pd.DataFrame, ledger: pd.DataFrame, orders: pd.DataFrame
) -> dict[pd.Timestamp, dict[str, float]]:
    """Independently reconstruct daily holdings from filled orders and verify equity-cash identity."""
    trades = orders.loc[orders["quantity"].gt(0)].copy()
    trades["delta"] = trades["quantity"].where(trades["side"] == "buy", -trades["quantity"])
    trade_map = {d: dict(zip(g["code"], g["delta"])) for d, g in trades.groupby("date")}

    qty: dict[str, int] = {}
    mark: dict[str, float] = {}
    factor_map: dict[str, float] = {}
    missing: dict[str, int] = {}

    idx = panel.index
    prices = panel["close"].to_numpy(dtype=float)
    ratios = panel["factor"].to_numpy(dtype=float)
    active = panel["tradable"].to_numpy(dtype=bool)
    gone = panel["delisted"].to_numpy(dtype=bool)
    ids = {c: i for i, c in enumerate(idx.levels[1])}
    sessions = ledger.index
    starts = np.searchsorted(idx.codes[0], idx.levels[0].get_indexer(sessions))
    lookup = np.empty(len(ids), dtype=int)

    output: dict[pd.Timestamp, dict[str, float]] = {}
    sums: list[float] = []
    save_days = set(sessions[~sessions.to_period("M").duplicated()])

    for day, a, b in zip(sessions, starts, [*starts[1:], len(panel)]):
        lookup.fill(-1)
        lookup[idx.codes[1][a:b]] = np.arange(a, b)
        changes = trade_map.get(day, {})
        for code in set(qty) | set(changes):
            i = lookup[ids[code]]
            if i < 0 or not active[i]:
                if code in changes:
                    raise ValueError(f"halted fill detected on {day} for {code}")
                missing[code] = missing.get(code, 0) + 1
                if missing[code] > 60 or (i >= 0 and gone[i]):
                    qty.pop(code, None)
                continue
            missing[code] = 0
            n = qty.get(code, 0)
            if n:
                n = int(np.floor(n * (ratios[i] / factor_map[code]) + 1e-9))
            n += int(changes.get(code, 0))
            if n < 0:
                raise ValueError(f"negative share inventory on {day} for {code}")
            mark[code], factor_map[code] = prices[i], ratios[i]
            if n:
                qty[code] = n
            else:
                qty.pop(code, None)
        values = {c: n * mark[c] for c, n in qty.items()}
        sums.append(sum(values.values()))
        if day in save_days:
            output[day] = values

    np.testing.assert_allclose(sums, (ledger["equity"] - ledger["cash"]).to_numpy(), atol=1e-6)
    return output
