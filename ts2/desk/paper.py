"""Offline paper-trading book for Track A (A-share board-lot order sheets) & Track B intraday signal preview."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ALL_BANDS, DEFAULT_EQUITY_CAPITAL, DataPaths, INTRADAY_TF_PAIR
from ..data.store import AShareDataset, CausalStore
from ..equities.execution import calculate_fees, round_lot
from ..equities.factors import build_ts2_equity_panel
from ..equities.hedge import diagnose_hedge_fracture, estimate_rolling_beta
from ..equities.portfolio import build_targets
from ..intraday.aggregator import aggregate_orderflow_vote
from ..intraday.deciders import AblationConfig, RulePADecider
from ..intraday.microstructure import (
    classify_price_action_structure,
    compute_dynamic_profile,
    compute_tradeflow_features,
)

TS2_PAPER_PRESETS: dict[str, dict[str, object]] = {
    "ts2_sm_hedged_im": dict(
        description="TS2 中小盘异构正交旗舰 (20-50 def3 + 50-100 ortho_mid + 新仓跳空过滤) + 20% IM 保证金预留",
        equity_alloc=0.80,
        hedge_index="000852",
        cadence="monthly",
        sleeves=(
            dict(band="20-50", weight=0.50, score="ts2_small_def3", weighting="equal", buffer_mult=2, holding_bonus=0.0),
            dict(band="50-100", weight=0.50, score="ts2_ortho_mid", weighting="score_invvol", buffer_mult=3, holding_bonus=0.06),
        ),
    ),
    "ts2_all4_flagship": dict(
        description="TS2 全四档正交旗舰纯多头 (20-50 def3 + 50-200 ortho_mid + 200-500 双估值锚 ortho_large + 新仓跳空过滤)",
        equity_alloc=1.00,
        hedge_index=None,
        cadence="monthly",
        sleeves=(
            dict(band="20-50", weight=0.25, score="ts2_small_def3", weighting="equal", buffer_mult=2, holding_bonus=0.0),
            dict(band="50-100", weight=0.25, score="ts2_ortho_mid", weighting="score_invvol", buffer_mult=3, holding_bonus=0.06),
            dict(band="100-200", weight=0.25, score="ts2_ortho_mid", weighting="score_invvol", buffer_mult=3, holding_bonus=0.06),
            dict(band="200-500", weight=0.25, score="ts2_ortho_large", weighting="score_invvol", buffer_mult=3, holding_bonus=0.06),
        ),
    ),
    "ts2_all4_dual_hedged_ic_im": dict(
        description="TS2 全四档市值匹配双指数对冲旗舰 (20-100亿对冲IM 000852 + 100-500亿对冲IC 000905 + 20%保证金预留)",
        equity_alloc=0.80,
        hedge_index="000852(IM,50%)+000905(IC,50%)",
        cadence="monthly",
        sleeves=(
            dict(band="20-50", weight=0.25, score="ts2_small_def3", weighting="equal", buffer_mult=2, holding_bonus=0.0),
            dict(band="50-100", weight=0.25, score="ts2_ortho_mid", weighting="score_invvol", buffer_mult=3, holding_bonus=0.06),
            dict(band="100-200", weight=0.25, score="ts2_ortho_mid", weighting="score_invvol", buffer_mult=3, holding_bonus=0.06),
            dict(band="200-500", weight=0.25, score="ts2_ortho_large", weighting="score_invvol", buffer_mult=3, holding_bonus=0.06),
        ),
    ),
    "ts2_mid_biweekly_fast": dict(
        description="TS2 中盘 10 交易日双周频快变量增强 (50-200 亿 ts2_biweekly_fast，含隔夜减日内反转与成交额稳定性)",
        equity_alloc=1.00,
        hedge_index=None,
        cadence="biweekly",
        sleeves=(
            dict(band="50-100", weight=0.50, score="ts2_biweekly_fast", weighting="score_invvol", buffer_mult=2, holding_bonus=0.04),
            dict(band="100-200", weight=0.50, score="ts2_biweekly_fast", weighting="score_invvol", buffer_mult=2, holding_bonus=0.04),
        ),
    ),
}


def _append_audit(book_dir: Path, record: dict[str, object]) -> None:
    entry = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), **record)
    with (book_dir / "paper_ledger.jsonl").open("a", encoding="utf8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def init_paper_book(
    book_dir: Path,
    *,
    preset: str = "ts2_sm_hedged_im",
    capital: float = DEFAULT_EQUITY_CAPITAL,
    overwrite: bool = False,
) -> Path:
    """Create a local offline paper-trading book and JSONL audit log."""
    if preset not in TS2_PAPER_PRESETS:
        raise ValueError(f"unknown TS2 preset: {preset}")
    if capital <= 0:
        raise ValueError("capital must be positive")
    book_dir.mkdir(parents=True, exist_ok=True)
    book_path = book_dir / "paper_book.json"
    if book_path.exists() and not overwrite:
        raise FileExistsError(f"paper book already exists: {book_path}")

    state = dict(
        version="ts2-paper-v2",
        mode="OFFLINE_PAPER_ONLY",
        preset=preset,
        description=TS2_PAPER_PRESETS[preset]["description"],
        created_utc=datetime.now(timezone.utc).isoformat(),
        initial_capital=float(capital),
        peak_equity=float(capital),
        cash=float(capital),
        positions={},
        futures_shorts=[],
        last_signal_date=None,
        last_mark_date=None,
        rebalance_count=0,
    )
    book_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf8")
    _append_audit(book_dir, dict(event="init", preset=preset, capital=float(capital)))
    return book_path


def load_paper_book(book_dir: Path) -> dict[str, object]:
    book_path = book_dir / "paper_book.json"
    if not book_path.exists():
        raise FileNotFoundError(f"missing paper book at {book_path}")
    return json.loads(book_path.read_text(encoding="utf8"))


def plan_rebalance_from_sample(
    book: dict[str, object],
    sample_on_date: pd.DataFrame,
    signal_date: pd.Timestamp,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Generate an executable A-share board-lot order sheet with sell-before-buy & 1% ADV check."""
    preset_cfg = TS2_PAPER_PRESETS[str(book["preset"])]
    equity_alloc = float(preset_cfg["equity_alloc"])
    current_pos: dict[str, dict] = dict(book.get("positions") or {})
    date_int = signal_date.year * 10000 + signal_date.month * 100 + signal_date.day

    prices = sample_on_date.set_index("code")["close"].to_dict()
    amounts = sample_on_date.set_index("code")["adv"].to_dict()
    ind_lookup = sample_on_date.set_index("code")["industry"].to_dict()

    pos_value = sum(
        int(info["shares"]) * float(prices.get(code, info.get("cost_price", 0.0)))
        for code, info in current_pos.items()
    )
    total_equity = float(book["cash"]) + pos_value
    stock_budget = total_equity * equity_alloc

    target_weights: dict[str, float] = {}
    code_meta: dict[str, tuple[str, str, float]] = {}
    for sleeve in preset_cfg["sleeves"]:  # type: ignore[union-attr]
        sub = sample_on_date[sample_on_date["band"] == sleeve["band"]].copy()
        if sub.empty:
            raise ValueError(f"no eligible stocks for band {sleeve['band']} on {signal_date.date()}")
        plan = build_targets(
            sub,
            str(sleeve["score"]),
            pd.DatetimeIndex([signal_date]),
            industry_neutral=True,
            buffer_mult=int(sleeve["buffer_mult"]),
            holding_bonus=float(sleeve["holding_bonus"]),
            initial_held=set(current_pos),
            entry_gap_exclude_fraction=0.20,
            weighting=str(sleeve["weighting"]),
        )[signal_date]
        sleeve_w = float(sleeve["weight"])
        sub_idx = sub.set_index("code")
        for code, w in plan.items():
            target_weights[code] = target_weights.get(code, 0.0) + w * sleeve_w
            code_meta[code] = (
                str(sub_idx.loc[code, "band"]),
                str(sub_idx.loc[code, "industry"]),
                float(sub_idx.loc[code, sleeve["score"]]),
            )

    order_rows = []
    est_buy_cash = est_sell_cash = est_total_fees = 0.0
    for code in sorted(set(current_pos) | set(target_weights)):
        cur_sh = int(current_pos.get(code, {}).get("shares", 0))
        tgt_w = target_weights.get(code, 0.0)
        px = float(prices.get(code, current_pos.get(code, {}).get("cost_price", 0.0)))
        if px <= 0:
            continue
        tgt_sh = round_lot(code, (stock_budget * tgt_w) / px) if tgt_w > 0 else 0
        delta_sh = tgt_sh - cur_sh
        if delta_sh == 0:
            continue

        is_sell = delta_sh < 0
        qty = abs(delta_sh)
        notional = qty * px
        fee = sum(calculate_fees(notional, is_sell, date_int, 1.0))
        adv = float(amounts.get(code, np.nan))
        cap_ratio = notional / adv if np.isfinite(adv) and adv > 0 else np.nan
        cap_warn = "OVER_1PCT_ADV" if (np.isfinite(cap_ratio) and cap_ratio > 0.01) else "OK"
        high_adv_share = bool(np.isfinite(cap_ratio) and cap_ratio > 0.005)
        if is_sell:
            exec_hint = "VWAP_FULL_DAY" if high_adv_share else "TWAP_FIRST_30M_OR_VWAP"
        else:
            exec_hint = "OPEN_PLUS_TWAP_30M" if high_adv_share else "OPEN_AUCTION_OR_FIRST_30M"

        if is_sell:
            est_sell_cash += notional - fee
        else:
            est_buy_cash += notional + fee
        est_total_fees += fee

        band_lbl, ind_lbl, sc_val = code_meta.get(
            code, (current_pos.get(code, {}).get("band", "-"), ind_lookup.get(code, "-"), np.nan)
        )
        order_rows.append(
            dict(
                priority=1 if is_sell else 2,
                side="SELL" if is_sell else "BUY",
                code=code,
                band=band_lbl,
                industry=ind_lbl,
                ref_close=round(px, 2),
                current_shares=cur_sh,
                target_shares=tgt_sh,
                order_shares=qty,
                target_weight=round(tgt_w * equity_alloc, 5),
                est_notional=round(notional, 2),
                est_fees=round(fee, 2),
                adv_share=round(cap_ratio, 5) if np.isfinite(cap_ratio) else np.nan,
                capacity_check=cap_warn,
                exec_hint=exec_hint,
                score=round(sc_val, 4) if np.isfinite(sc_val) else np.nan,
            )
        )

    orders_df = pd.DataFrame(order_rows)
    if not orders_df.empty:
        orders_df = orders_df.sort_values(["priority", "est_notional"], ascending=[True, False]).reset_index(drop=True)

    summary = dict(
        signal_date=str(signal_date.date()),
        preset=book["preset"],
        total_equity=round(total_equity, 2),
        equity_alloc=equity_alloc,
        target_stock_budget=round(stock_budget, 2),
        margin_reserve_cash=round(total_equity * (1.0 - equity_alloc), 2),
        hedge_index=preset_cfg["hedge_index"],
        target_positions=len(target_weights),
        order_count=len(orders_df),
        sell_orders=int((orders_df["side"] == "SELL").sum()) if not orders_df.empty else 0,
        buy_orders=int((orders_df["side"] == "BUY").sum()) if not orders_df.empty else 0,
        est_sell_proceeds=round(est_sell_cash, 2),
        est_buy_required=round(est_buy_cash, 2),
        est_total_fees=round(est_total_fees, 2),
        projected_ending_cash=round(float(book["cash"]) + est_sell_cash - est_buy_cash, 2),
        capacity_warnings=int((orders_df["capacity_check"] != "OK").sum()) if not orders_df.empty else 0,
        _target_weights=target_weights,
        _code_bands={c: m[0] for c, m in code_meta.items()},
    )
    return orders_df, summary


def _compute_pit_futures_hedge_plan(
    ds: AShareDataset,
    preset_name: str,
    stock_budget: float,
    target_weights: dict[str, float],
    code_bands: dict[str, str],
    signal_date: pd.Timestamp,
) -> list[dict[str, object]]:
    """Compute strictly causal 60-day basket OLS beta, fracture status, and IC/IM (200 CNY/pt) short lots."""
    preset_cfg = TS2_PAPER_PRESETS[preset_name]
    if not preset_cfg.get("hedge_index") or not target_weights:
        return []

    if preset_name == "ts2_all4_dual_hedged_ic_im":
        leg_specs = [
            ("IM(中证1000)", "000852", {"20-50", "50-100"}),
            ("IC(中证500)", "000905", {"100-200", "200-500"}),
        ]
    else:
        leg_specs = [("IM(中证1000)", str(preset_cfg["hedge_index"]), {"20-50", "50-100", "100-200", "200-500"})]

    adj_slice = ds.warmup_adj.loc[:signal_date].tail(65)
    ret_mat = adj_slice.pct_change(fill_method=None).iloc[1:]

    legs_out: list[dict[str, object]] = []
    for contract_lbl, idx_code, band_set in leg_specs:
        leg_codes = {c: w for c, w in target_weights.items() if code_bands.get(c) in band_set and c in ret_mat.columns}
        w_sum = sum(leg_codes.values())
        if w_sum <= 0:
            continue
        leg_budget = stock_budget * w_sum
        norm_w = pd.Series({c: w / w_sum for c, w in leg_codes.items()})
        sub_ret = ret_mat[list(norm_w.index)]
        basket_ret = sub_ret.mul(norm_w, axis=1).sum(axis=1, min_count=1).fillna(0.0)

        idx_close_ser = ds.indices[idx_code]["close"].loc[:signal_date].tail(65)
        idx_ret = idx_close_ser.pct_change(fill_method=None).reindex(basket_ret.index).fillna(0.0)
        ols_beta = estimate_rolling_beta(basket_ret, idx_ret, lookback=60)
        diag = diagnose_hedge_fracture(basket_ret, idx_close_ser, lookback=min(60, len(basket_ret) - 1))
        last_diag = diag.iloc[-1]
        is_frac = bool(last_diag["fracture_alert"])
        raw_b = float(last_diag["realized_beta_60"]) if pd.notna(last_diag["realized_beta_60"]) else ols_beta
        corr_60 = float(last_diag["rolling_corr_60"]) if pd.notna(last_diag["rolling_corr_60"]) else float("nan")

        eff_ratio = float(np.clip(raw_b, 0.25, 0.50)) if is_frac else ols_beta
        eff_leg_budget = leg_budget * (0.75 if is_frac else 1.0)
        idx_px = float(idx_close_ser.iloc[-1])
        mult = 200.0
        lot_notional = idx_px * mult
        short_notional = eff_leg_budget * eff_ratio
        exact_lots = short_notional / lot_notional if lot_notional > 0 else 0.0

        legs_out.append(
            dict(
                contract=contract_lbl,
                index_code=idx_code,
                index_close=round(idx_px, 2),
                multiplier_cny=mult,
                one_lot_notional=round(lot_notional, 2),
                leg_stock_budget=round(leg_budget, 2),
                rolling_corr_60=round(corr_60, 4) if np.isfinite(corr_60) else None,
                realized_beta_60=round(raw_b, 4) if np.isfinite(raw_b) else None,
                fracture_alert=is_frac,
                effective_hedge_ratio=round(eff_ratio, 4),
                target_short_notional=round(short_notional, 2),
                exact_short_lots=round(exact_lots, 3),
                recommended_integer_short_lots=int(round(exact_lots)),
            )
        )
    return legs_out


def apply_simulated_fills(
    book_dir: Path,
    orders_df: pd.DataFrame,
    signal_date: pd.Timestamp,
    futures_hedge_plan: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    """Commit simulated reference-price fills (and optional integer-lot IC/IM futures hedge) to the offline paper book."""
    book = load_paper_book(book_dir)
    date_int = signal_date.year * 10000 + signal_date.month * 100 + signal_date.day
    cash = float(book["cash"])
    positions: dict[str, dict] = {k: dict(v) for k, v in dict(book.get("positions") or {}).items()}

    executed = 0
    for row in orders_df.sort_values("priority").itertuples():
        is_sell = row.side == "SELL"
        qty = int(row.order_shares)
        px = float(row.ref_close)
        notional = qty * px
        fee = sum(calculate_fees(notional, is_sell, date_int, 1.0))
        if is_sell:
            cur = int(positions.get(row.code, {}).get("shares", 0))
            if qty > cur:
                raise ValueError(f"cannot sell {qty} > {cur} for {row.code}")
            cash += notional - fee
            if cur - qty == 0:
                positions.pop(row.code, None)
            else:
                positions[row.code]["shares"] = cur - qty
            executed += 1
        else:
            needed = notional + fee
            if needed > cash + 1e-6:
                continue
            cash -= needed
            cur_info = positions.get(
                row.code, {"shares": 0, "cost_price": px, "industry": row.industry, "band": row.band}
            )
            cur_sh = int(cur_info["shares"])
            new_sh = cur_sh + qty
            avg_cost = (cur_sh * float(cur_info["cost_price"]) + notional) / new_sh
            positions[row.code] = dict(
                shares=new_sh, cost_price=round(avg_cost, 4), industry=row.industry, band=row.band
            )
            executed += 1

    if futures_hedge_plan is not None:
        recorded_shorts = []
        for hleg in futures_hedge_plan:
            lots = int(hleg.get("recommended_integer_short_lots", 0))
            if lots > 0:
                idx_code = str(hleg["index_code"])
                recorded_shorts.append(
                    dict(
                        contract=str(hleg["contract"]),
                        index_code=idx_code,
                        short_lots=lots,
                        entry_index_close=float(hleg["index_close"]),
                        multiplier_cny=float(hleg.get("multiplier_cny", 200.0)),
                        annual_basis_cost=0.045 if idx_code == "000905" else 0.06,
                        opened_date=str(signal_date.date()),
                    )
                )
        book["futures_shorts"] = recorded_shorts

    book["cash"] = round(cash, 2)
    book["positions"] = positions
    book["last_signal_date"] = str(signal_date.date())
    book["rebalance_count"] = int(book.get("rebalance_count") or 0) + 1

    book_path = book_dir / "paper_book.json"
    book_path.write_text(json.dumps(book, indent=2, ensure_ascii=False), encoding="utf8")
    _append_audit(
        book_dir,
        dict(
            event="rebalance_paper_fill",
            signal_date=str(signal_date.date()),
            executed_orders=executed,
            cash=book["cash"],
            positions_count=len(positions),
            futures_short_legs=len(book.get("futures_shorts") or []),
            book_sha256=sha256(book_path.read_bytes()).hexdigest(),
        ),
    )
    return book


def compute_paper_mark_snapshot(
    book: dict[str, object],
    stock_closes: dict[str, float],
    index_closes: dict[str, float],
    mark_date: pd.Timestamp,
    *,
    margin_rate: float = 0.15,
) -> dict[str, object]:
    """Pure point-in-time mark-to-market valuation for stocks + integer-lot IC/IM futures shorts."""
    cash = float(book["cash"])
    init_cap = float(book["initial_capital"])
    prev_peak = float(book.get("peak_equity") or init_cap)
    positions: dict[str, dict] = dict(book.get("positions") or {})
    futures_shorts: list[dict[str, object]] = list(book.get("futures_shorts") or [])

    stock_mv = 0.0
    stock_cost = 0.0
    stale_count = 0
    for code, info in positions.items():
        sh = int(info["shares"])
        c_px = float(info.get("cost_price", 0.0))
        m_px = stock_closes.get(code)
        if m_px is None or not np.isfinite(m_px) or m_px <= 0:
            m_px = c_px
            stale_count += 1
        stock_mv += sh * float(m_px)
        stock_cost += sh * c_px

    stock_unreal_pnl = stock_mv - stock_cost

    fut_details: list[dict[str, object]] = []
    fut_net_pnl = 0.0
    fut_margin_req = 0.0
    fut_short_notional = 0.0
    for leg in futures_shorts:
        lots = int(leg["short_lots"])
        if lots <= 0:
            continue
        idx_code = str(leg["index_code"])
        entry_idx = float(leg["entry_index_close"])
        cur_idx = float(index_closes.get(idx_code, entry_idx))
        mult = float(leg.get("multiplier_cny", 200.0))
        ann_basis = float(leg.get("annual_basis_cost", 0.06))
        opened_dt = pd.Timestamp(str(leg.get("opened_date", str(mark_date.date()))))
        days_held = max(0, int((mark_date - opened_dt).days))

        price_pnl = lots * mult * (entry_idx - cur_idx)
        basis_drag = lots * entry_idx * mult * ann_basis * (days_held / 365.0)
        leg_net = price_pnl - basis_drag
        cur_notional = lots * cur_idx * mult
        leg_margin = cur_notional * margin_rate

        fut_net_pnl += leg_net
        fut_margin_req += leg_margin
        fut_short_notional += cur_notional
        fut_details.append(
            dict(
                contract=str(leg["contract"]),
                index_code=idx_code,
                short_lots=lots,
                entry_index_close=round(entry_idx, 2),
                mark_index_close=round(cur_idx, 2),
                days_held=days_held,
                price_pnl=round(price_pnl, 2),
                accrued_basis_drag=round(basis_drag, 2),
                net_futures_pnl=round(leg_net, 2),
                current_short_notional=round(cur_notional, 2),
                margin_required_15pct=round(leg_margin, 2),
            )
        )

    total_equity = cash + stock_mv + fut_net_pnl
    new_peak = max(prev_peak, total_equity)
    drawdown = total_equity / max(new_peak, 1e-9) - 1.0
    effective_cash_pool = max(cash + fut_net_pnl, 0.0)
    margin_util = (fut_margin_req / effective_cash_pool) if (fut_margin_req > 0 and effective_cash_pool > 0) else (1.0 if fut_margin_req > 0 else 0.0)
    net_exposure = (stock_mv - fut_short_notional) / max(total_equity, 1e-9)

    alerts: list[str] = []
    if margin_util > 0.85:
        alerts.append("MARGIN_UTILIZATION_HIGH(>85%)")
    if drawdown <= -0.10:
        alerts.append("PORTFOLIO_DRAWDOWN_ALERT(<=-10%)")

    return dict(
        mark_date=str(mark_date.date()),
        preset=str(book["preset"]),
        initial_capital=round(init_cap, 2),
        cash=round(cash, 2),
        stock_positions=len(positions),
        stale_positions=stale_count,
        stock_market_value=round(stock_mv, 2),
        stock_unrealized_pnl=round(stock_unreal_pnl, 2),
        futures_short_notional=round(fut_short_notional, 2),
        futures_net_pnl=round(fut_net_pnl, 2),
        futures_margin_required=round(fut_margin_req, 2),
        margin_utilization=round(margin_util, 4),
        total_equity=round(total_equity, 2),
        cum_return=round(total_equity / max(init_cap, 1e-9) - 1.0, 6),
        peak_equity=round(new_peak, 2),
        drawdown=round(drawdown, 6),
        net_market_exposure=round(net_exposure, 4),
        risk_alerts=alerts,
        futures_legs=fut_details,
    )


def mark_paper_book(
    book_dir: Path,
    *,
    mark_date_str: str | None = None,
    paths: DataPaths | None = None,
) -> tuple[Path, Path, dict[str, object]]:
    """Mark an offline TS2 paper book (stocks + IC/IM integer-lot shorts) to archived market close on `mark_date`."""
    store = CausalStore(paths)
    ds = store.load_ashare()
    book = load_paper_book(book_dir)

    target_date = pd.Timestamp(mark_date_str) if mark_date_str else ds.calendar[-1]
    if target_date not in ds.calendar:
        raise ValueError(f"mark date {target_date.date()} not in archived trading calendar")
    if book.get("last_signal_date") and target_date < pd.Timestamp(str(book["last_signal_date"])):
        raise ValueError(f"mark date {target_date.date()} precedes last rebalance {book['last_signal_date']}")

    day_panel = ds.panel.loc[target_date]
    tradable_slice = day_panel[day_panel["tradable"].astype(bool)]
    stock_closes = tradable_slice["close"].astype(float).to_dict()
    index_closes = {
        code: float(idf["close"].loc[:target_date].iloc[-1])
        for code, idf in ds.indices.items()
    }

    snap = compute_paper_mark_snapshot(book, stock_closes, index_closes, target_date)

    # Persist peak_equity and last_mark_date into paper_book.json
    book["peak_equity"] = snap["peak_equity"]
    book["last_mark_date"] = snap["mark_date"]
    book_path = book_dir / "paper_book.json"
    book_path.write_text(json.dumps(book, indent=2, ensure_ascii=False), encoding="utf8")

    # Idempotently upsert nav_history.csv
    nav_csv = book_dir / "nav_history.csv"
    nav_row = pd.DataFrame(
        [
            dict(
                mark_date=snap["mark_date"],
                total_equity=snap["total_equity"],
                cum_return=snap["cum_return"],
                drawdown=snap["drawdown"],
                cash=snap["cash"],
                stock_market_value=snap["stock_market_value"],
                stock_unrealized_pnl=snap["stock_unrealized_pnl"],
                futures_short_notional=snap["futures_short_notional"],
                futures_net_pnl=snap["futures_net_pnl"],
                margin_utilization=snap["margin_utilization"],
                net_market_exposure=snap["net_market_exposure"],
                alerts="|".join(snap["risk_alerts"]),  # type: ignore[arg-type]
            )
        ]
    )
    if nav_csv.exists():
        old_nav = pd.read_csv(nav_csv)
        old_nav = old_nav[old_nav["mark_date"].astype(str) != str(snap["mark_date"])]
        merged_nav = pd.concat([old_nav, nav_row], ignore_index=True).sort_values("mark_date")
    else:
        merged_nav = nav_row
    merged_nav.to_csv(nav_csv, index=False, encoding="utf-8-sig")

    tag = target_date.strftime("%Y%m%d")
    md_path = book_dir / f"mark_{tag}.md"
    alert_txt = "、".join(snap["risk_alerts"]) if snap["risk_alerts"] else "无（保证金与回撤均处于安全阈值内）"  # type: ignore[arg-type]
    md_lines = [
        f"# TS2 模拟盘联合盯市估值单（{snap['mark_date']}）",
        "",
        "> 离线只读归档盯市核算（股票多头未复权市值 + 中金所 200 元/点整手期指空头浮动损益与贴水计提）。",
        "",
        f"- 策略预设：`{snap['preset']}`｜初始本金：`{snap['initial_capital']:,.2f}` 元",
        f"- **盯市总权益**：**`{snap['total_equity']:,.2f}` 元**（累计净收益率 `{snap['cum_return'] * 100:+.2f}%`，历史峰值 `{snap['peak_equity']:,.2f}` 元，当前水下回撤 `{snap['drawdown'] * 100:.2f}%`）",
        f"- 股票多头：`{snap['stock_positions']}` 只（停牌回退 `{snap['stale_positions']}` 只），市值 `{snap['stock_market_value']:,.2f}` 元，浮动盈亏 `{snap['stock_unrealized_pnl']:+,.2f}` 元",
        f"- 期指空头：总名义 `{snap['futures_short_notional']:,.2f}` 元，净浮动损益（含贴水计提）`{snap['futures_net_pnl']:+,.2f}` 元，15% 保证金占用 `{snap['futures_margin_required']:,.2f}` 元（保证金占用率 `{snap['margin_utilization'] * 100:.1f}%`）",
        f"- 组合净市场敞口：`{snap['net_market_exposure'] * 100:+.2f}%`｜风控告警：{alert_txt}",
    ]
    for fl in snap["futures_legs"]:  # type: ignore[union-attr]
        md_lines.append(
            f"  - `{fl['contract']}` `{fl['short_lots']}` 手：开仓指数 `{fl['entry_index_close']}` → 盯市 `{fl['mark_index_close']}`（持仓 `{fl['days_held']}` 天），点位盈亏 `{fl['price_pnl']:+,.2f}` 元，贴水计提 `-{fl['accrued_basis_drag']:,.2f}` 元，净损益 `{fl['net_futures_pnl']:+,.2f}` 元"
        )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf8")

    _append_audit(
        book_dir,
        dict(
            event="paper_mark_to_market",
            mark_date=snap["mark_date"],
            total_equity=snap["total_equity"],
            drawdown=snap["drawdown"],
            margin_utilization=snap["margin_utilization"],
            alerts=snap["risk_alerts"],
        ),
    )
    return nav_csv, md_path, snap


def run_paper_plan(
    book_dir: Path,
    *,
    signal_date_str: str | None = None,
    apply_fills: bool = False,
    paths: DataPaths | None = None,
) -> tuple[Path, Path, dict[str, object]]:
    """Compute point-in-time TS2 orthogonal scores on `signal_date` and write CSV + MD order sheets."""
    store = CausalStore(paths)
    ds = store.load_ashare()
    book = load_paper_book(book_dir)
    preset_cfg = TS2_PAPER_PRESETS[str(book["preset"])]
    needed_bands = tuple(sorted({str(s["band"]) for s in preset_cfg["sleeves"]}))  # type: ignore[union-attr]

    if preset_cfg.get("cadence") == "biweekly":
        valid_signals = ds.calendar[:-1:10]
        target_date = pd.Timestamp(signal_date_str) if signal_date_str else valid_signals[-1]
    else:
        ends = ds.calendar[~ds.calendar.to_period("M").duplicated(keep="last")]
        valid_signals = ends[:-1]
        target_date = pd.Timestamp(signal_date_str) if signal_date_str else valid_signals[-1]

    if target_date not in ds.calendar[:-1]:
        raise ValueError(f"signal date {target_date.date()} not in archived trading calendar")

    _, scored = build_ts2_equity_panel(store, pd.DatetimeIndex([target_date]), bands=needed_bands)
    sub = scored[scored["date"] == target_date]
    orders_df, summary = plan_rebalance_from_sample(book, sub, target_date)
    tgt_w = dict(summary.pop("_target_weights", {}) or {})
    c_bands = dict(summary.pop("_code_bands", {}) or {})
    hedge_legs = _compute_pit_futures_hedge_plan(
        ds,
        str(book["preset"]),
        float(summary["target_stock_budget"]),
        tgt_w,
        c_bands,
        target_date,
    )
    summary["futures_hedge_plan"] = hedge_legs

    tag = target_date.strftime("%Y%m%d")
    csv_path = book_dir / f"rebalance_{tag}.csv"
    md_path = book_dir / f"rebalance_{tag}.md"
    orders_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    md_lines = [
        f"# TS2 模拟盘调仓清单（{summary['signal_date']}）",
        "",
        "> 离线研究与模拟核算清单，严格只读归档行情，不连接任何实盘交易接口。",
        "",
        f"- 策略预设：`{summary['preset']}`（{preset_cfg['description']}）",
        f"- 账面总权益：`{summary['total_equity']:,.2f}` 元｜股票目标预算：`{summary['target_stock_budget']:,.2f}` 元",
        f"- 期货保证金预留现金：`{summary['margin_reserve_cash']:,.2f}` 元｜对冲指数参考：`{summary['hedge_index'] or '无'}`",
        f"- 委托汇总：共 `{summary['order_count']}` 笔（先卖 `{summary['sell_orders']}` 笔，后买 `{summary['buy_orders']}` 笔），预估总摩擦 `{summary['est_total_fees']:,.2f}` 元，超 1% ADV 容量警告 `{summary['capacity_warnings']}` 笔",
        f"- 调仓后预估现金余额：`{summary['projected_ending_cash']:,.2f}` 元",
        "- 执行拆单指引（依据 v2.7 A 股 5m 高频执行审计）：买单优先开盘/早盘 30m 成交，卖单采用早盘 30m TWAP 或全日 VWAP 拆单以捕捉日内正漂移并降低冲击。",
    ]
    if hedge_legs:
        md_lines.extend(["", "## 股指期货空头对冲时点因果核算（200 元/点）", ""])
        for hleg in hedge_legs:
            md_lines.append(
                f"- **{hleg['contract']}（`{hleg['index_code']}` 收盘 `{hleg['index_close']}`，单手名义 `{hleg['one_lot_notional']:,.0f}` 元）**："
                f"60日相关系数 `{hleg['rolling_corr_60']}`，实测 Beta `{hleg['realized_beta_60']}`，"
                f"风格断裂预警 `{hleg['fracture_alert']}`，有效对冲比 `{hleg['effective_hedge_ratio']}` → "
                f"目标空头名义 `{hleg['target_short_notional']:,.2f}` 元（理论 `{hleg['exact_short_lots']}` 手，建议整手 **`{hleg['recommended_integer_short_lots']}` 手**）"
            )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf8")

    if apply_fills and not orders_df.empty:
        apply_simulated_fills(book_dir, orders_df, target_date, futures_hedge_plan=hedge_legs)
    return csv_path, md_path, summary


def preview_intraday_signal(
    symbol: str = "BTCUSDT",
    base_interval: str = "15m",
    *,
    months: tuple[str, ...] | None = None,
    as_of_close_time: int | None = None,
    paths: DataPaths | None = None,
) -> dict[str, object]:
    """Generate a strictly causal Track B Price Action + Microstructure diagnostic & ticket card."""
    store = CausalStore(paths)
    eff_months = months if months is not None else (("2025-01",) if base_interval == "15m" else None)
    base_df = store.load_bars(symbol, base_interval, months=eff_months)
    high_tf = INTRADAY_TF_PAIR[base_interval]
    high_df = store.load_bars(symbol, high_tf, months=eff_months)

    ts = int(as_of_close_time) if as_of_close_time is not None else int(base_df["close_time"].iloc[-1])
    view = store.intraday_view_as_of(
        base_df,
        high_df,
        symbol=symbol,
        base_interval=base_interval,
        as_of_close_time=ts,
    )
    pa = classify_price_action_structure(view.base_bars)
    vp = compute_dynamic_profile(view.base_bars, base_interval)
    flow = compute_tradeflow_features(view.base_bars, base_interval)
    vote = aggregate_orderflow_vote(flow=flow)
    decider = RulePADecider(
        AblationConfig(
            "ts2_intraday_full",
            use_frozen_vp=True,
            use_single_vote_flow=True,
            use_cvd_divergence_filter=True,
            use_funding_crowding_guard=True,
        ),
        base_interval=base_interval,
    )
    decision = decider(view.base_bars, view.high_bars, None, None)

    return {
        "symbol": symbol,
        "base_interval": base_interval,
        "high_interval": view.high_interval,
        "as_of_close_time": ts,
        "price_action": pa,
        "volume_profile": vp,
        "orderflow_single_vote": vote,
        "cvd_divergence": flow.get("divergence"),
        "cvd_divergence_layer": flow.get("divergence_layer"),
        "recommended_ticket": decision,
    }
