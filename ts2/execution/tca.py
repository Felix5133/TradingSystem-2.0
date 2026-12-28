"""Transaction Cost Analysis (TCA) & Perold Implementation Shortfall closed-loop audit (`ts2.cli exec-tca-audit`).

Decomposes every executed/expired OMS order into four exact additive components (bps vs `arrival_price`):
    total_is_bps = explicit_fee_bps + slippage_impact_bps + opportunity_cost_bps
And tracks `slippage_drift_bps = total_is_bps - backtest_assumed_bps` to close the research-vs-execution loop.
"""
from __future__ import annotations

from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun, save_json
from ..config import (
    ALL_BANDS,
    DEFAULT_EQUITY_CAPITAL,
    DEFAULT_INTRADAY_FEE_BPS,
    DEFAULT_INTRADAY_HALF_SPREAD_BPS,
    DEFAULT_INTRADAY_MAKER_FEE_BPS,
    DEFAULT_INTRADAY_SLIPPAGE_BPS,
    INTRADAY_TF_SECONDS,
    DataPaths,
)
from ..data.binance_sync import (
    DEFAULT_CRYPTO_HOLDOUT_STAGING,
    DEFAULT_CRYPTO_UNIVERSE_MONTHS,
    DEFAULT_CRYPTO_UNIVERSE_STAGING,
    DEFAULT_CRYPTO_UNIVERSE_SYMBOLS,
)
from ..data.store import CausalStore
from ..equities.factors import build_ts2_equity_panel
from ..equities.portfolio import build_targets
from ..equities.study import BAND_FLAGSHIP_SCORE
from ..intraday.carry import simulate_funding_carry
from ..intraday.cross_section import CRYPTO_UNIVERSE_WINDOWS, blend_universe_carry_equal, load_universe_symbol_bars
from .ems import AShareOfflineEMSAdapter, CryptoOfflineEMSAdapter, ExecutionRouter
from .oms import OfflineOMS, OrderIntent, OrderRecord, OrderState, PreTradeRiskGate, PreTradeRiskLimits


def analyze_order_tca(record: OrderRecord, *, mark_close_price: float) -> dict[str, object]:
    """Compute exact Perold Implementation Shortfall decomposition for a single OMS order record."""
    it = record.intent
    arr_px = float(it.arrival_price)
    qty = float(it.quantity)
    base_notional = max(qty * arr_px, 1e-12)
    side_sign = 1.0 if it.side == "BUY" else -1.0

    fill_ratio = float(min(1.0, max(0.0, record.filled_qty / max(qty, 1e-12))))
    explicit_fee_bps = float((record.total_fee / base_notional) * 10_000.0)
    if fill_ratio > 0.0 and record.avg_fill_price > 0.0:
        slippage_impact_bps = float(fill_ratio * side_sign * ((record.avg_fill_price - arr_px) / arr_px) * 10_000.0)
    else:
        slippage_impact_bps = 0.0
    opportunity_cost_bps = float((1.0 - fill_ratio) * side_sign * ((float(mark_close_price) - arr_px) / arr_px) * 10_000.0)
    total_is_bps = float(explicit_fee_bps + slippage_impact_bps + opportunity_cost_bps)
    drift_bps = float(total_is_bps - float(it.backtest_assumed_bps))

    return {
        "client_order_id": it.client_order_id,
        "market": it.market,
        "symbol": it.symbol,
        "side": it.side,
        "order_type": it.order_type,
        "strategy_tag": it.strategy_tag,
        "state": record.state.value,
        "order_notional": qty * arr_px,
        "fill_ratio": fill_ratio,
        "explicit_fee_bps": explicit_fee_bps,
        "slippage_impact_bps": slippage_impact_bps,
        "opportunity_cost_bps": opportunity_cost_bps,
        "total_is_bps": total_is_bps,
        "backtest_assumed_bps": float(it.backtest_assumed_bps),
        "slippage_drift_bps": drift_bps,
    }


def summarize_tca_records(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Aggregate TCA rows by group columns with mean/median/P95 Implementation Shortfall statistics."""
    if df.empty:
        return pd.DataFrame(
            columns=[
                *group_cols,
                "n_orders",
                "fill_rate",
                "mean_explicit_fee_bps",
                "mean_slippage_impact_bps",
                "mean_opportunity_cost_bps",
                "mean_total_is_bps",
                "median_total_is_bps",
                "p95_total_is_bps",
                "mean_drift_bps",
            ]
        )

    rows: list[dict[str, object]] = []
    for key, grp in df.groupby(group_cols, sort=True, observed=True):
        k_vals = key if isinstance(key, tuple) else (key,)
        rec: dict[str, object] = dict(zip(group_cols, k_vals))
        rec.update(
            {
                "n_orders": int(len(grp)),
                "fill_rate": float(grp["fill_ratio"].mean()),
                "mean_explicit_fee_bps": float(grp["explicit_fee_bps"].mean()),
                "mean_slippage_impact_bps": float(grp["slippage_impact_bps"].mean()),
                "mean_opportunity_cost_bps": float(grp["opportunity_cost_bps"].mean()),
                "mean_total_is_bps": float(grp["total_is_bps"].mean()),
                "median_total_is_bps": float(grp["total_is_bps"].median()),
                "p95_total_is_bps": float(np.quantile(grp["total_is_bps"].to_numpy(dtype=float), 0.95)),
                "mean_drift_bps": float(grp["slippage_drift_bps"].mean()),
            }
        )
        rows.append(rec)
    return pd.DataFrame(rows)


def _simulate_carry_with_cost_bps(base_df: pd.DataFrame, *, one_leg_bps: float) -> pd.DataFrame:
    """Causal 8H funding carry replay parameterized directly by realized effective one-leg friction bps."""
    two_leg_fee = (2.0 * float(one_leg_bps)) / 10_000.0
    equity = peak = 10_000.0
    notional_alloc = 0.80
    active = False
    pending: str | None = None
    settled_hist: list[float] = []
    rows = []
    close_times = base_df["close_time"].to_numpy(dtype=np.int64)
    fundings = base_df["funding"].to_numpy(dtype=float)

    for i in range(len(base_df)):
        ts = int(close_times[i])
        fv = float(fundings[i]) if np.isfinite(fundings[i]) else np.nan
        prev_eq = equity
        bar_cost = 0.0
        if pending == "enter" and not active:
            fee = equity * notional_alloc * two_leg_fee
            equity -= fee
            bar_cost += fee
            active = True
        elif pending == "exit" and active:
            fee = equity * notional_alloc * two_leg_fee
            equity -= fee
            bar_cost += fee
            active = False
        pending = None

        if active and np.isfinite(fv):
            equity += equity * notional_alloc * fv
        if np.isfinite(fv):
            settled_hist.append(fv)
        if len(settled_hist) >= 21 and i < len(base_df) - 1:
            fast_m = float(np.mean(settled_hist[-9:]))
            slow_m = float(np.mean(settled_hist[-21:]))
            if not active and fast_m >= 0.00008 and slow_m > 0.0:
                pending = "enter"
            elif active and (fast_m < 0.0 or slow_m < 0.0):
                pending = "exit"
        peak = max(peak, equity)
        r = 0.0 if i == 0 else (equity / prev_eq - 1.0)
        rows.append((ts, equity, r, equity / peak - 1.0, max(equity, 0.0), bar_cost))
    return pd.DataFrame(rows, columns=["time", "equity", "returns", "drawdown", "cash", "costs"])


def _summarize_window_stats(led: pd.DataFrame, start_s: str, end_s: str, bars_per_year: float) -> dict[str, float]:
    dt = pd.to_datetime(led["time"], unit="s", utc=True)
    sub = led.loc[(dt >= pd.Timestamp(start_s, tz="UTC")) & (dt <= pd.Timestamp(end_s + " 23:59:59", tz="UTC"))]
    if len(sub) < 4:
        return dict(net_return=0.0, annual=0.0, sharpe=0.0, max_dd=0.0)
    r = sub["returns"].to_numpy(dtype=float)
    eq = np.cumprod(1.0 + r)
    pk = np.maximum.accumulate(np.maximum(eq, 1.0))
    n_yr = max(len(r) / bars_per_year, 1e-9)
    sd = float(np.std(r, ddof=1))
    return dict(
        net_return=float(eq[-1] - 1.0),
        annual=float(eq[-1] ** (1.0 / n_yr) - 1.0) if eq[-1] > 0.0 else -1.0,
        sharpe=float(np.mean(r) / sd * sqrt(bars_per_year)) if sd > 1e-12 else 0.0,
        max_dd=float(np.min(eq / pk - 1.0)),
    )


def run_execution_tca_audit_study(
    paths: DataPaths | None = None,
    *,
    ashare_capital: float = 20_000_000.0,
    universe_dir: Path | None = None,
    holdout_dir: Path | None = None,
) -> Path:
    """Execute sealed TS 3.0 Stage 4 dual-track OMS/EMS/TCA closed-loop audit (deterministic replica-safe)."""
    paths = paths or DataPaths()
    u_dir = Path(universe_dir) if universe_dir is not None else DEFAULT_CRYPTO_UNIVERSE_STAGING
    h_dir = Path(holdout_dir) if holdout_dir is not None else DEFAULT_CRYPTO_HOLDOUT_STAGING

    protocol: dict[str, object] = {
        "track": "execution_oms_ems_tca_3_3",
        "ashare_capital": float(ashare_capital),
        "ashare_algos": ["OPEN", "TWAP", "VWAP"],
        "crypto_policies": ["TAKER_1X", "TAKER_2X", "POST_ONLY_MAKER_0BP", "POST_ONLY_MAKER_5BP"],
        "mode": "OFFLINE_SIMULATOR_ONLY",
    }

    with ExperimentRun("ts3_exec_tca_audit_v33", protocol, paths=paths) as run:
        # ---------- Part 1: Track A A-share OMS -> RiskGate -> EMS (OPEN/TWAP/VWAP) -> TCA ----------
        store = CausalStore(paths)
        ds = store.load_ashare()
        ends = ds.calendar[~ds.calendar.to_period("M").duplicated(keep="last")]
        eval_signals = ends[(ends >= "2025-12-01") & (ends < ds.calendar[-1])][:9]
        _, scored = build_ts2_equity_panel(store, eval_signals, bands=ALL_BANDS)

        plan_weights: dict[pd.Timestamp, dict[str, float]] = {}
        for b in ALL_BANDS:
            sub = scored[scored["band"] == b]
            p_b = build_targets(
                sub,
                BAND_FLAGSHIP_SCORE[b],
                eval_signals,
                industry_neutral=True,
                buffer_mult=3,
                holding_bonus=0.06,
                entry_gap_exclude_fraction=0.20,
                weighting="score_invvol",
            )
            for dt_s, w_ser in p_b.items():
                w_dict = plan_weights.setdefault(dt_s, {})
                for code, wt in w_ser.items():
                    w_dict[str(code)] = w_dict.get(str(code), 0.0) + 0.25 * float(wt)

        panel = ds.panel
        adv20_mat = ds.ohlca_matrices["amount"].rolling(20, min_periods=15).median()
        vol20_mat = ds.ohlca_matrices["adj_close"].pct_change(fill_method=None).rolling(20, min_periods=15).std() * 10_000.0
        cal_list = list(ds.calendar)

        ashare_tca_rows: list[dict[str, object]] = []
        oms_gate_rows: list[dict[str, object]] = []

        for algo in ("OPEN", "TWAP", "VWAP"):
            oms = OfflineOMS(
                PreTradeRiskGate(
                    PreTradeRiskLimits(
                        portfolio_nav=ashare_capital,
                        max_order_notional=ashare_capital * 0.15,
                        max_order_pct_nav=0.15,
                        max_daily_turnover_pct=2.0,
                        max_adv_participation_ashare=0.015,
                    )
                ),
                audit_dir=(run.dir / "oms_logs" / f"ashare_{algo.lower()}") if False else None,
            )
            router = ExecutionRouter()
            router.register("ashare", AShareOfflineEMSAdapter())

            approved_n = 0
            rejected_n = 0
            for sig_dt in sorted(plan_weights.keys()):
                oms.reset_daily_counters()
                pos = ds.calendar.get_loc(sig_dt)
                if not isinstance(pos, int) or pos + 1 >= len(cal_list):
                    continue
                exec_dt = cal_list[pos + 1]
                for code, wt in sorted(plan_weights[sig_dt].items()):
                    if wt <= 0.0:
                        continue
                    if (exec_dt, code) not in panel.index:
                        continue
                    px_row = panel.loc[(exec_dt, code)]
                    op = float(px_row["open"])
                    cl = float(px_row["close"])
                    pc = float(px_row["pre_close"])
                    if not (np.isfinite(op) and op > 0.0 and np.isfinite(cl) and cl > 0.0):
                        continue
                    tradable = bool(px_row["tradable"])
                    lim_pct = 0.20 if str(code).startswith(("300", "301", "688")) else 0.10
                    is_lu = bool(np.isfinite(pc) and pc > 0.0 and op >= pc * (1.0 + lim_pct - 0.002))
                    is_ld = bool(np.isfinite(pc) and pc > 0.0 and op <= pc * (1.0 - lim_pct + 0.002))
                    adv_val = float(adv20_mat.at[sig_dt, code]) if (sig_dt in adv20_mat.index and code in adv20_mat.columns and np.isfinite(adv20_mat.at[sig_dt, code])) else 50_000_000.0
                    vbps = float(vol20_mat.at[sig_dt, code]) if (sig_dt in vol20_mat.index and code in vol20_mat.columns and np.isfinite(vol20_mat.at[sig_dt, code])) else 220.0
                    raw_qty = (ashare_capital * wt) / op
                    if raw_qty < (200.0 if str(code).startswith("688") else 100.0):
                        continue

                    cid = f"AS-{algo}-{exec_dt.strftime('%Y%m%d')}-{code}"
                    intent = OrderIntent(
                        client_order_id=cid,
                        symbol=code,
                        market="ashare",
                        side="BUY",
                        quantity=raw_qty,
                        arrival_price=op,
                        order_type="MARKET" if algo == "OPEN" else algo,
                        adv_notional=adv_val,
                        signal_timestamp=sig_dt.strftime("%Y-%m-%d"),
                        strategy_tag=f"ashare_{algo}",
                        backtest_assumed_bps=8.0,
                    )
                    rec = oms.submit_intent(intent)
                    if rec.state == OrderState.RISK_APPROVED:
                        approved_n += 1
                        oms.route_and_execute(
                            cid,
                            router,
                            {
                                "tradable": tradable,
                                "is_limit_up": is_lu,
                                "is_limit_down": is_ld,
                                "open": op,
                                "high": max(op, cl),
                                "low": min(op, cl),
                                "close": cl,
                                "daily_vol_bps": vbps,
                                "adv_notional": adv_val,
                                "trade_date": exec_dt.strftime("%Y-%m-%d"),
                            },
                        )
                        ashare_tca_rows.append(analyze_order_tca(rec, mark_close_price=cl))
                    else:
                        rejected_n += 1

            ch = oms.verify_audit_chain()
            oms_gate_rows.append(
                dict(
                    engine=f"ashare_{algo}",
                    submitted=len(oms.orders),
                    risk_approved=approved_n,
                    risk_rejected=rejected_n,
                    audit_chain_entries=int(ch["entries"]),
                    audit_chain_valid=bool(ch["valid"]),
                )
            )

        ashare_tca_df = pd.DataFrame(ashare_tca_rows)
        ashare_sum = summarize_tca_records(ashare_tca_df, ["strategy_tag", "order_type"])
        ashare_sum.to_csv(run.dir / "tca_ashare_algo_summary.csv", index=False)

        # ---------- Part 2: Track B 10-coin Maker vs Taker OMS/EMS/TCA ----------
        sym_list = list(DEFAULT_CRYPTO_UNIVERSE_SYMBOLS)
        month_list = list(DEFAULT_CRYPTO_UNIVERSE_MONTHS)
        bars_4h_map: dict[str, pd.DataFrame] = {}
        carry_events: list[tuple[str, int, str, float, float, float, float]] = []
        for sym in sym_list:
            b4, _, _ = load_universe_symbol_bars(sym, month_list, paths=paths, universe_dir=u_dir, holdout_dir=h_dir)
            bars_4h_map[sym] = b4
            _, tr_df = simulate_funding_carry(b4, cost_mult=1.0)
            ct_map = {int(t): idx for idx, t in enumerate(b4["close_time"].to_numpy(dtype=np.int64))}
            opens = b4["open"].to_numpy(dtype=float)
            highs = b4["high"].to_numpy(dtype=float)
            lows = b4["low"].to_numpy(dtype=float)
            closes = b4["close"].to_numpy(dtype=float)
            for _, tr in tr_df.iterrows():
                for side, ts_col in (("SELL", "entry_time"), ("BUY", "exit_time")):
                    idx_b = ct_map.get(int(tr[ts_col]))
                    if idx_b is not None:
                        carry_events.append(
                            (sym, idx_b, side, float(opens[idx_b]), float(highs[idx_b]), float(lows[idx_b]), float(closes[idx_b]))
                        )

        crypto_policies = [
            ("TAKER_1X", "MARKET", 0.0, 1.0),
            ("TAKER_2X", "MARKET", 0.0, 2.0),
            ("POST_ONLY_MAKER_0BP", "LIMIT_MAKER", 0.0, 1.0),
            ("POST_ONLY_MAKER_5BP", "LIMIT_MAKER", 5.0, 1.0),
        ]
        crypto_tca_rows: list[dict[str, object]] = []
        maker_fill_rates: dict[str, float] = {}

        for p_tag, o_type, offset_bps, c_mult in crypto_policies:
            oms_c = OfflineOMS(
                PreTradeRiskGate(
                    PreTradeRiskLimits(
                        portfolio_nav=1_000_000.0,
                        max_order_notional=200_000.0,
                        max_order_pct_nav=0.25,
                        max_daily_turnover_pct=20.0,
                        max_adv_participation_crypto=0.10,
                    )
                )
            )
            router_c = ExecutionRouter()
            router_c.register("crypto", CryptoOfflineEMSAdapter(cost_mult=c_mult))
            app_n = rej_n = 0
            for e_idx, (sym, bar_idx, side, op, hi, lo, cl) in enumerate(sorted(carry_events)):
                side_sign = 1.0 if side == "BUY" else -1.0
                lim_px = op * (1.0 - side_sign * offset_bps / 10_000.0) if o_type == "LIMIT_MAKER" else None
                qty = 10_000.0 / max(op, 1e-8)
                assumed = float(DEFAULT_INTRADAY_FEE_BPS + DEFAULT_INTRADAY_HALF_SPREAD_BPS + DEFAULT_INTRADAY_SLIPPAGE_BPS) * c_mult
                cid = f"CR-{p_tag}-{sym}-{bar_idx}-{e_idx}"
                it = OrderIntent(
                    client_order_id=cid,
                    symbol=sym,
                    market="crypto",
                    side=side,
                    quantity=qty,
                    arrival_price=op,
                    order_type=o_type,
                    limit_price=lim_px,
                    signal_timestamp=f"bar:{bar_idx}",
                    strategy_tag=p_tag,
                    backtest_assumed_bps=assumed,
                )
                rec = oms_c.submit_intent(it)
                if rec.state == OrderState.RISK_APPROVED:
                    app_n += 1
                    oms_c.route_and_execute(
                        cid,
                        router_c,
                        {"bar_high": hi, "bar_low": lo, "fill_timestamp": f"bar:{bar_idx}"},
                    )
                    crypto_tca_rows.append(analyze_order_tca(rec, mark_close_price=cl))
                else:
                    rej_n += 1

            ch_c = oms_c.verify_audit_chain()
            oms_gate_rows.append(
                dict(
                    engine=f"crypto_{p_tag}",
                    submitted=len(oms_c.orders),
                    risk_approved=app_n,
                    risk_rejected=rej_n,
                    audit_chain_entries=int(ch_c["entries"]),
                    audit_chain_valid=bool(ch_c["valid"]),
                )
            )
            sub_p = [r["fill_ratio"] for r in crypto_tca_rows if r["strategy_tag"] == p_tag]
            maker_fill_rates[p_tag] = float(np.mean(sub_p)) if sub_p else 0.0

        crypto_tca_df = pd.DataFrame(crypto_tca_rows)
        crypto_sum = summarize_tca_records(crypto_tca_df, ["strategy_tag", "order_type"])
        crypto_sum.to_csv(run.dir / "tca_crypto_maker_vs_taker.csv", index=False)

        # ---------- Part 3: Hybrid Maker->Taker Carry Basket Impact ----------
        taker_1x_bps = float(DEFAULT_INTRADAY_FEE_BPS + DEFAULT_INTRADAY_HALF_SPREAD_BPS + DEFAULT_INTRADAY_SLIPPAGE_BPS)
        taker_2x_bps = 2.0 * taker_1x_bps
        m0_fill = maker_fill_rates.get("POST_ONLY_MAKER_0BP", 0.0)
        eff_hybrid_1x_bps = m0_fill * float(DEFAULT_INTRADAY_MAKER_FEE_BPS) + (1.0 - m0_fill) * taker_1x_bps
        eff_hybrid_2x_bps = m0_fill * float(DEFAULT_INTRADAY_MAKER_FEE_BPS * 2.0) + (1.0 - m0_fill) * taker_2x_bps

        bars_per_year = (365.0 * 86400.0) / INTRADAY_TF_SECONDS["4h"]
        carry_impact_rows: list[dict[str, object]] = []
        for mode_name, one_leg_bps in (
            ("TAKER_1X_BASELINE", taker_1x_bps),
            ("TAKER_2X_STRESS", taker_2x_bps),
            ("HYBRID_MAKER_1X", eff_hybrid_1x_bps),
            ("HYBRID_MAKER_2X", eff_hybrid_2x_bps),
        ):
            cr_map = {s: _simulate_carry_with_cost_bps(bars_4h_map[s], one_leg_bps=one_leg_bps) for s in sym_list}
            common_t = sorted(set.intersection(*[set(df["time"].to_numpy(dtype=np.int64)) for df in cr_map.values()]))
            t_set = set(common_t)
            cr_al = {s: df[df["time"].isin(t_set)].sort_values("time").reset_index(drop=True) for s, df in cr_map.items()}
            basket = blend_universe_carry_equal(cr_al)
            for w_name, w_s, w_e in CRYPTO_UNIVERSE_WINDOWS:
                st = _summarize_window_stats(basket, w_s, w_e, bars_per_year)
                carry_impact_rows.append(
                    dict(mode=mode_name, effective_one_leg_bps=one_leg_bps, window=w_name, **st)
                )
        pd.DataFrame(carry_impact_rows).to_csv(run.dir / "tca_carry_maker_pnl_impact.csv", index=False)

        oms_gate_df = pd.DataFrame(oms_gate_rows)
        oms_gate_df.to_csv(run.dir / "oms_risk_gate_audit.csv", index=False)

        h2_t2 = next((r for r in carry_impact_rows if r["mode"] == "TAKER_2X_STRESS" and r["window"] == "ext_2025_05_2026_11"), {})
        h2_m2 = next((r for r in carry_impact_rows if r["mode"] == "HYBRID_MAKER_2X" and r["window"] == "ext_2025_05_2026_11"), {})
        h1_full = next((r for r in carry_impact_rows if r["mode"] == "HYBRID_MAKER_1X" and r["window"] == "full_35m"), {})

        save_json(
            run.dir / "tests.json",
            {
                "all_oms_chains_valid": bool(oms_gate_df["audit_chain_valid"].all()),
                "total_orders_submitted": int(oms_gate_df["submitted"].sum()),
                "total_risk_rejected": int(oms_gate_df["risk_rejected"].sum()),
                "maker_0bp_fill_rate": float(m0_fill),
                "maker_5bp_fill_rate": float(maker_fill_rates.get("POST_ONLY_MAKER_5BP", 0.0)),
                "effective_hybrid_1x_bps": float(eff_hybrid_1x_bps),
                "effective_hybrid_2x_bps": float(eff_hybrid_2x_bps),
                "ext_carry_taker_2x_net": float(h2_t2.get("net_return", 0.0)),
                "ext_carry_hybrid_maker_2x_net": float(h2_m2.get("net_return", 0.0)),
                "full_carry_hybrid_maker_1x_net": float(h1_full.get("net_return", 0.0)),
                "full_carry_hybrid_maker_1x_sharpe": float(h1_full.get("sharpe", 0.0)),
            },
        )
        return run.dir
