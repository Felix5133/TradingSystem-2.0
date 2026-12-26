"""Track B 16-Month 1H Causal Rolling-Quantile Multi-Scale Time-Series Momentum, Vol-Breakout & Tri-Pillar Core."""
from __future__ import annotations

import math
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun, save_json
from ..audit.stats import evaluate_matrix
from ..config import (
    DEFAULT_INTRADAY_FEE_BPS,
    DEFAULT_INTRADAY_HALF_SPREAD_BPS,
    DEFAULT_INTRADAY_SLIPPAGE_BPS,
    DataPaths,
    INTRADAY_TF_SECONDS,
)
from ..data.store import CausalStore
from .aggregator import aggregate_orderflow_vote
from .carry import simulate_funding_carry
from .microstructure import compute_tradeflow_features
from .trend import simulate_4h_trend_micro


def _taker_fee_rate(cost_mult: float) -> float:
    return (
        (DEFAULT_INTRADAY_FEE_BPS + DEFAULT_INTRADAY_HALF_SPREAD_BPS + DEFAULT_INTRADAY_SLIPPAGE_BPS)
        * cost_mult
        / 10_000.0
    )


def compute_causal_1h_ts_features(bars_1h: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal 1H multi-scale momentum (12h/48h) and volatility-adjusted 24h breakout."""
    close = bars_1h["close"].astype(float)
    log_c = np.log(close.where(close > 0))
    dlog = log_c.diff()

    # 1) Multi-scale momentum: 0.5 * (C_t / C_{t-12} + C_t / C_{t-48}) - 1.0
    mom_12 = close / close.shift(12) - 1.0
    mom_48 = close / close.shift(48) - 1.0
    ts_mom = 0.5 * (mom_12 + mom_48)

    # 2) Volatility-normalized 24h breakout: ln(C_t / mean_{24}(C_{t-24..t-1})) / std_{24}(dlog_{t-23..t})
    prior_mean_24 = close.shift(1).rolling(24, min_periods=24).mean()
    vol_24 = dlog.rolling(24, min_periods=20).std(ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ts_brk = np.log(close / prior_mean_24.where(prior_mean_24 > 0)) / (vol_24.where(vol_24 > 1e-6) * sqrt(24.0))

    return pd.DataFrame(
        {
            "ts_mom_12_48h": ts_mom,
            "ts_vol_breakout_24h": ts_brk,
        },
        index=bars_1h.index,
    )


def simulate_1h_rolling_ts_momentum(
    bars_1h: pd.DataFrame,
    *,
    mode: str = "blend_micro",  # "mom_only" | "breakout_only" | "blend_raw" | "blend_micro"
    train_window_bars: int = 1440,  # 60 days * 24h strictly causal rolling quantile window
    rebalance_every_bars: int = 6,  # 6h rebalance grid
    upper_q: float = 0.78,
    lower_q: float = 0.22,
    exit_q_band: tuple[float, float] = (0.45, 0.55),
    target_annual_vol: float = 0.18,
    max_leverage: float = 1.25,
    initial_capital: float = 10_000.0,
    cost_mult: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate causal 1H rolling-quantile time-series momentum & breakout with hysteresis and TS2 micro gate.

    Strict causality invariants:
    - Signal at 1H bar `i` close uses ONLY `features[i - train_window_bars : i]` for rolling quantiles and
      `bars_1h[:i+1]` for realized volatility & microstructure crowding checks.
    - Target position changes signaled at bar `i` close (`signal_time = close_time[i]`) execute at bar `i+1`
      open/close step (`entry_time = close_time[i+1] > signal_time`), paying full Taker friction (`7.5 bps * cost_mult`)
      and settling 8H funding payments on active notional.
    """
    if mode not in ("mom_only", "breakout_only", "blend_raw", "blend_micro"):
        raise ValueError(f"unsupported TS momentum mode: {mode}")

    feats = compute_causal_1h_ts_features(bars_1h)
    c_arr = bars_1h["close"].to_numpy(dtype=float)
    o_arr = bars_1h["open"].to_numpy(dtype=float)
    ts_arr = bars_1h["close_time"].to_numpy(dtype=np.int64)
    f_arr = bars_1h["funding"].to_numpy(dtype=float) if "funding" in bars_1h else np.full(len(bars_1h), np.nan)

    r_1h = np.zeros(len(bars_1h), dtype=float)
    r_1h[1:] = c_arr[1:] / np.maximum(c_arr[:-1], 1e-9) - 1.0

    mom_v = feats["ts_mom_12_48h"].to_numpy(dtype=float)
    brk_v = feats["ts_vol_breakout_24h"].to_numpy(dtype=float)
    fee_rate = _taker_fee_rate(cost_mult)
    bars_per_year = (365.0 * 86400.0) / INTRADAY_TF_SECONDS["1h"]

    equity = peak = float(initial_capital)
    cur_side = 0  # -1, 0, +1
    cur_weight = 0.0  # signed exposure in [-max_leverage, +max_leverage]
    pending_target: tuple[int, float, int] | None = None  # (new_side, new_signed_weight, signal_ts)

    active_trade: dict[str, object] | None = None
    ledger_rows: list[tuple] = []
    trade_rows: list[dict[str, object]] = []

    for i in range(len(bars_1h)):
        b_ts = int(ts_arr[i])
        prev_eq = equity
        bar_cost = 0.0

        # 1) Execute pending position transition scheduled at bar `i-1` close (`signal_time < b_ts`)
        if pending_target is not None and i > 0:
            new_side, new_w, sig_ts = pending_target
            pending_target = None
            delta_w = abs(new_w - cur_weight)
            if delta_w > 1e-6:
                fee = equity * delta_w * fee_rate
                equity -= fee
                bar_cost += fee

                # Close existing episode record if side flipped or went flat
                if active_trade is not None and new_side != cur_side:
                    ep_entry = float(active_trade["entry_px"])  # type: ignore[arg-type]
                    ep_side = int(active_trade["side_num"])  # type: ignore[arg-type]
                    fill_px = float(o_arr[i])
                    ep_notional = float(active_trade["notional"])  # type: ignore[arg-type]
                    close_fee = ep_notional * fee_rate
                    tot_c = float(active_trade["costs"]) + close_fee  # type: ignore[arg-type]
                    tot_f = float(active_trade["funding"])  # type: ignore[arg-type]
                    gross_pnl = ep_notional * ep_side * (fill_px - ep_entry) / max(ep_entry, 1e-9)
                    risk_ref = max(ep_notional * 0.02, 1e-9)
                    trade_rows.append(
                        dict(
                            signal_time=int(active_trade["signal_time"]),  # type: ignore[arg-type]
                            entry_time=int(active_trade["entry_time"]),  # type: ignore[arg-type]
                            exit_time=b_ts,
                            side="buy" if ep_side > 0 else "sell",
                            entry=ep_entry,
                            sl=ep_entry * (0.98 if ep_side > 0 else 1.02),
                            tp1=ep_entry * (1.03 if ep_side > 0 else 0.97),
                            tp2=fill_px,
                            exit_price=fill_px,
                            exit_reason="quantile_regime_exit",
                            half_tp1_hit=gross_pnl > 0,
                            gross_r=gross_pnl / risk_ref,
                            net_r=(gross_pnl - tot_c - tot_f) / risk_ref,
                            costs=tot_c,
                            funding=tot_f,
                        )
                    )
                    active_trade = None

                if new_side != 0 and active_trade is None:
                    active_trade = dict(
                        side_num=new_side,
                        signal_time=sig_ts,
                        entry_time=b_ts,
                        entry_px=float(o_arr[i]),
                        notional=equity * abs(new_w),
                        costs=equity * abs(new_w) * fee_rate,
                        funding=0.0,
                    )

                cur_side = new_side
                cur_weight = new_w

        # 2) Accrue bar price return & 8H funding payment on active exposure
        if i > 0 and abs(cur_weight) > 1e-9:
            # If newly entered at `o_arr[i]`, earn open->close on bar `i`; otherwise prior close->close
            if active_trade is not None and int(active_trade["entry_time"]) == b_ts:  # type: ignore[arg-type]
                seg_ret = c_arr[i] / max(o_arr[i], 1e-9) - 1.0
            else:
                seg_ret = r_1h[i]
            equity *= 1.0 + cur_weight * seg_ret

            if np.isfinite(f_arr[i]) and f_arr[i] != 0.0:
                f_pay = (equity * cur_weight) * float(f_arr[i])
                equity -= f_pay
                if active_trade is not None:
                    active_trade["funding"] = float(active_trade["funding"]) + f_pay  # type: ignore[arg-type]

        peak = max(peak, equity)
        bar_ret = 0.0 if i == 0 else (equity / prev_eq - 1.0)
        ledger_rows.append((b_ts, equity, bar_ret, equity / peak - 1.0, max(equity, 0.0), bar_cost))

        # 3) Strictly causal 6-hour signal evaluation at bar `i` close for bar `i+1`
        if i < train_window_bars or i >= len(bars_1h) - 1 or (i - train_window_bars) % rebalance_every_bars != 0:
            continue

        m_hist = mom_v[i - train_window_bars : i]
        b_hist = brk_v[i - train_window_bars : i]
        m_cur, b_cur = mom_v[i], brk_v[i]
        if not (np.isfinite(m_cur) and np.isfinite(b_cur)):
            continue

        m_valid = m_hist[np.isfinite(m_hist)]
        b_valid = b_hist[np.isfinite(b_hist)]
        if len(m_valid) < 200 or len(b_valid) < 200:
            continue

        # Causal empirical percentile rank of current observation within trailing 60-day window
        p_mom = float(np.mean(m_valid <= m_cur))
        p_brk = float(np.mean(b_valid <= b_cur))

        if mode == "mom_only":
            score_q = p_mom
        elif mode == "breakout_only":
            score_q = p_brk
        else:
            score_q = 0.5 * p_mom + 0.5 * p_brk

        desired_side = cur_side
        if cur_side == 0:
            if score_q >= upper_q:
                desired_side = 1
            elif score_q <= lower_q:
                desired_side = -1
        elif cur_side == 1:
            if score_q <= lower_q:
                desired_side = -1
            elif score_q < exit_q_band[1]:
                desired_side = 0
        elif cur_side == -1:
            if score_q >= upper_q:
                desired_side = 1
            elif score_q > exit_q_band[0]:
                desired_side = 0

        # Optional TS2 zero-lookahead microstructure orderflow & funding crowding gate on new entries
        if mode == "blend_micro" and desired_side != 0 and desired_side != cur_side:
            v1h = bars_1h.iloc[max(0, i - 60) : i + 1]
            fl = compute_tradeflow_features(v1h, "1h")
            vt = aggregate_orderflow_vote(flow=fl)
            fv = float(vt["flow_vote"]) if (vt.get("available") and vt["flow_vote"] is not None) else 0.0
            div = fl.get("divergence") if fl.get("available") else None
            f_recent_ser = v1h["funding"].tail(24).dropna() if "funding" in v1h else pd.Series(dtype=float)
            f_recent = float(f_recent_ser.iloc[-1]) if len(f_recent_ser) > 0 else 0.0

            if desired_side == 1 and (div == "bearish" or fv < -0.15 or f_recent > 0.0006):
                desired_side = 0
            elif desired_side == -1 and (div == "bullish" or fv > 0.15 or f_recent < -0.0006):
                desired_side = 0

        # Causal inverse-volatility sizing (trailing 7 days = 168 1H bars) with 15% rebalance deadband
        if desired_side == 0:
            desired_w = 0.0
        else:
            real_vol = float(np.std(r_1h[max(1, i - 167) : i + 1], ddof=1) * sqrt(bars_per_year))
            mag = min(max_leverage, target_annual_vol / max(real_vol, 0.08))
            desired_w = float(desired_side) * mag

        if desired_side != cur_side or abs(desired_w - cur_weight) >= 0.20:
            pending_target = (desired_side, desired_w, b_ts)

    # Settle open episode at final bar
    if active_trade is not None:
        last_c = float(c_arr[-1])
        last_ts = int(ts_arr[-1])
        ep_entry = float(active_trade["entry_px"])  # type: ignore[arg-type]
        ep_side = int(active_trade["side_num"])  # type: ignore[arg-type]
        ep_notional = float(active_trade["notional"])  # type: ignore[arg-type]
        fee = abs(cur_weight) * equity * fee_rate
        prev_last_eq = ledger_rows[-2][1] if len(ledger_rows) >= 2 else initial_capital
        equity -= fee
        peak = max(peak, equity)
        tot_c = float(active_trade["costs"]) + fee  # type: ignore[arg-type]
        tot_f = float(active_trade["funding"])  # type: ignore[arg-type]
        gross_pnl = ep_notional * ep_side * (last_c - ep_entry) / max(ep_entry, 1e-9)
        risk_ref = max(ep_notional * 0.02, 1e-9)
        trade_rows.append(
            dict(
                signal_time=int(active_trade["signal_time"]),  # type: ignore[arg-type]
                entry_time=int(active_trade["entry_time"]),  # type: ignore[arg-type]
                exit_time=last_ts,
                side="buy" if ep_side > 0 else "sell",
                entry=ep_entry,
                sl=ep_entry * (0.98 if ep_side > 0 else 1.02),
                tp1=ep_entry * (1.03 if ep_side > 0 else 0.97),
                tp2=last_c,
                exit_price=last_c,
                exit_reason="eod_close",
                half_tp1_hit=gross_pnl > 0,
                gross_r=gross_pnl / risk_ref,
                net_r=(gross_pnl - tot_c - tot_f) / risk_ref,
                costs=tot_c,
                funding=tot_f,
            )
        )
        ledger_rows[-1] = (
            last_ts,
            equity,
            equity / prev_last_eq - 1.0,
            equity / peak - 1.0,
            max(equity, 0.0),
            ledger_rows[-1][5] + fee,
        )

    ledger_df = pd.DataFrame(ledger_rows, columns=["time", "equity", "returns", "drawdown", "cash", "costs"])
    trades_df = pd.DataFrame(trade_rows)
    return ledger_df, trades_df


def run_intraday_ts_momentum_study(
    paths: DataPaths | None = None,
    *,
    symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT"),
    months: tuple[str, ...] | None = None,
) -> Path:
    """Execute 16-month sealed 1H rolling-quantile TS momentum/breakout ablation & Tri-Pillar (TS-Mom + 4H-Trend + 8H-Carry) study."""
    store = CausalStore(paths)
    modes = ("mom_only", "breakout_only", "blend_raw", "blend_micro")
    protocol = {
        "track": "intraday_1h_rolling_ts_momentum_and_tripillar_2_7",
        "symbols": list(symbols),
        "months": list(months) if months else "all_available_16m",
        "modes": [*modes, "tri_pillar_core"],
        "train_window_hours": 1440,
        "rebalance_hours": 6,
        "cost_multipliers": [1.0, 2.0],
    }
    bpy_1h = (365.0 * 86400.0) / INTRADAY_TF_SECONDS["1h"]
    bpy_4h = (365.0 * 86400.0) / INTRADAY_TF_SECONDS["4h"]

    with ExperimentRun("ts2_intraday_ts_momentum_v27", protocol, paths=store.paths) as run:
        summary_rows: list[dict[str, object]] = []
        daily_frames: list[pd.DataFrame] = []
        trade_frames: list[pd.DataFrame] = []

        def _rec(sym: str, v_name: str, bpy: float, cm: float, led: pd.DataFrame, trd: pd.DataFrame) -> None:
            s_key = f"{sym}/1h/{v_name}/cost_{int(cm)}x"
            r = led["returns"].iloc[1:]
            net_ret = float(led["equity"].iloc[-1] / led["equity"].iloc[0] - 1.0)
            sd = float(r.std(ddof=1))
            sr = float(r.mean() / sd * sqrt(bpy)) if sd > 1e-12 else 0.0
            dd = float(led["drawdown"].min())
            summary_rows.append(
                dict(
                    strategy=s_key,
                    symbol=sym,
                    variant=v_name,
                    cost_mult=cm,
                    net_return=net_ret,
                    sharpe_ann=sr,
                    max_drawdown=dd,
                    trades=len(trd),
                    win_rate=float((trd["net_r"] > 0).mean()) if len(trd) > 0 else 0.0,
                    total_costs=float(led["costs"].sum()),
                )
            )
            daily_frames.append(led.assign(strategy=s_key))
            if len(trd) > 0:
                trade_frames.append(trd.assign(strategy=s_key, variant=v_name, symbol=sym, cost_mult=cm))

        for sym in symbols:
            b1h = store.load_bars(sym, "1h", months=months)
            b4h = store.load_bars(sym, "4h", months=months)
            b1d = store.load_bars(sym, "1d", months=months)
            sc4: dict[tuple[int, str], dict[str, object]] = {}

            for cm in (1.0, 2.0):
                led_by_mode: dict[str, pd.DataFrame] = {}
                for m in modes:
                    lm, tm = simulate_1h_rolling_ts_momentum(b1h, mode=m, cost_mult=cm)
                    led_by_mode[m] = lm
                    _rec(sym, f"ts_{m}", bpy_1h, cm, lm, tm)

                # Build 4H-aligned Tri-Pillar sleeve: 1/3 1H Rolling TS-Mom Micro + 1/3 4H Donchian Micro Trend + 1/3 8H Carry
                l_tr4, _ = simulate_4h_trend_micro(b4h, b1d, micro_gated=True, cost_mult=cm, shared_cache=sc4)
                l_ca4, _ = simulate_funding_carry(b4h, cost_mult=cm)

                # Compound 1H `blend_micro` returns onto exact 4H buckets (`close_time_4h`)
                ts_1h = led_by_mode["blend_micro"]
                bucket_4h = ((ts_1h["time"].to_numpy(dtype=np.int64) - 1) // 14400 + 1) * 14400
                r_ts_4h = (
                    pd.Series(1.0 + ts_1h["returns"].to_numpy(dtype=float))
                    .groupby(bucket_4h)
                    .prod()
                    .reindex(l_tr4["time"].to_numpy(dtype=np.int64))
                    .fillna(1.0)
                    .to_numpy(dtype=float)
                    - 1.0
                )
                c_ts_4h = (
                    pd.Series(ts_1h["costs"].to_numpy(dtype=float))
                    .groupby(bucket_4h)
                    .sum()
                    .reindex(l_tr4["time"].to_numpy(dtype=np.int64))
                    .fillna(0.0)
                    .to_numpy(dtype=float)
                )
                tri_r = (r_ts_4h + l_tr4["returns"].to_numpy(dtype=float) + l_ca4["returns"].to_numpy(dtype=float)) / 3.0
                tri_r[0] = 0.0
                tri_eq = 10_000.0 * np.cumprod(1.0 + tri_r)
                tri_pk = np.maximum.accumulate(tri_eq)
                tri_led = pd.DataFrame(
                    {
                        "time": l_tr4["time"].to_numpy(dtype=np.int64),
                        "equity": tri_eq,
                        "returns": tri_r,
                        "drawdown": tri_eq / tri_pk - 1.0,
                        "cash": np.maximum(tri_eq, 0.0),
                        "costs": (c_ts_4h + l_tr4["costs"].to_numpy(dtype=float) + l_ca4["costs"].to_numpy(dtype=float)) / 3.0,
                    }
                )
                _rec(sym, "tri_pillar_core", bpy_4h, cm, tri_led, pd.DataFrame())

        pd.DataFrame(summary_rows).to_csv(run.dir / "ts_momentum_summary.csv", index=False)
        all_daily = pd.concat(daily_frames, ignore_index=True)
        all_daily.to_parquet(run.dir / "daily.parquet", index=False)

        d_1x = all_daily[all_daily["strategy"].str.endswith("/cost_1x")].copy()
        d_1x["day"] = pd.to_datetime(d_1x["time"], unit="s", utc=True).dt.tz_localize(None).dt.normalize()
        day_piv = (
            d_1x.groupby(["day", "strategy"])["returns"]
            .apply(lambda s: float(np.prod(1.0 + s.to_numpy(dtype=float)) - 1.0))
            .unstack("strategy")
            .fillna(0.0)
            .sort_index()
        )
        if len(day_piv) >= 30 and day_piv.shape[1] >= 2:
            cols = list(day_piv.columns)
            inf = evaluate_matrix(day_piv.to_numpy(dtype=float))
            inf["names"] = cols
            save_json(run.dir / "tests.json", inf)
            mt_rows = [
                dict(
                    strategy=nm,
                    mean_day_return=doc["mean"],
                    sharpe_day=doc["sharpe_per_period"],
                    psr=doc["psr"],
                    dsr=doc["dsr"],
                    hac_p=doc["hac_p"],
                    fdr_by=doc["fdr_by"],
                    family_pbo=inf["pbo"],
                )
                for nm, doc in zip(cols, inf["columns"])  # type: ignore[arg-type]
            ]
            pd.DataFrame(mt_rows).to_csv(run.dir / "multiple_testing_audit.csv", index=False)

        if trade_frames:
            pd.concat(trade_frames, ignore_index=True).to_parquet(run.dir / "trades.parquet", index=False)
        else:
            pd.DataFrame(columns=["signal_time", "entry_time", "exit_time", "costs", "variant"]).to_parquet(
                run.dir / "trades.parquet", index=False
            )
        return run.dir
