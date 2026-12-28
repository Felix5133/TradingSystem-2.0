"""TS 3.0 Stage 3 (v3.2): Multi-coin crypto cross-section carry rotation, trend diversification & LOCO audit.

Strictly read-only against upstream `crypto_raw_root` and Sealed Holdout staging. Reuses locked
TS 2.0 single-symbol engines (`donchian_entry=20`, `chandelier_atr_mult=3.2`, default 8H funding carry)
and applies frozen a-priori cross-symbol allocators with zero post-hoc grid search.

Sample honesty:
- `study_2024_2025_04`: previously viewed 16-month research window (BTC/ETH baseline).
- `ext_2025_05_2026_11`: previously evaluated 19-month window (never relabeled as new Sealed Holdout).
- `full_35m`: combined 35-month cross-regime diagnostic window.
"""
from __future__ import annotations

from collections.abc import Sequence
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun, save_json
from ..audit.stats import evaluate_matrix
from ..config import INTRADAY_TF_SECONDS, DataPaths
from ..data.binance_sync import (
    DEFAULT_CRYPTO_HOLDOUT_STAGING,
    DEFAULT_CRYPTO_UNIVERSE_MONTHS,
    DEFAULT_CRYPTO_UNIVERSE_STAGING,
    DEFAULT_CRYPTO_UNIVERSE_SYMBOLS,
)
from ..data.intraday import _read_verified_binance_zip, attach_bar_indicators, resample_bars_causally
from .carry import simulate_funding_carry
from .robustness import blend_cross_symbol_vol_adaptive
from .trend import simulate_4h_trend_micro

CRYPTO_UNIVERSE_WINDOWS: tuple[tuple[str, str, str], ...] = (
    ("study_2024_2025_04", "2024-01-01", "2025-04-30"),
    ("ext_2025_05_2026_11", "2025-05-01", "2026-11-30"),
    ("full_35m", "2024-01-01", "2026-11-30"),
)


def _find_archive_dir(search_dirs: Sequence[Path], filename: str) -> Path | None:
    for d in search_dirs:
        if (d / filename).exists() and (d / f"{filename}.CHECKSUM").exists():
            return d
    return None


def load_universe_symbol_bars(
    symbol: str,
    months: Sequence[str],
    *,
    paths: DataPaths,
    universe_dir: Path,
    holdout_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Load SHA256-verified 1h klines + fundingRate across read-only dirs and causally resample to 4h/1d."""
    step = INTRADAY_TF_SECONDS["1h"]
    h_dir = holdout_dir if holdout_dir is not None else DEFAULT_CRYPTO_HOLDOUT_STAGING
    search_dirs = [paths.crypto_raw_root, h_dir, universe_dir]

    frames: list[pd.DataFrame] = []
    missing_1h_bars = 0
    funding_months = 0

    for month in sorted(months):
        k_name = f"{symbol}-1h-{month}.zip"
        k_dir = _find_archive_dir(search_dirs, k_name)
        if k_dir is None:
            raise FileNotFoundError(f"missing verified archive {k_name} across {[str(d) for d in search_dirs]}")
        kdf = _read_verified_binance_zip(k_dir, symbol, "1h", month)
        start = pd.Timestamp(month + "-01", tz="UTC")
        end = start + pd.offsets.MonthBegin()
        expected_len = int((int(end.timestamp()) - int(start.timestamp())) // step)

        open_raw = pd.to_numeric(kdf["open_time"], errors="raise").to_numpy(dtype=np.int64)
        open_s = np.where(open_raw > 10**11, open_raw // 1000, open_raw)
        if len(open_s) < expected_len:
            missing_1h_bars += expected_len - len(open_s)

        part = pd.DataFrame(
            {
                "time": open_s,
                "open": kdf["open"].astype(float),
                "high": kdf["high"].astype(float),
                "low": kdf["low"].astype(float),
                "close": kdf["close"].astype(float),
                "volume": kdf["volume"].astype(float),
                "tick_volume": kdf["volume"].astype(float),
                "quote_volume": kdf["quote_volume"].astype(float),
                "trade_count": kdf["count"].astype(np.int64),
                "taker_buy_volume": kdf["taker_buy_volume"].astype(float),
                "taker_buy_quote_volume": kdf["taker_buy_quote_volume"].astype(float),
            }
        )

        f_name = f"{symbol}-fundingRate-{month}.zip"
        f_dir = _find_archive_dir(search_dirs, f_name)
        if f_dir is not None:
            fdf = _read_verified_binance_zip(f_dir, symbol, "fundingRate", month)
            c_raw = pd.to_numeric(fdf["calc_time"], errors="raise").to_numpy(dtype=np.int64)
            f_sec = (np.where(c_raw > 10**11, c_raw // 1000, c_raw) // step) * step
            f_map = dict(zip(f_sec, fdf["last_funding_rate"].astype(float)))
            part["funding"] = [f_map.get(int(t), np.nan) for t in open_s]
            funding_months += 1
        else:
            part["funding"] = np.nan
        frames.append(part)

    merged_1h = pd.concat(frames, ignore_index=True).sort_values("time").drop_duplicates("time", keep="last").reset_index(drop=True)
    if (merged_1h["time"].diff().dropna() <= 0).any():
        raise ValueError(f"non-monotonic 1h timestamps detected for {symbol}")
    full_1h = attach_bar_indicators(merged_1h, interval="1h")
    bars_4h = resample_bars_causally(full_1h, "4h")
    bars_1d = resample_bars_causally(full_1h, "1d")

    meta = {
        "symbol": symbol,
        "months": len(months),
        "funding_months": funding_months,
        "bars_1h": int(len(full_1h)),
        "bars_4h": int(len(bars_4h)),
        "bars_1d": int(len(bars_1d)),
        "missing_1h_bars": int(missing_1h_bars),
    }
    return bars_4h, bars_1d, meta


def _project_capped_weights(raw_pos: np.ndarray, max_weight: float) -> np.ndarray:
    """Normalize positive scores and cap each entry at `max_weight` while preserving sum=1.0."""
    n = len(raw_pos)
    if n == 0:
        return np.empty(0, dtype=float)
    r = np.where(np.isfinite(raw_pos) & (raw_pos > 0.0), raw_pos, 0.0)
    if float(r.sum()) <= 0.0:
        return np.full(n, 1.0 / n, dtype=float)
    cap = max(float(max_weight), 1.0 / n)
    w = r / float(r.sum())
    if bool(np.all(w <= cap + 1e-12)):
        return w

    fixed = np.zeros(n, dtype=bool)
    out = np.zeros(n, dtype=float)
    rem = 1.0
    for _ in range(n):
        free = ~fixed
        if not bool(free.any()):
            break
        r_free = r[free]
        s_free = float(r_free.sum())
        cand = (r_free / s_free) * rem if s_free > 0.0 else np.full(int(free.sum()), rem / int(free.sum()))
        over = cand > cap + 1e-12
        if not bool(over.any()):
            out[free] = cand
            break
        free_idx = np.flatnonzero(free)
        capped_idx = free_idx[over]
        out[capped_idx] = cap
        fixed[capped_idx] = True
        rem = max(0.0, 1.0 - float(out[fixed].sum()))
    return out


def _simulate_weighted_basket(
    t_arr: np.ndarray,
    r_mat: np.ndarray,
    c_mat: np.ndarray,
    weight_fn,
    *,
    lookback_bars: int,
    rebalance_every_bars: int,
    rebal_fee_bps: float,
    initial_capital: float,
    init_weights: np.ndarray,
) -> pd.DataFrame:
    n_bars, n_cols = r_mat.shape
    eq = peak = float(initial_capital)
    cur_w = init_weights.astype(float).copy()
    prev_drifted_w = cur_w.copy()
    rows: list[tuple] = []

    for i in range(n_bars):
        if i == 0:
            rows.append((int(t_arr[0]), eq, 0.0, 0.0, eq, 0.0))
            continue

        rebal_turn = 0.0
        if i >= lookback_bars and (i - lookback_bars) % rebalance_every_bars == 0:
            new_w = np.asarray(weight_fn(i), dtype=float)
            if new_w.shape != (n_cols,):
                raise ValueError(f"weight_fn returned shape {new_w.shape}, expected ({n_cols},)")
            rebal_turn = float(np.abs(new_w - prev_drifted_w).sum())
            cur_w = new_w

        fee_rate = rebal_turn * (rebal_fee_bps / 10_000.0)
        gross_ret = float(cur_w @ r_mat[i])
        net_ret = gross_ret - fee_rate
        prev_eq = eq
        eq *= 1.0 + net_ret
        peak = max(peak, eq)

        grown = cur_w * (1.0 + r_mat[i])
        tot_w = float(grown.sum())
        cash_w = max(0.0, 1.0 - float(cur_w.sum()))
        denom = tot_w + cash_w
        prev_drifted_w = grown / denom if denom > 1e-9 else cur_w.copy()

        under_cost = float(cur_w @ c_mat[i]) * (prev_eq / initial_capital)
        tot_cost = under_cost + fee_rate * prev_eq
        rows.append((int(t_arr[i]), eq, net_ret, eq / peak - 1.0, max(eq, 0.0), tot_cost))

    return pd.DataFrame(rows, columns=["time", "equity", "returns", "drawdown", "cash", "costs"])


def _stack_ledgers(ledgers: dict[str, pd.DataFrame]) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    syms = list(ledgers.keys())
    if not syms:
        raise ValueError("ledger map cannot be empty")
    t_arr = ledgers[syms[0]]["time"].to_numpy(dtype=np.int64)
    for s in syms[1:]:
        if len(ledgers[s]) != len(t_arr):
            raise ValueError(f"unaligned 4H grid length for {s}")
    r_mat = np.column_stack([ledgers[s]["returns"].to_numpy(dtype=float) for s in syms])
    c_mat = np.column_stack([ledgers[s]["costs"].to_numpy(dtype=float) for s in syms])
    return syms, t_arr, r_mat, c_mat


def blend_universe_carry_equal(
    carry_ledgers: dict[str, pd.DataFrame],
    *,
    rebalance_every_bars: int = 6,
    rebal_fee_bps: float = 2.0,
    initial_capital: float = 10_000.0,
) -> pd.DataFrame:
    """Equal-weighted N-coin delta-neutral 8H funding-carry basket."""
    syms, t_arr, r_mat, c_mat = _stack_ledgers(carry_ledgers)
    w_eq = np.full(len(syms), 1.0 / len(syms), dtype=float)
    return _simulate_weighted_basket(
        t_arr,
        r_mat,
        c_mat,
        lambda _i: w_eq,
        lookback_bars=6,
        rebalance_every_bars=rebalance_every_bars,
        rebal_fee_bps=rebal_fee_bps,
        initial_capital=initial_capital,
        init_weights=w_eq,
    )


def blend_universe_carry_top_k(
    carry_ledgers: dict[str, pd.DataFrame],
    bars_map: dict[str, pd.DataFrame],
    *,
    top_k: int = 4,
    lookback_bars: int = 90,
    rebalance_every_bars: int = 6,
    rebal_fee_bps: float = 2.0,
    initial_capital: float = 10_000.0,
) -> pd.DataFrame:
    """Causally rotate into the top-K positive-funding coins using lagged settled funding `< i`."""
    syms, t_arr, r_mat, c_mat = _stack_ledgers(carry_ledgers)
    n_syms = len(syms)
    k = max(1, min(int(top_k), n_syms))
    f_mat = np.column_stack(
        [
            bars_map[s]["funding"].to_numpy(dtype=float) if "funding" in bars_map[s] else np.full(len(t_arr), np.nan)
            for s in syms
        ]
    )

    def _pick(i: int) -> np.ndarray:
        win = f_mat[i - lookback_bars : i]
        means = np.full(n_syms, -np.inf, dtype=float)
        for j in range(n_syms):
            col = win[:, j]
            fin = col[np.isfinite(col)]
            if len(fin) >= 6:
                means[j] = float(np.mean(fin))
        pos_idx = [j for j in np.argsort(-means) if np.isfinite(means[j]) and means[j] > 0.0][:k]
        w = np.zeros(n_syms, dtype=float)
        for j in pos_idx:
            w[j] = 1.0 / k
        return w

    w0 = np.full(n_syms, 1.0 / n_syms, dtype=float)
    return _simulate_weighted_basket(
        t_arr,
        r_mat,
        c_mat,
        _pick,
        lookback_bars=lookback_bars,
        rebalance_every_bars=rebalance_every_bars,
        rebal_fee_bps=rebal_fee_bps,
        initial_capital=initial_capital,
        init_weights=w0,
    )


def blend_universe_trend_invvol(
    trend_ledgers: dict[str, pd.DataFrame],
    *,
    lookback_bars: int = 90,
    rebalance_every_bars: int = 6,
    max_symbol_weight: float = 0.25,
    rebal_fee_bps: float = 2.0,
    initial_capital: float = 10_000.0,
) -> pd.DataFrame:
    """Causally weight N-coin 4H trend sleeves inversely to lagged vol with single-coin weight cap."""
    syms, t_arr, r_mat, c_mat = _stack_ledgers(trend_ledgers)
    n_syms = len(syms)

    def _wfn(i: int) -> np.ndarray:
        vols = np.std(r_mat[i - lookback_bars : i], axis=0, ddof=1)
        inv_v = 1.0 / np.maximum(vols, 1e-5)
        return _project_capped_weights(inv_v, max_symbol_weight)

    w0 = np.full(n_syms, 1.0 / n_syms, dtype=float)
    return _simulate_weighted_basket(
        t_arr,
        r_mat,
        c_mat,
        _wfn,
        lookback_bars=lookback_bars,
        rebalance_every_bars=rebalance_every_bars,
        rebal_fee_bps=rebal_fee_bps,
        initial_capital=initial_capital,
        init_weights=w0,
    )


def blend_universe_vol_adaptive(
    trend_ledgers: dict[str, pd.DataFrame],
    carry_ledgers: dict[str, pd.DataFrame],
    bars_map: dict[str, pd.DataFrame],
    *,
    vol_lookback_bars: int = 90,
    rebalance_every_bars: int = 6,
    max_symbol_weight: float = 0.25,
    rebal_fee_bps: float = 2.0,
    initial_capital: float = 10_000.0,
    carry_ann_threshold: float = 0.10,
    high_carry_trend_budget: float = 0.45,
    low_carry_trend_budget: float = 0.65,
) -> pd.DataFrame:
    """N-coin causal generalization of TS 2.0 `blend_cross_symbol_vol_adaptive`."""
    syms = list(trend_ledgers.keys())
    if set(syms) != set(carry_ledgers.keys()):
        raise ValueError("trend_ledgers and carry_ledgers symbol sets must match")
    n_syms = len(syms)
    _, t_arr, r_tr, c_tr = _stack_ledgers({s: trend_ledgers[s] for s in syms})
    _, _, r_cr, c_cr = _stack_ledgers({s: carry_ledgers[s] for s in syms})
    r_mat = np.column_stack([r_tr, r_cr])
    c_mat = np.column_stack([c_tr, c_cr])
    f_mat = np.column_stack(
        [
            bars_map[s]["funding"].to_numpy(dtype=float) if "funding" in bars_map[s] else np.full(len(t_arr), np.nan)
            for s in syms
        ]
    )

    def _wfn(i: int) -> np.ndarray:
        vols = np.std(r_tr[i - vol_lookback_bars : i], axis=0, ddof=1)
        inv_v = 1.0 / np.maximum(vols, 1e-5)
        tr_split = _project_capped_weights(inv_v, max_symbol_weight)

        f_win = f_mat[i - vol_lookback_bars : i]
        f_fin = f_win[np.isfinite(f_win)]
        mean_8h_f = float(np.mean(f_fin)) if len(f_fin) >= 6 else 0.0
        ann_carry_yield = mean_8h_f * 3.0 * 365.0

        trend_budget = high_carry_trend_budget if ann_carry_yield >= carry_ann_threshold else low_carry_trend_budget
        carry_budget = 1.0 - trend_budget
        w_tr = trend_budget * tr_split
        w_cr = np.full(n_syms, carry_budget / n_syms, dtype=float)
        return np.concatenate([w_tr, w_cr])

    w0 = np.full(2 * n_syms, 1.0 / (2 * n_syms), dtype=float)
    return _simulate_weighted_basket(
        t_arr,
        r_mat,
        c_mat,
        _wfn,
        lookback_bars=vol_lookback_bars,
        rebalance_every_bars=rebalance_every_bars,
        rebal_fee_bps=rebal_fee_bps,
        initial_capital=initial_capital,
        init_weights=w0,
    )


def blend_universe_static_equal(
    trend_ledgers: dict[str, pd.DataFrame],
    carry_ledgers: dict[str, pd.DataFrame],
    *,
    rebalance_every_bars: int = 6,
    rebal_fee_bps: float = 2.0,
    initial_capital: float = 10_000.0,
) -> pd.DataFrame:
    """Zero-parameter static equal-weight benchmark across all 2*N (trend + carry) sleeves."""
    syms = list(trend_ledgers.keys())
    _, t_arr, r_tr, c_tr = _stack_ledgers({s: trend_ledgers[s] for s in syms})
    _, _, r_cr, c_cr = _stack_ledgers({s: carry_ledgers[s] for s in syms})
    r_mat = np.column_stack([r_tr, r_cr])
    c_mat = np.column_stack([c_tr, c_cr])
    w_eq = np.full(2 * len(syms), 1.0 / (2 * len(syms)), dtype=float)
    return _simulate_weighted_basket(
        t_arr,
        r_mat,
        c_mat,
        lambda _i: w_eq,
        lookback_bars=6,
        rebalance_every_bars=rebalance_every_bars,
        rebal_fee_bps=rebal_fee_bps,
        initial_capital=initial_capital,
        init_weights=w_eq,
    )


def _to_daily_returns(ledger: pd.DataFrame) -> pd.Series:
    dt_idx = pd.to_datetime(ledger["time"], unit="s", utc=True).dt.normalize()
    s = pd.Series(ledger["returns"].to_numpy(dtype=float), index=dt_idx)
    return s.groupby(level=0, sort=True).apply(lambda x: float(np.prod(1.0 + x.to_numpy(dtype=float)) - 1.0))


def _summarize_window(ledger: pd.DataFrame, start_s: str, end_s: str, bars_per_year: float) -> dict[str, float]:
    dt = pd.to_datetime(ledger["time"], unit="s", utc=True)
    t0 = pd.Timestamp(start_s, tz="UTC")
    t1 = pd.Timestamp(end_s + " 23:59:59", tz="UTC")
    sub = ledger.loc[(dt >= t0) & (dt <= t1)]
    if len(sub) < 4:
        return dict(n_bars=float(len(sub)), net_return=0.0, annual=0.0, vol=0.0, sharpe=0.0, max_dd=0.0)
    r = sub["returns"].to_numpy(dtype=float)
    eq = np.cumprod(1.0 + r)
    pk = np.maximum.accumulate(np.maximum(eq, 1.0))
    dd = eq / pk - 1.0
    n_yr = max(len(r) / bars_per_year, 1e-9)
    sd = float(np.std(r, ddof=1))
    return dict(
        n_bars=float(len(r)),
        net_return=float(eq[-1] - 1.0),
        annual=float(eq[-1] ** (1.0 / n_yr) - 1.0) if eq[-1] > 0.0 else -1.0,
        vol=float(sd * sqrt(bars_per_year)),
        sharpe=float(np.mean(r) / sd * sqrt(bars_per_year)) if sd > 1e-12 else 0.0,
        max_dd=float(np.min(dd)),
    )


def compute_universe_diversification_audit(
    symbol_ledgers: dict[str, pd.DataFrame],
    basket_ledger: pd.DataFrame,
    btc_bars: pd.DataFrame,
    *,
    sleeve_name: str,
) -> dict[str, object]:
    """Compute cross-coin pairwise correlation, diversification ratio, effective N & BTC-crash correlation."""
    syms = list(symbol_ledgers.keys())
    daily_df = pd.DataFrame({s: _to_daily_returns(symbol_ledgers[s]) for s in syms}).dropna(how="all").fillna(0.0)
    basket_d = _to_daily_returns(basket_ledger).reindex(daily_df.index).fillna(0.0)

    corr_mat = daily_df.corr().to_numpy(dtype=float)
    tri_idx = np.triu_indices(len(syms), k=1)
    pair_corrs = corr_mat[tri_idx] if len(syms) >= 2 else np.array([1.0])
    pair_corrs = pair_corrs[np.isfinite(pair_corrs)]
    mean_corr = float(np.mean(pair_corrs)) if len(pair_corrs) else 0.0

    stds = daily_df.std(ddof=1).to_numpy(dtype=float)
    w_eq = np.full(len(syms), 1.0 / len(syms), dtype=float)
    cov = np.cov(daily_df.to_numpy(dtype=float).T, ddof=1) if len(syms) >= 2 else np.array([[float(stds[0] ** 2)]])
    port_var = float(w_eq @ cov @ w_eq)
    port_sd = sqrt(max(port_var, 0.0))
    dr = float((w_eq @ stds) / port_sd) if port_sd > 1e-12 else 1.0

    # Euler risk contribution effective N
    if port_var > 1e-18 and len(syms) >= 2:
        mrc = cov @ w_eq
        rc = (w_eq * mrc) / port_var
        hhi = float(np.sum(rc * rc))
        eff_n = float(1.0 / hhi) if hhi > 1e-12 else 1.0
    else:
        eff_n = 1.0

    # BTC worst 10% crash-day correlation
    btc_dt = pd.to_datetime(btc_bars["time"], unit="s", utc=True).dt.normalize()
    btc_close = pd.Series(btc_bars["close"].to_numpy(dtype=float), index=btc_dt).groupby(level=0).last()
    btc_dret = btc_close.pct_change(fill_method=None).reindex(daily_df.index).dropna()
    crash_corr = float("nan")
    crash_basket_mean = float("nan")
    if len(btc_dret) >= 20:
        q10 = float(btc_dret.quantile(0.10))
        c_idx = btc_dret.index[btc_dret <= q10]
        if len(c_idx) >= 5:
            c_mat = daily_df.loc[c_idx].corr().to_numpy(dtype=float)
            c_vals = c_mat[tri_idx] if len(syms) >= 2 else np.array([1.0])
            c_vals = c_vals[np.isfinite(c_vals)]
            crash_corr = float(np.mean(c_vals)) if len(c_vals) else float("nan")
            crash_basket_mean = float(basket_d.loc[c_idx].mean())

    return {
        "sleeve": sleeve_name,
        "n_symbols": len(syms),
        "n_days": int(len(daily_df)),
        "mean_pairwise_corr": mean_corr,
        "diversification_ratio": dr,
        "effective_n_risk": eff_n,
        "btc_crash_mean_corr": crash_corr,
        "btc_crash_mean_daily_ret": crash_basket_mean,
    }


def _align_maps(
    bars_4h_map: dict[str, pd.DataFrame],
    ledgers_map: dict[str, pd.DataFrame],
    common_t: list[int],
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    t_set = set(common_t)
    b_out = {s: df[df["time"].isin(t_set)].sort_values("time").reset_index(drop=True) for s, df in bars_4h_map.items()}
    l_out = {s: df[df["time"].isin(t_set)].sort_values("time").reset_index(drop=True) for s, df in ledgers_map.items()}
    return b_out, l_out


def run_crypto_universe_study(
    *,
    symbols: Sequence[str] = DEFAULT_CRYPTO_UNIVERSE_SYMBOLS,
    months: Sequence[str] = DEFAULT_CRYPTO_UNIVERSE_MONTHS,
    universe_dir: Path | None = None,
    holdout_dir: Path | None = None,
    paths: DataPaths | None = None,
) -> Path:
    """Execute sealed TS 3.0 Stage 3 multi-coin cross-section carry/trend & LOCO robustness audit."""
    paths = paths or DataPaths()
    u_dir = Path(universe_dir) if universe_dir is not None else DEFAULT_CRYPTO_UNIVERSE_STAGING
    h_dir = Path(holdout_dir) if holdout_dir is not None else DEFAULT_CRYPTO_HOLDOUT_STAGING
    sym_list = [str(s).upper() for s in symbols]
    month_list = sorted(str(m) for m in months)
    bars_per_year = (365.0 * 86400.0) / INTRADAY_TF_SECONDS["4h"]

    protocol: dict[str, object] = {
        "track": "intraday_crypto_universe_3_2",
        "symbols": sym_list,
        "months": month_list,
        "n_symbols": len(sym_list),
        "n_months": len(month_list),
        "windows": [w[0] for w in CRYPTO_UNIVERSE_WINDOWS],
        "cost_multipliers": [1.0, 2.0],
        "donchian_entry": 20,
        "chandelier_atr_mult": 3.2,
    }

    with ExperimentRun("ts3_crypto_universe_v32", protocol, paths=paths) as run:
        bars_4h_raw: dict[str, pd.DataFrame] = {}
        bars_1d_raw: dict[str, pd.DataFrame] = {}
        meta_rows: list[dict[str, object]] = []
        for sym in sym_list:
            b4, b1d, meta = load_universe_symbol_bars(sym, month_list, paths=paths, universe_dir=u_dir, holdout_dir=h_dir)
            bars_4h_raw[sym] = b4
            bars_1d_raw[sym] = b1d
            meta_rows.append(meta)

        symbol_rows: list[dict[str, object]] = []
        portfolio_rows: list[dict[str, object]] = []
        div_rows: list[dict[str, object]] = []
        loco_rows: list[dict[str, object]] = []
        daily_parts: list[pd.DataFrame] = []
        daily_returns_for_mt: dict[str, pd.Series] = {}

        for cm_val, cm_tag in ((1.0, "cost_1x"), (2.0, "cost_2x")):
            tr_raw: dict[str, pd.DataFrame] = {}
            cr_raw: dict[str, pd.DataFrame] = {}
            for sym in sym_list:
                tr_led, _ = simulate_4h_trend_micro(
                    bars_4h_raw[sym],
                    bars_1d_raw[sym],
                    micro_gated=True,
                    donchian_entry=20,
                    chandelier_atr_mult=3.2,
                    cost_mult=cm_val,
                )
                cr_led, _ = simulate_funding_carry(bars_4h_raw[sym], cost_mult=cm_val)
                tr_raw[sym] = tr_led
                cr_raw[sym] = cr_led

            # Intersect common 4H timestamps across all N symbols & both engines
            common_set = set(tr_raw[sym_list[0]]["time"].to_numpy(dtype=np.int64))
            for sym in sym_list:
                common_set &= set(tr_raw[sym]["time"].to_numpy(dtype=np.int64))
                common_set &= set(cr_raw[sym]["time"].to_numpy(dtype=np.int64))
                common_set &= set(bars_4h_raw[sym]["time"].to_numpy(dtype=np.int64))
            common_t = sorted(common_set)
            if len(common_t) < 120:
                raise ValueError(f"insufficient aligned 4H bars across universe: {len(common_t)}")

            b_al, tr_al = _align_maps(bars_4h_raw, tr_raw, common_t)
            _, cr_al = _align_maps(bars_4h_raw, cr_raw, common_t)

            # Per-symbol window breakdown
            for sym in sym_list:
                for slv_kind, led in (("trend_4h_micro", tr_al[sym]), ("funding_carry_8h", cr_al[sym])):
                    for w_name, w_s, w_e in CRYPTO_UNIVERSE_WINDOWS:
                        st = _summarize_window(led, w_s, w_e, bars_per_year)
                        symbol_rows.append(
                            dict(symbol=sym, sleeve=slv_kind, cost=cm_tag, window=w_name, **st)
                        )

            # Portfolio composites
            top_k = min(4, len(sym_list))
            n_tag = f"UNIVERSE_{len(sym_list)}"
            baskets: dict[str, pd.DataFrame] = {}
            if "BTCUSDT" in tr_al and "ETHUSDT" in tr_al:
                baskets[f"BASELINE_2/vol_adaptive/{cm_tag}"] = blend_cross_symbol_vol_adaptive(
                    tr_al["BTCUSDT"], tr_al["ETHUSDT"], cr_al["BTCUSDT"], cr_al["ETHUSDT"], b_al["BTCUSDT"], b_al["ETHUSDT"]
                )
            baskets[f"{n_tag}/carry_equal/{cm_tag}"] = blend_universe_carry_equal(cr_al)
            baskets[f"{n_tag}/carry_top{top_k}_rot/{cm_tag}"] = blend_universe_carry_top_k(cr_al, b_al, top_k=top_k)
            baskets[f"{n_tag}/trend_invvol/{cm_tag}"] = blend_universe_trend_invvol(tr_al)
            baskets[f"{n_tag}/vol_adaptive_core/{cm_tag}"] = blend_universe_vol_adaptive(tr_al, cr_al, b_al)
            baskets[f"{n_tag}/static_equal/{cm_tag}"] = blend_universe_static_equal(tr_al, cr_al)

            for strat_lbl, led in baskets.items():
                # Normalize initial equity cleanly so verify_experiment holds across every path
                part = led[["time", "equity", "returns", "drawdown", "cash", "costs"]].copy()
                part["strategy"] = strat_lbl
                daily_parts.append(part)
                if cm_val == 1.0:
                    daily_returns_for_mt[strat_lbl] = _to_daily_returns(part)
                for w_name, w_s, w_e in CRYPTO_UNIVERSE_WINDOWS:
                    st = _summarize_window(part, w_s, w_e, bars_per_year)
                    portfolio_rows.append(dict(strategy=strat_lbl, cost=cm_tag, window=w_name, **st))

            # Diversification audit (1x & 2x)
            ref_btc = b_al["BTCUSDT"] if "BTCUSDT" in b_al else b_al[sym_list[0]]
            div_rows.append(
                compute_universe_diversification_audit(
                    tr_al, baskets[f"{n_tag}/trend_invvol/{cm_tag}"], ref_btc, sleeve_name=f"trend_invvol/{cm_tag}"
                )
            )
            div_rows.append(
                compute_universe_diversification_audit(
                    cr_al, baskets[f"{n_tag}/carry_equal/{cm_tag}"], ref_btc, sleeve_name=f"carry_equal/{cm_tag}"
                )
            )

            # Leave-One-Coin-Out (LOCO) audit on vol_adaptive_core (full window)
            full_base_sr = _summarize_window(
                baskets[f"{n_tag}/vol_adaptive_core/{cm_tag}"],
                CRYPTO_UNIVERSE_WINDOWS[-1][1],
                CRYPTO_UNIVERSE_WINDOWS[-1][2],
                bars_per_year,
            )["sharpe"]
            if len(sym_list) >= 3:
                for drop_sym in sym_list:
                    keep = [s for s in sym_list if s != drop_sym]
                    l_led = blend_universe_vol_adaptive(
                        {s: tr_al[s] for s in keep},
                        {s: cr_al[s] for s in keep},
                        {s: b_al[s] for s in keep},
                    )
                    l_st = _summarize_window(
                        l_led,
                        CRYPTO_UNIVERSE_WINDOWS[-1][1],
                        CRYPTO_UNIVERSE_WINDOWS[-1][2],
                        bars_per_year,
                    )
                    ret_ratio = float(l_st["sharpe"] / full_base_sr) if abs(full_base_sr) > 1e-12 else float("nan")
                    loco_rows.append(
                        dict(
                            cost=cm_tag,
                            dropped_symbol=drop_sym,
                            base_sharpe=full_base_sr,
                            loco_sharpe=l_st["sharpe"],
                            sharpe_retention=ret_ratio,
                            loco_net_return=l_st["net_return"],
                            loco_max_dd=l_st["max_dd"],
                        )
                    )

        sym_df = pd.DataFrame(symbol_rows)
        port_df = pd.DataFrame(portfolio_rows)
        div_df = pd.DataFrame(div_rows)
        loco_df = pd.DataFrame(loco_rows)
        daily_out = pd.concat(daily_parts, ignore_index=True)

        # Multiple testing on 1x daily compounded returns
        mt_df = pd.DataFrame(daily_returns_for_mt).dropna()
        cols = list(mt_df.columns)
        inf = evaluate_matrix(mt_df[cols].to_numpy(dtype=float)) if len(mt_df) >= 20 and len(cols) >= 2 else {"columns": [], "pbo": float("nan")}
        inf["names"] = cols
        mt_rows = [
            dict(
                strategy=nm,
                mean_day_return=doc["mean"],
                sharpe_day=doc["sharpe_per_period"],
                psr=doc["psr"],
                dsr=doc["dsr"],
                hac_p=doc["hac_p"],
                fdr_by=doc["fdr_by"],
                family_pbo=inf.get("pbo", float("nan")),
            )
            for nm, doc in zip(cols, inf.get("columns", []))  # type: ignore[arg-type]
        ]

        sym_df.to_csv(run.dir / "universe_symbol_breakdown.csv", index=False)
        port_df.to_csv(run.dir / "universe_portfolio_summary.csv", index=False)
        div_df.to_csv(run.dir / "universe_diversification_audit.csv", index=False)
        loco_df.to_csv(run.dir / "universe_leave_one_coin_out.csv", index=False)
        pd.DataFrame(mt_rows).to_csv(run.dir / "multiple_testing_audit.csv", index=False)
        pd.DataFrame(meta_rows).to_csv(run.dir / "universe_data_manifest.csv", index=False)
        daily_out.to_parquet(run.dir / "daily.parquet", index=False)

        n_tag = f"UNIVERSE_{len(sym_list)}"
        def _pick_sr(strat: str, win: str) -> float:
            s = port_df[(port_df["strategy"] == strat) & (port_df["window"] == win)]
            return float(s.iloc[0]["sharpe"]) if not s.empty else float("nan")

        loco_1x = loco_df[loco_df["cost"] == "cost_1x"] if not loco_df.empty else pd.DataFrame()
        save_json(
            run.dir / "tests.json",
            {
                "n_symbols": len(sym_list),
                "n_months": len(month_list),
                "common_4h_bars": int(len(common_t)),
                "baseline_2_full_1x_sharpe": _pick_sr("BASELINE_2/vol_adaptive/cost_1x", "full_35m"),
                "universe_core_full_1x_sharpe": _pick_sr(f"{n_tag}/vol_adaptive_core/cost_1x", "full_35m"),
                "universe_core_full_2x_sharpe": _pick_sr(f"{n_tag}/vol_adaptive_core/cost_2x", "full_35m"),
                "universe_core_ext_1x_sharpe": _pick_sr(f"{n_tag}/vol_adaptive_core/cost_1x", "ext_2025_05_2026_11"),
                "universe_carry_topk_full_1x_sharpe": _pick_sr(f"{n_tag}/carry_top{min(4, len(sym_list))}_rot/cost_1x", "full_35m"),
                "loco_1x_min_retention": float(loco_1x["sharpe_retention"].min()) if not loco_1x.empty else float("nan"),
                "family_pbo": float(inf.get("pbo", float("nan"))),
            },
        )
        return run.dir


__all__ = [
    "CRYPTO_UNIVERSE_WINDOWS",
    "blend_universe_carry_equal",
    "blend_universe_carry_top_k",
    "blend_universe_static_equal",
    "blend_universe_trend_invvol",
    "blend_universe_vol_adaptive",
    "compute_universe_diversification_audit",
    "load_universe_symbol_bars",
    "run_crypto_universe_study",
]
