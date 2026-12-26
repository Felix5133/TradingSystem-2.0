"""A-share T+1 execution-day 5-minute intraday order-splitting slippage & participation audit.

Compares TS2's daily `replay()` T+1 opening-price benchmark (`open_benchmark`) against three
strictly causal intraday 5-minute execution schedules on unadjusted 5m OHLCVA bars:
1. `open_benchmark`: fill at first 5m bar open (`09:30/09:35`), capped at 20% of bar-1 volume;
2. `twap_first_30m`: 6 equal time slices across `09:35..10:00` with 5% per-bar volume cap & carry-over;
3. `vwap_full_day`: 48 equal time slices across `09:35..15:00` with 5% per-bar volume cap & carry-over;
4. `twap_last_30m`: 6 equal time slices across `14:35..15:00` with 10% closing liquidity volume cap & carry-over.
"""
from __future__ import annotations

from hashlib import sha256
from math import floor, isfinite
from pathlib import Path
import re

import numpy as np
import pandas as pd

from ..audit.registry import ExperimentRun
from ..config import ALL_BANDS, DataPaths
from ..data.ashare import sha256_file
from ..data.store import CausalStore
from .execution import audit_holdings, replay, round_lot
from .factors import build_ts2_equity_panel
from .portfolio import build_targets
from .study import BAND_FLAGSHIP_SCORE

EXEC_5M_ALGOS: tuple[str, ...] = (
    "open_benchmark",
    "twap_first_30m",
    "vwap_full_day",
    "twap_last_30m",
)
EXEC_SCOPES: tuple[str, ...] = (
    "matched_strategy_orders",
    "all_469_r5_samples",
)
EXEC_SIDES: tuple[str, ...] = ("BUY", "SELL", "ALL")

DEFAULT_EXEC_AUDIT_CAPITAL: float = 10_000_000.0
DEFAULT_MAX_BAR_PARTICIPATION: float = 0.05
OPEN_AUCTION_BAR_PARTICIPATION: float = 0.20
CLOSE_WINDOW_BAR_PARTICIPATION: float = 0.10
ANNUAL_TURNOVER_BENCHMARK_MULT: float = 5.0

_R5_FILENAME_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})-(\d{6})\.csv$")
_REQUIRED_BAR_COLS: frozenset[str] = frozenset({"open", "high", "low", "close", "volume", "amount"})


def _simulate_window_sliced_fill(
    volumes: np.ndarray,
    bar_vwaps: np.ndarray,
    active_mask: np.ndarray,
    *,
    order_shares: int,
    bar_participation_cap: float,
) -> tuple[int, float]:
    """Simulate equal-time-sliced execution with carry-over and per-bar volume participation cap."""
    n_slices = int(len(volumes))
    if n_slices <= 0 or order_shares <= 0:
        return 0, float("nan")

    filled_so_far = 0
    notional_so_far = 0.0
    for k in range(n_slices):
        cum_target = (order_shares * (k + 1) + n_slices // 2) // n_slices
        if k == n_slices - 1:
            cum_target = order_shares
        desired = cum_target - filled_so_far
        if desired <= 0 or not bool(active_mask[k]):
            continue
        bar_cap = int(floor(float(volumes[k]) * bar_participation_cap + 1e-9))
        if bar_cap <= 0:
            continue
        fill_qty = min(desired, bar_cap)
        filled_so_far += fill_qty
        notional_so_far += float(fill_qty) * float(bar_vwaps[k])

    if filled_so_far <= 0:
        return 0, float("nan")
    return int(filled_so_far), float(notional_so_far / float(filled_so_far))


def _compute_edge_vs_open_bps(side: str, benchmark_open: float, exec_price: float) -> float:
    """Compute direction-aware implementation edge vs opening price in bps (> 0 means cheaper/better than open)."""
    if not isfinite(exec_price) or not isfinite(benchmark_open) or benchmark_open <= 0.0:
        return float("nan")
    if side == "buy":
        raw_bps = (benchmark_open - exec_price) / benchmark_open * 10_000.0
    else:
        raw_bps = (exec_price - benchmark_open) / benchmark_open * 10_000.0
    return 0.0 if abs(raw_bps) < 1e-12 else float(raw_bps)


def evaluate_5m_execution_algorithms_on_bars(
    bars_5m: pd.DataFrame,
    *,
    order_side: str,
    order_shares: int,
    max_bar_participation: float = DEFAULT_MAX_BAR_PARTICIPATION,
) -> list[dict[str, object]]:
    """Evaluate 4 causal intraday execution algorithms on a single stock-day's 5m unadjusted OHLCVA bars.

    Parameters
    ----------
    bars_5m:
        Single-stock single-day 5-minute unadjusted bars (sorted by `time` ascending if present) containing
        `open, high, low, close, volume, amount`, where `volume` is denominated in shares (`股`).
    order_side:
        `"buy"` or `"sell"` (case-insensitive).
    order_shares:
        Target order quantity in shares (`> 0`).
    max_bar_participation:
        Maximum per-5m-bar volume participation cap for `twap_first_30m` and `vwap_full_day` (default `0.05` = 5%).

    Returns
    -------
    list[dict[str, object]]
        Empty list `[]` if `bars_5m` is empty or halted (no active volume/amount or invalid opening print);
        otherwise 4 records ordered as `open_benchmark`, `twap_first_30m`, `vwap_full_day`, `twap_last_30m`.
    """
    side_norm = str(order_side).strip().lower()
    if side_norm not in ("buy", "sell"):
        raise ValueError(f"invalid order_side {order_side!r}; expected 'buy' or 'sell'")
    target_shares = int(order_shares)
    if target_shares <= 0:
        raise ValueError(f"order_shares must be > 0, got {order_shares!r}")
    part_cap = float(max_bar_participation)
    if not isfinite(part_cap) or not (0.0 < part_cap <= 1.0):
        raise ValueError(f"max_bar_participation must be in (0, 1], got {max_bar_participation!r}")

    if bars_5m is None or bars_5m.empty:
        return []
    missing_cols = _REQUIRED_BAR_COLS - set(bars_5m.columns)
    if missing_cols:
        raise ValueError(f"bars_5m missing required columns: {sorted(missing_cols)}")

    ordered = (
        bars_5m.sort_values("time", kind="mergesort").reset_index(drop=True)
        if "time" in bars_5m.columns
        else bars_5m.reset_index(drop=True)
    )

    opens = pd.to_numeric(ordered["open"], errors="coerce").to_numpy(dtype=float)
    highs = pd.to_numeric(ordered["high"], errors="coerce").to_numpy(dtype=float)
    lows = pd.to_numeric(ordered["low"], errors="coerce").to_numpy(dtype=float)
    closes = pd.to_numeric(ordered["close"], errors="coerce").to_numpy(dtype=float)
    volumes = pd.to_numeric(ordered["volume"], errors="coerce").to_numpy(dtype=float)
    amounts = pd.to_numeric(ordered["amount"], errors="coerce").to_numpy(dtype=float)

    if (volumes < -1e-9).any() or (amounts < -1e-9).any():
        raise ValueError("negative volume or amount detected in 5m bars")

    active_mask = np.isfinite(volumes) & np.isfinite(amounts) & (volumes > 0.0) & (amounts > 0.0)
    if not bool(active_mask.any()):
        return []

    benchmark_open = float(opens[0])
    if not isfinite(benchmark_open) or benchmark_open <= 0.0:
        return []

    # Validate OHLC sanity and share-unit implied bar VWAP bounds [low * 0.98, high * 1.02] on active bars
    act_hi = highs[active_mask]
    act_lo = lows[active_mask]
    act_cl = closes[active_mask]
    if (
        not np.isfinite(act_hi).all()
        or not np.isfinite(act_lo).all()
        or not np.isfinite(act_cl).all()
        or (act_lo <= 0.0).any()
        or (act_hi < act_lo).any()
    ):
        raise ValueError("invalid OHLC values on active 5m bars")

    bar_vwaps = np.full(len(ordered), np.nan, dtype=float)
    bar_vwaps[active_mask] = amounts[active_mask] / volumes[active_mask]
    act_vwap = bar_vwaps[active_mask]
    if bool(((act_vwap < act_lo * 0.98) | (act_vwap > act_hi * 1.02)).any()):
        raise ValueError("implied bar_vwap = amount / volume outside [low * 0.98, high * 1.02]; verify share units")

    mkt_day_vwap = float(amounts[active_mask].sum() / volumes[active_mask].sum())
    n_bars = len(ordered)

    # 1) open_benchmark: first 5m bar at px_open, 20% opening auction + first-5m volume participation cap
    if bool(active_mask[0]):
        open_cap = int(floor(float(volumes[0]) * OPEN_AUCTION_BAR_PARTICIPATION + 1e-9))
        open_filled = min(target_shares, max(open_cap, 0))
    else:
        open_filled = 0
    open_exec_px = benchmark_open if open_filled > 0 else float("nan")

    # 2) twap_first_30m: first 6 bars (09:35..10:00) equal slices + max_bar_participation cap & carry-over
    first_n = min(6, n_bars)
    twap_early_filled, twap_early_px = _simulate_window_sliced_fill(
        volumes[:first_n],
        bar_vwaps[:first_n],
        active_mask[:first_n],
        order_shares=target_shares,
        bar_participation_cap=part_cap,
    )

    # 3) vwap_full_day: all 48 bars causal uniform time slicing + max_bar_participation cap & carry-over
    vwap_day_filled, vwap_day_px = _simulate_window_sliced_fill(
        volumes,
        bar_vwaps,
        active_mask,
        order_shares=target_shares,
        bar_participation_cap=part_cap,
    )

    # 4) twap_last_30m: last 6 bars (14:35..15:00) equal slices + 10% closing liquidity participation cap & carry-over
    last_n = min(6, n_bars)
    last_start = n_bars - last_n
    twap_late_filled, twap_late_px = _simulate_window_sliced_fill(
        volumes[last_start:],
        bar_vwaps[last_start:],
        active_mask[last_start:],
        order_shares=target_shares,
        bar_participation_cap=CLOSE_WINDOW_BAR_PARTICIPATION,
    )

    algo_outcomes = (
        ("open_benchmark", open_filled, open_exec_px),
        ("twap_first_30m", twap_early_filled, twap_early_px),
        ("vwap_full_day", vwap_day_filled, vwap_day_px),
        ("twap_last_30m", twap_late_filled, twap_late_px),
    )

    records: list[dict[str, object]] = []
    for algo_name, filled_qty, exec_px in algo_outcomes:
        fill_ratio = float(filled_qty) / float(target_shares)
        edge_bps = _compute_edge_vs_open_bps(side_norm, benchmark_open, exec_px)
        records.append(
            {
                "algo": algo_name,
                "side": side_norm,
                "order_shares": target_shares,
                "filled_shares": int(filled_qty),
                "fill_ratio": fill_ratio,
                "benchmark_open": benchmark_open,
                "mkt_day_vwap": mkt_day_vwap,
                "exec_price": float(exec_px),
                "edge_vs_open_bps": edge_bps,
            }
        )
    return records


def _scan_and_hash_r5_bars(r5_dir: Path) -> tuple[list[tuple[str, str, Path]], str]:
    """Read-only scan of `YYYY-MM-DD-CCCCCC.csv` files in `r5_dir` and deterministic combined SHA256."""
    if not r5_dir.exists():
        raise FileNotFoundError(f"missing read-only 5m bar directory: {r5_dir}")

    entries: list[tuple[str, str, Path]] = []
    combo_hasher = sha256()
    for csv_path in sorted(r5_dir.glob("*.csv"), key=lambda p: p.name):
        m = _R5_FILENAME_RE.match(csv_path.name)
        if m is None:
            continue
        date_str, code_6 = m.group(1), m.group(2)
        file_digest = sha256_file(csv_path)
        combo_hasher.update(f"{csv_path.name}:{file_digest}\n".encode("utf8"))
        entries.append((date_str, code_6, csv_path))

    if not entries:
        raise FileNotFoundError(f"no YYYY-MM-DD-CCCCCC.csv files found in {r5_dir}")
    return entries, combo_hasher.hexdigest()


def _standard_sample_shares(code: str, target_notional: float, px_open: float) -> int:
    """Convert standard single-name target notional (`capital / 120`) into valid A-share board-lot shares."""
    raw_qty = target_notional / px_open
    lot_qty = round_lot(code, raw_qty)
    if lot_qty > 0:
        return int(lot_qty)
    is_star = code.lower().removeprefix("sh").lstrip(".").startswith("68")
    return 200 if is_star else 100


def _summarize_exec_records(details_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate execution order details by `scope x side x algo`."""
    rows: list[dict[str, object]] = []
    for scope in EXEC_SCOPES:
        scope_df = details_df[details_df["scope"] == scope]
        if scope_df.empty:
            continue
        for side_label in EXEC_SIDES:
            side_df = scope_df if side_label == "ALL" else scope_df[scope_df["side"] == side_label]
            if side_df.empty:
                continue
            for algo in EXEC_5M_ALGOS:
                grp = side_df[side_df["algo"] == algo]
                if grp.empty:
                    continue
                n_orders = int(len(grp))
                mean_fill = float(grp["fill_ratio"].mean())
                valid_edges = grp["edge_vs_open_bps"].dropna()
                if len(valid_edges) > 0:
                    mean_edge = float(valid_edges.mean())
                    median_edge = float(valid_edges.median())
                    win_vs_open = float((valid_edges > 0.0).mean())
                    est_ann_alpha = float(ANNUAL_TURNOVER_BENCHMARK_MULT * mean_fill * mean_edge)
                else:
                    mean_edge = float("nan")
                    median_edge = float("nan")
                    win_vs_open = 0.0
                    est_ann_alpha = float("nan")

                rows.append(
                    {
                        "scope": scope,
                        "side": side_label,
                        "algo": algo,
                        "n_orders": n_orders,
                        "mean_fill_ratio": mean_fill,
                        "mean_edge_vs_open_bps": mean_edge,
                        "median_edge_vs_open_bps": median_edge,
                        "better_than_open_rate": win_vs_open,
                        "est_annual_alpha_bps": est_ann_alpha,
                    }
                )
    return pd.DataFrame(rows)


def run_ashare_5m_execution_audit(
    paths: DataPaths | None = None,
    *,
    capital: float = DEFAULT_EXEC_AUDIT_CAPITAL,
) -> Path:
    """Run read-only A-share 2026 T+1 rebalance-day 5m intraday execution slippage & participation audit."""
    if not isfinite(capital) or capital <= 0.0:
        raise ValueError(f"capital must be finite and > 0, got {capital!r}")

    store = CausalStore(paths)
    r5_dir = store.paths.ashare_root / "r5_bars"
    r5_entries, r5_combined_sha256 = _scan_and_hash_r5_bars(r5_dir)

    ds = store.load_ashare()
    ends = ds.calendar[~ds.calendar.to_period("M").duplicated(keep="last")]
    monthly_signals = ends[(ends >= pd.Timestamp("2025-12-31")) & (ends <= pd.Timestamp("2026-08-31"))]
    if len(monthly_signals) == 0:
        raise ValueError("no monthly rebalance signal dates found in 2025-12-31..2026-08-31")

    sleeve_capital = float(capital) / float(len(ALL_BANDS))
    std_single_notional = float(capital) / 120.0
    r5_dates = sorted({d for d, _, _ in r5_entries})

    protocol: dict[str, object] = {
        "track": "equities_5m_intraday_execution_audit_2_7",
        "bands": list(ALL_BANDS),
        "flagship_map": dict(BAND_FLAGSHIP_SCORE),
        "total_capital_cny": float(capital),
        "sleeve_capital_cny": sleeve_capital,
        "standard_single_order_notional_cny": std_single_notional,
        "max_bar_participation": DEFAULT_MAX_BAR_PARTICIPATION,
        "open_bar_participation": OPEN_AUCTION_BAR_PARTICIPATION,
        "close_bar_participation": CLOSE_WINDOW_BAR_PARTICIPATION,
        "annual_turnover_benchmark_mult": ANNUAL_TURNOVER_BENCHMARK_MULT,
        "signal_dates": [str(d.date()) for d in monthly_signals],
        "r5_bars_dir": str(r5_dir),
        "r5_csv_count": len(r5_entries),
        "r5_date_span": [r5_dates[0], r5_dates[-1]],
        "r5_combined_sha256": r5_combined_sha256,
    }

    with ExperimentRun("ts2_ashare_5m_exec_audit_v27", protocol, paths=store.paths) as run:
        # 1) Load all read-only 5m bar CSVs into memory once
        r5_bars_map: dict[tuple[str, str], pd.DataFrame] = {}
        for date_str, code_6, csv_path in r5_entries:
            r5_bars_map[(date_str, code_6)] = pd.read_csv(csv_path)

        # 2) Run all-4-band flagship simulation across 2025-12-31..2026-08-31 signals (T+1 executions in 2026)
        _, scored = build_ts2_equity_panel(store, monthly_signals, bands=ALL_BANDS)
        panel_slice = ds.panel.loc[monthly_signals[0] :]

        band_ledgers: dict[str, pd.DataFrame] = {}
        strategy_orders_list: list[pd.DataFrame] = []
        for band in ALL_BANDS:
            sub = scored[scored["band"] == band]
            is_small = band == "20-50"
            plan = build_targets(
                sub,
                BAND_FLAGSHIP_SCORE[band],
                monthly_signals,
                industry_neutral=True,
                buffer_mult=2 if is_small else 3,
                holding_bonus=0.0 if is_small else 0.06,
                entry_gap_exclude_fraction=0.20,
                weighting="equal" if is_small else "score_invvol",
            )
            led, ords = replay(panel_slice, plan, capital=sleeve_capital, cost_mult=1.0)
            audit_holdings(panel_slice, led, ords)
            band_ledgers[band] = led
            filled_ords = ords.loc[ords["quantity"] > 0].copy()
            filled_ords["band"] = band
            strategy_orders_list.append(filled_ords)

        all_strat_orders = (
            pd.concat(strategy_orders_list, ignore_index=True)
            .sort_values(["date", "band", "code", "side"], kind="mergesort")
            .reset_index(drop=True)
        )

        # 3) Dual-perspective 5m intraday execution evaluation:
        #    Perspective A: `matched_strategy_orders` (exact flagship T+1 buy/sell orders matching r5_bars)
        #    Perspective B: `all_469_r5_samples` (all r5_bars stock-days evaluated at `capital / 120` for BUY & SELL)
        detail_rows: list[dict[str, object]] = []
        matched_order_flags = np.zeros(len(all_strat_orders), dtype=bool)
        matched_alpha_cny_by_algo_day: dict[str, dict[pd.Timestamp, float]] = {a: {} for a in EXEC_5M_ALGOS}

        for idx_row, ord_row in enumerate(all_strat_orders.itertuples(index=False)):
            dt_ts = pd.Timestamp(ord_row.date).normalize()
            date_str = str(dt_ts.date())
            code_6 = str(ord_row.code)
            bars_df = r5_bars_map.get((date_str, code_6))
            if bars_df is None:
                continue
            qty = int(ord_row.quantity)
            side_str = str(ord_row.side).lower()
            eval_recs = evaluate_5m_execution_algorithms_on_bars(
                bars_df,
                order_side=side_str,
                order_shares=qty,
                max_bar_participation=DEFAULT_MAX_BAR_PARTICIPATION,
            )
            if not eval_recs:
                continue

            matched_order_flags[idx_row] = True
            sig_str = str(pd.Timestamp(ord_row.signal_date).date()) if pd.notna(ord_row.signal_date) else ""
            for rec in eval_recs:
                algo_name = str(rec["algo"])
                bench_open = float(rec["benchmark_open"])  # type: ignore[arg-type]
                exec_px = float(rec["exec_price"])  # type: ignore[arg-type]
                filled_sh = int(rec["filled_shares"])  # type: ignore[arg-type]
                edge_bps = float(rec["edge_vs_open_bps"])  # type: ignore[arg-type]
                target_notional = float(qty) * bench_open
                filled_notional = float(filled_sh) * exec_px if filled_sh > 0 and isfinite(exec_px) else 0.0
                alpha_cny = (
                    float(filled_sh) * bench_open * (edge_bps / 10_000.0)
                    if filled_sh > 0 and isfinite(edge_bps)
                    else 0.0
                )
                day_bucket = matched_alpha_cny_by_algo_day[algo_name]
                day_bucket[dt_ts] = day_bucket.get(dt_ts, 0.0) + alpha_cny

                detail_rows.append(
                    {
                        "scope": "matched_strategy_orders",
                        "date": date_str,
                        "signal_date": sig_str,
                        "code": code_6,
                        "band": str(ord_row.band),
                        "side": side_str.upper(),
                        "algo": algo_name,
                        "order_shares": qty,
                        "filled_shares": filled_sh,
                        "fill_ratio": float(rec["fill_ratio"]),  # type: ignore[arg-type]
                        "benchmark_open": bench_open,
                        "mkt_day_vwap": float(rec["mkt_day_vwap"]),  # type: ignore[arg-type]
                        "exec_price": exec_px,
                        "target_notional": target_notional,
                        "filled_notional": filled_notional,
                        "edge_vs_open_bps": edge_bps,
                    }
                )

        # Perspective B: all r5_bars samples across BUY and SELL at standard single-stock notional `capital / 120`
        r5_day_side_eff_bps: dict[tuple[str, str, str], list[float]] = {}
        for date_str, code_6, _ in r5_entries:
            bars_df = r5_bars_map[(date_str, code_6)]
            if bars_df.empty:
                continue
            ordered_open = (
                bars_df.sort_values("time", kind="mergesort")["open"].iloc[0]
                if "time" in bars_df.columns
                else bars_df["open"].iloc[0]
            )
            px_open = float(pd.to_numeric(ordered_open, errors="coerce"))
            if not isfinite(px_open) or px_open <= 0.0:
                continue
            std_shares = _standard_sample_shares(code_6, std_single_notional, px_open)

            for side_str in ("buy", "sell"):
                eval_recs = evaluate_5m_execution_algorithms_on_bars(
                    bars_df,
                    order_side=side_str,
                    order_shares=std_shares,
                    max_bar_participation=DEFAULT_MAX_BAR_PARTICIPATION,
                )
                for rec in eval_recs:
                    algo_name = str(rec["algo"])
                    bench_open = float(rec["benchmark_open"])  # type: ignore[arg-type]
                    exec_px = float(rec["exec_price"])  # type: ignore[arg-type]
                    filled_sh = int(rec["filled_shares"])  # type: ignore[arg-type]
                    fill_rat = float(rec["fill_ratio"])  # type: ignore[arg-type]
                    edge_bps = float(rec["edge_vs_open_bps"])  # type: ignore[arg-type]
                    if isfinite(edge_bps):
                        r5_day_side_eff_bps.setdefault((algo_name, date_str, side_str), []).append(
                            fill_rat * edge_bps
                        )

                    detail_rows.append(
                        {
                            "scope": "all_469_r5_samples",
                            "date": date_str,
                            "signal_date": "",
                            "code": code_6,
                            "band": "ALL_R5",
                            "side": side_str.upper(),
                            "algo": algo_name,
                            "order_shares": std_shares,
                            "filled_shares": filled_sh,
                            "fill_ratio": fill_rat,
                            "benchmark_open": bench_open,
                            "mkt_day_vwap": float(rec["mkt_day_vwap"]),  # type: ignore[arg-type]
                            "exec_price": exec_px,
                            "target_notional": float(std_shares) * bench_open,
                            "filled_notional": (
                                float(filled_sh) * exec_px if filled_sh > 0 and isfinite(exec_px) else 0.0
                            ),
                            "edge_vs_open_bps": edge_bps,
                        }
                    )

        details_df = pd.DataFrame(detail_rows)
        summary_df = _summarize_exec_records(details_df)

        summary_df.to_csv(run.dir / "exec_5m_algo_summary.csv", index=False)
        details_df.to_csv(run.dir / "exec_5m_order_details.csv", index=False)

        # 4) Build `daily.parquet` for the 4 execution algorithms (`exec_5m/<algo>`)
        #    Combines the all-4-band 2026 flagship ledger with causal rebalance-day execution price adjustments
        #    (exact per-order CNY edge on matched orders + same-day empirical side edge on remaining batch orders).
        base_equity = sum(band_ledgers[b]["equity"] for b in ALL_BANDS)
        base_cash = sum(band_ledgers[b]["cash"] for b in ALL_BANDS)
        base_costs = sum(band_ledgers[b]["costs"] for b in ALL_BANDS)
        base_traded = sum(
            band_ledgers[b]["turnover"] * band_ledgers[b]["equity"].shift(1).fillna(sleeve_capital)
            for b in ALL_BANDS
        )
        prev_base_eq = base_equity.shift(1).fillna(float(capital))
        base_returns = base_equity.pct_change().fillna(0.0)
        base_returns.iloc[0] = 0.0
        base_turnover = (base_traded / prev_base_eq).fillna(0.0)
        base_turnover.iloc[0] = 0.0
        cash_ratio = (base_cash / base_equity.where(base_equity > 0.0, 1.0)).clip(lower=0.0, upper=1.0)

        unmatched_orders = all_strat_orders.loc[~matched_order_flags]
        unmatched_notional_by_day_side: dict[tuple[pd.Timestamp, str], float] = {}
        for row in unmatched_orders.itertuples(index=False):
            key = (pd.Timestamp(row.date).normalize(), str(row.side).lower())
            unmatched_notional_by_day_side[key] = unmatched_notional_by_day_side.get(key, 0.0) + float(row.notional)

        daily_frames: list[pd.DataFrame] = []
        idx_dates = base_equity.index
        for algo in EXEC_5M_ALGOS:
            strat_name = f"exec_5m/{algo}"
            if algo == "open_benchmark":
                algo_ret = base_returns.copy()
                algo_costs = base_costs.copy()
            else:
                delta_cny = pd.Series(0.0, index=idx_dates, dtype=float)
                for dt_ts, exact_cny in matched_alpha_cny_by_algo_day[algo].items():
                    if dt_ts in delta_cny.index:
                        delta_cny.at[dt_ts] += exact_cny
                for (dt_ts, side_str), unm_notional in unmatched_notional_by_day_side.items():
                    if dt_ts not in delta_cny.index:
                        continue
                    eff_list = r5_day_side_eff_bps.get((algo, str(dt_ts.date()), side_str))
                    if eff_list:
                        mean_eff_bps = float(np.mean(eff_list))
                        delta_cny.at[dt_ts] += unm_notional * (mean_eff_bps / 10_000.0)
                delta_cny.iloc[0] = 0.0
                algo_ret = (base_returns + delta_cny / prev_base_eq).clip(lower=-0.95)
                algo_ret.iloc[0] = 0.0
                algo_costs = (base_costs - delta_cny).clip(lower=0.0)

            algo_eq = float(capital) * (1.0 + algo_ret).cumprod()
            algo_dd = algo_eq / algo_eq.cummax() - 1.0
            algo_cash = (cash_ratio * algo_eq).clip(lower=0.0)

            led_df = pd.DataFrame(
                {
                    "date": idx_dates,
                    "strategy": strat_name,
                    "equity": algo_eq.to_numpy(dtype=float),
                    "returns": algo_ret.to_numpy(dtype=float),
                    "drawdown": algo_dd.to_numpy(dtype=float),
                    "cash": algo_cash.to_numpy(dtype=float),
                    "turnover": base_turnover.to_numpy(dtype=float),
                    "costs": algo_costs.to_numpy(dtype=float),
                }
            )
            daily_frames.append(led_df)

        pd.concat(daily_frames, ignore_index=True).to_parquet(run.dir / "daily.parquet", index=False)
        return run.dir


__all__ = [
    "ANNUAL_TURNOVER_BENCHMARK_MULT",
    "CLOSE_WINDOW_BAR_PARTICIPATION",
    "DEFAULT_EXEC_AUDIT_CAPITAL",
    "DEFAULT_MAX_BAR_PARTICIPATION",
    "EXEC_5M_ALGOS",
    "OPEN_AUCTION_BAR_PARTICIPATION",
    "evaluate_5m_execution_algorithms_on_bars",
    "run_ashare_5m_execution_audit",
]
