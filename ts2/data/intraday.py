"""Read-only multi-timeframe bar, taker-buy tradeflow, funding, and tick loader with zero lookahead."""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re

import numpy as np
import pandas as pd

from ..config import DataPaths, INTRADAY_TF_PAIR, INTRADAY_TF_SECONDS


def compute_causal_ema(close: pd.Series, span: int = 20) -> pd.Series:
    """Strictly causal exponential moving average (depends only on close[0..i])."""
    return close.ewm(span=span, adjust=False, min_periods=span).mean()


def compute_wilder_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Strictly causal Wilder ATR (alpha = 1 / period, depends only on bars[0..i])."""
    h, l, c = df["high"], df["low"], df["close"]
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def attach_bar_indicators(df: pd.DataFrame, interval: str, atr_period: int = 14, ema_span: int = 20) -> pd.DataFrame:
    """Normalize bar frame with Unix open `time`, `close_time`, causal `atr`, and `ema20`."""
    if interval not in INTRADAY_TF_SECONDS:
        raise ValueError(f"unsupported interval: {interval}")
    step = INTRADAY_TF_SECONDS[interval]
    out = df.copy()
    if "time" not in out.columns:
        if isinstance(out.index, pd.DatetimeIndex):
            out["time"] = (out.index.asi8 // 10**9).astype(np.int64)
            out = out.reset_index(drop=True)
        elif "open_time" in out.columns:
            ot = pd.to_numeric(out["open_time"], errors="raise").to_numpy(dtype=np.int64)
            out["time"] = np.where(ot > 10**11, ot // 1000, ot)
        else:
            raise ValueError("bar frame must include 'time', 'open_time', or DatetimeIndex")

    out = out.sort_values("time").reset_index(drop=True)
    if out["time"].duplicated().any() or (out["time"].diff().dropna() <= 0).any():
        raise ValueError("bar timestamps must be strictly increasing")
    out["close_time"] = out["time"].astype(np.int64) + step
    if "tick_volume" not in out.columns and "volume" in out.columns:
        out["tick_volume"] = out["volume"].astype(float)
    elif "volume" not in out.columns and "tick_volume" in out.columns:
        out["volume"] = out["tick_volume"].astype(float)

    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="raise").astype(float)
    if (out["low"] <= 0).any() or (out["high"] < out["low"]).any() or (out["volume"] < 0).any():
        raise ValueError("invalid OHLCV bounds")

    out["atr"] = compute_wilder_atr(out, period=atr_period)
    out["ema20"] = compute_causal_ema(out["close"], span=ema_span)
    return out


def align_higher_timeframe(
    high_df: pd.DataFrame,
    decision_close_time: int,
    max_bars: int = 80,
) -> pd.DataFrame:
    """Return strictly closed higher-timeframe bars (`close_time <= decision_close_time`).

    Any still-forming higher-timeframe bar (`close_time > decision_close_time`) is excluded
    to guarantee zero look-ahead bias.
    """
    if "close_time" not in high_df.columns:
        raise ValueError("higher-timeframe DataFrame must contain 'close_time'")
    closed = high_df.loc[high_df["close_time"] <= int(decision_close_time)]
    if max_bars > 0:
        closed = closed.tail(max_bars)
    return closed.reset_index(drop=True)


def _read_verified_binance_zip(raw_root: Path, symbol: str, kind: str, month: str) -> pd.DataFrame:
    """Verify SHA256 against `.zip.CHECKSUM` and read a Binance Vision monthly zip."""
    name = f"{symbol}-{kind}-{month}.zip"
    zip_path = raw_root / name
    chk_path = raw_root / f"{name}.CHECKSUM"
    if not zip_path.exists() or not chk_path.exists():
        raise FileNotFoundError(f"missing verified archive or checksum: {zip_path}")
    expected = chk_path.read_text(encoding="ascii").strip().split()[0]
    raw_bytes = zip_path.read_bytes()
    if sha256(raw_bytes).hexdigest() != expected:
        raise ValueError(f"SHA256 mismatch on {zip_path}")
    return pd.read_csv(BytesIO(raw_bytes), compression="zip")


def resample_bars_causally(source_df: pd.DataFrame, target_interval: str) -> pd.DataFrame:
    """Causally aggregate verified lower-timeframe bars (e.g. 1h) into complete 2h/4h/1d bars.

    Incomplete buckets (`count < ratio`) are strictly dropped so partial forming bars are never emitted.
    """
    if target_interval not in INTRADAY_TF_SECONDS:
        raise ValueError(f"unsupported target interval: {target_interval}")
    if source_df.empty:
        raise ValueError("cannot resample empty source_df")

    t_arr = source_df["time"].to_numpy(dtype=np.int64)
    cl_arr = source_df["close_time"].to_numpy(dtype=np.int64)
    step_src = int(cl_arr[0] - t_arr[0])
    step_tgt = INTRADAY_TF_SECONDS[target_interval]
    if step_tgt < step_src or step_tgt % step_src != 0:
        raise ValueError(f"cannot causally resample step={step_src}s into {target_interval} ({step_tgt}s)")
    if step_tgt == step_src:
        return source_df.copy()

    ratio = step_tgt // step_src
    work = source_df.copy()
    work["_bucket"] = (work["time"].to_numpy(dtype=np.int64) // step_tgt) * step_tgt

    # Enforce strict completeness & contiguous spacing inside each bucket
    counts = work.groupby("_bucket")["_bucket"].transform("count")
    complete = work.loc[counts == ratio].copy()
    if complete.empty:
        raise ValueError(f"no complete {target_interval} buckets found in source bars")

    agg_spec: dict[str, object] = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
        "tick_volume": "sum",
    }
    for opt_sum in ("quote_volume", "trade_count", "taker_buy_volume", "taker_buy_quote_volume"):
        if opt_sum in complete.columns:
            agg_spec[opt_sum] = "sum"
    if "funding" in complete.columns:
        agg_spec["funding"] = lambda s: s.sum(min_count=1)

    grouped = complete.groupby("_bucket", sort=True).agg(agg_spec).reset_index().rename(columns={"_bucket": "time"})
    return attach_bar_indicators(grouped, interval=target_interval)


def load_binance_archive_bars(
    paths: DataPaths,
    symbol: str,
    interval: str,
    months: list[str] | tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Load SHA256-verified Binance USD-M bars including `taker_buy_volume`, `trade_count`, and `funding`.

    When native monthly zip archives for `2h`/`4h`/`1d` are unavailable, causally synthesizes them from
    SHA256-verified `1h` monthly archives across the requested months.
    """
    if interval not in ("15m", "1h", "2h", "4h", "1d"):
        raise ValueError(f"unsupported archived Binance interval: {interval}")
    step = INTRADAY_TF_SECONDS[interval]
    if months is None:
        pattern = re.compile(rf"^{re.escape(symbol)}-{re.escape(interval)}-(20\d{{2}}-\d{{2}})\.zip$")
        native_months = sorted(
            m.group(1)
            for p in paths.crypto_raw_root.glob(f"{symbol}-{interval}-*.zip")
            if (m := pattern.match(p.name))
        )
        if interval in ("2h", "4h", "1d"):
            pat_1h = re.compile(rf"^{re.escape(symbol)}-1h-(20\d{{2}}-\d{{2}})\.zip$")
            months_1h = sorted(
                m.group(1)
                for p in paths.crypto_raw_root.glob(f"{symbol}-1h-*.zip")
                if (m := pat_1h.match(p.name))
            )
            if len(months_1h) > len(native_months):
                src_1h = load_binance_archive_bars(paths, symbol, "1h", months=months_1h)
                return resample_bars_causally(src_1h, interval)
        months = native_months
    if not months:
        raise FileNotFoundError(f"no verified raw zip archives for {symbol} {interval}")

    # Check if all requested months exist natively; if not and interval in (2h, 4h, 1d), synthesize from verified 1h
    all_native = all((paths.crypto_raw_root / f"{symbol}-{interval}-{m}.zip").exists() for m in months)
    if not all_native and interval in ("2h", "4h", "1d"):
        src_1h = load_binance_archive_bars(paths, symbol, "1h", months=months)
        return resample_bars_causally(src_1h, interval)

    frames: list[pd.DataFrame] = []
    for month in months:
        kdf = _read_verified_binance_zip(paths.crypto_raw_root, symbol, interval, month)
        start = pd.Timestamp(month + "-01", tz="UTC")
        end = start + pd.offsets.MonthBegin()
        expected_open_s = (pd.date_range(start, end, freq=f"{step}s", inclusive="left").asi8 // 10**9)

        open_s = (pd.to_numeric(kdf["open_time"], errors="raise").to_numpy(dtype=np.int64) // 1000)
        if len(open_s) != len(expected_open_s) or not np.array_equal(open_s, expected_open_s):
            raise ValueError(f"misaligned or incomplete {symbol} {interval} grid in {month}")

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

        # Attach settled 8-hour funding rate strictly at settlement bar open_time
        f_zip = paths.crypto_raw_root / f"{symbol}-fundingRate-{month}.zip"
        if f_zip.exists():
            fdf = _read_verified_binance_zip(paths.crypto_raw_root, symbol, "fundingRate", month)
            f_sec = ((pd.to_numeric(fdf["calc_time"], errors="raise").to_numpy(dtype=np.int64) // 1000) // step) * step
            f_map = dict(zip(f_sec, fdf["last_funding_rate"].astype(float)))
            part["funding"] = [f_map.get(int(t), np.nan) for t in open_s]
        else:
            part["funding"] = np.nan

        frames.append(part)

    merged = pd.concat(frames, ignore_index=True)
    return attach_bar_indicators(merged, interval=interval)


def load_mt5_bars(paths: DataPaths, symbol: str, interval: str) -> pd.DataFrame:
    """Load local MT5 Parquet bars (`<SYMBOL>_<TF>.parquet`) if available."""
    tf_tag = {"15m": "M15", "1h": "H1", "4h": "H4", "1d": "D1"}.get(interval, interval.upper())
    pq_path = paths.mt5_bar_root / f"{symbol}_{tf_tag}.parquet"
    if not pq_path.exists():
        raise FileNotFoundError(f"MT5 bar parquet not found: {pq_path}")
    raw = pd.read_parquet(pq_path)
    return attach_bar_indicators(raw, interval=interval)
