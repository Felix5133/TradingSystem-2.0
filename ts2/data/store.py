"""Unified point-in-time CausalStore deep module fronting A-share and Intraday adapters."""
from __future__ import annotations

from dataclasses import dataclass
import pandas as pd

from ..config import ALL_BANDS, DataPaths, INTRADAY_TF_PAIR
from .ashare import (
    asof_attach,
    bucket_market_cap,
    build_trailing_quarterly,
    load_annual_financials,
    load_broad_etfs,
    load_cash_dividends,
    load_ch3_factors,
    load_complete_ohlcv,
    load_daily_panel,
    load_indices,
    load_industry,
    load_quarterly_filings,
    load_share_history,
    load_warmup_ohlca,
    sha256_file,
    verify_experiment_file,
)
from .intraday import (
    align_higher_timeframe,
    attach_bar_indicators,
    load_binance_archive_bars,
    load_mt5_bars,
    resample_bars_causally,
)


@dataclass(frozen=True)
class AShareDataset:
    """Immutable read-only A-share point-in-time bundle."""

    panel: pd.DataFrame
    warmup_adj: pd.DataFrame
    calendar: pd.DatetimeIndex
    indices: dict[str, pd.DataFrame]
    annual_financials: pd.DataFrame
    trailing_quarterly: pd.DataFrame
    share_history: pd.DataFrame
    industries: pd.DataFrame
    ch3: pd.DataFrame
    ohlca_matrices: dict[str, pd.DataFrame]


@dataclass(frozen=True)
class IntradayContextView:
    """Strictly causal decision-time multi-timeframe bar view (`as_of_close_time`)."""

    symbol: str
    base_interval: str
    high_interval: str
    as_of_close_time: int
    base_bars: pd.DataFrame
    high_bars: pd.DataFrame


class CausalStore:
    """Deep point-in-time read-only market data store with zero look-ahead guarantees."""

    def __init__(self, paths: DataPaths | None = None) -> None:
        self.paths = paths or DataPaths()
        self._ashare_cache: AShareDataset | None = None
        self._complete_ohlcv_cache: dict[str, pd.DataFrame] | None = None
        self._etf_cache: dict[str, pd.DataFrame] | None = None
        self._dividend_cache: pd.DataFrame | None = None
        self._bar_cache: dict[tuple[str, str, tuple[str, ...] | None], pd.DataFrame] = {}

    def load_ashare(self) -> AShareDataset:
        """Load and SHA256-verify the full A-share point-in-time research dataset."""
        if self._ashare_cache is None:
            indices = load_indices(self.paths)
            panel, warmup_adj, calendar = load_daily_panel(self.paths)
            annual = load_annual_financials(self.paths)
            trailing_q = build_trailing_quarterly(load_quarterly_filings(self.paths))
            shares = load_share_history(self.paths)
            industries = load_industry(self.paths)
            ch3 = load_ch3_factors(self.paths)
            ohlca = load_warmup_ohlca(self.paths, panel)
            self._ashare_cache = AShareDataset(
                panel=panel,
                warmup_adj=warmup_adj,
                calendar=calendar,
                indices=indices,
                annual_financials=annual,
                trailing_quarterly=trailing_q,
                share_history=shares,
                industries=industries,
                ch3=ch3,
                ohlca_matrices=ohlca,
            )
        return self._ashare_cache

    def load_ashare_complete_ohlcv(self, valid_codes: list[str] | set[str]) -> dict[str, pd.DataFrame]:
        """Load unadjusted high/low/open/close/volume/amount matrices for OHLCV microstructure factors."""
        return load_complete_ohlcv(self.paths, valid_codes)

    def load_etfs(self) -> dict[str, pd.DataFrame]:
        """Load SHA256-verified CSI300 (510300), CSI500 (510500), and CSI1000 (512100) ETF daily histories."""
        if self._etf_cache is None:
            self._etf_cache = load_broad_etfs(self.paths)
        return self._etf_cache

    def load_dividends(self) -> pd.DataFrame:
        """Load double-SHA256-verified A-share historical cash dividend & ex-dividend records."""
        if self._dividend_cache is None:
            self._dividend_cache = load_cash_dividends(self.paths)
        return self._dividend_cache

    def load_bars(
        self,
        symbol: str,
        interval: str,
        *,
        months: tuple[str, ...] | None = None,
        source: str = "binance_archive",
    ) -> pd.DataFrame:
        """Load SHA256-verified Binance archive bars or local MT5 bars."""
        key = (f"{source}:{symbol}", interval, months)
        if key not in self._bar_cache:
            if source == "binance_archive":
                df = load_binance_archive_bars(self.paths, symbol, interval, months=months)
            elif source == "mt5":
                df = load_mt5_bars(self.paths, symbol, interval)
            else:
                raise ValueError(f"unsupported bar source: {source}")
            self._bar_cache[key] = df
        return self._bar_cache[key]

    def intraday_view_as_of(
        self,
        base_df: pd.DataFrame,
        high_df: pd.DataFrame,
        *,
        symbol: str,
        base_interval: str,
        as_of_close_time: int,
        base_lookback: int = 200,
        high_lookback: int = 80,
    ) -> IntradayContextView:
        """Slice base and higher-timeframe bars strictly closed on or before `as_of_close_time`."""
        high_interval = INTRADAY_TF_PAIR.get(base_interval, "1h")
        closed_base = base_df.loc[base_df["close_time"] <= int(as_of_close_time)]
        if base_lookback > 0:
            closed_base = closed_base.tail(base_lookback)
        closed_base = closed_base.reset_index(drop=True)
        closed_high = align_higher_timeframe(high_df, int(as_of_close_time), max_bars=high_lookback)
        return IntradayContextView(
            symbol=symbol,
            base_interval=base_interval,
            high_interval=high_interval,
            as_of_close_time=int(as_of_close_time),
            base_bars=closed_base,
            high_bars=closed_high,
        )


__all__ = [
    "ALL_BANDS",
    "AShareDataset",
    "CausalStore",
    "IntradayContextView",
    "asof_attach",
    "attach_bar_indicators",
    "bucket_market_cap",
    "resample_bars_causally",
    "sha256_file",
    "verify_experiment_file",
]
