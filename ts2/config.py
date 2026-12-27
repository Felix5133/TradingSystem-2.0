"""Immutable configuration, read-only upstream data paths, and protocol constants for TS2."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEPLOYABLE: bool = False
HOLDOUT_PROMOTED: bool = False

DEFAULT_LEGACY_ROOT = Path(os.environ.get("TS2_LEGACY_ROOT", r"d:\交易系统"))
DEFAULT_ASHARE_ROOT = Path(
    os.environ.get("TS2_ASHARE_DATA_ROOT", str(DEFAULT_LEGACY_ROOT / "data" / "ashare"))
)
DEFAULT_PANEL_SOURCE = Path(
    os.environ.get(
        "TS2_ASHARE_PANEL_SOURCE",
        str(DEFAULT_LEGACY_ROOT / "experiments" / "65e1e35e1d1b4f3f8f51903af5e89736"),
    )
)
DEFAULT_CRYPTO_RAW_ROOT = Path(
    os.environ.get("TS2_CRYPTO_RAW_ROOT", str(DEFAULT_LEGACY_ROOT / "data" / "raw"))
)
DEFAULT_CRYPTO_PROCESSED_ROOT = Path(
    os.environ.get("TS2_CRYPTO_PROCESSED_ROOT", str(DEFAULT_LEGACY_ROOT / "data" / "processed"))
)
DEFAULT_MT5_BAR_ROOT = Path(os.environ.get("TS2_MT5_BAR_ROOT", r"D:\MT5_K线数据"))
DEFAULT_MT5_TICK_ROOT = Path(os.environ.get("TS2_MT5_TICK_ROOT", r"D:\MT5_tick数据\tickmonths"))

DEFAULT_EXPERIMENTS_ROOT = PROJECT_ROOT / "experiments"
DEFAULT_PAPER_ROOT = PROJECT_ROOT / "paper_desk"

# A-share market-cap buckets in 100M CNY [low, high)
ALL_BANDS: tuple[str, ...] = ("20-50", "50-100", "100-200", "200-500")
BAND_EDGES: tuple[float, ...] = (20.0, 50.0, 100.0, 200.0, 500.0)
FINANCIAL_INDUSTRIES: frozenset[str] = frozenset({"金融"})

ASHARE_STUDY_START = "2019-12-31"
ASHARE_STUDY_END = "2026-09-30"
ASHARE_PHASES: dict[str, tuple[str, str]] = {
    "early": ("2020", "2022"),
    "late": ("2023", "2025"),
    "history": ("2020", "2025"),
    "new": ("2026", "2026"),
}

DEFAULT_EQUITY_CAPITAL = 1_000_000.0
DEFAULT_TARGET_NAMES = 30
MAX_SINGLE_STOCK_WEIGHT = 0.05
MIN_ADV_CNY = 10_000_000.0

# Intraday / multi-asset structural & friction defaults (non-zero realistic costs!)
INTRADAY_TF_PAIR: dict[str, str] = {
    "1m": "15m",
    "5m": "30m",
    "15m": "1h",
    "30m": "2h",
    "1h": "4h",
    "4h": "1d",
}
INTRADAY_TF_SECONDS: dict[str, int] = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "2h": 7200,
    "4h": 14400,
    "1d": 86400,
}
DEFAULT_INTRADAY_FEE_BPS = 5.0
DEFAULT_INTRADAY_MAKER_FEE_BPS = 2.0
DEFAULT_INTRADAY_HALF_SPREAD_BPS = 0.5
DEFAULT_INTRADAY_SLIPPAGE_BPS = 2.0  # Total 7.5 bps per side taker baseline vs 2.0 bps passive maker
MIN_TP1_ATR = 3.0
RR1_BOUNDS: tuple[float, float] = (1.0, 1.5)

# Portfolio hard risk limits
RISK_DAILY_LOSS_LIMIT = 0.02
RISK_MAX_DRAWDOWN_STOP = 0.10
RISK_MAX_SLEEVE_WEIGHT = 0.25
RISK_CORR_CLUSTER_THRESHOLD = 0.85
RISK_CORR_CLUSTER_CAP = 0.40
RISK_TARGET_ANNUAL_VOL = 0.15
RISK_MAX_HOURLY_CVAR975 = 0.01
HEDGE_CORR_FRACTURE_WARN = 0.65
HEDGE_BETA_FRACTURE_WARN = 0.50


@dataclass(frozen=True)
class DataPaths:
    """Immutable read-only upstream data locations and local output directories."""

    ashare_root: Path = DEFAULT_ASHARE_ROOT
    panel_source: Path = DEFAULT_PANEL_SOURCE
    crypto_raw_root: Path = DEFAULT_CRYPTO_RAW_ROOT
    crypto_processed_root: Path = DEFAULT_CRYPTO_PROCESSED_ROOT
    mt5_bar_root: Path = DEFAULT_MT5_BAR_ROOT
    mt5_tick_root: Path = DEFAULT_MT5_TICK_ROOT
    experiments_root: Path = DEFAULT_EXPERIMENTS_ROOT
    paper_root: Path = DEFAULT_PAPER_ROOT

    @property
    def daily_dir(self) -> Path:
        return self.ashare_root / "daily"

    @property
    def extension_dir(self) -> Path:
        return self.ashare_root / "extension"

    @property
    def financial_dir(self) -> Path:
        return self.ashare_root / "financial"

    @property
    def quarter_dir(self) -> Path:
        return self.ashare_root / "quarter"

    @property
    def quarter_seed_dir(self) -> Path:
        return self.ashare_root / "quarter_seed"

    @property
    def industry_dir(self) -> Path:
        return self.ashare_root / "industry"

    @property
    def index_dir(self) -> Path:
        return self.ashare_root / "index"

    @property
    def academic_dir(self) -> Path:
        return self.ashare_root / "academic"

    @property
    def etf_dir(self) -> Path:
        return self.ashare_root / "etf"

    @property
    def dividend_dir(self) -> Path:
        return self.ashare_root / "r6_dividend"

    @property
    def st_dir(self) -> Path:
        return self.ashare_root / "st"

    @property
    def gap_hf_dir(self) -> Path:
        return self.ashare_root / "gap_hf"

    @property
    def boundary_dir(self) -> Path:
        return self.ashare_root / "boundary"

    @property
    def gap_dir(self) -> Path:
        return self.ashare_root / "gap"
