"""Konfigurasi terpusat untuk Forex AI Assistant.

Keamanan:
- Eksekusi transaksi otomatis dikunci MATI (AUTO_TRADING_ENABLED = False).
- Tidak ada kredensial/API key yang disimpan di source code.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

from dotenv import load_dotenv

# Muat file .env jika ada (tanpa memaksa atau mencetak nilai rahasia)
PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = PROJECT_ROOT / "forex_assistant.db"

# Kunci keamanan permanen: aplikasi ini HANYA untuk analisis, bukan auto-trading
AUTO_TRADING_ENABLED: bool = False


def get_secret(key: str, default: str = "") -> str:
    """Ambil konfigurasi rahasia secara aman dari Streamlit Secrets (Cloud) atau env var (.env).

    Tidak pernah mencetak nilai rahasia ke log dan aman dipanggil di luar runtime Streamlit (mis. pytest).
    """
    env_val = os.getenv(key)
    try:
        import streamlit as st  # type: ignore

        if hasattr(st, "secrets") and key in st.secrets:
            val = st.secrets[key]
            if val is not None and str(val).strip() != "":
                return str(val).strip()
    except Exception:
        pass
    if env_val is not None and str(env_val).strip() != "":
        return str(env_val).strip()
    return default


def is_mt5_runtime_supported() -> bool:
    """True hanya jika berjalan di Windows dan paket MetaTrader5 tersedia."""
    if sys.platform != "win32":
        return False
    return importlib.util.find_spec("MetaTrader5") is not None


def is_cloud_environment() -> bool:
    """Deteksi apakah aplikasi berjalan di server Cloud/Linux (bukan laptop Windows lokal)."""
    if sys.platform != "win32":
        return True
    if os.getenv("STREAMLIT_SHARING_MODE") or os.getenv("STREAMLIT_RUNTIME_ENV") == "cloud":
        return True
    return False


def get_default_data_source_mode() -> str:
    """Di Cloud/Linux otomatis pakai API Publik (Yahoo Finance); di Windows lokal pakai CSV/MT5."""
    if is_cloud_environment() or not is_mt5_runtime_supported():
        return "public_api"
    return "csv"


APP_TIMEZONE: str = get_secret("APP_TIMEZONE", "Asia/Jakarta")
DEFAULT_CALENDAR_URL: str = get_secret(
    "ECONOMIC_CALENDAR_URL",
    "https://nfs.faireconomy.media/ff_calendar_thisweek.json",
)

SAFETY_DISCLAIMER_ID: str = (
    "Peringatan Risiko: Aplikasi ini hanya menyediakan analisis teknikal, manajemen risiko, "
    "dan simulasi berbasis data aktual. Tidak ada jaminan keuntungan, dan aplikasi tidak "
    "mengeksekusi transaksi trading secara otomatis. Semua keputusan trading sepenuhnya "
    "menjadi tanggung jawab pengguna."
)


@dataclass(frozen=True)
class PairSpec:
    """Spesifikasi instrumen untuk perhitungan pip, lot, dan validasi broker."""

    symbol: str
    display_name: str
    asset_class: str  # "forex", "metal", "crypto"
    base_currency: str
    quote_currency: str
    pip_size: float
    digits: int
    contract_size_standard: float
    contract_size_cent: float
    min_lot: float = 0.01
    max_lot: float = 100.0
    lot_step: float = 0.01
    min_sl_pips: float = 10.0
    max_allowed_spread_pips: float = 4.0
    default_spread_pips: float = 1.5
    default_commission_per_lot_usd: float = 0.0
    yahoo_ticker: str = ""
    mt5_candidates: Tuple[str, ...] = ()


PAIR_SPECS: Dict[str, PairSpec] = {
    "EURUSD": PairSpec(
        symbol="EURUSD",
        display_name="EUR/USD (Euro vs US Dollar)",
        asset_class="forex",
        base_currency="EUR",
        quote_currency="USD",
        pip_size=0.0001,
        digits=5,
        contract_size_standard=100_000.0,
        contract_size_cent=1_000.0,
        min_sl_pips=10.0,
        max_allowed_spread_pips=3.5,
        default_spread_pips=1.2,
        yahoo_ticker="EURUSD=X",
        mt5_candidates=("EURUSD.vx", "EURUSD", "EURUSDm", "EURUSDc"),
    ),
    "GBPUSD": PairSpec(
        symbol="GBPUSD",
        display_name="GBP/USD (British Pound vs US Dollar)",
        asset_class="forex",
        base_currency="GBP",
        quote_currency="USD",
        pip_size=0.0001,
        digits=5,
        contract_size_standard=100_000.0,
        contract_size_cent=1_000.0,
        min_sl_pips=12.0,
        max_allowed_spread_pips=4.5,
        default_spread_pips=1.6,
        yahoo_ticker="GBPUSD=X",
        mt5_candidates=("GBPUSD.vx", "GBPUSD", "GBPUSDm", "GBPUSDc"),
    ),
    "USDJPY": PairSpec(
        symbol="USDJPY",
        display_name="USD/JPY (US Dollar vs Japanese Yen)",
        asset_class="forex",
        base_currency="USD",
        quote_currency="JPY",
        pip_size=0.01,
        digits=3,
        contract_size_standard=100_000.0,
        contract_size_cent=1_000.0,
        min_sl_pips=12.0,
        max_allowed_spread_pips=4.0,
        default_spread_pips=1.4,
        yahoo_ticker="USDJPY=X",
        mt5_candidates=("USDJPY.vx", "USDJPY", "USDJPYm", "USDJPYc"),
    ),
    "XAUUSD": PairSpec(
        symbol="XAUUSD",
        display_name="XAU/USD (Gold vs US Dollar)",
        asset_class="metal",
        base_currency="XAU",
        quote_currency="USD",
        pip_size=0.10,
        digits=2,
        contract_size_standard=100.0,
        contract_size_cent=1.0,
        min_sl_pips=20.0,
        max_allowed_spread_pips=8.0,
        default_spread_pips=3.0,
        yahoo_ticker="GC=F",
        mt5_candidates=("XAUUSD.vx", "XAUUSD", "GOLD", "XAUUSDm"),
    ),
    "BTCUSD": PairSpec(
        symbol="BTCUSD",
        display_name="BTC/USD (Bitcoin vs US Dollar)",
        asset_class="crypto",
        base_currency="BTC",
        quote_currency="USD",
        pip_size=1.0,
        digits=2,
        contract_size_standard=1.0,
        contract_size_cent=0.01,
        min_sl_pips=50.0,
        max_allowed_spread_pips=80.0,
        default_spread_pips=30.0,
        yahoo_ticker="BTC-USD",
        mt5_candidates=("BTCUSD.vx", "BTCUSD", "BTCUSDm"),
    ),
}

PRIMARY_PAIRS: List[str] = ["EURUSD", "GBPUSD", "USDJPY"]
OPTIONAL_PAIRS: List[str] = ["XAUUSD", "BTCUSD"]
ALL_PAIRS: List[str] = PRIMARY_PAIRS + OPTIONAL_PAIRS

# Timeframe utama sesuai spesifikasi
ANALYSIS_TIMEFRAMES: Tuple[str, str, str] = ("H4", "H1", "M15")

TIMEFRAME_MINUTES: Dict[str, int] = {
    "M5": 5,
    "M15": 15,
    "H1": 60,
    "H4": 240,
    "D1": 1440,
}

PANDAS_RESAMPLE_RULES: Dict[str, str] = {
    "M5": "5min",
    "M15": "15min",
    "H1": "1h",
    "H4": "4h",
    "D1": "1D",
}


@dataclass
class IndicatorConfig:
    ema_fast: int = 20
    ema_mid: int = 50
    ema_slow: int = 200
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    atr_period: int = 14
    sr_lookback_bars: int = 120
    sr_swing_window: int = 3
    sr_cluster_atr_mult: float = 0.5


@dataclass
class StrategyConfig:
    rsi_buy_min: float = 40.0
    rsi_buy_max: float = 68.0
    rsi_sell_min: float = 32.0
    rsi_sell_max: float = 60.0
    min_atr_ratio: float = 0.0001  # ATR minimum relatif terhadap harga
    sl_atr_multiplier: float = 1.5
    target_rr: float = 2.0
    min_rr: float = 1.5
    sr_clearance_atr_mult: float = 0.35
    pullback_ema_atr_mult: float = 1.2
    require_h4_h1_alignment: bool = True
    require_closed_candle: bool = True
    max_data_age_hours_live: float = 72.0  # Toleransi akhir pekan/libur untuk mode live
    account_mode: str = "margin_cfd"  # "margin_cfd" atau "spot"
    decision_speed: str = "responsif"  # "responsif" (cepat multi-metode) atau "konservatif" (ketat 7/7)


@dataclass
class RiskConfig:
    account_balance: float = 10_000.0
    account_currency: str = "USD"
    account_type: str = "standard"  # "standard" atau "cent"
    risk_per_trade_pct: float = 0.5  # Default 0,5% sesuai spesifikasi
    max_daily_risk_pct: float = 2.0
    max_open_positions: int = 3
    target_rr: float = 2.0
    min_rr: float = 1.5
    commission_per_lot_usd: float = 0.0
    slippage_pips: float = 0.3


@dataclass
class NewsConfig:
    enabled: bool = True
    minutes_before_high_impact: int = 30
    minutes_after_high_impact: int = 30
    calendar_url: str = field(default_factory=lambda: DEFAULT_CALENDAR_URL)


@dataclass
class AppConfig:
    indicators: IndicatorConfig = field(default_factory=IndicatorConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    news: NewsConfig = field(default_factory=NewsConfig)


def get_pair_spec(pair: str) -> PairSpec:
    """Ambil spesifikasi pair berdasarkan nama standar atau nama broker (mis. EURUSD.vx)."""
    cleaned = pair.upper().replace("/", "").split(".")[0].strip()
    if cleaned in PAIR_SPECS:
        return PAIR_SPECS[cleaned]
    raise ValueError(
        f"Pair '{pair}' belum terdaftar. Pilihan tersedia: {', '.join(PAIR_SPECS.keys())}"
    )
