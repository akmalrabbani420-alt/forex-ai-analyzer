"""Modul sumber data harga forex (CSV, MetaTrader 5, dan API publik).

Prinsip keamanan & integritas data:
- Tidak pernah mengarang atau mengisi harga buatan untuk data yang hilang.
- Memvalidasi kolom wajib, konsistensi OHLC, duplikat, candle belum selesai,
  keterlambatan data (stale), dan celah candle hilang.
- Antarmuka seragam (DataFeed) sehingga mesin strategi tidak bergantung pada sumber data.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from config import (
    ANALYSIS_TIMEFRAMES,
    APP_TIMEZONE,
    DATA_DIR,
    PANDAS_RESAMPLE_RULES,
    TIMEFRAME_MINUTES,
    PairSpec,
    get_pair_spec,
    get_secret,
)


REQUIRED_OHLC_COLS = ("open", "high", "low", "close")
TIMESTAMP_ALIASES = ("timestamp", "time", "datetime", "date", "gmt time", "utc_time")

# Cache internal berbasis (path, mtime_ns, size) untuk mencegah baca/validasi CSV berulang
_CSV_FILE_CACHE: Dict[Tuple[str, int, int, str, int], MarketDataBundle] = {}
_CSV_CACHE_MAX = 64

# Cache singkat TTL 30 detik untuk API Publik agar klik halaman di Cloud responsif & lebih dekat ke live MT5
_PUBLIC_API_CACHE: Dict[Tuple[str, str, int, float], Tuple[datetime, MarketDataBundle]] = {}
_PUBLIC_API_TTL_SEC = 30


def clear_data_feed_caches() -> None:
    """Bersihkan cache internal data_feed (berguna saat pengujian)."""
    _CSV_FILE_CACHE.clear()
    _PUBLIC_API_CACHE.clear()


@dataclass
class DataQualityReport:
    """Laporan audit kualitas data harga sebelum dipakai analisis."""

    is_valid: bool
    row_count: int
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    duplicate_count: int = 0
    missing_candle_gaps: int = 0
    dropped_unclosed_candle: bool = False
    is_stale: bool = False
    data_age_hours: Optional[float] = None
    first_timestamp_utc: Optional[datetime] = None
    last_timestamp_utc: Optional[datetime] = None


@dataclass
class ConnectionStatus:
    """Status koneksi sumber data saat ini."""

    source_name: str
    connected: bool
    mode: str  # "csv", "mt5", "public_api"
    detail: str
    server_or_endpoint: str = ""
    timezone_name: str = APP_TIMEZONE
    checked_at_wib: str = ""


@dataclass
class OpenPositionInfo:
    """Data posisi trading yang sedang berjalan di MT5 (READ-ONLY)."""

    ticket: int
    broker_symbol: str
    standard_pair: str
    direction: str  # "BUY" atau "SELL"
    volume: float
    price_open: float
    price_current: float
    stop_loss: float
    take_profit: float
    profit_usd: float
    swap_usd: float
    opened_at_utc: datetime
    comment: str = ""

    @property
    def opened_at_wib(self) -> str:
        return self.opened_at_utc.astimezone(ZoneInfo(APP_TIMEZONE)).strftime(
            "%Y-%m-%d %H:%M WIB"
        )


@dataclass
class ClosedTradeRecord:
    """Data transaksi yang sudah ditutup dari histori MT5 (READ-ONLY)."""

    position_id: int
    broker_symbol: str
    standard_pair: str
    direction: str  # "BUY" atau "SELL"
    volume: float
    entry_price: float
    exit_price: float
    stop_loss: float
    take_profit: float
    entry_time_utc: datetime
    exit_time_utc: datetime
    profit_usd: float
    commission_usd: float
    swap_usd: float
    net_pnl_usd: float
    close_reason: str  # "TP", "SL", "MANUAL"
    account_mode: str = "DEMO"

    @property
    def entry_time_wib(self) -> str:
        return self.entry_time_utc.astimezone(ZoneInfo(APP_TIMEZONE)).strftime(
            "%Y-%m-%d %H:%M WIB"
        )

    @property
    def exit_time_wib(self) -> str:
        return self.exit_time_utc.astimezone(ZoneInfo(APP_TIMEZONE)).strftime(
            "%Y-%m-%d %H:%M WIB"
        )


@dataclass
class MT5AccountSnapshot:
    """Ringkasan akun & posisi terbuka di terminal MT5 lokal (READ-ONLY)."""

    connected: bool
    account_login: Optional[int] = None
    server: str = ""
    account_mode: str = ""  # "DEMO" atau "REAL"
    currency: str = "USD"
    balance: float = 0.0
    equity: float = 0.0
    free_margin: float = 0.0
    floating_profit: float = 0.0
    positions: List[OpenPositionInfo] = field(default_factory=list)
    status_message: str = ""
    checked_at_wib: str = ""


@dataclass
class MarketDataBundle:
    """Paket data OHLCV tervalidasi beserta metadata sumber & spread aktual."""

    pair: str
    timeframe: str
    df: pd.DataFrame
    source_name: str
    source_detail: str
    fetched_at_utc: datetime
    timezone_display: str
    quality: DataQualityReport
    bid: Optional[float] = None
    ask: Optional[float] = None
    spread_pips: Optional[float] = None
    broker_symbol: Optional[str] = None
    is_historical_csv: bool = False

    @property
    def last_candle_time_wib(self) -> Optional[str]:
        if self.quality.last_timestamp_utc is None:
            return None
        wib = self.quality.last_timestamp_utc.astimezone(ZoneInfo(self.timezone_display))
        return wib.strftime("%Y-%m-%d %H:%M WIB")

    @property
    def fetched_at_wib(self) -> str:
        wib = self.fetched_at_utc.astimezone(ZoneInfo(self.timezone_display))
        return wib.strftime("%Y-%m-%d %H:%M:%S WIB")


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _format_wib(dt_utc: datetime, tz_name: str = APP_TIMEZONE) -> str:
    return dt_utc.astimezone(ZoneInfo(tz_name)).strftime("%Y-%m-%d %H:%M:%S WIB")


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standarkan nama kolom CSV/API tanpa mengubah nilai data."""
    renamed = {}
    for col in df.columns:
        low = str(col).strip().lower()
        if low in TIMESTAMP_ALIASES and "timestamp" not in renamed.values():
            renamed[col] = "timestamp"
        elif low in ("open", "o"):
            renamed[col] = "open"
        elif low in ("high", "h"):
            renamed[col] = "high"
        elif low in ("low", "l"):
            renamed[col] = "low"
        elif low in ("close", "c"):
            renamed[col] = "close"
        elif low in ("volume", "tick_volume", "tickvol", "vol"):
            if "volume" not in renamed.values():
                renamed[col] = "volume"
        elif low in ("spread", "spread_pips"):
            renamed[col] = "spread"
        elif low == "bid":
            renamed[col] = "bid"
        elif low == "ask":
            renamed[col] = "ask"
    return df.rename(columns=renamed)


def _count_unexpected_gaps(
    timestamps: pd.Series, timeframe: str, asset_class: str
) -> int:
    """Hitung celah candle hilang (mengecualikan tutup akhir pekan untuk forex/logam)."""
    if len(timestamps) < 2:
        return 0
    tf_minutes = TIMEFRAME_MINUTES.get(timeframe, 15)
    expected_delta = timedelta(minutes=tf_minutes)
    diffs = timestamps.diff().dropna()

    gaps = 0
    for idx, delta in diffs.items():
        if delta <= expected_delta * 1.05:
            continue
        # Untuk forex & logam mulia, jeda Jumat malam -> Minggu malam/Senin pagi adalah normal
        if asset_class in ("forex", "metal"):
            prev_ts = timestamps.loc[idx - 1]
            curr_ts = timestamps.loc[idx]
            spans_weekend = (
                prev_ts.weekday() == 4
                and curr_ts.weekday() in (6, 0)
                and delta <= timedelta(hours=56)
            )
            if spans_weekend:
                continue
        gaps += 1
    return gaps


def validate_and_clean_ohlcv(
    raw_df: pd.DataFrame,
    pair: str,
    timeframe: str,
    *,
    now_utc: Optional[datetime] = None,
    check_freshness: bool = False,
    max_age_hours: float = 72.0,
    drop_unclosed: bool = True,
    min_rows: int = 30,
) -> Tuple[pd.DataFrame, DataQualityReport]:
    """Validasi ketat data OHLCV.

    Tidak pernah mengarang harga yang hilang; jika ada kolom hilang, nilai NaN,
    harga <= 0, atau OHLC tidak konsisten, validasi akan gagal dan menghentikan sinyal.
    """
    spec = get_pair_spec(pair)
    now = now_utc or _now_utc()
    errors: List[str] = []
    warnings: List[str] = []

    if raw_df is None or len(raw_df) == 0:
        return pd.DataFrame(), DataQualityReport(
            is_valid=False,
            row_count=0,
            errors=["Data harga kosong atau tidak tersedia."],
        )

    df = _normalize_columns(raw_df.copy())

    # 1. Validasi kolom wajib
    missing_cols = [c for c in ("timestamp", *REQUIRED_OHLC_COLS) if c not in df.columns]
    if missing_cols:
        return pd.DataFrame(), DataQualityReport(
            is_valid=False,
            row_count=len(df),
            errors=[f"Kolom wajib tidak ditemukan: {', '.join(missing_cols)}"],
        )

    # 2. Validasi dan parsing timestamp (UTC)
    parsed_ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    bad_ts_count = int(parsed_ts.isna().sum())
    if bad_ts_count > 0:
        errors.append(f"Terdapat {bad_ts_count} baris dengan format timestamp tidak valid.")
        return pd.DataFrame(), DataQualityReport(
            is_valid=False, row_count=len(df), errors=errors
        )
    df["timestamp"] = parsed_ts

    # 3. Validasi numerik OHLC (jangan mengisi/interpolasi harga buatan!)
    for col in REQUIRED_OHLC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        nan_count = int(df[col].isna().sum())
        if nan_count > 0:
            errors.append(
                f"Kolom '{col}' memiliki {nan_count} nilai kosong/tidak valid. "
                "Sistem tidak mengarang harga pengganti."
            )
        elif not np.isfinite(df[col].to_numpy(dtype=float)).all():
            errors.append(f"Kolom '{col}' mengandung nilai tak terhingga (inf).")

    if errors:
        return pd.DataFrame(), DataQualityReport(
            is_valid=False, row_count=len(df), errors=errors
        )

    # Kolom opsional
    if "volume" in df.columns:
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
    else:
        df["volume"] = 0.0

    for opt_col in ("spread", "bid", "ask"):
        if opt_col in df.columns:
            df[opt_col] = pd.to_numeric(df[opt_col], errors="coerce")

    # 4. Urutkan kronologis & cek duplikat
    df = df.sort_values("timestamp").reset_index(drop=True)
    duplicate_count = int(df.duplicated(subset=["timestamp"]).sum())
    if duplicate_count > 0:
        warnings.append(
            f"Ditemukan {duplicate_count} timestamp duplikat; baris terakhir dipertahankan."
        )
        df = df.drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)

    # 5. Validasi konsistensi OHLC
    non_positive = (
        (df["open"] <= 0) | (df["high"] <= 0) | (df["low"] <= 0) | (df["close"] <= 0)
    )
    if non_positive.any():
        errors.append(
            f"Ditemukan {int(non_positive.sum())} candle dengan harga <= 0."
        )

    bad_high = df["high"] < df[["open", "close", "low"]].max(axis=1)
    bad_low = df["low"] > df[["open", "close", "high"]].min(axis=1)
    if bad_high.any() or bad_low.any():
        errors.append(
            f"Inkonsistensi OHLC: {int(bad_high.sum())} baris High terlalu rendah, "
            f"{int(bad_low.sum())} baris Low terlalu tinggi."
        )

    if errors:
        return pd.DataFrame(), DataQualityReport(
            is_valid=False,
            row_count=len(df),
            errors=errors,
            warnings=warnings,
            duplicate_count=duplicate_count,
        )

    # 6. Deteksi & buang candle yang belum selesai (forming candle)
    tf_minutes = TIMEFRAME_MINUTES.get(timeframe, 15)
    dropped_unclosed = False
    if drop_unclosed and len(df) > 0:
        last_open_ts = df["timestamp"].iloc[-1].to_pydatetime()
        candle_close_ts = last_open_ts + timedelta(minutes=tf_minutes)
        if candle_close_ts > now:
            df = df.iloc[:-1].reset_index(drop=True)
            dropped_unclosed = True
            warnings.append(
                f"Candle terakhir ({timeframe}) belum ditutup dan dikeluarkan agar tidak bias."
            )

    if len(df) < min_rows:
        errors.append(
            f"Jumlah candle valid ({len(df)}) kurang dari minimum yang dibutuhkan ({min_rows})."
        )
        return df, DataQualityReport(
            is_valid=False,
            row_count=len(df),
            errors=errors,
            warnings=warnings,
            duplicate_count=duplicate_count,
            dropped_unclosed_candle=dropped_unclosed,
        )

    # 7. Cek celah candle hilang
    missing_gaps = _count_unexpected_gaps(df["timestamp"], timeframe, spec.asset_class)
    if missing_gaps > 0:
        warnings.append(
            f"Terdeteksi {missing_gaps} celah/jeda candle pada timeframe {timeframe} "
            "(bisa disebabkan libur pasar atau data terputus)."
        )

    first_ts = df["timestamp"].iloc[0].to_pydatetime()
    last_ts = df["timestamp"].iloc[-1].to_pydatetime()
    last_close_ts = last_ts + timedelta(minutes=tf_minutes)
    age_hours = max(0.0, (now - last_close_ts).total_seconds() / 3600.0)

    is_stale = False
    if check_freshness and age_hours > max_age_hours:
        is_stale = True
        errors.append(
            f"Data terlambat/kedaluwarsa: pembaruan terakhir {age_hours:.1f} jam lalu "
            f"(batas toleransi {max_age_hours:.1f} jam)."
        )

    keep_cols = ["timestamp", "open", "high", "low", "close", "volume"]
    for opt_col in ("spread", "bid", "ask"):
        if opt_col in df.columns:
            keep_cols.append(opt_col)

    clean_df = df[keep_cols].copy()

    report = DataQualityReport(
        is_valid=len(errors) == 0,
        row_count=len(clean_df),
        errors=errors,
        warnings=warnings,
        duplicate_count=duplicate_count,
        missing_candle_gaps=missing_gaps,
        dropped_unclosed_candle=dropped_unclosed,
        is_stale=is_stale,
        data_age_hours=round(age_hours, 2),
        first_timestamp_utc=first_ts,
        last_timestamp_utc=last_ts,
    )
    return clean_df, report


def resample_ohlcv_strict(
    base_df: pd.DataFrame,
    base_timeframe: str,
    target_timeframe: str,
) -> pd.DataFrame:
    """Ubah timeframe rendah ke timeframe lebih tinggi secara ketat tanpa data masa depan.

    Hanya membentuk candle HTF dari candle-candle base yang sudah selesai.
    """
    base_min = TIMEFRAME_MINUTES[base_timeframe]
    target_min = TIMEFRAME_MINUTES[target_timeframe]
    if target_min < base_min:
        raise ValueError(
            f"Tidak dapat menurunkan timeframe {base_timeframe} ke {target_timeframe}."
        )
    if target_min == base_min:
        return base_df.copy()

    rule = PANDAS_RESAMPLE_RULES[target_timeframe]
    work = base_df.set_index("timestamp").sort_index()
    agg = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    if "spread" in work.columns:
        agg["spread"] = "mean"

    resampled = work.resample(rule, label="left", closed="left").agg(agg)
    # Jangan pernah mengarang bar kosong: buang bucket tanpa data aktual
    resampled = resampled.dropna(subset=["open", "high", "low", "close"])

    # Pastikan bucket terakhir benar-benar lengkap (bukan candle HTF yang masih berjalan)
    last_base_close = base_df["timestamp"].iloc[-1] + timedelta(minutes=base_min)
    if len(resampled) > 0:
        last_htf_end = resampled.index[-1] + timedelta(minutes=target_min)
        if last_htf_end > last_base_close:
            resampled = resampled.iloc[:-1]

    return resampled.reset_index()


class DataFeed(ABC):
    """Antarmuka dasar semua penyedia data (CSV, MT5, API)."""

    @abstractmethod
    def get_ohlcv(
        self, pair: str, timeframe: str, limit: int = 500
    ) -> MarketDataBundle:
        """Ambil data OHLCV tervalidasi untuk 1 pair dan 1 timeframe."""

    def get_multi_timeframe(
        self,
        pair: str,
        timeframes: Sequence[str] = ANALYSIS_TIMEFRAMES,
        limit: int = 400,
    ) -> Dict[str, MarketDataBundle]:
        """Ambil beberapa timeframe secara konsisten dari sumber yang sama."""
        return {tf: self.get_ohlcv(pair, tf, limit=limit) for tf in timeframes}

    @abstractmethod
    def get_connection_status(self) -> ConnectionStatus:
        """Laporkan status koneksi sumber data."""


class CSVDataFeed(DataFeed):
    """Konektor data historis dari file CSV lokal."""

    def __init__(
        self,
        data_dir: Path = DATA_DIR,
        source_label: str = "CSV Historis Lokal",
        custom_files: Optional[Dict[Tuple[str, str], Path]] = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.source_label = source_label
        self.custom_files = custom_files or {}

    def _find_csv_path(self, pair: str, timeframe: str) -> Optional[Path]:
        pair_std = get_pair_spec(pair).symbol
        if (pair_std, timeframe) in self.custom_files:
            p = Path(self.custom_files[(pair_std, timeframe)])
            if p.exists():
                return p
        candidates = [
            self.data_dir / f"{pair_std}_{timeframe}.csv",
            self.data_dir / f"{pair_std.lower()}_{timeframe.lower()}.csv",
            self.data_dir / f"{pair_std}.csv",
        ]
        for path in candidates:
            if path.exists():
                return path
        return None

    def _detect_source_comment(self, path: Path) -> str:
        """Baca komentar sumber di baris awal CSV jika ada (# source: ...)."""
        try:
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                first_line = f.readline().strip()
            if first_line.startswith("#"):
                return first_line.lstrip("#").strip()
        except OSError:
            pass
        return f"{self.source_label} ({path.name})"

    def _read_csv(self, path: Path) -> pd.DataFrame:
        return pd.read_csv(path, comment="#")

    def get_ohlcv(
        self, pair: str, timeframe: str, limit: int = 500
    ) -> MarketDataBundle:
        spec = get_pair_spec(pair)
        now = _now_utc()
        direct_path = self._find_csv_path(spec.symbol, timeframe)

        # Cek smart cache berbasis (path, mtime_ns, size, timeframe, limit)
        cache_key: Optional[Tuple[str, int, int, str, int]] = None
        if direct_path is not None and direct_path.exists():
            st_info = direct_path.stat()
            cache_key = (
                str(direct_path.resolve()),
                int(st_info.st_mtime_ns),
                int(st_info.st_size),
                timeframe,
                int(limit or 0),
            )
            cached_bundle = _CSV_FILE_CACHE.get(cache_key)
            if cached_bundle is not None:
                return MarketDataBundle(
                    pair=cached_bundle.pair,
                    timeframe=cached_bundle.timeframe,
                    df=cached_bundle.df.copy(),
                    source_name=cached_bundle.source_name,
                    source_detail=cached_bundle.source_detail,
                    fetched_at_utc=cached_bundle.fetched_at_utc,
                    timezone_display=cached_bundle.timezone_display,
                    quality=cached_bundle.quality,
                    bid=cached_bundle.bid,
                    ask=cached_bundle.ask,
                    spread_pips=cached_bundle.spread_pips,
                    broker_symbol=cached_bundle.broker_symbol,
                    is_historical_csv=True,
                )

        if direct_path is not None:
            raw = self._read_csv(direct_path)
            source_detail = self._detect_source_comment(direct_path)
        else:
            # Coba resample ketat dari M15 (atau H1) CSV jika tersedia
            fallback_df = None
            source_detail = ""
            for base_tf in ("M15", "H1"):
                if TIMEFRAME_MINUTES[base_tf] < TIMEFRAME_MINUTES[timeframe]:
                    base_path = self._find_csv_path(spec.symbol, base_tf)
                    if base_path is not None:
                        base_raw = self._read_csv(base_path)
                        base_clean, base_q = validate_and_clean_ohlcv(
                            base_raw,
                            spec.symbol,
                            base_tf,
                            now_utc=now,
                            check_freshness=False,
                            drop_unclosed=False,
                        )
                        if not base_q.is_valid:
                            return MarketDataBundle(
                                pair=spec.symbol,
                                timeframe=timeframe,
                                df=pd.DataFrame(),
                                source_name=self.source_label,
                                source_detail=f"Gagal baca {base_path.name}",
                                fetched_at_utc=now,
                                timezone_display=APP_TIMEZONE,
                                quality=base_q,
                                is_historical_csv=True,
                            )
                        fallback_df = resample_ohlcv_strict(
                            base_clean, base_tf, timeframe
                        )
                        source_detail = (
                            f"{self._detect_source_comment(base_path)} "
                            f"[di-resample ketat dari {base_tf} -> {timeframe}]"
                        )
                        break

            if fallback_df is None:
                return MarketDataBundle(
                    pair=spec.symbol,
                    timeframe=timeframe,
                    df=pd.DataFrame(),
                    source_name=self.source_label,
                    source_detail=f"File CSV tidak ditemukan di {self.data_dir}",
                    fetched_at_utc=now,
                    timezone_display=APP_TIMEZONE,
                    quality=DataQualityReport(
                        is_valid=False,
                        row_count=0,
                        errors=[
                            f"File CSV untuk {spec.symbol} ({timeframe}) tidak ditemukan di {self.data_dir}."
                        ],
                    ),
                    is_historical_csv=True,
                )
            raw = fallback_df

        clean_df, quality = validate_and_clean_ohlcv(
            raw,
            spec.symbol,
            timeframe,
            now_utc=now,
            check_freshness=False,
            drop_unclosed=False,
            min_rows=30,
        )
        if limit and len(clean_df) > limit:
            clean_df = clean_df.iloc[-limit:].reset_index(drop=True)
            quality.row_count = len(clean_df)
            quality.first_timestamp_utc = clean_df["timestamp"].iloc[0].to_pydatetime()

        spread_pips = None
        if "spread" in clean_df.columns and clean_df["spread"].notna().any():
            spread_pips = float(clean_df["spread"].dropna().iloc[-1])

        bundle = MarketDataBundle(
            pair=spec.symbol,
            timeframe=timeframe,
            df=clean_df,
            source_name=self.source_label,
            source_detail=source_detail,
            fetched_at_utc=now,
            timezone_display=APP_TIMEZONE,
            quality=quality,
            spread_pips=spread_pips,
            is_historical_csv=True,
        )
        if cache_key is not None and quality.is_valid:
            if len(_CSV_FILE_CACHE) >= _CSV_CACHE_MAX:
                _CSV_FILE_CACHE.pop(next(iter(_CSV_FILE_CACHE)))
            _CSV_FILE_CACHE[cache_key] = bundle
        return bundle

    def get_connection_status(self) -> ConnectionStatus:
        csv_files = list(self.data_dir.glob("*.csv")) if self.data_dir.exists() else []
        connected = len(csv_files) > 0 or len(self.custom_files) > 0
        detail = (
            f"Ditemukan {len(csv_files)} file CSV di {self.data_dir.name}/"
            if connected
            else f"Belum ada file CSV di {self.data_dir}"
        )
        return ConnectionStatus(
            source_name=self.source_label,
            connected=connected,
            mode="csv",
            detail=detail,
            server_or_endpoint=str(self.data_dir),
            checked_at_wib=_format_wib(_now_utc()),
        )


class MT5DataFeed(DataFeed):
    """Konektor langsung ke aplikasi MetaTrader 5 lokal di Windows (READ-ONLY)."""

    def __init__(
        self,
        max_age_hours: float = 96.0,
        custom_symbol_map: Optional[Dict[str, str]] = None,
    ) -> None:
        self.max_age_hours = max_age_hours
        self.custom_symbol_map = custom_symbol_map or {}

    @staticmethod
    def _import_mt5():
        try:
            import MetaTrader5 as mt5  # type: ignore

            return mt5
        except ImportError:
            return None

    def _resolve_broker_symbol(self, mt5, spec: PairSpec) -> Optional[str]:
        if spec.symbol in self.custom_symbol_map:
            cand = self.custom_symbol_map[spec.symbol]
            if mt5.symbol_select(cand, True):
                return cand

        for cand in spec.mt5_candidates:
            info = mt5.symbol_info(cand)
            if info is not None and mt5.symbol_select(cand, True):
                # Utamakan simbol yang aktif ditradingkan (trade_mode != 0)
                if getattr(info, "trade_mode", 0) != 0:
                    return cand

        # Fallback jika trade_mode == 0 (view-only) tetap bisa dibaca
        for cand in spec.mt5_candidates:
            if mt5.symbol_info(cand) is not None and mt5.symbol_select(cand, True):
                return cand

        # Cari lewat prefix di daftar semua simbol MT5
        matches = mt5.symbols_get(f"{spec.symbol}*")
        if matches:
            for item in matches:
                if getattr(item, "trade_mode", 0) != 0 and mt5.symbol_select(
                    item.name, True
                ):
                    return item.name
            if mt5.symbol_select(matches[0].name, True):
                return matches[0].name
        return None

    def get_ohlcv(
        self, pair: str, timeframe: str, limit: int = 500
    ) -> MarketDataBundle:
        spec = get_pair_spec(pair)
        now = _now_utc()
        mt5 = self._import_mt5()
        if mt5 is None:
            return MarketDataBundle(
                pair=spec.symbol,
                timeframe=timeframe,
                df=pd.DataFrame(),
                source_name="MetaTrader 5 Lokal",
                source_detail="Library MetaTrader5 belum terinstal",
                fetched_at_utc=now,
                timezone_display=APP_TIMEZONE,
                quality=DataQualityReport(
                    is_valid=False,
                    row_count=0,
                    errors=["Paket Python 'MetaTrader5' tidak ditemukan."],
                ),
            )

        if not mt5.initialize():
            err = mt5.last_error()
            return MarketDataBundle(
                pair=spec.symbol,
                timeframe=timeframe,
                df=pd.DataFrame(),
                source_name="MetaTrader 5 Lokal",
                source_detail=f"Gagal terhubung ke terminal MT5 ({err})",
                fetched_at_utc=now,
                timezone_display=APP_TIMEZONE,
                quality=DataQualityReport(
                    is_valid=False,
                    row_count=0,
                    errors=[
                        "MetaTrader 5 belum terbuka atau gagal terhubung. "
                        f"Pastikan aplikasi MT5 sedang berjalan di Windows. Detail: {err}"
                    ],
                ),
            )

        try:
            tf_map = {
                "M5": mt5.TIMEFRAME_M5,
                "M15": mt5.TIMEFRAME_M15,
                "H1": mt5.TIMEFRAME_H1,
                "H4": mt5.TIMEFRAME_H4,
                "D1": mt5.TIMEFRAME_D1,
            }
            if timeframe not in tf_map:
                raise ValueError(f"Timeframe '{timeframe}' tidak didukung MT5DataFeed.")

            broker_symbol = self._resolve_broker_symbol(mt5, spec)
            if broker_symbol is None:
                return MarketDataBundle(
                    pair=spec.symbol,
                    timeframe=timeframe,
                    df=pd.DataFrame(),
                    source_name="MetaTrader 5 Lokal",
                    source_detail=f"Simbol {spec.symbol} tidak ditemukan di broker MT5",
                    fetched_at_utc=now,
                    timezone_display=APP_TIMEZONE,
                    quality=DataQualityReport(
                        is_valid=False,
                        row_count=0,
                        errors=[
                            f"Simbol {spec.symbol} tidak tersedia di Market Watch/Broker MT5 Anda."
                        ],
                    ),
                )

            acct = mt5.account_info()
            server_name = acct.server if acct is not None else "MT5 Terminal"
            # Ambil +2 bar untuk jaga-jaga jika candle terakhir sedang berjalan (unclosed)
            rates = mt5.copy_rates_from_pos(broker_symbol, tf_map[timeframe], 0, limit + 2)
            tick = mt5.symbol_info_tick(broker_symbol)
            sym_info = mt5.symbol_info(broker_symbol)

            if rates is None or len(rates) == 0:
                return MarketDataBundle(
                    pair=spec.symbol,
                    timeframe=timeframe,
                    df=pd.DataFrame(),
                    source_name=f"MetaTrader 5 ({server_name})",
                    source_detail=f"{broker_symbol} tidak mengembalikan candle",
                    fetched_at_utc=now,
                    timezone_display=APP_TIMEZONE,
                    broker_symbol=broker_symbol,
                    quality=DataQualityReport(
                        is_valid=False,
                        row_count=0,
                        errors=[
                            f"MT5 tidak mengembalikan data historis untuk {broker_symbol} ({timeframe})."
                        ],
                    ),
                )

            raw = pd.DataFrame(rates)
            # Waktu bar MT5 menggunakan waktu server; kita konversi ke UTC dengan hati-hati
            # Hitung estimasi offset server dari tick terbaru dibanding UTC sekarang
            server_offset_sec = 0.0
            if tick is not None and getattr(tick, "time", 0) > 0:
                tick_dt_naive = datetime.fromtimestamp(tick.time, tz=timezone.utc)
                raw_diff = (tick_dt_naive - now).total_seconds()
                # Bulatkan ke jam terdekat hanya jika selisih wajar (<= 14 jam = timezone offset)
                if abs(raw_diff) <= 14 * 3600:
                    server_offset_sec = round(raw_diff / 3600.0) * 3600.0

            raw["timestamp"] = pd.to_datetime(
                raw["time"] - server_offset_sec, unit="s", utc=True
            )
            raw["volume"] = raw.get("tick_volume", 0)

            point = getattr(sym_info, "point", spec.pip_size / 10.0) if sym_info else spec.pip_size / 10.0
            if "spread" in raw.columns:
                raw["spread"] = (raw["spread"] * point) / spec.pip_size

            bid = float(tick.bid) if tick is not None and tick.bid > 0 else None
            ask = float(tick.ask) if tick is not None and tick.ask > 0 else None
            spread_pips = (
                round((ask - bid) / spec.pip_size, 2)
                if bid is not None and ask is not None
                else None
            )

            clean_df, quality = validate_and_clean_ohlcv(
                raw[["timestamp", "open", "high", "low", "close", "volume", "spread"]],
                spec.symbol,
                timeframe,
                now_utc=now,
                check_freshness=True,
                max_age_hours=self.max_age_hours,
                drop_unclosed=True,
                min_rows=30,
            )
            if len(clean_df) > limit:
                clean_df = clean_df.iloc[-limit:].reset_index(drop=True)
                quality.row_count = len(clean_df)

            return MarketDataBundle(
                pair=spec.symbol,
                timeframe=timeframe,
                df=clean_df,
                source_name=f"MetaTrader 5 ({server_name})",
                source_detail=f"Simbol broker: {broker_symbol} | Mode Read-Only",
                fetched_at_utc=now,
                timezone_display=APP_TIMEZONE,
                quality=quality,
                bid=bid,
                ask=ask,
                spread_pips=spread_pips,
                broker_symbol=broker_symbol,
                is_historical_csv=False,
            )
        finally:
            mt5.shutdown()

    def get_multi_timeframe(
        self,
        pair: str,
        timeframes: Sequence[str] = ANALYSIS_TIMEFRAMES,
        limit: int = 400,
    ) -> Dict[str, MarketDataBundle]:
        """Optimasi: ambil seluruh timeframe (H4, H1, M15) dalam 1 sesi koneksi MT5 saja."""
        spec = get_pair_spec(pair)
        now = _now_utc()
        mt5 = self._import_mt5()
        if mt5 is None or not mt5.initialize():
            return {tf: self.get_ohlcv(pair, tf, limit=limit) for tf in timeframes}

        try:
            tf_map = {
                "M5": mt5.TIMEFRAME_M5,
                "M15": mt5.TIMEFRAME_M15,
                "H1": mt5.TIMEFRAME_H1,
                "H4": mt5.TIMEFRAME_H4,
                "D1": mt5.TIMEFRAME_D1,
            }
            broker_symbol = self._resolve_broker_symbol(mt5, spec)
            if broker_symbol is None:
                err_q = DataQualityReport(
                    is_valid=False,
                    row_count=0,
                    errors=[f"Simbol {spec.symbol} tidak tersedia di Market Watch/Broker MT5 Anda."],
                )
                return {
                    tf: MarketDataBundle(
                        pair=spec.symbol,
                        timeframe=tf,
                        df=pd.DataFrame(),
                        source_name="MetaTrader 5 Lokal",
                        source_detail=f"Simbol {spec.symbol} tidak ditemukan",
                        fetched_at_utc=now,
                        timezone_display=APP_TIMEZONE,
                        quality=err_q,
                    )
                    for tf in timeframes
                }

            acct = mt5.account_info()
            server_name = acct.server if acct is not None else "MT5 Terminal"
            tick = mt5.symbol_info_tick(broker_symbol)
            sym_info = mt5.symbol_info(broker_symbol)

            server_offset_sec = 0.0
            if tick is not None and getattr(tick, "time", 0) > 0:
                tick_dt_naive = datetime.fromtimestamp(tick.time, tz=timezone.utc)
                raw_diff = (tick_dt_naive - now).total_seconds()
                if abs(raw_diff) <= 14 * 3600:
                    server_offset_sec = round(raw_diff / 3600.0) * 3600.0

            point = getattr(sym_info, "point", spec.pip_size / 10.0) if sym_info else spec.pip_size / 10.0
            bid = float(tick.bid) if tick is not None and tick.bid > 0 else None
            ask = float(tick.ask) if tick is not None and tick.ask > 0 else None
            spread_pips = (
                round((ask - bid) / spec.pip_size, 2)
                if bid is not None and ask is not None
                else None
            )

            out: Dict[str, MarketDataBundle] = {}
            for tf in timeframes:
                if tf not in tf_map:
                    raise ValueError(f"Timeframe '{tf}' tidak didukung MT5DataFeed.")
                rates = mt5.copy_rates_from_pos(broker_symbol, tf_map[tf], 0, limit + 2)
                if rates is None or len(rates) == 0:
                    out[tf] = MarketDataBundle(
                        pair=spec.symbol,
                        timeframe=tf,
                        df=pd.DataFrame(),
                        source_name=f"MetaTrader 5 ({server_name})",
                        source_detail=f"{broker_symbol} tidak mengembalikan candle",
                        fetched_at_utc=now,
                        timezone_display=APP_TIMEZONE,
                        broker_symbol=broker_symbol,
                        quality=DataQualityReport(
                            is_valid=False,
                            row_count=0,
                            errors=[f"MT5 tidak mengembalikan data untuk {broker_symbol} ({tf})."],
                        ),
                    )
                    continue

                raw = pd.DataFrame(rates)
                raw["timestamp"] = pd.to_datetime(raw["time"] - server_offset_sec, unit="s", utc=True)
                raw["volume"] = raw.get("tick_volume", 0)
                if "spread" in raw.columns:
                    raw["spread"] = (raw["spread"] * point) / spec.pip_size

                clean_df, quality = validate_and_clean_ohlcv(
                    raw[["timestamp", "open", "high", "low", "close", "volume", "spread"]],
                    spec.symbol,
                    tf,
                    now_utc=now,
                    check_freshness=True,
                    max_age_hours=self.max_age_hours,
                    drop_unclosed=True,
                    min_rows=30,
                )
                if len(clean_df) > limit:
                    clean_df = clean_df.iloc[-limit:].reset_index(drop=True)
                    quality.row_count = len(clean_df)

                out[tf] = MarketDataBundle(
                    pair=spec.symbol,
                    timeframe=tf,
                    df=clean_df,
                    source_name=f"MetaTrader 5 ({server_name})",
                    source_detail=f"Simbol broker: {broker_symbol} | Mode Read-Only",
                    fetched_at_utc=now,
                    timezone_display=APP_TIMEZONE,
                    quality=quality,
                    bid=bid,
                    ask=ask,
                    spread_pips=spread_pips,
                    broker_symbol=broker_symbol,
                    is_historical_csv=False,
                )
            return out
        finally:
            mt5.shutdown()

    def get_connection_status(self) -> ConnectionStatus:
        mt5 = self._import_mt5()
        now = _now_utc()
        if mt5 is None:
            return ConnectionStatus(
                source_name="MetaTrader 5 Lokal",
                connected=False,
                mode="mt5",
                detail="Paket MetaTrader5 belum terinstal.",
                checked_at_wib=_format_wib(now),
            )
        if not mt5.initialize():
            return ConnectionStatus(
                source_name="MetaTrader 5 Lokal",
                connected=False,
                mode="mt5",
                detail=f"Terminal MT5 tidak aktif atau gagal tersambung: {mt5.last_error()}",
                checked_at_wib=_format_wib(now),
            )
        try:
            acct = mt5.account_info()
            term = mt5.terminal_info()
            if acct is None:
                return ConnectionStatus(
                    source_name="MetaTrader 5 Lokal",
                    connected=False,
                    mode="mt5",
                    detail="MT5 terbuka tetapi belum login ke akun trading.",
                    checked_at_wib=_format_wib(now),
                )
            acct_kind = "Demo" if acct.trade_mode == 0 else "Real/Contest"
            return ConnectionStatus(
                source_name="MetaTrader 5 Lokal (Read-Only)",
                connected=bool(term.connected) if term else True,
                mode="mt5",
                detail=f"Terhubung ke akun {acct_kind} #{acct.login} | Server: {acct.server}",
                server_or_endpoint=str(acct.server),
                checked_at_wib=_format_wib(now),
            )
        finally:
            mt5.shutdown()

    def get_account_and_open_positions(self) -> MT5AccountSnapshot:
        """Baca saldo akun & seluruh posisi trading yang sedang berjalan di MT5 (100% READ-ONLY)."""
        mt5 = self._import_mt5()
        now = _now_utc()
        if mt5 is None:
            return MT5AccountSnapshot(
                connected=False,
                status_message="Paket Python 'MetaTrader5' belum terinstal.",
                checked_at_wib=_format_wib(now),
            )
        if not mt5.initialize():
            return MT5AccountSnapshot(
                connected=False,
                status_message=(
                    f"MetaTrader 5 belum terbuka atau gagal tersambung: {mt5.last_error()}"
                ),
                checked_at_wib=_format_wib(now),
            )
        try:
            acct = mt5.account_info()
            if acct is None:
                return MT5AccountSnapshot(
                    connected=False,
                    status_message="MT5 terbuka tetapi belum login ke akun trading.",
                    checked_at_wib=_format_wib(now),
                )

            raw_positions = mt5.positions_get()
            positions: List[OpenPositionInfo] = []
            if raw_positions:
                for p in raw_positions:
                    b_sym = str(p.symbol)
                    std_pair = b_sym.upper().split(".")[0]
                    # Normalisasi umum seperti GOLD -> XAUUSD
                    if std_pair == "GOLD":
                        std_pair = "XAUUSD"
                    direction = "BUY" if int(p.type) == 0 else "SELL"
                    open_dt = datetime.fromtimestamp(int(p.time), tz=timezone.utc)
                    positions.append(
                        OpenPositionInfo(
                            ticket=int(p.ticket),
                            broker_symbol=b_sym,
                            standard_pair=std_pair,
                            direction=direction,
                            volume=float(p.volume),
                            price_open=float(p.price_open),
                            price_current=float(p.price_current),
                            stop_loss=float(p.sl),
                            take_profit=float(p.tp),
                            profit_usd=float(p.profit),
                            swap_usd=float(p.swap),
                            opened_at_utc=open_dt,
                            comment=str(getattr(p, "comment", "") or ""),
                        )
                    )

            acct_mode = "DEMO" if int(acct.trade_mode) == 0 else "REAL"
            return MT5AccountSnapshot(
                connected=True,
                account_login=int(acct.login),
                server=str(acct.server),
                account_mode=acct_mode,
                currency=str(acct.currency),
                balance=float(acct.balance),
                equity=float(acct.equity),
                free_margin=float(acct.margin_free),
                floating_profit=float(acct.profit),
                positions=positions,
                status_message=(
                    f"Terhubung (Read-Only) ke {acct_mode} #{acct.login} ({acct.server}) | "
                    f"{len(positions)} posisi aktif."
                ),
                checked_at_wib=_format_wib(now),
            )
        finally:
            mt5.shutdown()

    def get_closed_trade_history(
        self, days: int = 30
    ) -> Tuple[bool, List[ClosedTradeRecord], str]:
        """Baca riwayat transaksi yang sudah ditutup dari terminal MT5 (100% READ-ONLY)."""
        mt5 = self._import_mt5()
        if mt5 is None:
            return False, [], "Paket MetaTrader5 belum terinstal."
        if not mt5.initialize():
            return False, [], f"MT5 belum terbuka atau gagal terhubung: {mt5.last_error()}"

        try:
            acct = mt5.account_info()
            acct_mode = "DEMO" if (acct is None or int(acct.trade_mode) == 0) else "REAL"
            to_dt = datetime.now(timezone.utc) + timedelta(days=1)
            from_dt = to_dt - timedelta(days=max(1, int(days)))

            deals = mt5.history_deals_get(from_dt, to_dt)
            orders = mt5.history_orders_get(from_dt, to_dt)
            if deals is None:
                return True, [], "Belum ada riwayat transaksi tertutup di MT5."

            # Peta SL/TP dari order historis berdasarkan position_id
            sl_tp_map: Dict[int, Tuple[float, float]] = {}
            if orders:
                for o in orders:
                    pid = int(getattr(o, "position_id", 0))
                    if pid <= 0:
                        continue
                    sl_v = float(getattr(o, "sl", 0.0) or 0.0)
                    tp_v = float(getattr(o, "tp", 0.0) or 0.0)
                    prev_sl, prev_tp = sl_tp_map.get(pid, (0.0, 0.0))
                    sl_tp_map[pid] = (sl_v if sl_v > 0 else prev_sl, tp_v if tp_v > 0 else prev_tp)

            # Kelompokkan deal masuk (entry==0) dan deal keluar (entry in 1,2) per position_id
            by_pos: Dict[int, List[object]] = {}
            for d in deals:
                pid = int(getattr(d, "position_id", 0))
                d_type = int(getattr(d, "type", -1))
                if pid <= 0 or d_type not in (0, 1):  # Hanya BUY(0) / SELL(1), abaikan deposit/balance
                    continue
                by_pos.setdefault(pid, []).append(d)

            records: List[ClosedTradeRecord] = []
            for pid, pos_deals in by_pos.items():
                pos_deals.sort(key=lambda x: int(getattr(x, "time", 0)))
                in_deals = [x for x in pos_deals if int(getattr(x, "entry", -1)) == 0]
                out_deals = [x for x in pos_deals if int(getattr(x, "entry", -1)) in (1, 2)]
                if not in_deals or not out_deals:
                    continue

                d_in = in_deals[0]
                d_out = out_deals[-1]
                b_sym = str(getattr(d_in, "symbol", "") or getattr(d_out, "symbol", ""))
                std_pair = b_sym.upper().split(".")[0]
                if std_pair == "GOLD":
                    std_pair = "XAUUSD"

                direction = "BUY" if int(getattr(d_in, "type", 0)) == 0 else "SELL"
                volume = float(getattr(d_in, "volume", 0.0))
                entry_price = float(getattr(d_in, "price", 0.0))
                exit_price = float(getattr(d_out, "price", 0.0))
                profit_usd = sum(float(getattr(x, "profit", 0.0)) for x in out_deals)
                comm_usd = sum(float(getattr(x, "commission", 0.0)) for x in pos_deals)
                swap_usd = sum(float(getattr(x, "swap", 0.0)) for x in pos_deals)
                net_pnl = profit_usd + comm_usd + swap_usd

                # Deteksi alasan penutupan (SL=4, TP=5 di MT5 DEAL_REASON)
                reason_code = int(getattr(d_out, "reason", 0))
                comment_low = str(getattr(d_out, "comment", "") or "").lower()
                if reason_code == 4 or "[sl" in comment_low:
                    close_reason = "SL"
                elif reason_code == 5 or "[tp" in comment_low:
                    close_reason = "TP"
                else:
                    close_reason = "MANUAL"

                sl_val, tp_val = sl_tp_map.get(pid, (0.0, 0.0))
                if close_reason == "SL" and sl_val <= 0:
                    sl_val = exit_price
                if close_reason == "TP" and tp_val <= 0:
                    tp_val = exit_price

                records.append(
                    ClosedTradeRecord(
                        position_id=pid,
                        broker_symbol=b_sym,
                        standard_pair=std_pair,
                        direction=direction,
                        volume=volume,
                        entry_price=entry_price,
                        exit_price=exit_price,
                        stop_loss=sl_val,
                        take_profit=tp_val,
                        entry_time_utc=datetime.fromtimestamp(int(getattr(d_in, "time", 0)), tz=timezone.utc),
                        exit_time_utc=datetime.fromtimestamp(int(getattr(d_out, "time", 0)), tz=timezone.utc),
                        profit_usd=round(profit_usd, 2),
                        commission_usd=round(comm_usd, 2),
                        swap_usd=round(swap_usd, 2),
                        net_pnl_usd=round(net_pnl, 2),
                        close_reason=close_reason,
                        account_mode=acct_mode,
                    )
                )

            records.sort(key=lambda r: r.exit_time_utc, reverse=True)
            return True, records, f"Berhasil membaca {len(records)} transaksi tertutup dari MT5 ({days} hari terakhir)."
        finally:
            mt5.shutdown()


class PublicAPIDataFeed(DataFeed):
    """Konektor API publik tanpa API key (Binance Vision real-time untuk BTCUSD + Yahoo Finance untuk Forex/XAU) + fallback CSV."""

    BINANCE_VISION_KLINES_URL = "https://data-api.binance.vision/api/v3/klines"
    BINANCE_SYMBOL_MAP = {
        "BTCUSD": "BTCUSDT",
    }

    def __init__(
        self,
        max_age_hours: float = 96.0,
        fallback_to_csv: bool = True,
        broker_price_offsets: Optional[Dict[str, float]] = None,
    ) -> None:
        self.max_age_hours = max_age_hours
        self.fallback_to_csv = fallback_to_csv
        self.twelvedata_key = get_secret("TWELVEDATA_API_KEY", "").strip()
        self.broker_price_offsets: Dict[str, float] = {
            str(k).upper().strip(): float(v)
            for k, v in (broker_price_offsets or {}).items()
            if v is not None and abs(float(v)) > 0.0
        }

    def _get_offset(self, symbol: str) -> float:
        return float(self.broker_price_offsets.get(symbol.upper().strip(), 0.0))

    @staticmethod
    def _apply_broker_offset(
        bundle: MarketDataBundle, spec: PairSpec, offset: float
    ) -> MarketDataBundle:
        """Terapkan kalibrasi selisih harga broker secara transparan (mis. Futures GC=F -> Spot XAUUSD MT5)."""
        if abs(offset) <= 1e-9 or not bundle.quality.is_valid or bundle.df.empty:
            return bundle

        adjusted_df = bundle.df.copy()
        for col in ("open", "high", "low", "close"):
            if col in adjusted_df.columns:
                adjusted_df[col] = adjusted_df[col] + offset

        # Pastikan harga hasil kalibrasi tetap positif dan valid
        if (adjusted_df[["open", "high", "low", "close"]] <= 0).any().any():
            bundle.quality.warnings.append(
                f"Kalibrasi broker ({offset:+.{spec.digits}f}) diabaikan karena menghasilkan harga <= 0."
            )
            return bundle

        bundle.df = adjusted_df
        if bundle.bid is not None:
            bundle.bid = round(bundle.bid + offset, spec.digits)
        if bundle.ask is not None:
            bundle.ask = round(bundle.ask + offset, spec.digits)
        sign_txt = f"{offset:+.{spec.digits}f}"
        bundle.source_detail = f"{bundle.source_detail} | Kalibrasi MT5: {sign_txt}"
        bundle.quality.warnings.append(
            f"Kalibrasi selisih harga broker aktif ({sign_txt}) agar selaras dengan harga MT5 Anda."
        )
        return bundle

    def _fetch_binance_vision_ohlcv(
        self, spec: PairSpec, timeframe: str, limit: int, now: datetime
    ) -> Optional[MarketDataBundle]:
        """Ambil candle kripto real-time gratis dari Binance Vision (US-cloud-safe, tanpa API key)."""
        binance_sym = self.BINANCE_SYMBOL_MAP.get(spec.symbol)
        if not binance_sym:
            return None

        interval_map = {
            "M5": "5m",
            "M15": "15m",
            "H1": "1h",
            "H4": "4h",
            "D1": "1d",
        }
        if timeframe not in interval_map:
            return None

        try:
            import requests

            req_limit = min(1000, max(60, int(limit) + 2))
            resp = requests.get(
                self.BINANCE_VISION_KLINES_URL,
                params={
                    "symbol": binance_sym,
                    "interval": interval_map[timeframe],
                    "limit": req_limit,
                },
                timeout=8,
            )
            if resp.status_code != 200:
                return None
            klines = resp.json()
            if not isinstance(klines, list) or len(klines) < 30:
                return None

            rows = [
                {
                    "timestamp": pd.to_datetime(int(k[0]), unit="ms", utc=True),
                    "open": float(k[1]),
                    "high": float(k[2]),
                    "low": float(k[3]),
                    "close": float(k[4]),
                    "volume": float(k[5]),
                }
                for k in klines
            ]
            raw = pd.DataFrame(rows)
            clean_df, quality = validate_and_clean_ohlcv(
                raw,
                spec.symbol,
                timeframe,
                now_utc=now,
                check_freshness=True,
                max_age_hours=self.max_age_hours,
                drop_unclosed=True,
                min_rows=30,
            )
            if not quality.is_valid or clean_df.empty:
                return None
            if len(clean_df) > limit:
                clean_df = clean_df.iloc[-limit:].reset_index(drop=True)
                quality.row_count = len(clean_df)

            return MarketDataBundle(
                pair=spec.symbol,
                timeframe=timeframe,
                df=clean_df,
                source_name="API Publik Live (Binance Vision)",
                source_detail=f"Spot {binance_sym} real-time (tanpa API key, US-cloud-safe)",
                fetched_at_utc=now,
                timezone_display=APP_TIMEZONE,
                quality=quality,
                bid=None,
                ask=None,
                spread_pips=None,
                broker_symbol=binance_sym,
                is_historical_csv=False,
            )
        except Exception:
            return None

    def _csv_fallback_bundle(
        self, pair: str, timeframe: str, limit: int, api_reason: str, offset: float = 0.0
    ) -> Optional[MarketDataBundle]:
        if not self.fallback_to_csv:
            return None
        spec = get_pair_spec(pair)
        csv_b = CSVDataFeed(data_dir=DATA_DIR).get_ohlcv(pair, timeframe, limit=limit)
        if csv_b.quality.is_valid and len(csv_b.df) > 0:
            csv_b.source_name = "Fallback CSV Historis (API Publik sementara gagal)"
            csv_b.source_detail = f"{csv_b.source_detail} | Penyebab fallback: {api_reason}"
            csv_b.quality.warnings.append(
                f"API Publik tidak dapat dijangkau ({api_reason}); beralih aman ke data CSV historis."
            )
            csv_b = self._apply_broker_offset(csv_b, spec, offset)
            _PUBLIC_API_CACHE[(pair, timeframe, int(limit or 0), round(offset, 6))] = (_now_utc(), csv_b)
            return csv_b
        return None

    def get_ohlcv(
        self, pair: str, timeframe: str, limit: int = 500
    ) -> MarketDataBundle:
        spec = get_pair_spec(pair)
        now = _now_utc()
        offset = self._get_offset(spec.symbol)
        api_key = (spec.symbol, timeframe, int(limit or 0), round(offset, 6))
        cached = _PUBLIC_API_CACHE.get(api_key)
        if cached is not None:
            c_time, c_bundle = cached
            if (now - c_time).total_seconds() < _PUBLIC_API_TTL_SEC:
                return MarketDataBundle(
                    pair=c_bundle.pair,
                    timeframe=c_bundle.timeframe,
                    df=c_bundle.df.copy(),
                    source_name=c_bundle.source_name,
                    source_detail=c_bundle.source_detail,
                    fetched_at_utc=c_bundle.fetched_at_utc,
                    timezone_display=c_bundle.timezone_display,
                    quality=c_bundle.quality,
                    bid=c_bundle.bid,
                    ask=c_bundle.ask,
                    spread_pips=c_bundle.spread_pips,
                    broker_symbol=c_bundle.broker_symbol,
                    is_historical_csv=c_bundle.is_historical_csv,
                )

        # Utamakan Binance Vision real-time untuk BTCUSD agar jauh lebih sinkron dengan MT5 dibanding Yahoo
        if spec.symbol in self.BINANCE_SYMBOL_MAP:
            bn_bundle = self._fetch_binance_vision_ohlcv(spec, timeframe, limit, now)
            if bn_bundle is not None and bn_bundle.quality.is_valid:
                bn_bundle = self._apply_broker_offset(bn_bundle, spec, offset)
                _PUBLIC_API_CACHE[api_key] = (now, bn_bundle)
                return bn_bundle

        try:
            import yfinance as yf  # type: ignore
        except ImportError:
            fb = self._csv_fallback_bundle(spec.symbol, timeframe, limit, "yfinance belum terinstal", offset=offset)
            if fb is not None:
                return fb
            return MarketDataBundle(
                pair=spec.symbol,
                timeframe=timeframe,
                df=pd.DataFrame(),
                source_name="API Publik (Yahoo Finance)",
                source_detail="Paket yfinance belum terinstal",
                fetched_at_utc=now,
                timezone_display=APP_TIMEZONE,
                quality=DataQualityReport(
                    is_valid=False,
                    row_count=0,
                    errors=["Paket 'yfinance' tidak terinstal."],
                ),
            )

        # Pemetaan interval & periode aman untuk Yahoo Finance
        yf_interval_map = {
            "M5": ("5m", "14d"),
            "M15": ("15m", "30d"),
            "H1": ("60m", "90d"),
            "H4": ("60m", "180d"),  # Di-resample ketat dari 1H -> 4H
            "D1": ("1d", "2y"),
        }
        if timeframe not in yf_interval_map:
            raise ValueError(f"Timeframe '{timeframe}' tidak didukung PublicAPIDataFeed.")

        yf_interval, yf_period = yf_interval_map[timeframe]
        try:
            ticker = yf.Ticker(spec.yahoo_ticker)
            hist = ticker.history(period=yf_period, interval=yf_interval, auto_adjust=False)
        except Exception as exc:
            fb = self._csv_fallback_bundle(spec.symbol, timeframe, limit, str(exc), offset=offset)
            if fb is not None:
                return fb
            return MarketDataBundle(
                pair=spec.symbol,
                timeframe=timeframe,
                df=pd.DataFrame(),
                source_name="API Publik (Yahoo Finance)",
                source_detail=f"Gagal mengambil {spec.yahoo_ticker}: {exc}",
                fetched_at_utc=now,
                timezone_display=APP_TIMEZONE,
                quality=DataQualityReport(
                    is_valid=False,
                    row_count=0,
                    errors=[f"Gagal terhubung ke API publik Yahoo Finance: {exc}"],
                ),
            )

        if hist is None or len(hist) == 0:
            fb = self._csv_fallback_bundle(spec.symbol, timeframe, limit, "respon kosong", offset=offset)
            if fb is not None:
                return fb
            return MarketDataBundle(
                pair=spec.symbol,
                timeframe=timeframe,
                df=pd.DataFrame(),
                source_name="API Publik (Yahoo Finance)",
                source_detail=f"Tidak ada data untuk {spec.yahoo_ticker}",
                fetched_at_utc=now,
                timezone_display=APP_TIMEZONE,
                quality=DataQualityReport(
                    is_valid=False,
                    row_count=0,
                    errors=[f"Yahoo Finance tidak mengembalikan data untuk {spec.yahoo_ticker}."],
                ),
            )

        raw = hist.reset_index()
        ts_col = "Datetime" if "Datetime" in raw.columns else "Date"
        raw = raw.rename(
            columns={
                ts_col: "timestamp",
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Volume": "volume",
            }
        )

        if timeframe == "H4":
            h1_clean, h1_q = validate_and_clean_ohlcv(
                raw,
                spec.symbol,
                "H1",
                now_utc=now,
                check_freshness=False,
                drop_unclosed=True,
                min_rows=20,
            )
            if not h1_q.is_valid:
                return MarketDataBundle(
                    pair=spec.symbol,
                    timeframe=timeframe,
                    df=pd.DataFrame(),
                    source_name="API Publik (Yahoo Finance)",
                    source_detail=f"{spec.yahoo_ticker} gagal validasi H1 sebelum resample H4",
                    fetched_at_utc=now,
                    timezone_display=APP_TIMEZONE,
                    quality=h1_q,
                )
            raw = resample_ohlcv_strict(h1_clean, "H1", "H4")

        clean_df, quality = validate_and_clean_ohlcv(
            raw,
            spec.symbol,
            timeframe,
            now_utc=now,
            check_freshness=True,
            max_age_hours=self.max_age_hours,
            drop_unclosed=True,
            min_rows=30,
        )
        if len(clean_df) > limit:
            clean_df = clean_df.iloc[-limit:].reset_index(drop=True)
            quality.row_count = len(clean_df)

        bundle = MarketDataBundle(
            pair=spec.symbol,
            timeframe=timeframe,
            df=clean_df,
            source_name="API Publik (Yahoo Finance)",
            source_detail=f"Ticker: {spec.yahoo_ticker} (data publik tanpa bid/ask broker)",
            fetched_at_utc=now,
            timezone_display=APP_TIMEZONE,
            quality=quality,
            bid=None,
            ask=None,
            spread_pips=None,
            broker_symbol=spec.yahoo_ticker,
            is_historical_csv=False,
        )
        bundle = self._apply_broker_offset(bundle, spec, offset)
        if quality.is_valid:
            _PUBLIC_API_CACHE[api_key] = (now, bundle)
        return bundle

    def get_connection_status(self) -> ConnectionStatus:
        now = _now_utc()
        cal_note = ""
        if self.broker_price_offsets:
            pairs_cal = ", ".join(f"{k}({v:+g})" for k, v in self.broker_price_offsets.items())
            cal_note = f" | Kalibrasi MT5 aktif: {pairs_cal}"
        try:
            import yfinance  # noqa: F401

            return ConnectionStatus(
                source_name="API Publik Live (Binance BTC + Yahoo Forex/XAU)",
                connected=True,
                mode="public_api",
                detail=(
                    "BTCUSD real-time via Binance Vision; Forex & XAUUSD via Yahoo Finance "
                    f"(gratis tanpa API key, refresh tiap 30 detik){cal_note}."
                ),
                server_or_endpoint="data-api.binance.vision & query1.finance.yahoo.com",
                checked_at_wib=_format_wib(now),
            )
        except ImportError:
            return ConnectionStatus(
                source_name="API Publik Live",
                connected=False,
                mode="public_api",
                detail="Paket yfinance belum terinstal.",
                checked_at_wib=_format_wib(now),
            )


def export_mt5_history_to_csv(
    pairs: Sequence[str] = ("EURUSD", "GBPUSD", "USDJPY"),
    timeframes: Sequence[str] = ANALYSIS_TIMEFRAMES,
    output_dir: Path = DATA_DIR,
    bars: int = 1200,
) -> Dict[str, str]:
    """Ekspor data historis aktual dari terminal MT5 lokal ke file CSV di folder data/.

    Tidak pernah mengarang harga; hanya menulis candle aktual dari broker MT5.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    feed = MT5DataFeed(max_age_hours=24 * 30)  # Izinkan ekspor data meski akhir pekan/libur
    results: Dict[str, str] = {}

    for pair in pairs:
        for tf in timeframes:
            bundle = feed.get_ohlcv(pair, tf, limit=bars)
            key = f"{pair}_{tf}"
            if bundle.quality.is_valid and len(bundle.df) > 0:
                out_path = output_dir / f"{pair}_{tf}.csv"
                header_comment = (
                    f"# source: {bundle.source_name} | broker_symbol: {bundle.broker_symbol} "
                    f"| exported_utc: {bundle.fetched_at_utc.strftime('%Y-%m-%dT%H:%M:%SZ')}\n"
                )
                with out_path.open("w", encoding="utf-8", newline="") as f:
                    f.write(header_comment)
                    bundle.df.to_csv(f, index=False)
                results[key] = f"OK ({len(bundle.df)} candle -> {out_path.name})"
            else:
                results[key] = f"GAGAL: {'; '.join(bundle.quality.errors)}"
    return results
