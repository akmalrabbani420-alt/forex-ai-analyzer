"""Pengujian otomatis untuk data_feed.py (validasi CSV, integritas OHLC, dan resample ketat)."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from data_feed import (
    CSVDataFeed,
    resample_ohlcv_strict,
    validate_and_clean_ohlcv,
)


def _make_sample_df(n: int = 80, start: datetime | None = None, step_min: int = 15) -> pd.DataFrame:
    t0 = start or datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)
    times = [t0 + timedelta(minutes=step_min * i) for i in range(n)]
    base = 1.0800 + np.linspace(0, 0.0080, n)
    return pd.DataFrame(
        {
            "timestamp": times,
            "open": base,
            "high": base + 0.0005,
            "low": base - 0.0004,
            "close": base + 0.0002,
            "volume": np.full(n, 100.0),
        }
    )


def test_validate_rejects_missing_columns():
    df = pd.DataFrame({"timestamp": ["2026-01-05T00:00:00Z"], "open": [1.08], "close": [1.081]})
    clean, report = validate_and_clean_ohlcv(df, "EURUSD", "M15")
    assert not report.is_valid
    assert clean.empty
    assert any("Kolom wajib" in e for e in report.errors)


def test_validate_rejects_nan_without_fabricating_prices():
    df = _make_sample_df(50)
    df.loc[10, "close"] = np.nan
    clean, report = validate_and_clean_ohlcv(df, "EURUSD", "M15")
    assert not report.is_valid
    assert clean.empty
    assert any("tidak mengarang harga" in e.lower() for e in report.errors)


def test_validate_rejects_inconsistent_ohlc():
    df = _make_sample_df(50)
    # High lebih rendah dari Close -> tidak valid
    df.loc[5, "high"] = df.loc[5, "low"] - 0.001
    clean, report = validate_and_clean_ohlcv(df, "EURUSD", "M15")
    assert not report.is_valid
    assert any("Inkonsistensi OHLC" in e for e in report.errors)


def test_validate_deduplicates_and_drops_unclosed_candle():
    now = datetime(2026, 1, 5, 12, 5, tzinfo=timezone.utc)
    # 50 candle M15 berakhir pukul 12:00 (candle terakhir 12:00-12:15 BELUM tutup pada 12:05)
    start = now - timedelta(minutes=15 * 49) - timedelta(minutes=5)
    df = _make_sample_df(50, start=start, step_min=15)
    # Tambahkan duplikat
    df = pd.concat([df, df.iloc[[3]]], ignore_index=True)

    clean, report = validate_and_clean_ohlcv(
        df, "EURUSD", "M15", now_utc=now, drop_unclosed=True, min_rows=30
    )
    assert report.is_valid
    assert report.duplicate_count == 1
    assert report.dropped_unclosed_candle is True
    assert len(clean) == 49


def test_validate_flags_stale_live_data():
    old_start = datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc)
    now = datetime(2026, 1, 5, 12, 0, tzinfo=timezone.utc)
    df = _make_sample_df(50, start=old_start, step_min=15)
    _, report = validate_and_clean_ohlcv(
        df, "EURUSD", "M15", now_utc=now, check_freshness=True, max_age_hours=24.0
    )
    assert not report.is_valid
    assert report.is_stale is True


def test_strict_resample_no_incomplete_htf_candle():
    # 5 bar M15 (00:00, 00:15, 00:30, 00:45, 01:00) -> hanya 1 bar H1 lengkap (00:00)!
    df = _make_sample_df(5, step_min=15)
    h1 = resample_ohlcv_strict(df, "M15", "H1")
    assert len(h1) == 1
    assert h1["timestamp"].iloc[0] == df["timestamp"].iloc[0]
    assert h1["close"].iloc[0] == df["close"].iloc[3]


def test_csv_data_feed_reads_and_resamples(tmp_path: Path):
    df = _make_sample_df(400, step_min=15)
    csv_path = tmp_path / "EURUSD_M15.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        f.write("# source: UnitTest Historical CSV\n")
        df.to_csv(f, index=False)

    feed = CSVDataFeed(data_dir=tmp_path)
    assert feed.get_connection_status().connected is True

    m15 = feed.get_ohlcv("EURUSD", "M15")
    h1 = feed.get_ohlcv("EURUSD", "H1")
    assert m15.quality.is_valid
    assert h1.quality.is_valid
    assert "UnitTest Historical CSV" in m15.source_detail
    assert len(h1.df) > 0
