"""Pengujian otomatis untuk indicators.py (EMA, RSI, MACD, ATR, S/R historis)."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from config import IndicatorConfig
from indicators import compute_indicators, detect_support_resistance, summarize_timeframe


def _make_trend_df(n: int = 260, direction: int = 1) -> pd.DataFrame:
    t0 = datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)
    times = [t0 + timedelta(minutes=15 * i) for i in range(n)]
    wave = 0.0006 * np.sin(np.linspace(0, 12 * np.pi, n))
    drift = np.linspace(0, 0.025 * direction, n)
    close = 1.1000 + drift + wave
    open_p = np.roll(close, 1)
    open_p[0] = close[0]
    high = np.maximum(open_p, close) + 0.0004
    low = np.minimum(open_p, close) - 0.0004
    return pd.DataFrame(
        {"timestamp": times, "open": open_p, "high": high, "low": low, "close": close, "volume": 100.0}
    )


def test_indicators_uptrend_values_and_bounds():
    df = _make_trend_df(260, direction=1)
    ind = compute_indicators(df, IndicatorConfig())

    for col in ("ema_20", "ema_50", "ema_200", "rsi_14", "macd", "macd_signal", "macd_hist", "atr_14"):
        assert col in ind.columns

    valid_rsi = ind["rsi_14"].dropna()
    assert (valid_rsi >= 0.0).all() and (valid_rsi <= 100.0).all()
    assert ind["ema_20"].iloc[-1] > ind["ema_50"].iloc[-1] > ind["ema_200"].iloc[-1]
    assert ind["atr_14"].iloc[-1] > 0

    snap = summarize_timeframe(ind, "EURUSD", "H1")
    assert snap.trend_direction == "BULLISH"
    assert snap.atr_pips > 0


def test_indicators_downtrend_classification():
    df = _make_trend_df(260, direction=-1)
    ind = compute_indicators(df, IndicatorConfig())
    snap = summarize_timeframe(ind, "EURUSD", "H4")
    assert snap.trend_direction == "BEARISH"
    assert ind["ema_20"].iloc[-1] < ind["ema_50"].iloc[-1] < ind["ema_200"].iloc[-1]


def test_support_resistance_uses_only_past_confirmed_swings():
    df = _make_trend_df(160, direction=1)
    ind_base = compute_indicators(df, IndicatorConfig())
    sr_t = detect_support_resistance(ind_base.iloc[:120], IndicatorConfig())

    # Modifikasi keras data MASA DEPAN (bar > 120) tidak boleh mengubah S/R pada bar 120!
    df_mut = df.copy()
    df_mut.loc[120:, "high"] = 1.9999
    df_mut.loc[120:, "low"] = 0.5000
    df_mut.loc[120:, "close"] = 1.5000
    ind_mut = compute_indicators(df_mut, IndicatorConfig())
    sr_t_after = detect_support_resistance(ind_mut.iloc[:120], IndicatorConfig())

    assert sr_t.nearest_support == sr_t_after.nearest_support
    assert sr_t.nearest_resistance == sr_t_after.nearest_resistance
