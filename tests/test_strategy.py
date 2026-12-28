"""Pengujian otomatis untuk strategy.py (BUY/SELL/WAIT, 8 elemen wajib, validasi, spot vs CFD)."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from config import IndicatorConfig, RiskConfig, StrategyConfig
from data_feed import DataQualityReport, MarketDataBundle, validate_and_clean_ohlcv
from news_calendar import NewsBlackoutResult
from strategy import generate_signal


def _make_bundle(
    pair: str,
    timeframe: str,
    n: int,
    direction: int,
    *,
    pullback_tail: bool = True,
    valid: bool = True,
) -> MarketDataBundle:
    now = datetime(2026, 3, 10, 12, 0, tzinfo=timezone.utc)
    step = {"M15": 15, "H1": 60, "H4": 240}[timeframe]
    t0 = now - timedelta(minutes=step * (n + 2))
    times = [t0 + timedelta(minutes=step * i) for i in range(n)]

    # Buat tren mulus + akselerasi ringan agar RSI berada di zona sehat (~55-62 / ~38-45) dan MACD searah
    drift = np.linspace(0, 0.018 * direction, n)
    osc = 0.0003 * np.sin(np.linspace(0, 8 * np.pi, n))
    close = 1.0900 + drift + osc
    if pullback_tail:
        # Beri koreksi singkat lalu pantulan ringan di akhir agar RSI tidak overbought/oversold
        close[-12:-4] -= 0.0018 * direction
        close[-4:] = close[-5] + np.linspace(0.0002, 0.0010, 4) * direction

    open_p = np.roll(close, 1)
    open_p[0] = close[0]
    high = np.maximum(open_p, close) + 0.00035
    low = np.minimum(open_p, close) - 0.00035
    raw = pd.DataFrame(
        {"timestamp": times, "open": open_p, "high": high, "low": low, "close": close, "volume": 120.0}
    )

    if not valid:
        return MarketDataBundle(
            pair=pair,
            timeframe=timeframe,
            df=pd.DataFrame(),
            source_name="UnitTest CSV",
            source_detail="Invalid Mock",
            fetched_at_utc=now,
            timezone_display="Asia/Jakarta",
            quality=DataQualityReport(is_valid=False, row_count=0, errors=["Data rusak"]),
        )

    clean, q = validate_and_clean_ohlcv(raw, pair, timeframe, now_utc=now, drop_unclosed=False)
    return MarketDataBundle(
        pair=pair,
        timeframe=timeframe,
        df=clean,
        source_name="UnitTest CSV",
        source_detail="Synthetic Valid Test Fixture",
        fetched_at_utc=now,
        timezone_display="Asia/Jakarta",
        quality=q,
        spread_pips=1.0,
        is_historical_csv=True,
    )


def test_signal_halts_when_data_invalid():
    bundles = {
        "H4": _make_bundle("EURUSD", "H4", 220, 1, valid=False),
        "H1": _make_bundle("EURUSD", "H1", 220, 1, valid=True),
        "M15": _make_bundle("EURUSD", "M15", 220, 1, valid=True),
    }
    sig = generate_signal("EURUSD", bundles)
    assert sig.status == "WAIT"
    assert sig.data_valid is False
    assert sig.confirmation_level == "DATA TIDAK VALID"
    assert sig.reference_price is None


def test_signal_wait_when_h4_and_h1_conflict():
    bundles = {
        "H4": _make_bundle("EURUSD", "H4", 240, direction=1),
        "H1": _make_bundle("EURUSD", "H1", 240, direction=-1),
        "M15": _make_bundle("EURUSD", "M15", 240, direction=1),
    }
    sig = generate_signal("EURUSD", bundles)
    assert sig.status == "WAIT"
    assert sig.data_valid is True
    assert any("bertentangan" in c.lower() or "belum selaras" in c.lower() for c in sig.unmet_conditions)


def test_signal_wait_during_high_impact_news_blackout():
    bundles = {
        "H4": _make_bundle("EURUSD", "H4", 240, direction=1),
        "H1": _make_bundle("EURUSD", "H1", 240, direction=1),
        "M15": _make_bundle("EURUSD", "M15", 240, direction=1),
    }
    blackout = NewsBlackoutResult(in_blackout=True, reason="Jeda NFP aktif.")
    sig = generate_signal("EURUSD", bundles, news_blackout=blackout)
    assert sig.status == "WAIT"
    assert sig.confirmation_level == "FILTER BERITA AKTIF"


def test_signal_contains_all_8_mandatory_fields_and_distinguishes_spot_sell():
    bundles = {
        "H4": _make_bundle("EURUSD", "H4", 240, direction=-1),
        "H1": _make_bundle("EURUSD", "H1", 240, direction=-1),
        "M15": _make_bundle("EURUSD", "M15", 240, direction=-1),
    }
    strat = StrategyConfig(account_mode="spot", rsi_sell_min=15.0, rsi_sell_max=70.0)
    sig = generate_signal(
        "EURUSD",
        bundles,
        indicator_cfg=IndicatorConfig(),
        strategy_cfg=strat,
        risk_cfg=RiskConfig(account_balance=10_000.0, risk_per_trade_pct=0.5),
    )
    # Cek semua 8 elemen wajib hadir
    assert sig.pair == "EURUSD"
    assert sig.timestamp_wib != ""
    assert sig.status in ("BUY", "SELL", "WAIT")
    assert sig.reference_price is not None
    assert sig.timeframes_analyzed == ["H4", "H1", "M15"]
    assert isinstance(sig.supporting_indicators, list)
    assert isinstance(sig.unmet_conditions, list)
    assert sig.invalidation_reason != ""
    assert "aturan terpenuhi" in sig.rule_score_label
    # Tidak boleh ada klaim probabilitas menang buatan
    assert "peluang menang" not in sig.rule_score_label.lower()
    if sig.status == "SELL":
        assert "bukan otomatis membuka posisi short" in sig.execution_note.lower()
