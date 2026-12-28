"""Pengujian otomatis untuk market_news.py (sentimen berita, dampak USD invers, sinyal gabungan)."""

from datetime import datetime, timezone

from market_news import (
    MarketNewsResult,
    classify_headline_for_pair,
    combine_technical_and_news,
)
from strategy import SignalResult


def _mock_signal(pair: str, status: str, valid: bool = True) -> SignalResult:
    return SignalResult(
        pair=pair,
        timestamp_utc=datetime(2026, 12, 26, 10, 0, tzinfo=timezone.utc),
        timestamp_wib="2026-12-26 17:00 WIB",
        status=status,
        reference_price=1.0850 if valid else None,
        price_source="MT5 Valetax",
        timeframes_analyzed=["H4", "H1", "M15"],
        rules_passed=7 if status in ("BUY", "SELL") else 4,
        rules_total=7,
        confirmation_level="KONFIRMASI KUAT" if status in ("BUY", "SELL") else "BELUM TERPENUHI",
        data_valid=valid,
    )


def test_usd_strength_is_bearish_for_eurusd_and_xauusd_but_bullish_for_usdjpy():
    s_eur, sc_eur, _, _ = classify_headline_for_pair(
        "EURUSD", "Fed turns hawkish and signals rate hike as dollar surges"
    )
    s_xau, sc_xau, _, _ = classify_headline_for_pair(
        "XAUUSD", "Fed turns hawkish and signals rate hike as dollar surges"
    )
    s_jpy, sc_jpy, _, _ = classify_headline_for_pair(
        "USDJPY", "Fed turns hawkish and signals rate hike as dollar surges"
    )
    assert s_eur == "BEARISH" and sc_eur < 0
    assert s_xau == "BEARISH" and sc_xau < 0
    assert s_jpy == "BULLISH" and sc_jpy > 0


def test_direct_crypto_headlines_classification():
    s_up, sc_up, kws_up, _ = classify_headline_for_pair(
        "BTCUSD", "Bitcoin rallies sharply with strong ETF inflows and breakout"
    )
    s_dn, sc_dn, kws_dn, _ = classify_headline_for_pair(
        "BTCUSD", "Bitcoin plunges in heavy crypto sell-off amid ETF outflows"
    )
    assert s_up == "BULLISH" and sc_up > 0 and len(kws_up) > 0
    assert s_dn == "BEARISH" and sc_dn < 0 and len(kws_dn) > 0


def test_combined_recommendation_aligned_vs_conflict_vs_wait():
    bull_news = MarketNewsResult(
        pair="EURUSD", connected=True, status_message="OK", overall_bias="BULLISH", summary_id="Bullish"
    )
    bear_news = MarketNewsResult(
        pair="EURUSD", connected=True, status_message="OK", overall_bias="BEARISH", summary_id="Bearish"
    )

    # 1. BUY + BULLISH -> BUY (Selaras Kuat)
    c1 = combine_technical_and_news(_mock_signal("EURUSD", "BUY"), bull_news)
    assert c1.verdict == "BUY"
    assert c1.alignment_status == "SELARAS KUAT"

    # 2. BUY + BEARISH -> Konflik -> WAIT!
    c2 = combine_technical_and_news(_mock_signal("EURUSD", "BUY"), bear_news)
    assert c2.verdict == "WAIT"
    assert "KONFLIK" in c2.alignment_status

    # 3. SELL + BULLISH -> Konflik -> WAIT!
    c3 = combine_technical_and_news(_mock_signal("EURUSD", "SELL"), bull_news)
    assert c3.verdict == "WAIT"
    assert "KONFLIK" in c3.alignment_status

    # 4. WAIT + BULLISH -> tetap WAIT (berita saja tidak cukup tanpa konfirmasi grafik!)
    c4 = combine_technical_and_news(_mock_signal("EURUSD", "WAIT"), bull_news)
    assert c4.verdict == "WAIT"

    # 5. Data tidak valid -> wajib WAIT
    c5 = combine_technical_and_news(_mock_signal("EURUSD", "WAIT", valid=False), bull_news)
    assert c5.verdict == "WAIT"
    assert c5.alignment_status == "DATA TIDAK VALID"
