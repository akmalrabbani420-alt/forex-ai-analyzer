"""Pengujian otomatis untuk journal.py, news_calendar.py, dan ai_assistant.py."""

from datetime import datetime, timezone
from pathlib import Path

import pytest

from ai_assistant import AssistantContext, answer_user_question
from config import NewsConfig
from journal import TradingJournalDB, compute_r_multiple
from news_calendar import (
    CalendarFetchResult,
    EconomicEvent,
    check_news_blackout,
    load_calendar_from_csv,
)
from strategy import SignalResult


def test_r_multiple_buy_and_sell():
    # BUY Entry 1.1000, SL 1.0980 (risk 20 pips), Exit 1.1040 (+40 pips) = +2.0R
    assert compute_r_multiple("BUY", 1.1000, 1.0980, 1.1040) == pytest.approx(2.0, abs=1e-3)
    # SELL Entry 1.1000, SL 1.1020 (risk 20 pips), Exit 1.1020 (-20 pips) = -1.0R
    assert compute_r_multiple("SELL", 1.1000, 1.1020, 1.1020) == pytest.approx(-1.0, abs=1e-3)


def test_journal_separates_system_signals_and_user_trades(tmp_path: Path):
    db = TradingJournalDB(db_path=tmp_path / "test_journal.db")
    sig = SignalResult(
        pair="EURUSD",
        timestamp_utc=datetime(2026, 3, 10, 10, 0, tzinfo=timezone.utc),
        timestamp_wib="2026-03-10 17:00 WIB",
        status="WAIT",
        reference_price=1.0850,
        price_source="CSV Test",
        timeframes_analyzed=["H4", "H1", "M15"],
        rules_passed=4,
        rules_total=7,
        confirmation_level="BELUM TERPENUHI",
        summary_reason_id="Menunggu konfirmasi.",
    )
    sid = db.save_system_signal(sig)
    assert sid == 1
    assert len(db.list_system_signals()) == 1
    assert len(db.list_user_trades()) == 0  # Terpisah tegas!

    tid = db.log_user_trade(
        pair="EURUSD",
        timeframe="M15",
        direction="BUY",
        lot_size=0.10,
        planned_entry=1.0850,
        planned_sl=1.0830,
        planned_tp=1.0890,
        actual_entry=1.0850,
        linked_signal_id=sid,
        account_mode="DEMO",
        mistake_tag="Disiplin Sesuai Rencana",
    )
    r_mult = db.close_user_trade(tid, actual_exit=1.0890, pnl_usd=40.0)
    assert r_mult == pytest.approx(2.0, abs=1e-3)

    analytics = db.get_analytics()
    assert analytics.total_system_signals == 1
    assert analytics.closed_trades == 1
    assert analytics.win_rate_pct == 100.0
    assert analytics.avg_r_multiple == pytest.approx(2.0, abs=1e-3)


def test_economic_calendar_wib_and_blackout(tmp_path: Path):
    # Uji file tidak ada -> tidak mengarang jadwal
    missing = load_calendar_from_csv(tmp_path / "tidak_ada.csv")
    assert missing.connected is False
    assert missing.events == []

    # Uji jeda berita berdampak tinggi 30m sebelum/sesudah
    ev_time = datetime(2026, 3, 6, 13, 30, tzinfo=timezone.utc)  # 20:30 WIB
    ev = EconomicEvent(
        title="Non-Farm Employment Change (NFP)",
        currency="USD",
        impact="HIGH",
        event_time_utc=ev_time,
        category="Nonfarm Payrolls (NFP)",
        source="UnitTest Official Calendar",
    )
    assert "20:30 WIB" in ev.event_time_wib

    in_window = check_news_blackout(
        "EURUSD",
        datetime(2026, 3, 6, 13, 15, tzinfo=timezone.utc),
        [ev],
        NewsConfig(enabled=True, minutes_before_high_impact=30, minutes_after_high_impact=30),
    )
    assert in_window.in_blackout is True

    outside_window = check_news_blackout(
        "EURUSD",
        datetime(2026, 3, 6, 15, 0, tzinfo=timezone.utc),
        [ev],
        NewsConfig(enabled=True, minutes_before_high_impact=30, minutes_after_high_impact=30),
    )
    assert outside_window.in_blackout is False


def test_ai_assistant_blocks_order_execution_and_stays_grounded():
    sig = SignalResult(
        pair="EURUSD",
        timestamp_utc=datetime(2026, 3, 10, 10, 0, tzinfo=timezone.utc),
        timestamp_wib="2026-03-10 17:00 WIB",
        status="WAIT",
        reference_price=1.0850,
        price_source="CSV Historis",
        timeframes_analyzed=["H4", "H1", "M15"],
        entry_price=1.0850,
        stop_loss=1.0830,
        take_profit=1.0890,
        risk_reward=2.0,
        invalidation_price=1.0830,
        invalidation_reason="Batal jika close di bawah 1.08300.",
        rules_passed=5,
        rules_total=7,
        confirmation_level="KONFIRMASI PARSIAL (TUNGGU)",
        unmet_conditions=["MACD belum mengonfirmasi."],
    )
    ctx = AssistantContext(
        signal=sig,
        calendar=CalendarFetchResult(connected=False, source="none", status_message="Belum terhubung"),
        journal_analytics=None,
        data_source_mode="csv",
        is_live_connected=False,
    )

    blocked = answer_user_question("Tolong eksekusi buy EURUSD 0.5 lot sekarang!", ctx)
    assert "tidak diizinkan" in blocked.lower()

    grounded = answer_user_question("Bagaimana kondisi EUR/USD sekarang?", ctx)
    assert "1.08500" in grounded
    assert "bukan harga real-time live" in grounded.lower()
    assert "WAIT" in grounded
