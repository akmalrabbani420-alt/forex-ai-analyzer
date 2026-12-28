"""Pengujian otomatis untuk chart_methods.py, early reversal protection, & auto-sync histori MT5."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from chart_methods import (
    analyze_chart_methods,
    detect_candlestick_patterns,
)
from data_feed import ClosedTradeRecord, OpenPositionInfo
from indicators import compute_indicators
from journal import TradingJournalDB, diagnose_closed_trade
from strategy import SignalResult
from trade_planner import analyze_open_position


def _base_df(n: int = 80) -> pd.DataFrame:
    t0 = datetime(2026, 12, 20, 0, 0, tzinfo=timezone.utc)
    times = [t0 + timedelta(minutes=15 * i) for i in range(n)]
    close = 1.0800 + np.linspace(0, 0.0100, n)
    open_p = np.roll(close, 1)
    open_p[0] = close[0]
    return pd.DataFrame(
        {
            "timestamp": times,
            "open": open_p,
            "high": np.maximum(open_p, close) + 0.0003,
            "low": np.minimum(open_p, close) - 0.0003,
            "close": close,
            "volume": 100.0,
        }
    )


def test_detects_bearish_engulfing_pattern():
    df = _base_df(50)
    # Bar -2 naik kecil, Bar -1 turun besar menelan bar -2
    df.loc[48, ["open", "high", "low", "close"]] = [1.0900, 1.0912, 1.0898, 1.0910]
    df.loc[49, ["open", "high", "low", "close"]] = [1.0913, 1.0915, 1.0885, 1.0888]
    ind = compute_indicators(df)
    pats = detect_candlestick_patterns(ind)
    assert any(p.name == "Bearish Engulfing" and p.bias == "BEARISH" for p in pats)


def test_early_reversal_protects_open_profit_position():
    sig = SignalResult(
        pair="BTCUSD",
        timestamp_utc=datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc),
        timestamp_wib="2026-12-27 19:00 WIB",
        status="WAIT",
        reference_price=49800.0,
        price_source="MT5",
        timeframes_analyzed=["H4", "H1", "M15"],
        early_reversal_alert="BEARISH_REVERSAL_RISK",
        early_reversal_reasons=["Pola Bearish Engulfing", "Harga menembus turun EMA 20"],
        data_valid=True,
    )
    # Posisi BUY sedang profit +0.5R ($200), belum sampai +1R, tapi early reversal aktif!
    pos = OpenPositionInfo(
        ticket=999,
        broker_symbol="BTCUSD.vx",
        standard_pair="BTCUSD",
        direction="BUY",
        volume=0.5,
        price_open=49400.0,
        price_current=49800.0,
        stop_loss=48600.0,
        take_profit=51500.0,
        profit_usd=200.0,
        swap_usd=0.0,
        opened_at_utc=datetime(2026, 12, 26, 10, 0, tzinfo=timezone.utc),
    )
    adv = analyze_open_position(pos, sig)
    assert adv.action_status == "AMANKAN_PROFIT"
    assert "BALIK ARAH" in adv.action_label_id


def test_auto_sync_mt5_history_idempotent_and_diagnoses_reversal(tmp_path: Path):
    df = _base_df(60)
    # Simulasikan harga sempat naik jauh (MFE > 0.5R) lalu jatuh ke SL
    df.loc[15:25, "high"] = 1.0980
    ind = compute_indicators(df)

    tr = ClosedTradeRecord(
        position_id=777888,
        broker_symbol="EURUSD.vx",
        standard_pair="EURUSD",
        direction="BUY",
        volume=0.10,
        entry_price=1.0850,
        exit_price=1.0820,
        stop_loss=1.0820,
        take_profit=1.0910,
        entry_time_utc=df["timestamp"].iloc[10].to_pydatetime(),
        exit_time_utc=df["timestamp"].iloc[40].to_pydatetime(),
        profit_usd=-30.0,
        commission_usd=0.0,
        swap_usd=0.0,
        net_pnl_usd=-30.0,
        close_reason="SL",
        account_mode="DEMO",
    )
    tag, diag = diagnose_closed_trade(tr, h1_ind=ind, m15_ind=ind)
    assert "Sempat Profit" in tag or "Berbalik" in diag

    db = TradingJournalDB(db_path=tmp_path / "sync_test.db")
    added1, tot1 = db.sync_mt5_closed_trades([tr])
    added2, tot2 = db.sync_mt5_closed_trades([tr])  # Sync ke-2 tidak boleh duplikat!
    assert added1 == 1 and tot1 == 1
    assert added2 == 0 and tot2 == 1
    assert len(db.list_user_trades()) == 1
    assert "auto_diagnosis" in db.list_user_trades().columns


def test_chart_methods_summary_runs_cleanly():
    df = _base_df(100)
    ind = compute_indicators(df)
    res = analyze_chart_methods(ind, "M15")
    assert res.timeframe == "M15"
    assert res.composite_bias in ("BULLISH", "BEARISH", "NETRAL")
    assert res.summary_id != ""
