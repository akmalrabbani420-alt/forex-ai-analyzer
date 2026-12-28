"""Pengujian otomatis untuk trade_planner.py dan fitur AI Assistant baru (modal 200rb, monitor posisi, screenshot)."""

import io
from datetime import datetime, timezone

from PIL import Image

from ai_assistant import (
    AssistantContext,
    answer_user_question,
    inspect_screenshot_locally,
)
from data_feed import OpenPositionInfo
from indicators import SupportResistanceResult, TrendSnapshot
from strategy import SignalResult
from trade_planner import analyze_open_position, build_trade_setup_plan


def _sample_signal(pair: str = "EURUSD", status: str = "BUY") -> SignalResult:
    snap_bull = TrendSnapshot(
        timeframe="H1",
        close_price=1.0850,
        ema_fast=1.0840,
        ema_mid=1.0820,
        ema_slow=1.0780,
        rsi=56.0,
        macd=0.0005,
        macd_signal=0.0003,
        macd_hist=0.0002,
        atr=0.0012,
        atr_pips=12.0,
        trend_direction="BULLISH",
        trend_strength="KUAT",
        momentum_state="BULLISH",
        rsi_zone="BULLISH",
        volatility_regime="NORMAL",
        sr=SupportResistanceResult(),
    )
    snap_bear = TrendSnapshot(
        timeframe="H1",
        close_price=1.0800,
        ema_fast=1.0820,
        ema_mid=1.0840,
        ema_slow=1.0870,
        rsi=40.0,
        macd=-0.0005,
        macd_signal=-0.0002,
        macd_hist=-0.0003,
        atr=0.0012,
        atr_pips=12.0,
        trend_direction="BEARISH",
        trend_strength="KUAT",
        momentum_state="BEARISH",
        rsi_zone="BEARISH",
        volatility_regime="NORMAL",
        sr=SupportResistanceResult(),
    )
    s = snap_bull if status != "SELL" else snap_bear
    return SignalResult(
        pair=pair,
        timestamp_utc=datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc),
        timestamp_wib="2026-12-27 19:00 WIB",
        status=status,
        reference_price=s.close_price,
        price_source="MT5 Valetax",
        timeframes_analyzed=["H4", "H1", "M15"],
        entry_price=s.close_price,
        stop_loss=s.close_price - 0.0020 if status != "SELL" else s.close_price + 0.0020,
        take_profit=s.close_price + 0.0040 if status != "SELL" else s.close_price - 0.0040,
        risk_reward=2.0,
        rules_passed=7 if status in ("BUY", "SELL") else 4,
        rules_total=7,
        confirmation_level="KONFIRMASI KUAT" if status in ("BUY", "SELL") else "BELUM TERPENUHI",
        snapshots={"H4": s, "H1": s, "M15": s},
        data_valid=True,
    )


def test_trade_setup_plan_for_200k_idr_recommends_cent_and_valid_levels():
    sig = _sample_signal("EURUSD", "BUY")
    plan = build_trade_setup_plan(
        pair="EURUSD",
        signal=sig,
        capital_amount=200_000.0,
        capital_currency="IDR",
        usd_idr_rate=16_000.0,
        account_mode="REAL",
        risk_pct=0.5,
    )
    assert plan.recommended_account_type == "cent"
    assert plan.feasible is True
    assert plan.recommended_lot >= 0.01
    assert plan.stop_loss < plan.entry_price < plan.take_profit_1 < plan.take_profit_2
    assert plan.actual_risk_idr > 0
    assert plan.tp2_reward_idr > plan.tp1_reward_idr


def test_open_position_monitor_flags_missing_sl_and_profit_breakeven_and_reversal():
    sig_bull = _sample_signal("EURUSD", "BUY")
    sig_bear = _sample_signal("EURUSD", "SELL")

    # 1. Tanpa SL -> WAJIB PASANG_SL_DARURAT
    pos_no_sl = OpenPositionInfo(
        ticket=101, broker_symbol="EURUSD.vx", standard_pair="EURUSD",
        direction="BUY", volume=0.05, price_open=1.0850, price_current=1.0840,
        stop_loss=0.0, take_profit=1.0900, profit_usd=-5.0, swap_usd=0.0,
        opened_at_utc=datetime(2026, 12, 27, 10, 0, tzinfo=timezone.utc),
    )
    adv_no_sl = analyze_open_position(pos_no_sl, sig_bull)
    assert adv_no_sl.action_status == "PASANG_SL_DARURAT"
    assert adv_no_sl.suggested_sl_adjustment is not None

    # 2. Profit >= +1R -> AMANKAN_PROFIT (geser SL ke break-even / close)
    pos_profit = OpenPositionInfo(
        ticket=102, broker_symbol="EURUSD.vx", standard_pair="EURUSD",
        direction="BUY", volume=0.10, price_open=1.0850, price_current=1.0880,
        stop_loss=1.0830, take_profit=1.0890, profit_usd=30.0, swap_usd=0.0,
        opened_at_utc=datetime(2026, 12, 27, 10, 0, tzinfo=timezone.utc),
    )
    adv_profit = analyze_open_position(pos_profit, sig_bull)
    assert adv_profit.action_status == "AMANKAN_PROFIT"
    assert adv_profit.floating_r is not None and adv_profit.floating_r >= 1.0

    # 3. Minus & tren H1 + momentum M15 berbalik -> PERTIMBANGKAN_CLOSE
    pos_against = OpenPositionInfo(
        ticket=103, broker_symbol="EURUSD.vx", standard_pair="EURUSD",
        direction="BUY", volume=0.10, price_open=1.0850, price_current=1.0838,
        stop_loss=1.0820, take_profit=1.0910, profit_usd=-12.0, swap_usd=0.0,
        opened_at_utc=datetime(2026, 12, 27, 10, 0, tzinfo=timezone.utc),
    )
    adv_against = analyze_open_position(pos_against, sig_bear)
    assert adv_against.action_status == "PERTIMBANGKAN_CLOSE"


def test_ai_assistant_capital_query_educational_and_screenshot_inspection():
    sig = _sample_signal("EURUSD", "BUY")
    ctx = AssistantContext(
        signal=sig,
        calendar=None,
        journal_analytics=None,
        data_source_mode="mt5",
        is_live_connected=True,
        usd_idr_rate=16_000.0,
    )

    # 1. Tanya modal 200 ribu langsung di chat
    rep_cap = answer_user_question("Kalau modal 200 ribu pakai lot berapa, SL berapa, TP berapa?", ctx)
    assert "CENT" in rep_cap
    assert "Stop Loss" in rep_cap
    assert "Take Profit" in rep_cap

    # 2. Tanya ilmu candlestick & breakout
    rep_edu = answer_user_question("Jelaskan candlestick dan breakout vs fakeout", ctx)
    assert "fakeout" in rep_edu.lower() or "breakout" in rep_edu.lower() or "candlestick" in rep_edu.lower()

    # 3. Kirim screenshot PNG valid
    buf = io.BytesIO()
    Image.new("RGB", (320, 200), color=(20, 30, 25)).save(buf, format="PNG")
    png_bytes = buf.getvalue()
    insp = inspect_screenshot_locally(png_bytes)
    assert insp.valid is True and insp.width == 320 and insp.height == 200

    rep_shot = answer_user_question("Analisa screenshot ini", ctx, image_bytes=png_bytes)
    assert "320×200" in rep_shot
    assert "EURUSD" in rep_shot
