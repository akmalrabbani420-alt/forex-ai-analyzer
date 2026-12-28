"""Pengujian otomatis untuk backtest.py (kronologis, split dev/test, SL konservatif, bebas look-ahead)."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from backtest import _simulate_segment, run_backtest
from config import IndicatorConfig, RiskConfig, StrategyConfig


def _make_m15_history(n: int = 900) -> pd.DataFrame:
    t0 = datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)
    times = [t0 + timedelta(minutes=15 * i) for i in range(n)]
    # Buat rezim tren naik lalu turun dengan gelombang realistis
    x = np.linspace(0, 1, n)
    trend = 0.020 * np.sin(2.5 * np.pi * x)
    micro = 0.0012 * np.sin(30 * np.pi * x)
    close = 1.0900 + trend + micro
    open_p = np.roll(close, 1)
    open_p[0] = close[0]
    high = np.maximum(open_p, close) + 0.0006
    low = np.minimum(open_p, close) - 0.0006
    return pd.DataFrame(
        {"timestamp": times, "open": open_p, "high": high, "low": low, "close": close, "volume": 100.0}
    )


def test_backtest_splits_chronologically_and_compares_baselines():
    m15 = _make_m15_history(900)
    res = run_backtest(
        "EURUSD",
        m15,
        source_name="UnitTest M15",
        dev_ratio=0.70,
        indicator_cfg=IndicatorConfig(),
        strategy_cfg=StrategyConfig(),
        risk_cfg=RiskConfig(account_balance=10_000.0, risk_per_trade_pct=0.5),
    )
    assert res.dev_metrics.total_bars == 630
    assert res.test_metrics.total_bars == 270
    assert res.dev_metrics.end_time < res.test_metrics.start_time
    assert isinstance(res.baseline_buy_hold_return_pct, float)
    assert res.baseline_ema_cross_metrics.segment_name.startswith("Baseline")


def test_same_candle_sl_and_tp_hit_handled_conservatively_as_sl():
    """Jika SL dan TP keduanya disentuh di 1 candle yang sama, WAJIB dianggap SL kena duluan."""
    t0 = datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)
    rows = []
    for i in range(10):
        rows.append(
            {
                "timestamp": t0 + timedelta(minutes=15 * i),
                "open": 1.1000,
                "high": 1.1005,
                "low": 1.0995,
                "close": 1.1000,
                "volume": 100.0,
                "ema_20": 1.0998,
                "ema_50": 1.0990,
                "ema_200": 1.0950,
                "rsi_14": 55.0,
                "macd": 0.0004,
                "macd_signal": 0.0002,
                "macd_hist": 0.0002,
                "atr_14": 0.0010,
                "h4_trend": "BULLISH",
                "h1_trend": "BULLISH",
            }
        )
    # Bar 2 (bar entry untuk sinyal bar 1): candle super liar menyentuh SL DAN TP sekaligus!
    rows[2]["high"] = 1.1200  # Jauh di atas TP
    rows[2]["low"] = 1.0800   # Jauh di bawah SL
    df_seg = pd.DataFrame(rows)

    trades, _, _ = _simulate_segment(
        df_seg,
        "EURUSD",
        "TieTest",
        StrategyConfig(target_rr=2.0, min_rr=1.5),
        RiskConfig(account_balance=10_000.0, risk_per_trade_pct=0.5),
        mode="main_strategy",
    )
    assert len(trades) >= 1
    assert trades[0].exit_reason == "SL_CONSERVATIVE_TIE"
    assert trades[0].pnl_usd < 0


def test_backtest_has_zero_lookahead_bias():
    """Mengubah harga masa depan pada segmen test TIDAK BOLEH mengubah 1 pun trade pada segmen dev."""
    m15_a = _make_m15_history(800)
    m15_b = m15_a.copy()
    # Ubah ekstrem 20% terakhir data
    m15_b.loc[640:, ["open", "high", "low", "close"]] *= 1.35

    res_a = run_backtest("EURUSD", m15_a, dev_ratio=0.70)
    res_b = run_backtest("EURUSD", m15_b, dev_ratio=0.70)

    assert res_a.dev_metrics.total_trades == res_b.dev_metrics.total_trades
    assert res_a.dev_metrics.net_profit_usd == res_b.dev_metrics.net_profit_usd
