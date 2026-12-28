"""Pengujian otomatis untuk AI Brain Upgrade (pola candlestick lengkap, fakeout/retest, regime, 6 strategi, caching inkremental)."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from backtest import evaluate_strategies_backtest
from chart_methods import (
    analyze_chart_methods,
    clear_chart_methods_cache,
    detect_candlestick_patterns,
    detect_price_action_events,
)
from config import IndicatorConfig, StrategyConfig
from indicators import (
    SupportResistanceLevel,
    SupportResistanceResult,
    clear_indicator_caches,
    compute_indicators,
    summarize_timeframe,
)
from risk_manager import evaluate_trade_risk
from strategies import STRATEGY_NAMES, evaluate_all_strategies, select_best_strategy_for_regime


def _make_df(n: int = 80, drift: float = 0.0) -> pd.DataFrame:
    t0 = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    times = [t0 + timedelta(minutes=15 * i) for i in range(n)]
    close = 1.0900 + np.linspace(0, drift, n) + 0.0002 * np.sin(np.linspace(0, 6 * np.pi, n))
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


def test_detects_morning_star_inside_bar_and_shooting_star_contextually():
    # 1. Morning Star setelah penurunan
    df = _make_df(40, drift=-0.0080)
    df.loc[37, ["open", "high", "low", "close"]] = [1.0840, 1.0842, 1.0815, 1.0818]  # besar turun
    df.loc[38, ["open", "high", "low", "close"]] = [1.0817, 1.0820, 1.0813, 1.0819]  # jeda kecil
    df.loc[39, ["open", "high", "low", "close"]] = [1.0820, 1.0842, 1.0819, 1.0838]  # naik > titik tengah
    ind = compute_indicators(df)
    pats = detect_candlestick_patterns(ind)
    assert any(p.name == "Morning Star" and p.bias == "BULLISH" for p in pats)

    # 2. Inside Bar
    df_ib = _make_df(40, drift=0.0020)
    df_ib.loc[38, ["open", "high", "low", "close"]] = [1.0910, 1.0935, 1.0895, 1.0928]  # mother bar
    df_ib.loc[39, ["open", "high", "low", "close"]] = [1.0915, 1.0925, 1.0905, 1.0920]  # di dalam mother bar
    pats_ib = detect_candlestick_patterns(compute_indicators(df_ib))
    assert any("Inside Bar" in p.name for p in pats_ib)

    # 3. Shooting Star di Resistance setelah reli naik
    df_ss = _make_df(40, drift=0.0080)
    df_ss.loc[39, ["open", "high", "low", "close"]] = [1.0982, 1.1010, 1.0979, 1.0980]
    sr = SupportResistanceResult(
        resistances=[SupportResistanceLevel(1.0990, "resistance", 3, df_ss["timestamp"].iloc[20])],
        nearest_resistance=1.0990,
    )
    pats_ss = detect_candlestick_patterns(compute_indicators(df_ss), sr=sr)
    assert any("Shooting Star" in p.name and p.context_confirmed for p in pats_ss)


def test_detects_false_breakout_up_bull_trap():
    df = _make_df(50, drift=0.0030)
    res_lvl = 1.0935
    df.loc[49, ["open", "high", "low", "close"]] = [1.0928, 1.0948, 1.0922, 1.0925]
    ind = compute_indicators(df)
    sr = SupportResistanceResult(nearest_resistance=res_lvl)
    m = analyze_chart_methods(ind, "M15", sr=sr)
    pa = detect_price_action_events(ind, sr, m.structure)
    assert pa.event_type == "FALSE_BREAKOUT_UP"
    assert pa.bias == "BEARISH"


def test_incremental_indicator_update_matches_full_recomputation():
    clear_indicator_caches()
    df_full = _make_df(100, drift=0.0120)
    # 1. Hitung 99 bar -> masuk cache
    _ = compute_indicators(df_full.iloc[:-1].copy(), IndicatorConfig())
    # 2. Tambah 1 bar baru -> menggunakan jalur inkremental O(1)
    ind_inc = compute_indicators(df_full.copy(), IndicatorConfig())

    # 3. Bandingkan dengan perhitungan penuh dari nol
    clear_indicator_caches()
    ind_fresh = compute_indicators(df_full.copy(), IndicatorConfig())

    for col in ("ema_20", "ema_50", "ema_200", "rsi_14", "macd", "macd_signal", "macd_hist", "atr_14", "efficiency_ratio"):
        assert ind_inc[col].iloc[-1] == pytest.approx(ind_fresh[col].iloc[-1], rel=1e-6, abs=1e-8)


def test_six_strategies_evaluated_independently_and_choppy_forces_wait():
    clear_chart_methods_cache()
    df = _make_df(220, drift=0.0200)
    ind = compute_indicators(df)
    snap = summarize_timeframe(ind, "EURUSD", "M15")
    cm = analyze_chart_methods(ind, "M15", sr=snap.sr)
    votes = evaluate_all_strategies(snap, snap, snap, cm, StrategyConfig())
    assert len(votes) == 6
    assert tuple(v.strategy_key for v in votes) == STRATEGY_NAMES

    # Regime CHOPPY_UNTRADABLE wajib menolak semua strategi -> None (WAIT)
    assert select_best_strategy_for_regime(votes, "CHOPPY_UNTRADABLE") is None


def test_evaluate_strategies_backtest_returns_all_six_strategies():
    df = _make_df(600, drift=0.0150)
    res = evaluate_strategies_backtest("EURUSD", df, dev_ratio=0.70)
    assert set(res.keys()) == set(STRATEGY_NAMES)
    for skey in STRATEGY_NAMES:
        assert "dev" in res[skey] and "test" in res[skey]


def test_risk_manager_rejects_nan_prices_cleanly():
    res = evaluate_trade_risk("EURUSD", "BUY", float("nan"), 1.0800, 1.0950)
    assert res.approved is False
    assert len(res.rejection_reasons) > 0
