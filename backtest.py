"""Modul Backtesting Kronologis tanpa Look-Ahead Bias.

Fitur:
- Menguji strategi secara kronologis bar-demi-bar.
- Memisahkan data Pengembangan (In-Sample) dan Pengujian (Out-of-Sample).
- Menyelaraskan data H4 & H1 ke M15 hanya dari candle HTF yang SUDAH DITUTUP
  (merge_asof backward berdasarkan waktu penutupan bar HTF -> bebas data leakage).
- Eksekusi realistis: sinyal pada penutupan bar ke-i dieksekusi pada open bar ke-(i+1),
  memperhitungkan spread, komisi, dan slippage.
- Penanganan konservatif: jika Stop Loss dan Take Profit keduanya tersentuh pada candle
  yang sama, sistem SELALU menganggap Stop Loss terkena lebih dulu.
- Membandingkan strategi utama dengan baseline (Buy & Hold dan EMA Crossover sederhana).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config import (
    TIMEFRAME_MINUTES,
    IndicatorConfig,
    RiskConfig,
    StrategyConfig,
    get_pair_spec,
)
from data_feed import resample_ohlcv_strict
from indicators import compute_indicators
from risk_manager import calculate_pip_value_per_lot, evaluate_trade_risk
from strategies import STRATEGY_LABELS_ID, STRATEGY_NAMES


@dataclass
class BacktestTrade:
    trade_no: int
    segment: str  # "development" atau "testing"
    direction: str
    signal_time: pd.Timestamp
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    stop_loss: float
    take_profit: float
    exit_price: float
    exit_reason: str  # "TP", "SL", "SL_CONSERVATIVE_TIE", "END_OF_PERIOD"
    lot_size: float
    pnl_usd: float
    r_multiple: float
    total_cost_usd: float
    equity_after: float


@dataclass
class BacktestMetrics:
    segment_name: str
    start_time: str
    end_time: str
    total_bars: int
    total_trades: int
    wins: int
    losses: int
    win_rate_pct: float
    expectancy_usd: float
    expectancy_r: float
    profit_factor: float
    max_drawdown_usd: float
    max_drawdown_pct: float
    net_profit_usd: float
    total_return_pct: float
    final_equity: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BacktestComparison:
    pair: str
    source_name: str
    dev_ratio: float
    dev_metrics: BacktestMetrics
    test_metrics: BacktestMetrics
    baseline_buy_hold_return_pct: float
    baseline_ema_cross_metrics: BacktestMetrics
    trades_dev: List[BacktestTrade] = field(default_factory=list)
    trades_test: List[BacktestTrade] = field(default_factory=list)
    equity_curve_dev: pd.DataFrame = field(default_factory=pd.DataFrame)
    equity_curve_test: pd.DataFrame = field(default_factory=pd.DataFrame)
    config_summary: Dict[str, Any] = field(default_factory=dict)
    strategy_breakdown: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    regime_breakdown: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    processing_ms: float = 0.0


def _align_htf_closed_features(
    m15_ind: pd.DataFrame,
    htf_ind: pd.DataFrame,
    htf_name: str,
    prefix: str,
) -> pd.DataFrame:
    """Selaraskan fitur HTF ke M15 hanya saat candle HTF sudah SELESAI (zero look-ahead)."""
    m15_min = TIMEFRAME_MINUTES["M15"]
    htf_min = TIMEFRAME_MINUTES[htf_name]

    left = m15_ind[["timestamp"]].copy()
    left["m15_close_time"] = left["timestamp"] + timedelta(minutes=m15_min)

    right = htf_ind[["timestamp", "close", "ema_20", "ema_50", "ema_200"]].copy()
    right["htf_close_time"] = right["timestamp"] + timedelta(minutes=htf_min)
    right[f"{prefix}_trend"] = np.where(
        (right["close"] > right["ema_200"]) & (right["ema_20"] > right["ema_50"]),
        "BULLISH",
        np.where(
            (right["close"] < right["ema_200"]) & (right["ema_20"] < right["ema_50"]),
            "BEARISH",
            "SIDEWAYS",
        ),
    )

    merged = pd.merge_asof(
        left.sort_values("m15_close_time"),
        right[["htf_close_time", f"{prefix}_trend"]].sort_values("htf_close_time"),
        left_on="m15_close_time",
        right_on="htf_close_time",
        direction="backward",
    )
    return merged[[f"{prefix}_trend"]].fillna("SIDEWAYS")


def _compute_metrics(
    segment_name: str,
    df_seg: pd.DataFrame,
    trades: List[BacktestTrade],
    equity_curve: pd.DataFrame,
    initial_balance: float,
) -> BacktestMetrics:
    start_s = str(df_seg["timestamp"].iloc[0]) if len(df_seg) else "-"
    end_s = str(df_seg["timestamp"].iloc[-1]) if len(df_seg) else "-"

    if not trades:
        return BacktestMetrics(
            segment_name=segment_name,
            start_time=start_s,
            end_time=end_s,
            total_bars=len(df_seg),
            total_trades=0,
            wins=0,
            losses=0,
            win_rate_pct=0.0,
            expectancy_usd=0.0,
            expectancy_r=0.0,
            profit_factor=0.0,
            max_drawdown_usd=0.0,
            max_drawdown_pct=0.0,
            net_profit_usd=0.0,
            total_return_pct=0.0,
            final_equity=round(initial_balance, 2),
        )

    pnls = np.array([t.pnl_usd for t in trades], dtype=float)
    rs = np.array([t.r_multiple for t in trades], dtype=float)
    wins = int((pnls > 0).sum())
    losses = int((pnls <= 0).sum())
    gross_profit = float(pnls[pnls > 0].sum())
    gross_loss = abs(float(pnls[pnls < 0].sum()))

    if gross_loss > 0:
        pf = gross_profit / gross_loss
    else:
        pf = 99.99 if gross_profit > 0 else 0.0

    eq_vals = equity_curve["equity"].to_numpy(dtype=float) if len(equity_curve) else np.array([initial_balance])
    peaks = np.maximum.accumulate(eq_vals)
    dd_usd_arr = peaks - eq_vals
    dd_pct_arr = np.where(peaks > 0, (dd_usd_arr / peaks) * 100.0, 0.0)

    final_eq = float(eq_vals[-1])
    net_profit = final_eq - initial_balance
    return BacktestMetrics(
        segment_name=segment_name,
        start_time=start_s,
        end_time=end_s,
        total_bars=len(df_seg),
        total_trades=len(trades),
        wins=wins,
        losses=losses,
        win_rate_pct=round((wins / len(trades)) * 100.0, 2),
        expectancy_usd=round(float(pnls.mean()), 2),
        expectancy_r=round(float(rs.mean()), 3),
        profit_factor=round(pf, 2),
        max_drawdown_usd=round(float(dd_usd_arr.max()), 2),
        max_drawdown_pct=round(float(dd_pct_arr.max()), 2),
        net_profit_usd=round(net_profit, 2),
        total_return_pct=round((net_profit / initial_balance) * 100.0, 2) if initial_balance > 0 else 0.0,
        final_equity=round(final_eq, 2),
    )


def _simulate_segment(
    df_seg: pd.DataFrame,
    pair: str,
    segment_name: str,
    strat_cfg: StrategyConfig,
    risk_cfg: RiskConfig,
    *,
    mode: str = "main_strategy",  # "main_strategy" atau "baseline_ema_cross"
) -> tuple[List[BacktestTrade], pd.DataFrame, BacktestMetrics]:
    """Simulasi kronologis 1 segmen berbasis array NumPy cepat (spread, komisi, slippage, dan SL konservatif)."""
    spec = get_pair_spec(pair)
    equity = float(risk_cfg.account_balance)
    trades: List[BacktestTrade] = []
    eq_rows: List[Dict[str, Any]] = []

    spread_pips_default = spec.default_spread_pips
    slippage_price = risk_cfg.slippage_pips * spec.pip_size
    min_sl_price = spec.min_sl_pips * spec.pip_size

    n = len(df_seg)
    if n < 3:
        eq_df = pd.DataFrame(eq_rows)
        return trades, eq_df, _compute_metrics(segment_name, df_seg, trades, eq_df, risk_cfg.account_balance)

    # Pra-ekstrak seluruh kolom ke array 1D NumPy agar simulasi ~10x lebih cepat daripada .iloc per bar
    ts_arr = df_seg["timestamp"].tolist()
    open_arr = df_seg["open"].to_numpy(dtype=float)
    high_arr = df_seg["high"].to_numpy(dtype=float)
    low_arr = df_seg["low"].to_numpy(dtype=float)
    close_arr = df_seg["close"].to_numpy(dtype=float)
    ema20_arr = df_seg["ema_20"].to_numpy(dtype=float)
    ema50_arr = df_seg["ema_50"].to_numpy(dtype=float)
    ema200_arr = df_seg["ema_200"].to_numpy(dtype=float)
    rsi_arr = df_seg["rsi_14"].to_numpy(dtype=float)
    macd_arr = df_seg["macd"].to_numpy(dtype=float)
    macds_arr = df_seg["macd_signal"].to_numpy(dtype=float)
    macdh_arr = df_seg["macd_hist"].to_numpy(dtype=float)
    atr_arr = df_seg["atr_14"].to_numpy(dtype=float)
    er_arr = (
        df_seg["efficiency_ratio"].to_numpy(dtype=float)
        if "efficiency_ratio" in df_seg.columns
        else np.full(n, 0.35, dtype=float)
    )
    h1_arr = df_seg["h1_trend"].astype(str).tolist() if "h1_trend" in df_seg.columns else ["SIDEWAYS"] * n
    h4_arr = df_seg["h4_trend"].astype(str).tolist() if "h4_trend" in df_seg.columns else ["SIDEWAYS"] * n
    has_spread = "spread" in df_seg.columns
    spread_arr = df_seg["spread"].to_numpy(dtype=float) if has_spread else np.full(n, np.nan, dtype=float)

    i = 1  # Mulai dari bar 1 agar prev bar tersedia
    trade_no = 0

    while i < n - 1:
        eq_rows.append({"timestamp": ts_arr[i], "equity": round(equity, 2)})

        atr = float(atr_arr[i])
        rsi = float(rsi_arr[i])
        macd_hist = float(macdh_arr[i])
        if not np.isfinite(atr) or atr <= 0 or not np.isfinite(rsi) or not np.isfinite(macd_hist):
            i += 1
            continue

        signal_dir: Optional[str] = None
        close_p = float(close_arr[i])
        open_p = float(open_arr[i])
        high_p = float(high_arr[i])
        low_p = float(low_arr[i])
        ema20 = float(ema20_arr[i])
        ema50 = float(ema50_arr[i])
        ema200 = float(ema200_arr[i])
        macd = float(macd_arr[i])
        macd_sig = float(macds_arr[i])
        prev_hist = float(macdh_arr[i - 1]) if np.isfinite(macdh_arr[i - 1]) else macd_hist
        er_val = float(er_arr[i]) if np.isfinite(er_arr[i]) else 0.35
        h4_t = h4_arr[i]
        h1_t = h1_arr[i]

        if mode == "main_strategy":
            dist_ok = abs(close_p - ema20) <= atr * strat_cfg.pullback_ema_atr_mult * 1.5
            not_choppy = er_val >= 0.12

            # Kualitas penutupan candle (CLV), kemiringan EMA 20, & momentum MACD sehat
            rng_i = high_p - low_p
            clv = ((close_p - low_p) / rng_i) if rng_i > 1e-12 else 0.5
            ema20_prev3 = float(ema20_arr[max(0, i - 3)])
            ema_slope_up = ema20 >= ema20_prev3
            ema_slope_dn = ema20 <= ema20_prev3
            macd_not_fading_up = macd_hist >= prev_hist * 0.85
            macd_not_fading_dn = macd_hist <= prev_hist * 0.85

            # Filter penolakan candle berlawanan (Engulfing & Liquidity Sweep) + Anti-Exhaustion
            o_prev, c_prev = float(open_arr[i - 1]), float(close_arr[i - 1])
            bear_engulf = c_prev > o_prev and close_p < open_p and open_p >= c_prev and close_p <= o_prev
            bull_engulf = c_prev < o_prev and close_p > open_p and open_p <= c_prev and close_p >= o_prev

            prior_hi = float(high_arr[max(0, i - 12) : i].max()) if i >= 4 else high_p
            prior_lo = float(low_arr[max(0, i - 12) : i].min()) if i >= 4 else low_p
            up_wick = high_p - max(open_p, close_p)
            lo_wick = min(open_p, close_p) - low_p
            sweep_high = rng_i > 1e-12 and high_p > prior_hi + 0.12 * atr and close_p < prior_hi and up_wick >= 0.38 * rng_i
            sweep_low = rng_i > 1e-12 and low_p < prior_lo - 0.12 * atr and close_p > prior_lo and lo_wick >= 0.38 * rng_i

            bull_exhaust = i >= 4 and (close_p - ema50) > 2.2 * atr and bool(np.all(close_arr[i - 3 : i + 1] > open_arr[i - 3 : i + 1]))
            bear_exhaust = i >= 4 and (ema50 - close_p) > 2.2 * atr and bool(np.all(close_arr[i - 3 : i + 1] < open_arr[i - 3 : i + 1]))

            if (
                not_choppy
                and not bear_engulf
                and not sweep_high
                and not bull_exhaust
                and clv >= 0.40
                and ema_slope_up
                and macd_not_fading_up
                and h4_t == "BULLISH"
                and h1_t == "BULLISH"
                and close_p > ema200
                and close_p >= ema50
                and ema20 >= ema50
                and dist_ok
                and strat_cfg.rsi_buy_min <= rsi <= strat_cfg.rsi_buy_max
                and macd > macd_sig
                and macd_hist > 0
            ):
                signal_dir = "BUY"
            elif (
                not_choppy
                and not bull_engulf
                and not sweep_low
                and not bear_exhaust
                and clv <= 0.60
                and ema_slope_dn
                and macd_not_fading_dn
                and h4_t == "BEARISH"
                and h1_t == "BEARISH"
                and close_p < ema200
                and close_p <= ema50
                and ema20 <= ema50
                and dist_ok
                and strat_cfg.rsi_sell_min <= rsi <= strat_cfg.rsi_sell_max
                and macd < macd_sig
                and macd_hist < 0
            ):
                signal_dir = "SELL"
        elif mode == "trend_following":
            if h4_t == "BULLISH" and h1_t == "BULLISH" and close_p > ema200 and ema20 > ema50 and 45 <= rsi <= 68:
                signal_dir = "BUY"
            elif h4_t == "BEARISH" and h1_t == "BEARISH" and close_p < ema200 and ema20 < ema50 and 32 <= rsi <= 55:
                signal_dir = "SELL"
        elif mode == "pullback_trend":
            dist_ema = abs(close_p - ema20)
            if h4_t == "BULLISH" and h1_t == "BULLISH" and dist_ema <= 0.7 * atr and close_p > open_p and 42 <= rsi <= 62:
                signal_dir = "BUY"
            elif h4_t == "BEARISH" and h1_t == "BEARISH" and dist_ema <= 0.7 * atr and close_p < open_p and 38 <= rsi <= 58:
                signal_dir = "SELL"
        elif mode == "momentum_rsi_macd":
            if h1_t == "BULLISH" and macd > macd_sig and macd_hist > prev_hist and 52 <= rsi <= 68:
                signal_dir = "BUY"
            elif h1_t == "BEARISH" and macd < macd_sig and macd_hist < prev_hist and 32 <= rsi <= 48:
                signal_dir = "SELL"
        elif mode == "breakout_retest":
            win_hi = float(high_arr[max(0, i - 20) : i].max())
            win_lo = float(low_arr[max(0, i - 20) : i].min())
            if close_p > win_hi and h1_t != "BEARISH" and macd_hist > 0:
                signal_dir = "BUY"
            elif close_p < win_lo and h1_t != "BULLISH" and macd_hist < 0:
                signal_dir = "SELL"
        elif mode == "sr_price_action":
            o_p, c_p = float(open_arr[i - 1]), float(close_arr[i - 1])
            bull_eng = c_p < o_p and close_p > open_p and open_p <= c_p and close_p >= o_p
            bear_eng = c_p > o_p and close_p < open_p and open_p >= c_p and close_p <= o_p
            if bull_eng and h1_t != "BEARISH" and rsi <= 60:
                signal_dir = "BUY"
            elif bear_eng and h1_t != "BULLISH" and rsi >= 40:
                signal_dir = "SELL"
        elif mode == "range_trading":
            win_hi = float(high_arr[max(0, i - 30) : i].max())
            win_lo = float(low_arr[max(0, i - 30) : i].min())
            rng = win_hi - win_lo
            if er_val < 0.30 and rng >= 2.2 * atr:
                pos_r = (close_p - win_lo) / rng
                if pos_r <= 0.25 and rsi <= 42 and close_p > open_p:
                    signal_dir = "BUY"
                elif pos_r >= 0.75 and rsi >= 58 and close_p < open_p:
                    signal_dir = "SELL"
        else:
            # Baseline pembanding: crossover sederhana EMA 20 & EMA 50
            if ema20_arr[i - 1] <= ema50_arr[i - 1] and ema20 > ema50:
                signal_dir = "BUY"
            elif ema20_arr[i - 1] >= ema50_arr[i - 1] and ema20 < ema50:
                signal_dir = "SELL"

        if signal_dir is None:
            i += 1
            continue

        # Eksekusi realistis pada OPEN candle berikutnya (i + 1) + spread/2 + slippage
        bar_spread_pips = (
            float(spread_arr[i + 1])
            if (has_spread and np.isfinite(spread_arr[i + 1]))
            else spread_pips_default
        )
        half_spread_price = (bar_spread_pips * spec.pip_size) / 2.0
        raw_open = float(open_arr[i + 1])
        sl_dist = max(atr * strat_cfg.sl_atr_multiplier, min_sl_price)

        if signal_dir == "BUY":
            entry_price = raw_open + half_spread_price + slippage_price
            stop_loss = entry_price - sl_dist
            take_profit = entry_price + sl_dist * strat_cfg.target_rr
        else:
            entry_price = raw_open - half_spread_price - slippage_price
            stop_loss = entry_price + sl_dist
            take_profit = entry_price - sl_dist * strat_cfg.target_rr

        dyn_risk_cfg = RiskConfig(
            account_balance=max(equity, 1.0),
            account_currency=risk_cfg.account_currency,
            account_type=risk_cfg.account_type,
            risk_per_trade_pct=risk_cfg.risk_per_trade_pct,
            max_daily_risk_pct=risk_cfg.max_daily_risk_pct,
            max_open_positions=risk_cfg.max_open_positions,
            target_rr=strat_cfg.target_rr,
            min_rr=strat_cfg.min_rr,
            commission_per_lot_usd=risk_cfg.commission_per_lot_usd,
            slippage_pips=risk_cfg.slippage_pips,
        )
        risk_eval = evaluate_trade_risk(
            spec.symbol,
            signal_dir,
            entry_price,
            stop_loss,
            take_profit,
            dyn_risk_cfg,
            spread_pips=bar_spread_pips,
        )
        if not risk_eval.approved or risk_eval.recommended_lot <= 0:
            i += 1
            continue

        lot = risk_eval.recommended_lot
        pip_val = calculate_pip_value_per_lot(
            spec.symbol,
            entry_price,
            risk_cfg.account_currency,
            risk_cfg.account_type,
        )
        commission_usd = risk_cfg.commission_per_lot_usd * lot

        # Telusuri candle demi candle dengan array NumPy cepat mulai bar entry (i + 1)
        exit_idx = n - 1
        exit_price = float(close_arr[-1])
        exit_reason = "END_OF_PERIOD"

        if signal_dir == "BUY":
            for j in range(i + 1, n):
                hit_sl = low_arr[j] <= stop_loss
                hit_tp = high_arr[j] >= take_profit
                if hit_sl and hit_tp:
                    exit_idx = j
                    exit_price = stop_loss - slippage_price
                    exit_reason = "SL_CONSERVATIVE_TIE"
                    break
                if hit_sl:
                    exit_idx = j
                    exit_price = stop_loss - slippage_price
                    exit_reason = "SL"
                    break
                if hit_tp:
                    exit_idx = j
                    exit_price = take_profit
                    exit_reason = "TP"
                    break
        else:
            for j in range(i + 1, n):
                hit_sl = high_arr[j] >= stop_loss
                hit_tp = low_arr[j] <= take_profit
                if hit_sl and hit_tp:
                    exit_idx = j
                    exit_price = stop_loss + slippage_price
                    exit_reason = "SL_CONSERVATIVE_TIE"
                    break
                if hit_sl:
                    exit_idx = j
                    exit_price = stop_loss + slippage_price
                    exit_reason = "SL"
                    break
                if hit_tp:
                    exit_idx = j
                    exit_price = take_profit
                    exit_reason = "TP"
                    break

        price_diff = (exit_price - entry_price) if signal_dir == "BUY" else (entry_price - exit_price)
        pips_gained = price_diff / spec.pip_size
        exit_spread_cost = (bar_spread_pips / 2.0) * pip_val * lot
        total_cost = (bar_spread_pips + risk_cfg.slippage_pips) * pip_val * lot + commission_usd
        pnl_usd = (pips_gained * pip_val * lot) - exit_spread_cost - commission_usd
        r_mult = price_diff / sl_dist if sl_dist > 0 else 0.0

        equity += pnl_usd
        trade_no += 1
        trades.append(
            BacktestTrade(
                trade_no=trade_no,
                segment=segment_name,
                direction=signal_dir,
                signal_time=ts_arr[i],
                entry_time=ts_arr[i + 1],
                exit_time=ts_arr[exit_idx],
                entry_price=round(entry_price, spec.digits),
                stop_loss=round(stop_loss, spec.digits),
                take_profit=round(take_profit, spec.digits),
                exit_price=round(exit_price, spec.digits),
                exit_reason=exit_reason,
                lot_size=lot,
                pnl_usd=round(pnl_usd, 2),
                r_multiple=round(r_mult, 3),
                total_cost_usd=round(total_cost, 2),
                equity_after=round(equity, 2),
            )
        )
        eq_rows.append({"timestamp": ts_arr[exit_idx], "equity": round(equity, 2)})
        # Lanjutkan setelah posisi ditutup (tidak overlap 1 pair)
        i = exit_idx + 1

    if n > 0:
        eq_rows.append({"timestamp": ts_arr[-1], "equity": round(equity, 2)})

    eq_df = pd.DataFrame(eq_rows).drop_duplicates(subset=["timestamp"], keep="last")
    metrics = _compute_metrics(segment_name, df_seg, trades, eq_df, risk_cfg.account_balance)
    return trades, eq_df, metrics


def _summarize_regime_performance(
    df_seg: pd.DataFrame, trades: List[BacktestTrade]
) -> Dict[str, Dict[str, Any]]:
    """Evaluasi performa transaksi terpisah menurut kondisi market (Trending vs Sideways/Choppy)."""
    if not trades:
        return {}
    ts_to_er = dict(zip(df_seg["timestamp"], df_seg["efficiency_ratio"])) if "efficiency_ratio" in df_seg.columns else {}
    ts_to_h1 = dict(zip(df_seg["timestamp"], df_seg["h1_trend"])) if "h1_trend" in df_seg.columns else {}

    buckets: Dict[str, List[BacktestTrade]] = {}
    for t in trades:
        er = float(ts_to_er.get(t.signal_time, 0.3))
        h1_t = str(ts_to_h1.get(t.signal_time, "SIDEWAYS"))
        if er >= 0.25 and h1_t in ("BULLISH", "BEARISH"):
            reg = f"TRENDING_{h1_t}"
        else:
            reg = "SIDEWAYS_OR_CHOPPY"
        buckets.setdefault(reg, []).append(t)

    summary: Dict[str, Dict[str, Any]] = {}
    for reg, b_trades in buckets.items():
        pnls = np.array([x.pnl_usd for x in b_trades], dtype=float)
        rs = np.array([x.r_multiple for x in b_trades], dtype=float)
        wins = int((pnls > 0).sum())
        gp = float(pnls[pnls > 0].sum())
        gl = abs(float(pnls[pnls < 0].sum()))
        summary[reg] = {
            "trades": len(b_trades),
            "win_rate_pct": round(wins / len(b_trades) * 100.0, 2),
            "expectancy_r": round(float(rs.mean()), 3),
            "profit_factor": round(gp / gl, 2) if gl > 0 else (99.99 if gp > 0 else 0.0),
            "net_pnl_usd": round(float(pnls.sum()), 2),
        }
    return summary


def evaluate_strategies_backtest(
    pair: str,
    m15_df: pd.DataFrame,
    *,
    h1_df: Optional[pd.DataFrame] = None,
    h4_df: Optional[pd.DataFrame] = None,
    dev_ratio: float = 0.70,
    indicator_cfg: Optional[IndicatorConfig] = None,
    strategy_cfg: Optional[StrategyConfig] = None,
    risk_cfg: Optional[RiskConfig] = None,
) -> Dict[str, Dict[str, Any]]:
    """Uji dan bandingkan performa seluruh 6 strategi secara terpisah pada periode Dev & Test."""
    ind_cfg = indicator_cfg or IndicatorConfig()
    strat_cfg = strategy_cfg or StrategyConfig()
    r_cfg = risk_cfg or RiskConfig()
    spec = get_pair_spec(pair)

    base = m15_df.sort_values("timestamp").reset_index(drop=True)
    h1_src = h1_df.sort_values("timestamp").reset_index(drop=True) if (h1_df is not None and len(h1_df) >= 40) else resample_ohlcv_strict(base, "M15", "H1")
    h4_src = h4_df.sort_values("timestamp").reset_index(drop=True) if (h4_df is not None and len(h4_df) >= 20) else resample_ohlcv_strict(base, "M15", "H4")

    m15_ind = compute_indicators(base, ind_cfg)
    h1_ind = compute_indicators(h1_src, ind_cfg)
    h4_ind = compute_indicators(h4_src, ind_cfg)
    m15_ind["h1_trend"] = _align_htf_closed_features(m15_ind, h1_ind, "H1", "h1")["h1_trend"].values
    m15_ind["h4_trend"] = _align_htf_closed_features(m15_ind, h4_ind, "H4", "h4")["h4_trend"].values

    split_idx = int(len(m15_ind) * dev_ratio)
    df_dev = m15_ind.iloc[:split_idx].reset_index(drop=True)
    df_test = m15_ind.iloc[split_idx:].reset_index(drop=True)

    results: Dict[str, Dict[str, Any]] = {}
    for skey in STRATEGY_NAMES:
        _, _, m_dev = _simulate_segment(df_dev, spec.symbol, f"{skey}_dev", strat_cfg, r_cfg, mode=skey)
        _, _, m_test = _simulate_segment(df_test, spec.symbol, f"{skey}_test", strat_cfg, r_cfg, mode=skey)
        results[skey] = {
            "label": STRATEGY_LABELS_ID[skey],
            "dev": m_dev.to_dict(),
            "test": m_test.to_dict(),
        }
    return results


def run_backtest(
    pair: str,
    m15_df: pd.DataFrame,
    *,
    h1_df: Optional[pd.DataFrame] = None,
    h4_df: Optional[pd.DataFrame] = None,
    source_name: str = "CSV Historis",
    dev_ratio: float = 0.70,
    indicator_cfg: Optional[IndicatorConfig] = None,
    strategy_cfg: Optional[StrategyConfig] = None,
    risk_cfg: Optional[RiskConfig] = None,
    include_strategy_breakdown: bool = True,
) -> BacktestComparison:
    """Jalankan backtest kronologis dengan pemisahan data pengembangan & pengujian + baseline."""
    t_start = time.perf_counter()
    if len(m15_df) < 120:
        raise ValueError(
            f"Data M15 terlalu sedikit untuk backtesting kronologis ({len(m15_df)} candle; minimal 120)."
        )
    if not (0.4 <= dev_ratio <= 0.85):
        raise ValueError("dev_ratio harus berada di antara 0.40 dan 0.85.")

    ind_cfg = indicator_cfg or IndicatorConfig()
    strat_cfg = strategy_cfg or StrategyConfig()
    r_cfg = risk_cfg or RiskConfig()
    spec = get_pair_spec(pair)

    base = m15_df.sort_values("timestamp").reset_index(drop=True)
    h1_src = (
        h1_df.sort_values("timestamp").reset_index(drop=True)
        if h1_df is not None and len(h1_df) >= 40
        else resample_ohlcv_strict(base, "M15", "H1")
    )
    h4_src = (
        h4_df.sort_values("timestamp").reset_index(drop=True)
        if h4_df is not None and len(h4_df) >= 20
        else resample_ohlcv_strict(base, "M15", "H4")
    )

    m15_ind = compute_indicators(base, ind_cfg)
    h1_ind = compute_indicators(h1_src, ind_cfg)
    h4_ind = compute_indicators(h4_src, ind_cfg)

    m15_ind["h1_trend"] = _align_htf_closed_features(m15_ind, h1_ind, "H1", "h1")["h1_trend"].values
    m15_ind["h4_trend"] = _align_htf_closed_features(m15_ind, h4_ind, "H4", "h4")["h4_trend"].values

    split_idx = int(len(m15_ind) * dev_ratio)
    df_dev = m15_ind.iloc[:split_idx].reset_index(drop=True)
    df_test = m15_ind.iloc[split_idx:].reset_index(drop=True)

    trades_dev, eq_dev, metrics_dev = _simulate_segment(
        df_dev, spec.symbol, "Pengembangan (In-Sample)", strat_cfg, r_cfg, mode="main_strategy"
    )
    trades_test, eq_test, metrics_test = _simulate_segment(
        df_test, spec.symbol, "Pengujian (Out-of-Sample)", strat_cfg, r_cfg, mode="main_strategy"
    )

    first_close = float(df_test["close"].iloc[0])
    last_close = float(df_test["close"].iloc[-1])
    bh_return_pct = round(((last_close - first_close) / first_close) * 100.0, 2) if first_close > 0 else 0.0

    _, _, baseline_ema_metrics = _simulate_segment(
        df_test, spec.symbol, "Baseline EMA 20/50 Crossover", strat_cfg, r_cfg, mode="baseline_ema_cross"
    )

    strat_breakdown: Dict[str, Dict[str, Any]] = {}
    if include_strategy_breakdown:
        for skey in STRATEGY_NAMES:
            _, _, s_dev = _simulate_segment(df_dev, spec.symbol, f"{skey}_dev", strat_cfg, r_cfg, mode=skey)
            _, _, s_test = _simulate_segment(df_test, spec.symbol, f"{skey}_test", strat_cfg, r_cfg, mode=skey)
            strat_breakdown[skey] = {
                "label": STRATEGY_LABELS_ID[skey],
                "dev_trades": s_dev.total_trades,
                "dev_win_rate": s_dev.win_rate_pct,
                "dev_pf": s_dev.profit_factor,
                "dev_return_pct": s_dev.total_return_pct,
                "test_trades": s_test.total_trades,
                "test_win_rate": s_test.win_rate_pct,
                "test_pf": s_test.profit_factor,
                "test_return_pct": s_test.total_return_pct,
            }

    regime_bd = _summarize_regime_performance(m15_ind, trades_dev + trades_test)
    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

    return BacktestComparison(
        pair=spec.symbol,
        source_name=source_name,
        dev_ratio=dev_ratio,
        dev_metrics=metrics_dev,
        test_metrics=metrics_test,
        baseline_buy_hold_return_pct=bh_return_pct,
        baseline_ema_cross_metrics=baseline_ema_metrics,
        trades_dev=trades_dev,
        trades_test=trades_test,
        equity_curve_dev=eq_dev,
        equity_curve_test=eq_test,
        config_summary={
            "pair": spec.symbol,
            "dev_ratio": dev_ratio,
            "risk_per_trade_pct": r_cfg.risk_per_trade_pct,
            "target_rr": strat_cfg.target_rr,
            "sl_atr_multiplier": strat_cfg.sl_atr_multiplier,
            "slippage_pips": r_cfg.slippage_pips,
            "commission_per_lot_usd": r_cfg.commission_per_lot_usd,
            "conservative_same_bar_sl": True,
            "choppy_regime_filter": True,
        },
        strategy_breakdown=strat_breakdown,
        regime_breakdown=regime_bd,
        processing_ms=elapsed_ms,
    )
