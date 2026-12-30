"""Modul analisis teknikal murni berbasis Pandas & NumPy dengan smart caching & update inkremental.

Menghitung:
- EMA 20, EMA 50, EMA 200
- RSI periode 14 (Wilder's smoothing, sesuai standar MT5)
- MACD (12, 26, 9)
- ATR periode 14 (Wilder's smoothing)
- Efficiency Ratio (smoothness tren untuk membedakan trending vs choppy)
- Support & Resistance murni dari swing historis terkonfirmasi (tanpa data masa depan)
- Struktur tren, momentum, volatilitas, serta penjelasan bahasa Indonesia untuk pemula
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import IndicatorConfig, PairSpec, get_pair_spec


INDICATOR_EXPLANATIONS_ID: Dict[str, str] = {
    "EMA 20 / 50 / 200": (
        "Garis rata-rata pergerakan harga eksponensial untuk membaca arah tren. "
        "EMA 20 = tren jangka pendek, EMA 50 = tren menengah, EMA 200 = tren besar. "
        "Harga di atas EMA menandakan kecenderungan naik (bullish), di bawahnya menandakan turun (bearish)."
    ),
    "RSI (14)": (
        "Mengukur kekuatan dan kejenuhan harga dalam skala 0–100. "
        "Di atas 70 = jenuh beli (overbought, rawan koreksi turun); "
        "di bawah 30 = jenuh jual (oversold, rawan memantul naik); sekitar 50 = netral."
    ),
    "MACD (12, 26, 9)": (
        "Mengukur momentum dan potensi perubahan arah tren melalui selisih dua EMA cepat & lambat. "
        "Histogram di atas 0 dan meningkat menandakan momentum naik menguat; di bawah 0 menandakan momentum turun."
    ),
    "ATR (14)": (
        "Mengukur rata-rata rentang pergerakan (volatilitas) harga per candle. "
        "Semakin tinggi ATR, semakin liar pergerakan harga sehingga jarak Stop Loss perlu disesuaikan agar tidak mudah tersentuh noise."
    ),
    "Support & Resistance": (
        "Area harga historis tempat harga sebelumnya sering memantul. "
        "Support = area batas bawah (lantai penahan turun); Resistance = area batas atas (atap penahan naik)."
    ),
    "Spread & Volatilitas": (
        "Spread adalah selisih harga beli (Ask) dan jual (Bid) dari broker — biaya langsung saat membuka posisi. "
        "Spread terlalu lebar dibanding ATR membuat peluang risk/reward menjadi kurang sehat."
    ),
    "Prinsip Penting": (
        "Satu indikator saja TIDAK PERNAH cukup untuk membuka posisi. "
        "Sistem selalu menggabungkan arah tren multi-timeframe (H4 & H1), struktur pasar (HH/HL/BOS/CHoCH), "
        "konfirmasi candlestick kontekstual, momentum (MACD & RSI), volatilitas (ATR), Support/Resistance, dan manajemen risiko."
    ),
}

# Cache terikat (maks 64 entri) berbasis fingerprint candle agar tidak menghitung ulang data identik
_INDICATOR_CACHE: "OrderedDict[Tuple, pd.DataFrame]" = OrderedDict()
_SR_CACHE: "OrderedDict[Tuple, SupportResistanceResult]" = OrderedDict()
_CACHE_MAX_SIZE = 64


def clear_indicator_caches() -> None:
    """Bersihkan cache internal (berguna untuk pengujian)."""
    _INDICATOR_CACHE.clear()
    _SR_CACHE.clear()


def _df_fingerprint(df: pd.DataFrame, cfg_key: Tuple) -> Tuple:
    """Buat fingerprint cepat & aman dari DataFrame OHLCV (tanpa hash seluruh baris lambat)."""
    n = len(df)
    if n == 0:
        return (0, None, None, 0.0, 0.0, 0.0, cfg_key)
    first_ts = df["timestamp"].iloc[0]
    last_ts = df["timestamp"].iloc[-1]
    mid_idx = n // 2
    tail_sum = float(df["close"].iloc[-min(n, 5) :].sum())
    return (
        n,
        first_ts,
        last_ts,
        round(float(df["close"].iloc[mid_idx]), 8),
        round(float(df["high"].iloc[-1]), 8),
        round(float(df["low"].iloc[-1]), 8),
        round(tail_sum, 8),
        cfg_key,
    )


def _cfg_tuple(cfg: IndicatorConfig) -> Tuple:
    return (
        cfg.ema_fast,
        cfg.ema_mid,
        cfg.ema_slow,
        cfg.rsi_period,
        cfg.macd_fast,
        cfg.macd_slow,
        cfg.macd_signal,
        cfg.atr_period,
        cfg.sr_lookback_bars,
        cfg.sr_swing_window,
        cfg.sr_cluster_atr_mult,
    )


def _cache_put(cache: OrderedDict, key: Tuple, value) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > _CACHE_MAX_SIZE:
        cache.popitem(last=False)


@dataclass
class SupportResistanceLevel:
    price: float
    level_type: str  # "support" atau "resistance"
    touches: int
    last_confirmed_timestamp: pd.Timestamp


@dataclass
class SupportResistanceResult:
    supports: List[SupportResistanceLevel] = field(default_factory=list)
    resistances: List[SupportResistanceLevel] = field(default_factory=list)
    nearest_support: Optional[float] = None
    nearest_resistance: Optional[float] = None
    breakout_status: str = "NONE"  # "BREAKOUT_UP", "BREAKOUT_DOWN", "NONE"
    breakout_level: Optional[float] = None


@dataclass
class TrendSnapshot:
    timeframe: str
    close_price: float
    ema_fast: float
    ema_mid: float
    ema_slow: float
    rsi: float
    macd: float
    macd_signal: float
    macd_hist: float
    atr: float
    atr_pips: float
    trend_direction: str  # "BULLISH", "BEARISH", "SIDEWAYS"
    trend_strength: str  # "KUAT", "MODERAT", "LEMAH"
    momentum_state: str  # "BULLISH", "BEARISH", "MELEMAH", "NETRAL"
    rsi_zone: str  # "OVERBOUGHT", "BULLISH", "NETRAL", "BEARISH", "OVERSOLD"
    volatility_regime: str  # "RENDAH", "NORMAL", "TINGGI"
    sr: SupportResistanceResult
    efficiency_ratio: float = 0.5  # 0 (sangat choppy) .. 1 (tren sangat mulus)
    ema_fast_slope: float = 0.0  # Kemiringan EMA 20 (positif = naik, negatif = turun)
    macd_hist_prev: float = 0.0  # Histogram MACD 1 candle sebelumnya (cek akselerasi)
    candle_clv: float = 0.5  # Close Location Value 0..1 (1 = tutup di puncak, 0 = di dasar)


def _wilder_rma(series: pd.Series, period: int) -> pd.Series:
    """Wilder's Moving Average (alpha = 1 / period), sesuai perhitungan RSI/ATR MT5."""
    return series.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def compute_ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=1).mean()


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = _wilder_rma(gain, period)
    avg_loss = _wilder_rma(loss, period)

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = np.where((avg_loss == 0) & (avg_gain > 0), 100.0, rsi)
    rsi = np.where((avg_loss == 0) & (avg_gain == 0), 50.0, rsi)
    return pd.Series(rsi, index=close.index, dtype=float).clip(0.0, 100.0)


def compute_macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> pd.DataFrame:
    ema_fast = compute_ema(close, fast)
    ema_slow = compute_ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = compute_ema(macd_line, signal)
    histogram = macd_line - signal_line
    return pd.DataFrame(
        {"macd": macd_line, "macd_signal": signal_line, "macd_hist": histogram},
        index=close.index,
    )


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return _wilder_rma(tr, period)


def compute_efficiency_ratio(close: pd.Series, period: int = 20) -> pd.Series:
    """Kaufman Efficiency Ratio (0..1): tinggi = tren bersih, rendah = pasar choppy/berombak."""
    direction = (close - close.shift(period)).abs()
    volatility = close.diff().abs().rolling(window=period, min_periods=period).sum()
    er = direction / volatility.replace(0.0, np.nan)
    return er.fillna(0.0).clip(0.0, 1.0)


def _try_incremental_update(
    df: pd.DataFrame, cfg: IndicatorConfig, cfg_k: Tuple
) -> Optional[pd.DataFrame]:
    """Jika hanya bertambah 1 candle baru di akhir DataFrame yang sudah ter-cache,
    perbarui indikator secara inkremental (O(1)) alih-alih menghitung ulang seluruh riwayat.
    """
    n = len(df)
    if n < 35:
        return None
    prev_slice = df.iloc[:-1]
    prev_fp = _df_fingerprint(prev_slice, cfg_k)
    prev_cached = _INDICATOR_CACHE.get(prev_fp)
    if prev_cached is None or len(prev_cached) != n - 1:
        return None

    # Pastikan kolom pembantu untuk update inkremental tersedia
    needed = ("_macd_ema_fast", "_macd_ema_slow", "_rsi_avg_gain", "_rsi_avg_loss")
    if any(c not in prev_cached.columns for c in needed):
        return None

    last_row = df.iloc[-1].to_dict()
    prev = prev_cached.iloc[-1]

    c_new = float(last_row["close"])
    h_new = float(last_row["high"])
    l_new = float(last_row["low"])
    c_prev = float(prev["close"])

    def _step_ema(prev_val: float, val: float, span: int) -> float:
        alpha = 2.0 / (span + 1.0)
        return alpha * val + (1.0 - alpha) * prev_val

    ema20 = _step_ema(float(prev["ema_20"]), c_new, cfg.ema_fast)
    ema50 = _step_ema(float(prev["ema_50"]), c_new, cfg.ema_mid)
    ema200 = _step_ema(float(prev["ema_200"]), c_new, cfg.ema_slow)

    m_fast = _step_ema(float(prev["_macd_ema_fast"]), c_new, cfg.macd_fast)
    m_slow = _step_ema(float(prev["_macd_ema_slow"]), c_new, cfg.macd_slow)
    macd_val = m_fast - m_slow
    macd_sig = _step_ema(float(prev["macd_signal"]), macd_val, cfg.macd_signal)
    macd_hist = macd_val - macd_sig

    alpha_r = 1.0 / cfg.rsi_period
    delta = c_new - c_prev
    g_new = max(delta, 0.0)
    loss_new = max(-delta, 0.0)
    avg_g = alpha_r * g_new + (1.0 - alpha_r) * float(prev["_rsi_avg_gain"])
    avg_l = alpha_r * loss_new + (1.0 - alpha_r) * float(prev["_rsi_avg_loss"])
    if avg_l == 0.0:
        rsi_val = 100.0 if avg_g > 0.0 else 50.0
    else:
        rsi_val = 100.0 - (100.0 / (1.0 + (avg_g / avg_l)))

    alpha_a = 1.0 / cfg.atr_period
    tr_new = max(h_new - l_new, abs(h_new - c_prev), abs(l_new - c_prev))
    atr_val = alpha_a * tr_new + (1.0 - alpha_a) * float(prev["atr_14"])

    # Efficiency ratio untuk bar terakhir (20 bar terakhir saja)
    er_win = 20
    if n > er_win:
        tail_c = df["close"].iloc[-(er_win + 1) :].to_numpy(dtype=float)
        vol_sum = float(np.abs(np.diff(tail_c)).sum())
        er_val = abs(tail_c[-1] - tail_c[0]) / vol_sum if vol_sum > 0 else 0.0
    else:
        er_val = 0.0

    new_row = dict(last_row)
    new_row.update(
        {
            "ema_20": ema20,
            "ema_50": ema50,
            "ema_200": ema200,
            "rsi_14": max(0.0, min(100.0, rsi_val)),
            "macd": macd_val,
            "macd_signal": macd_sig,
            "macd_hist": macd_hist,
            "atr_14": atr_val,
            "volatility_pct": (atr_val / c_new) * 100.0 if c_new > 0 else 0.0,
            "efficiency_ratio": max(0.0, min(1.0, er_val)),
            "_macd_ema_fast": m_fast,
            "_macd_ema_slow": m_slow,
            "_rsi_avg_gain": avg_g,
            "_rsi_avg_loss": avg_l,
        }
    )
    appended = pd.concat([prev_cached, pd.DataFrame([new_row])], ignore_index=True)
    appended.index = df.index
    return appended


def compute_indicators(
    df: pd.DataFrame,
    config: Optional[IndicatorConfig] = None,
    *,
    copy: bool = True,
) -> pd.DataFrame:
    """Tambahkan semua kolom indikator teknikal ke DataFrame OHLCV (dengan caching cerdas & opsi zero-copy)."""
    cfg = config or IndicatorConfig()
    cfg_k = _cfg_tuple(cfg)
    fp = _df_fingerprint(df, cfg_k)

    cached = _INDICATOR_CACHE.get(fp)
    if cached is not None:
        _INDICATOR_CACHE.move_to_end(fp)
        return cached.copy() if copy else cached

    inc = _try_incremental_update(df, cfg, cfg_k)
    if inc is not None:
        _cache_put(_INDICATOR_CACHE, fp, inc)
        return inc.copy() if copy else inc

    out = df.copy()
    close = out["close"]

    out["ema_20"] = compute_ema(close, cfg.ema_fast)
    out["ema_50"] = compute_ema(close, cfg.ema_mid)
    out["ema_200"] = compute_ema(close, cfg.ema_slow)

    # RSI Wilder + simpan state avg_gain/avg_loss untuk update inkremental
    delta = close.diff()
    avg_gain = _wilder_rma(delta.clip(lower=0.0), cfg.rsi_period)
    avg_loss = _wilder_rma((-delta).clip(lower=0.0), cfg.rsi_period)
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = np.where((avg_loss == 0) & (avg_gain > 0), 100.0, rsi)
    rsi = np.where((avg_loss == 0) & (avg_gain == 0), 50.0, rsi)
    out["rsi_14"] = pd.Series(rsi, index=close.index, dtype=float).clip(0.0, 100.0)
    out["_rsi_avg_gain"] = avg_gain
    out["_rsi_avg_loss"] = avg_loss

    m_fast = compute_ema(close, cfg.macd_fast)
    m_slow = compute_ema(close, cfg.macd_slow)
    macd_line = m_fast - m_slow
    macd_sig = compute_ema(macd_line, cfg.macd_signal)
    out["macd"] = macd_line
    out["macd_signal"] = macd_sig
    out["macd_hist"] = macd_line - macd_sig
    out["_macd_ema_fast"] = m_fast
    out["_macd_ema_slow"] = m_slow

    out["atr_14"] = compute_atr(out, cfg.atr_period)
    out["volatility_pct"] = (out["atr_14"] / out["close"]) * 100.0
    out["efficiency_ratio"] = compute_efficiency_ratio(close, period=20)

    _cache_put(_INDICATOR_CACHE, fp, out)
    return out.copy() if copy else out


def _cluster_levels(
    raw_points: List[tuple],
    tolerance: float,
    level_type: str,
) -> List[SupportResistanceLevel]:
    """Gabungkan level swing yang berdekatan ke dalam zona harga yang rapi."""
    if not raw_points:
        return []
    sorted_pts = sorted(raw_points, key=lambda item: item[0])
    clusters: List[List[tuple]] = [[sorted_pts[0]]]

    for price, ts in sorted_pts[1:]:
        cluster_avg = float(np.mean([p[0] for p in clusters[-1]]))
        if abs(price - cluster_avg) <= max(tolerance, 1e-9):
            clusters[-1].append((price, ts))
        else:
            clusters.append([(price, ts)])

    levels = [
        SupportResistanceLevel(
            price=float(np.mean([p[0] for p in cl])),
            level_type=level_type,
            touches=len(cl),
            last_confirmed_timestamp=max(p[1] for p in cl),
        )
        for cl in clusters
    ]
    levels.sort(key=lambda lv: (lv.touches, lv.last_confirmed_timestamp), reverse=True)
    return levels


def detect_support_resistance(
    df_ind: pd.DataFrame,
    config: Optional[IndicatorConfig] = None,
) -> SupportResistanceResult:
    """Deteksi Support & Resistance historis tanpa look-ahead bias (dengan cache fingerprint)."""
    cfg = config or IndicatorConfig()
    if len(df_ind) < (cfg.sr_swing_window * 2 + 5):
        return SupportResistanceResult()

    sr_key = _df_fingerprint(
        df_ind, ("SR", cfg.sr_lookback_bars, cfg.sr_swing_window, cfg.sr_cluster_atr_mult)
    )
    cached_sr = _SR_CACHE.get(sr_key)
    if cached_sr is not None:
        _SR_CACHE.move_to_end(sr_key)
        return cached_sr

    window_df = df_ind.iloc[-cfg.sr_lookback_bars :].reset_index(drop=True)
    n = len(window_df)
    w = cfg.sr_swing_window

    highs = window_df["high"].to_numpy(dtype=float)
    lows = window_df["low"].to_numpy(dtype=float)
    timestamps = window_df["timestamp"].to_numpy()

    swing_highs: List[tuple] = []
    swing_lows: List[tuple] = []

    win_size = 2 * w + 1
    if n > win_size:
        # Deteksi swing historis terkonfirmasi secara vektor (tanpa loop Python per bar, 0 look-ahead)
        hi_win = np.lib.stride_tricks.sliding_window_view(highs[:-1], win_size)
        lo_win = np.lib.stride_tricks.sliding_window_view(lows[:-1], win_size)
        center_h = highs[w : n - w - 1]
        center_l = lows[w : n - w - 1]
        is_sh = (center_h == hi_win.max(axis=1)) & (center_h > highs[w - 1 : n - w - 2]) & (center_h >= highs[w + 1 : n - w])
        is_sl = (center_l == lo_win.min(axis=1)) & (center_l < lows[w - 1 : n - w - 2]) & (center_l <= lows[w + 1 : n - w])

        for idx in np.flatnonzero(is_sh):
            pos = int(idx) + w
            swing_highs.append((float(highs[pos]), pd.Timestamp(timestamps[pos])))
        for idx in np.flatnonzero(is_sl):
            pos = int(idx) + w
            swing_lows.append((float(lows[pos]), pd.Timestamp(timestamps[pos])))

    atr_val = (
        float(window_df["atr_14"].dropna().iloc[-1])
        if ("atr_14" in window_df.columns and window_df["atr_14"].notna().any())
        else 0.0
    )
    last_close = float(window_df["close"].iloc[-1])
    prev_close = float(window_df["close"].iloc[-2])
    tolerance = atr_val * cfg.sr_cluster_atr_mult if atr_val > 0 else last_close * 0.001

    all_res = _cluster_levels(swing_highs, tolerance, "resistance")
    all_sup = _cluster_levels(swing_lows, tolerance, "support")

    supports = sorted(
        [lv for lv in (all_sup + all_res) if lv.price < last_close],
        key=lambda lv: lv.price,
        reverse=True,
    )[:5]
    resistances = sorted(
        [lv for lv in (all_res + all_sup) if lv.price > last_close],
        key=lambda lv: lv.price,
    )[:5]

    for lv in supports:
        lv.level_type = "support"
    for lv in resistances:
        lv.level_type = "resistance"

    nearest_support = supports[0].price if supports else None
    nearest_resistance = resistances[0].price if resistances else None

    breakout_status = "NONE"
    breakout_level: Optional[float] = None
    for lv in all_res:
        if prev_close <= lv.price < last_close:
            breakout_status = "BREAKOUT_UP"
            breakout_level = lv.price
            break
    if breakout_status == "NONE":
        for lv in all_sup:
            if prev_close >= lv.price > last_close:
                breakout_status = "BREAKOUT_DOWN"
                breakout_level = lv.price
                break

    result = SupportResistanceResult(
        supports=supports,
        resistances=resistances,
        nearest_support=nearest_support,
        nearest_resistance=nearest_resistance,
        breakout_status=breakout_status,
        breakout_level=breakout_level,
    )
    _cache_put(_SR_CACHE, sr_key, result)
    return result


def summarize_timeframe(
    df_ind: pd.DataFrame,
    pair: str,
    timeframe: str,
    config: Optional[IndicatorConfig] = None,
) -> TrendSnapshot:
    """Ringkas kondisi tren, momentum, RSI, volatilitas, efficiency ratio, dan S/R pada 1 timeframe."""
    cfg = config or IndicatorConfig()
    spec: PairSpec = get_pair_spec(pair)
    last = df_ind.iloc[-1]
    prev = df_ind.iloc[-2] if len(df_ind) >= 2 else last

    close_p = float(last["close"])
    ema_fast = float(last["ema_20"])
    ema_mid = float(last["ema_50"])
    ema_slow = float(last["ema_200"])
    rsi = float(last["rsi_14"]) if pd.notna(last["rsi_14"]) else 50.0
    macd = float(last["macd"]) if pd.notna(last["macd"]) else 0.0
    macd_sig = float(last["macd_signal"]) if pd.notna(last["macd_signal"]) else 0.0
    macd_hist = float(last["macd_hist"]) if pd.notna(last["macd_hist"]) else 0.0
    prev_hist = float(prev["macd_hist"]) if pd.notna(prev["macd_hist"]) else macd_hist
    atr = float(last["atr_14"]) if pd.notna(last["atr_14"]) else 0.0
    atr_pips = atr / spec.pip_size if spec.pip_size > 0 else 0.0
    er_val = (
        float(last["efficiency_ratio"])
        if ("efficiency_ratio" in df_ind.columns and pd.notna(last["efficiency_ratio"]))
        else 0.5
    )

    if close_p > ema_slow and ema_fast > ema_mid > ema_slow:
        trend_direction = "BULLISH"
        trend_strength = "KUAT" if close_p > ema_fast else "MODERAT"
    elif close_p < ema_slow and ema_fast < ema_mid < ema_slow:
        trend_direction = "BEARISH"
        trend_strength = "KUAT" if close_p < ema_fast else "MODERAT"
    elif close_p > ema_mid and ema_fast > ema_mid:
        trend_direction = "BULLISH"
        trend_strength = "MODERAT"
    elif close_p < ema_mid and ema_fast < ema_mid:
        trend_direction = "BEARISH"
        trend_strength = "MODERAT"
    else:
        trend_direction = "SIDEWAYS"
        trend_strength = "LEMAH"

    if macd > macd_sig and macd_hist >= prev_hist:
        momentum_state = "BULLISH"
    elif macd < macd_sig and macd_hist <= prev_hist:
        momentum_state = "BEARISH"
    elif abs(macd_hist) < abs(prev_hist):
        momentum_state = "MELEMAH"
    else:
        momentum_state = "NETRAL"

    if rsi >= 70.0:
        rsi_zone = "OVERBOUGHT"
    elif rsi <= 30.0:
        rsi_zone = "OVERSOLD"
    elif rsi >= 55.0:
        rsi_zone = "BULLISH"
    elif rsi <= 45.0:
        rsi_zone = "BEARISH"
    else:
        rsi_zone = "NETRAL"

    atr_median = (
        float(df_ind["atr_14"].dropna().tail(100).median())
        if df_ind["atr_14"].notna().any()
        else atr
    )
    if atr_median > 0 and atr > atr_median * 1.4:
        volatility_regime = "TINGGI"
    elif atr_median > 0 and atr < atr_median * 0.65:
        volatility_regime = "RENDAH"
    else:
        volatility_regime = "NORMAL"

    sr = detect_support_resistance(df_ind, cfg)

    # Kemiringan EMA 20 (3 bar terakhir) & Close Location Value (kualitas penutupan candle)
    ema_prev3 = float(df_ind["ema_20"].iloc[-4]) if len(df_ind) >= 4 and pd.notna(df_ind["ema_20"].iloc[-4]) else ema_fast
    ema_fast_slope = (ema_fast - ema_prev3) / atr if atr > 0 else 0.0
    hi_last = float(last["high"])
    lo_last = float(last["low"])
    rng_last = hi_last - lo_last
    candle_clv = ((close_p - lo_last) / rng_last) if rng_last > 1e-12 else 0.5

    return TrendSnapshot(
        timeframe=timeframe,
        close_price=close_p,
        ema_fast=ema_fast,
        ema_mid=ema_mid,
        ema_slow=ema_slow,
        rsi=round(rsi, 2),
        macd=macd,
        macd_signal=macd_sig,
        macd_hist=macd_hist,
        atr=atr,
        atr_pips=round(atr_pips, 2),
        trend_direction=trend_direction,
        trend_strength=trend_strength,
        momentum_state=momentum_state,
        rsi_zone=rsi_zone,
        volatility_regime=volatility_regime,
        sr=sr,
        efficiency_ratio=round(er_val, 3),
        ema_fast_slope=round(ema_fast_slope, 3),
        macd_hist_prev=prev_hist,
        candle_clv=round(candle_clv, 3),
    )
