"""Modul Otak Analisis Grafik Kontekstual (Market Structure, Candlestick, Breakout/Retest/Fakeout, & Market Regime).

Upgrade v2 (kompatibel 100% dengan kontrak dashboard yang ada):
1. Pola Candlestick Kontekstual (Engulfing, Pin Bar, Hammer, Shooting Star, Doji,
   Inside Bar, Morning Star, Evening Star) — dievaluasi berdasarkan lokasi Support/Resistance,
   tren sebelumnya, momentum, dan hanya menggunakan candle tertutup.
2. Market Structure: HH/HL, LH/LL, BOS, CHoCH (swing terkonfirmasi bebas look-ahead).
3. Deteksi Breakout valid, False Breakout (Fakeout), Retest, dan Pullback ke zona struktur.
4. Divergensi RSI klasik (Bearish & Bullish Divergence).
5. Klasifikasi Market Regime: TRENDING_BULLISH, TRENDING_BEARISH, SIDEWAYS_RANGE, CHOPPY_UNTRADABLE.
6. Smart caching berbasis fingerprint candle terakhir.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from indicators import SupportResistanceResult, detect_support_resistance


_METHODS_CACHE: "OrderedDict[Tuple, ChartMethodsSummary]" = OrderedDict()
_METHODS_CACHE_MAX = 64


def clear_chart_methods_cache() -> None:
    _METHODS_CACHE.clear()


@dataclass
class ChartPatternSignal:
    name: str
    bias: str  # "BULLISH", "BEARISH", "NETRAL"
    strength: str  # "KUAT", "SEDANG", "LEMAH"
    explanation_id: str
    context_confirmed: bool = False
    location_note: str = ""


@dataclass
class MarketStructureState:
    structure: str  # "UPTREND_HH_HL", "DOWNTREND_LH_LL", "TRANSISI_SIDEWAYS"
    event: str  # "BOS_BULLISH", "BOS_BEARISH", "CHOCH_BEARISH", "CHOCH_BULLISH", "NONE"
    last_swing_high: Optional[float] = None
    last_swing_low: Optional[float] = None
    explanation_id: str = ""


@dataclass
class PriceActionEvent:
    event_type: str  # "BREAKOUT_RETEST_BULL", "BREAKOUT_RETEST_BEAR", "FALSE_BREAKOUT_UP", "FALSE_BREAKOUT_DOWN", "PULLBACK_BULL", "PULLBACK_BEAR", "NONE"
    bias: str  # "BULLISH", "BEARISH", "NETRAL"
    level_price: Optional[float] = None
    explanation_id: str = ""


@dataclass
class MarketRegimeState:
    regime: str  # "TRENDING_BULLISH", "TRENDING_BEARISH", "SIDEWAYS_RANGE", "CHOPPY_UNTRADABLE"
    tradable: bool
    efficiency_ratio: float
    explanation_id: str = ""


@dataclass
class DivergenceState:
    status: str  # "BEARISH_DIVERGENCE", "BULLISH_DIVERGENCE", "NONE"
    explanation_id: str = ""


@dataclass
class ChartMethodsSummary:
    timeframe: str
    patterns: List[ChartPatternSignal] = field(default_factory=list)
    structure: MarketStructureState = field(
        default_factory=lambda: MarketStructureState("TRANSISI_SIDEWAYS", "NONE")
    )
    divergence: DivergenceState = field(
        default_factory=lambda: DivergenceState("NONE", "Tidak terdeteksi divergensi RSI.")
    )
    price_action: PriceActionEvent = field(
        default_factory=lambda: PriceActionEvent("NONE", "NETRAL", None, "Tidak ada event breakout/retest/fakeout aktif.")
    )
    regime: MarketRegimeState = field(
        default_factory=lambda: MarketRegimeState("SIDEWAYS_RANGE", True, 0.3, "")
    )
    early_reversal_warning: str = "NONE"  # "BEARISH_REVERSAL_RISK", "BULLISH_REVERSAL_RISK", "NONE"
    early_reversal_reasons: List[str] = field(default_factory=list)
    composite_bias: str = "NETRAL"  # "BULLISH", "BEARISH", "NETRAL"
    composite_score: int = 0
    summary_id: str = ""


def _near_level(price: float, level: Optional[float], atr: float, mult: float = 0.8) -> bool:
    if level is None or atr <= 0:
        return False
    return abs(price - level) <= atr * mult


def detect_candlestick_patterns(
    df_ind: pd.DataFrame,
    sr: Optional[SupportResistanceResult] = None,
) -> List[ChartPatternSignal]:
    """Deteksi pola candlestick lengkap + evaluasi konteks (lokasi S/R, tren sebelumnya, momentum).

    Hanya menggunakan candle tertutup (df_ind harus sudah dibersihkan dari candle yang belum tutup).
    """
    if len(df_ind) < 6:
        return []

    c0 = df_ind.iloc[-3]  # 2 candle lalu (untuk Morning/Evening Star)
    c1 = df_ind.iloc[-2]  # candle sebelumnya
    c2 = df_ind.iloc[-1]  # candle tertutup terbaru

    o0, h0, l0, cl0 = float(c0["open"]), float(c0["high"]), float(c0["low"]), float(c0["close"])
    o1, h1, l1, cl1 = float(c1["open"]), float(c1["high"]), float(c1["low"]), float(c1["close"])
    o2, h2, l2, cl2 = float(c2["open"]), float(c2["high"]), float(c2["low"]), float(c2["close"])

    body0 = abs(cl0 - o0)
    body1 = abs(cl1 - o1)
    body2 = abs(cl2 - o2)
    range0 = max(h0 - l0, 1e-9)
    range1 = max(h1 - l1, 1e-9)
    range2 = max(h2 - l2, 1e-9)
    upper_wick2 = h2 - max(o2, cl2)
    lower_wick2 = min(o2, cl2) - l2
    atr = (
        float(c2["atr_14"])
        if ("atr_14" in df_ind.columns and pd.notna(c2["atr_14"]) and float(c2["atr_14"]) > 0)
        else range2
    )

    # Konteks tren mikro 5 candle sebelum candle terakhir
    prior_closes = df_ind["close"].iloc[-7:-1].to_numpy(dtype=float)
    prior_slope = float(prior_closes[-1] - prior_closes[0]) if len(prior_closes) >= 2 else 0.0
    prior_down = prior_slope < -0.3 * atr
    prior_up = prior_slope > 0.3 * atr

    near_sup = (
        sr is not None
        and (
            _near_level(l2, sr.nearest_support, atr, 0.9)
            or _near_level(cl2, sr.nearest_support, atr, 0.9)
        )
    )
    near_res = (
        sr is not None
        and (
            _near_level(h2, sr.nearest_resistance, atr, 0.9)
            or _near_level(cl2, sr.nearest_resistance, atr, 0.9)
        )
    )
    ema20_val = float(c2["ema_20"]) if "ema_20" in df_ind.columns and pd.notna(c2["ema_20"]) else cl2
    near_ema20 = abs(cl2 - ema20_val) <= atr * 0.9

    patterns: List[ChartPatternSignal] = []

    # 1. Bullish / Bearish Engulfing
    if cl1 < o1 and cl2 > o2 and o2 <= cl1 and cl2 >= o1 and body2 > body1 * 1.05:
        ctx_ok = near_sup or prior_down or near_ema20
        loc = "di dekat Support/EMA20" if (near_sup or near_ema20) else "di area tengah"
        patterns.append(
            ChartPatternSignal(
                name="Bullish Engulfing",
                bias="BULLISH",
                strength="KUAT" if ctx_ok else "SEDANG",
                explanation_id=f"Candle naik terbaru menelan penuh candle turun sebelumnya ({loc}).",
                context_confirmed=ctx_ok,
                location_note=loc,
            )
        )
    elif cl1 > o1 and cl2 < o2 and o2 >= cl1 and cl2 <= o1 and body2 > body1 * 1.05:
        ctx_ok = near_res or prior_up or near_ema20
        loc = "di dekat Resistance/EMA20" if (near_res or near_ema20) else "di area tengah"
        patterns.append(
            ChartPatternSignal(
                name="Bearish Engulfing",
                bias="BEARISH",
                strength="KUAT" if ctx_ok else "SEDANG",
                explanation_id=f"Candle turun terbaru menelan penuh candle naik sebelumnya ({loc}).",
                context_confirmed=ctx_ok,
                location_note=loc,
            )
        )

    # 2. Morning Star & Evening Star (pola pembalikan 3 candle tertutup)
    mid0 = (o0 + cl0) / 2.0
    if (
        cl0 < o0
        and body0 >= range0 * 0.5
        and body1 <= range0 * 0.35
        and cl2 > o2
        and cl2 > mid0
        and body2 >= range2 * 0.45
    ):
        ctx_ok = prior_down or near_sup
        patterns.append(
            ChartPatternSignal(
                name="Morning Star",
                bias="BULLISH",
                strength="KUAT" if ctx_ok else "SEDANG",
                explanation_id="Pola pembalikan 3 candle (turun besar → jeda kecil → naik melewati titik tengah candle pertama).",
                context_confirmed=ctx_ok,
                location_note="setelah tekanan turun / dekat Support" if ctx_ok else "tanpa tren turun jelas",
            )
        )
    elif (
        cl0 > o0
        and body0 >= range0 * 0.5
        and body1 <= range0 * 0.35
        and cl2 < o2
        and cl2 < mid0
        and body2 >= range2 * 0.45
    ):
        ctx_ok = prior_up or near_res
        patterns.append(
            ChartPatternSignal(
                name="Evening Star",
                bias="BEARISH",
                strength="KUAT" if ctx_ok else "SEDANG",
                explanation_id="Pola pembalikan 3 candle (naik besar → jeda kecil → turun melewati titik tengah candle pertama).",
                context_confirmed=ctx_ok,
                location_note="setelah reli naik / dekat Resistance" if ctx_ok else "tanpa reli naik jelas",
            )
        )

    # 3. Hammer vs Bullish Pin Bar (penolakan bawah) & Shooting Star vs Bearish Pin Bar (penolakan atas)
    if lower_wick2 >= max(body2 * 2.0, range2 * 0.55) and upper_wick2 <= range2 * 0.25:
        if prior_down or near_sup:
            patterns.append(
                ChartPatternSignal(
                    name="Hammer (Rejection Support)",
                    bias="BULLISH",
                    strength="KUAT" if (near_sup and cl2 >= o2) else "SEDANG",
                    explanation_id="Hammer dengan ekor bawah panjang setelah penurunan / di dekat Support — pembeli menolak harga lebih rendah.",
                    context_confirmed=True,
                    location_note="area Support / pasca penurunan",
                )
            )
        else:
            patterns.append(
                ChartPatternSignal(
                    name="Bullish Pin Bar",
                    bias="BULLISH",
                    strength="SEDANG" if near_ema20 else "LEMAH",
                    explanation_id="Pin bar ekor bawah panjang (bukan di dasar tren, butuh konfirmasi lanjutan).",
                    context_confirmed=near_ema20,
                    location_note="dekat EMA 20" if near_ema20 else "tengah rentang",
                )
            )
    elif upper_wick2 >= max(body2 * 2.0, range2 * 0.55) and lower_wick2 <= range2 * 0.25:
        if prior_up or near_res:
            patterns.append(
                ChartPatternSignal(
                    name="Shooting Star (Rejection Resistance)",
                    bias="BEARISH",
                    strength="KUAT" if (near_res and cl2 <= o2) else "SEDANG",
                    explanation_id="Shooting Star ekor atas panjang setelah kenaikan / di dekat Resistance — penjual menolak kenaikan.",
                    context_confirmed=True,
                    location_note="area Resistance / pasca kenaikan",
                )
            )
        else:
            patterns.append(
                ChartPatternSignal(
                    name="Bearish Pin Bar",
                    bias="BEARISH",
                    strength="SEDANG" if near_ema20 else "LEMAH",
                    explanation_id="Pin bar ekor atas panjang (butuh konfirmasi struktur/momentum).",
                    context_confirmed=near_ema20,
                    location_note="dekat EMA 20" if near_ema20 else "tengah rentang",
                )
            )

    # 4. Inside Bar (kompresi volatilitas di dalam rentang mother bar -> potensi breakout)
    if h2 < h1 and l2 > l1 and range1 >= atr * 0.7:
        patterns.append(
            ChartPatternSignal(
                name="Inside Bar (Kompresi)",
                bias="NETRAL",
                strength="SEDANG",
                explanation_id="Candle berada sepenuhnya di dalam rentang candle sebelumnya (konsolidasi singkat sebelum potensi ekspansi/breakout).",
                context_confirmed=near_sup or near_res or near_ema20,
                location_note="zona kunci" if (near_sup or near_res or near_ema20) else "tengah rentang",
            )
        )

    # 5. Strong Momentum Candle
    if body2 >= range2 * 0.70 and range2 >= atr * 1.1:
        if cl2 > o2:
            patterns.append(
                ChartPatternSignal(
                    name="Strong Bullish Momentum Candle",
                    bias="BULLISH",
                    strength="KUAT",
                    explanation_id="Candle naik berbadan penuh dengan volatilitas di atas rata-rata ATR.",
                    context_confirmed=True,
                    location_note="ekspansi momentum naik",
                )
            )
        elif cl2 < o2:
            patterns.append(
                ChartPatternSignal(
                    name="Strong Bearish Momentum Candle",
                    bias="BEARISH",
                    strength="KUAT",
                    explanation_id="Candle turun berbadan penuh dengan tekanan jual di atas rata-rata ATR.",
                    context_confirmed=True,
                    location_note="ekspansi momentum turun",
                )
            )

    # 6. Doji (keraguan / potensi kelelahan bila di S/R)
    if body2 <= range2 * 0.14 and not any(p.name.startswith(("Hammer", "Shooting", "Morning", "Evening")) for p in patterns):
        at_key = near_sup or near_res
        patterns.append(
            ChartPatternSignal(
                name="Doji (Keraguan Pasar)",
                bias="NETRAL",
                strength="SEDANG" if at_key else "LEMAH",
                explanation_id=(
                    "Doji di area Support/Resistance — menandakan kelelahan dorongan, tunggu candle konfirmasi berikutnya."
                    if at_key
                    else "Doji di tengah rentang — pasar ragu-ragu tanpa arah tegas."
                ),
                context_confirmed=at_key,
                location_note="area S/R" if at_key else "tengah rentang",
            )
        )

    return patterns


def detect_market_structure(
    df_ind: pd.DataFrame, swing_window: int = 3, lookback: int = 80
) -> MarketStructureState:
    """Deteksi struktur pasar HH/HL vs LH/LL, BOS, dan CHoCH dari swing historis terkonfirmasi."""
    if len(df_ind) < swing_window * 2 + 10:
        return MarketStructureState(
            "TRANSISI_SIDEWAYS", "NONE", explanation_id="Data belum cukup untuk membaca struktur swing."
        )

    sub = df_ind.iloc[-lookback:].reset_index(drop=True)
    highs = sub["high"].to_numpy(dtype=float)
    lows = sub["low"].to_numpy(dtype=float)
    n = len(sub)
    w = swing_window

    sh_list: List[tuple[int, float]] = []
    sl_list: List[tuple[int, float]] = []
    for i in range(w, n - w - 1):
        if highs[i] == highs[i - w : i + w + 1].max() and highs[i] > highs[i - 1]:
            sh_list.append((i, float(highs[i])))
        if lows[i] == lows[i - w : i + w + 1].min() and lows[i] < lows[i - 1]:
            sl_list.append((i, float(lows[i])))

    if len(sh_list) < 2 or len(sl_list) < 2:
        return MarketStructureState(
            "TRANSISI_SIDEWAYS",
            "NONE",
            last_swing_high=sh_list[-1][1] if sh_list else None,
            last_swing_low=sl_list[-1][1] if sl_list else None,
            explanation_id="Belum cukup titik swing high/low untuk membentuk struktur tren yang tegas.",
        )

    prev_sh, last_sh = sh_list[-2][1], sh_list[-1][1]
    prev_sl, last_sl = sl_list[-2][1], sl_list[-1][1]
    last_close = float(sub["close"].iloc[-1])

    if last_sh > prev_sh and last_sl > prev_sl:
        structure = "UPTREND_HH_HL"
    elif last_sh < prev_sh and last_sl < prev_sl:
        structure = "DOWNTREND_LH_LL"
    else:
        structure = "TRANSISI_SIDEWAYS"

    event = "NONE"
    if structure == "UPTREND_HH_HL":
        if last_close < last_sl:
            event = "CHOCH_BEARISH"
            expl = (
                f"Waspada Change of Character (CHoCH Bearish): struktur naik (HH/HL) "
                f"ditembus ke bawah swing low terakhir ({last_sl:.5f})."
            )
        elif last_close > last_sh:
            event = "BOS_BULLISH"
            expl = f"Break of Structure (BOS Bullish): harga menembus puncak swing ({last_sh:.5f}), tren naik berlanjut."
        else:
            expl = f"Struktur Uptrend (Higher High & Higher Low) terjaga di atas swing low {last_sl:.5f}."
    elif structure == "DOWNTREND_LH_LL":
        if last_close > last_sh:
            event = "CHOCH_BULLISH"
            expl = (
                f"Change of Character (CHoCH Bullish): struktur turun (LH/LL) "
                f"ditembus ke atas swing high terakhir ({last_sh:.5f})."
            )
        elif last_close < last_sl:
            event = "BOS_BEARISH"
            expl = f"Break of Structure (BOS Bearish): harga menembus lembah swing ({last_sl:.5f}), tren turun berlanjut."
        else:
            expl = f"Struktur Downtrend (Lower High & Lower Low) terjaga di bawah swing high {last_sh:.5f}."
    else:
        if last_close > last_sh:
            event = "BOS_BULLISH"
            expl = f"Harga menembus ke atas swing high {last_sh:.5f} dari fase konsolidasi."
        elif last_close < last_sl:
            event = "BOS_BEARISH"
            expl = f"Harga menembus ke bawah swing low {last_sl:.5f} dari fase konsolidasi."
        else:
            expl = f"Struktur harga masih konsolidasi/transisi antara {last_sl:.5f} dan {last_sh:.5f}."

    return MarketStructureState(
        structure=structure,
        event=event,
        last_swing_high=last_sh,
        last_swing_low=last_sl,
        explanation_id=expl,
    )


def detect_price_action_events(
    df_ind: pd.DataFrame,
    sr: SupportResistanceResult,
    structure: MarketStructureState,
) -> PriceActionEvent:
    """Deteksi False Breakout (Fakeout), Breakout + Retest, dan Pullback Struktur."""
    if len(df_ind) < 12:
        return PriceActionEvent("NONE", "NETRAL", None, "Data belum cukup untuk analisis breakout/retest.")

    last = df_ind.iloc[-1]
    prev = df_ind.iloc[-2]
    atr = float(last["atr_14"]) if ("atr_14" in df_ind.columns and pd.notna(last["atr_14"])) else 0.0
    if atr <= 0:
        return PriceActionEvent("NONE", "NETRAL", None, "ATR nol; tidak dapat mengukur jarak breakout/retest.")

    close_n, high_n, low_n, open_n = (
        float(last["close"]),
        float(last["high"]),
        float(last["low"]),
        float(last["open"]),
    )

    # 1. False Breakout (Fakeout): ekor menembus S/R atau swing, tetapi close kembali ke dalam!
    res_ref = sr.nearest_resistance or structure.last_swing_high
    sup_ref = sr.nearest_support or structure.last_swing_low

    if res_ref is not None and high_n > res_ref + 0.1 * atr and close_n < res_ref and open_n < res_ref:
        return PriceActionEvent(
            "FALSE_BREAKOUT_UP",
            "BEARISH",
            res_ref,
            f"False Breakout (Bull Trap) di {res_ref:.5f}: ekor sempat menembus ke atas tetapi candle ditutup balik di bawah Resistance.",
        )
    if sup_ref is not None and low_n < sup_ref - 0.1 * atr and close_n > sup_ref and open_n > sup_ref:
        return PriceActionEvent(
            "FALSE_BREAKOUT_DOWN",
            "BULLISH",
            sup_ref,
            f"False Breakout (Bear Trap) di {sup_ref:.5f}: ekor sempat menembus ke bawah tetapi candle ditutup balik di atas Support.",
        )

    # 2. Breakout + Retest (dalam 2–8 bar terakhir ada close menembus level, lalu bar terbaru menguji & memantul)
    recent = df_ind.iloc[-9:-1]
    if sup_ref is not None:
        # Bekas resistance yang sudah menjadi support di bawah harga
        crossed_up = (recent["close"].shift(1) <= sup_ref) & (recent["close"] > sup_ref)
        if crossed_up.any() and low_n <= sup_ref + 0.35 * atr and close_n > sup_ref and close_n > open_n:
            return PriceActionEvent(
                "BREAKOUT_RETEST_BULL",
                "BULLISH",
                sup_ref,
                f"Breakout & Retest Bullish di {sup_ref:.5f}: harga menembus ke atas, menguji ulang area bekas Resistance, lalu memantul naik.",
            )
    if res_ref is not None:
        crossed_dn = (recent["close"].shift(1) >= res_ref) & (recent["close"] < res_ref)
        if crossed_dn.any() and high_n >= res_ref - 0.35 * atr and close_n < res_ref and close_n < open_n:
            return PriceActionEvent(
                "BREAKOUT_RETEST_BEAR",
                "BEARISH",
                res_ref,
                f"Breakout & Retest Bearish di {res_ref:.5f}: harga menembus ke bawah, menguji ulang bekas Support, lalu tertolak turun.",
            )

    # 3. Pullback Mengikuti Tren ke zona EMA 20–50
    ema20 = float(last["ema_20"])
    ema50 = float(last["ema_50"])
    if (
        structure.structure == "UPTREND_HH_HL"
        and ema20 > ema50
        and low_n <= ema20 + 0.25 * atr
        and low_n >= ema50 - 0.5 * atr
        and close_n > ema20
        and close_n > float(prev["close"])
    ):
        return PriceActionEvent(
            "PULLBACK_BULL",
            "BULLISH",
            ema20,
            f"Pullback Bullish sehat ke zona EMA 20 ({ema20:.5f}) di dalam struktur Uptrend HH/HL.",
        )
    if (
        structure.structure == "DOWNTREND_LH_LL"
        and ema20 < ema50
        and high_n >= ema20 - 0.25 * atr
        and high_n <= ema50 + 0.5 * atr
        and close_n < ema20
        and close_n < float(prev["close"])
    ):
        return PriceActionEvent(
            "PULLBACK_BEAR",
            "BEARISH",
            ema20,
            f"Pullback Bearish sehat ke zona EMA 20 ({ema20:.5f}) di dalam struktur Downtrend LH/LL.",
        )

    return PriceActionEvent("NONE", "NETRAL", None, "Tidak ada event breakout/retest/fakeout/pullback aktif.")


def classify_market_regime(
    df_ind: pd.DataFrame,
    structure: MarketStructureState,
    sr: SupportResistanceResult,
) -> MarketRegimeState:
    """Klasifikasikan kondisi pasar: Trending Bullish/Bearish, Sideways Range, atau Choppy/Untradable."""
    if len(df_ind) < 30:
        return MarketRegimeState("CHOPPY_UNTRADABLE", False, 0.0, "Data belum cukup untuk menilai regime pasar.")

    last = df_ind.iloc[-1]
    close_p = float(last["close"])
    ema20 = float(last["ema_20"])
    ema50 = float(last["ema_50"])
    ema200 = float(last["ema_200"])
    atr = float(last["atr_14"]) if pd.notna(last["atr_14"]) else 0.0
    er = (
        float(last["efficiency_ratio"])
        if ("efficiency_ratio" in df_ind.columns and pd.notna(last["efficiency_ratio"]))
        else 0.3
    )

    # Cek apakah pasar terlalu mati (volatilitas sangat rendah) atau terlalu kacau (EMA kusut + ER sangat kecil)
    atr_med = float(df_ind["atr_14"].dropna().tail(100).median()) if df_ind["atr_14"].notna().any() else atr
    dead_vol = atr <= 0 or (atr_med > 0 and atr < atr_med * 0.40)

    # Hitung seberapa sering harga memotong bolak-balik EMA 20 dalam 15 bar terakhir (indikator choppiness)
    tail15 = df_ind.iloc[-15:]
    above_ema = (tail15["close"] > tail15["ema_20"]).to_numpy(dtype=int)
    whipsaws = int(np.abs(np.diff(above_ema)).sum())

    ema_spread_ratio = abs(ema20 - ema50) / atr if atr > 0 else 0.0

    if dead_vol:
        return MarketRegimeState(
            "CHOPPY_UNTRADABLE",
            False,
            round(er, 3),
            "Volatilitas terlalu rendah/mati (<40% median ATR) — kondisi pasar tidak layak ditradingkan.",
        )

    if whipsaws >= 6 and er < 0.22 and ema_spread_ratio < 0.6:
        return MarketRegimeState(
            "CHOPPY_UNTRADABLE",
            False,
            round(er, 3),
            f"Pasar sangat berombak/choppy ({whipsaws}× bolak-balik EMA 20, Efficiency Ratio {er:.2f}) — rawan whipsaw, sebaiknya WAIT.",
        )

    if close_p > ema200 and ema20 > ema50 and (structure.structure == "UPTREND_HH_HL" or er >= 0.28):
        return MarketRegimeState(
            "TRENDING_BULLISH",
            True,
            round(er, 3),
            f"Regime TRENDING BULLISH (ER={er:.2f}, struktur {structure.structure}, harga di atas EMA 200).",
        )

    if close_p < ema200 and ema20 < ema50 and (structure.structure == "DOWNTREND_LH_LL" or er >= 0.28):
        return MarketRegimeState(
            "TRENDING_BEARISH",
            True,
            round(er, 3),
            f"Regime TRENDING BEARISH (ER={er:.2f}, struktur {structure.structure}, harga di bawah EMA 200).",
        )

    has_clear_bounds = (
        sr.nearest_support is not None
        and sr.nearest_resistance is not None
        and (sr.nearest_resistance - sr.nearest_support) >= atr * 2.2
    )
    if has_clear_bounds and whipsaws < 7:
        return MarketRegimeState(
            "SIDEWAYS_RANGE",
            True,
            round(er, 3),
            f"Regime SIDEWAYS RANGE dengan batas Support {sr.nearest_support:.5f} – Resistance {sr.nearest_resistance:.5f}.",
        )

    return MarketRegimeState(
        "CHOPPY_UNTRADABLE",
        False,
        round(er, 3),
        f"Pasar dalam transisi tidak rapi tanpa batas S/R jelas (ER={er:.2f}, whipsaws={whipsaws}) — lebih aman WAIT.",
    )


def detect_rsi_divergence(df_ind: pd.DataFrame, lookback: int = 45) -> DivergenceState:
    """Deteksi divergensi RSI klasik dari swing historis terkonfirmasi."""
    if len(df_ind) < 25 or "rsi_14" not in df_ind.columns:
        return DivergenceState("NONE", "Data RSI belum cukup untuk deteksi divergensi.")

    sub = df_ind.iloc[-lookback:].reset_index(drop=True)
    if sub["rsi_14"].isna().sum() > len(sub) // 2:
        return DivergenceState("NONE", "Nilai RSI belum lengkap.")

    highs = sub["high"].to_numpy(dtype=float)
    lows = sub["low"].to_numpy(dtype=float)
    rsis = sub["rsi_14"].ffill().to_numpy(dtype=float)
    n = len(sub)
    w = 2

    sh_idx = [i for i in range(w, n - w) if highs[i] == highs[i - w : i + w + 1].max()]
    sl_idx = [i for i in range(w, n - w) if lows[i] == lows[i - w : i + w + 1].min()]

    if len(sh_idx) >= 2:
        i1, i2 = sh_idx[-2], sh_idx[-1]
        if (n - 1 - i2) <= 12 and highs[i2] > highs[i1] and rsis[i2] < rsis[i1] - 3.0 and rsis[i1] >= 58.0:
            return DivergenceState(
                "BEARISH_DIVERGENCE",
                f"Bearish RSI Divergence: harga mencetak puncak lebih tinggi, tetapi RSI turun "
                f"({rsis[i1]:.1f} → {rsis[i2]:.1f}). Tenaga naik mulai habis — rawan berbalik turun!",
            )

    if len(sl_idx) >= 2:
        i1, i2 = sl_idx[-2], sl_idx[-1]
        if (n - 1 - i2) <= 12 and lows[i2] < lows[i1] and rsis[i2] > rsis[i1] + 3.0 and rsis[i1] <= 42.0:
            return DivergenceState(
                "BULLISH_DIVERGENCE",
                f"Bullish RSI Divergence: harga mencetak lembah lebih rendah, tetapi RSI naik "
                f"({rsis[i1]:.1f} → {rsis[i2]:.1f}). Tekanan jual melemah — potensi memantul naik.",
            )

    return DivergenceState("NONE", "Tidak ada divergensi RSI yang aktif.")


def analyze_chart_methods(
    df_ind: pd.DataFrame,
    timeframe: str,
    sr: Optional[SupportResistanceResult] = None,
) -> ChartMethodsSummary:
    """Gabungkan seluruh metode baca grafik kontekstual (dengan smart caching)."""
    n = len(df_ind)
    cache_key = (
        timeframe,
        n,
        df_ind["timestamp"].iloc[0] if n else None,
        df_ind["timestamp"].iloc[-1] if n else None,
        round(float(df_ind["close"].iloc[-1]), 8) if n else 0.0,
        round(float(df_ind["high"].iloc[-1]), 8) if n else 0.0,
        round(float(df_ind["low"].iloc[-1]), 8) if n else 0.0,
    )
    cached = _METHODS_CACHE.get(cache_key)
    if cached is not None:
        _METHODS_CACHE.move_to_end(cache_key)
        return cached

    sr_obj = sr if sr is not None else detect_support_resistance(df_ind)
    patterns = detect_candlestick_patterns(df_ind, sr=sr_obj)
    structure = detect_market_structure(df_ind)
    divergence = detect_rsi_divergence(df_ind)
    pa_event = detect_price_action_events(df_ind, sr_obj, structure)
    regime = classify_market_regime(df_ind, structure, sr_obj)

    score = 0
    bear_rev_reasons: List[str] = []
    bull_rev_reasons: List[str] = []

    # Skor dari Pola Candle (hanya pola terkonfirmasi konteks yang berbobot penuh)
    for pat in patterns:
        if pat.strength == "KUAT" and pat.context_confirmed:
            pts = 2
        elif pat.strength in ("KUAT", "SEDANG"):
            pts = 1
        else:
            pts = 0
        if pat.bias == "BULLISH" and pts > 0:
            score += pts
            bull_rev_reasons.append(f"Pola {pat.name}")
        elif pat.bias == "BEARISH" and pts > 0:
            score -= pts
            bear_rev_reasons.append(f"Pola {pat.name}")

    # Skor dari Event Breakout / Retest / Fakeout / Pullback
    if pa_event.bias == "BULLISH":
        score += 2
        if pa_event.event_type == "FALSE_BREAKOUT_DOWN":
            bull_rev_reasons.append("False Breakout Bawah (Bear Trap)")
    elif pa_event.bias == "BEARISH":
        score -= 2
        if pa_event.event_type == "FALSE_BREAKOUT_UP":
            bear_rev_reasons.append("False Breakout Atas (Bull Trap)")

    # Skor dari Struktur Pasar
    if structure.structure == "UPTREND_HH_HL":
        score += 1
    elif structure.structure == "DOWNTREND_LH_LL":
        score -= 1

    if structure.event == "BOS_BULLISH":
        score += 2
    elif structure.event == "BOS_BEARISH":
        score -= 2
    elif structure.event == "CHOCH_BEARISH":
        score -= 3
        bear_rev_reasons.append("Change of Character (CHoCH Bearish — swing low jebol)")
    elif structure.event == "CHOCH_BULLISH":
        score += 3
        bull_rev_reasons.append("Change of Character (CHoCH Bullish — swing high tembus)")

    # Skor dari Divergensi RSI
    if divergence.status == "BEARISH_DIVERGENCE":
        score -= 2
        bear_rev_reasons.append("Bearish RSI Divergence (tenaga naik melemah)")
    elif divergence.status == "BULLISH_DIVERGENCE":
        score += 2
        bull_rev_reasons.append("Bullish RSI Divergence (tekanan turun melemah)")

    # Pelemahan cepat EMA 20 & MACD histogram 2 bar terakhir
    if n >= 4 and "macd_hist" in df_ind.columns and "ema_20" in df_ind.columns:
        c_now = df_ind.iloc[-1]
        c_prev = df_ind.iloc[-2]
        c_prev2 = df_ind.iloc[-3]

        if float(c_prev["close"]) >= float(c_prev["ema_20"]) and float(c_now["close"]) < float(c_now["ema_20"]):
            score -= 1
            bear_rev_reasons.append("Harga baru saja menembus turun ke bawah EMA 20")
        elif float(c_prev["close"]) <= float(c_prev["ema_20"]) and float(c_now["close"]) > float(c_now["ema_20"]):
            score += 1
            bull_rev_reasons.append("Harga baru saja menembus naik ke atas EMA 20")

        h0, h1, h2 = float(c_prev2["macd_hist"]), float(c_prev["macd_hist"]), float(c_now["macd_hist"])
        if h0 > h1 > h2 and h0 > 0:
            bear_rev_reasons.append("Momentum MACD positif menyusut 2 candle berturut-turut")
        elif h0 < h1 < h2 and h0 < 0:
            bull_rev_reasons.append("Tekanan jual MACD menyusut 2 candle berturut-turut")

    early_warning = "NONE"
    early_reasons: List[str] = []
    if len(bear_rev_reasons) >= 2:
        early_warning = "BEARISH_REVERSAL_RISK"
        early_reasons = bear_rev_reasons
    elif len(bull_rev_reasons) >= 2:
        early_warning = "BULLISH_REVERSAL_RISK"
        early_reasons = bull_rev_reasons

    composite_bias = "BULLISH" if score >= 2 else ("BEARISH" if score <= -2 else "NETRAL")
    pat_names = ", ".join(p.name for p in patterns) if patterns else "Tidak ada pola ekstrem"
    pa_tag = f" | PA: {pa_event.event_type}" if pa_event.event_type != "NONE" else ""
    summary = (
        f"[{timeframe}] Regime: {regime.regime} | Struktur: {structure.structure} ({structure.event}) | "
        f"Pola: {pat_names}{pa_tag} | Divergensi: {divergence.status} | Bias: {composite_bias} ({score:+d})."
    )

    result = ChartMethodsSummary(
        timeframe=timeframe,
        patterns=patterns,
        structure=structure,
        divergence=divergence,
        price_action=pa_event,
        regime=regime,
        early_reversal_warning=early_warning,
        early_reversal_reasons=early_reasons,
        composite_bias=composite_bias,
        composite_score=score,
        summary_id=summary,
    )
    _METHODS_CACHE[cache_key] = result
    _METHODS_CACHE.move_to_end(cache_key)
    while len(_METHODS_CACHE) > _METHODS_CACHE_MAX:
        _METHODS_CACHE.popitem(last=False)
    return result
