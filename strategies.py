"""Mesin 6 Strategi Terpisah & Pemilih Strategi Berbasis Kondisi Pasar (Market Regime).

Ke-6 strategi dievaluasi secara independen sehingga performanya dapat diukur satu per satu
di backtesting maupun evaluasi sinyal real-time, lalu dipilih yang sesuai dengan kondisi market:
1. trend_following   — Mengikuti tren utama H4/H1/M15 + struktur HH/HL atau LH/LL.
2. breakout_retest   — Penembusan level S/R / swing + konfirmasi retest (menolak fakeout).
3. sr_price_action   — Pola candlestick kontekstual (Engulfing/Hammer/Shooting Star/Morning-Evening Star) di S/R.
4. momentum_rsi_macd — Ekspansi momentum RSI & MACD selaras arah H1.
5. pullback_trend    — Koreksi sehat (pullback) ke zona EMA 20–50 di dalam tren H4/H1.
6. range_trading     — Pantulan batas Support/Resistance khusus saat pasar SIDEWAYS_RANGE.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from chart_methods import ChartMethodsSummary
from config import StrategyConfig
from indicators import TrendSnapshot


STRATEGY_NAMES: tuple[str, ...] = (
    "trend_following",
    "breakout_retest",
    "sr_price_action",
    "momentum_rsi_macd",
    "pullback_trend",
    "range_trading",
)

STRATEGY_LABELS_ID: Dict[str, str] = {
    "trend_following": "Trend Following (Ikut Tren Utama)",
    "breakout_retest": "Breakout & Retest",
    "sr_price_action": "Support/Resistance & Price Action",
    "momentum_rsi_macd": "Momentum (RSI & MACD)",
    "pullback_trend": "Pullback Mengikuti Tren",
    "range_trading": "Range Trading (Pasar Sideways)",
}


@dataclass
class StrategyVote:
    """Hasil evaluasi independen dari 1 strategi."""

    strategy_key: str
    strategy_name: str
    direction: str  # "BUY", "SELL", atau "WAIT"
    score: int  # 0..100 skor bukti terukur (BUKAN probabilitas menang!)
    regime_compatible: bool
    reasons: List[str] = field(default_factory=list)
    blockers: List[str] = field(default_factory=list)


def evaluate_trend_following(
    h4: TrendSnapshot,
    h1: TrendSnapshot,
    m15: TrendSnapshot,
    m15_m: ChartMethodsSummary,
    cfg: StrategyConfig,
) -> StrategyVote:
    regime = m15_m.regime.regime
    compat = regime in ("TRENDING_BULLISH", "TRENDING_BEARISH")
    reasons: List[str] = []
    blockers: List[str] = []
    score = 0

    if not compat:
        blockers.append(f"Regime M15 ({regime}) bukan kondisi tren bersih.")
        return StrategyVote("trend_following", STRATEGY_LABELS_ID["trend_following"], "WAIT", 0, False, reasons, blockers)

    want = "BUY" if regime == "TRENDING_BULLISH" else "SELL"
    want_t = "BULLISH" if want == "BUY" else "BEARISH"

    if h4.trend_direction == want_t:
        score += 30
        reasons.append(f"H4 tren utama {want_t}.")
    else:
        blockers.append(f"H4 ({h4.trend_direction}) tidak searah dengan {want_t}.")

    if h1.trend_direction == want_t:
        score += 25
        reasons.append(f"H1 konfirmasi {want_t}.")
    else:
        blockers.append(f"H1 ({h1.trend_direction}) tidak searah.")

    if (want == "BUY" and m15_m.structure.structure == "UPTREND_HH_HL") or (
        want == "SELL" and m15_m.structure.structure == "DOWNTREND_LH_LL"
    ):
        score += 20
        reasons.append(f"Struktur M15 mendukung ({m15_m.structure.structure}).")
    else:
        blockers.append(f"Struktur M15 ({m15_m.structure.structure}) belum selaras.")

    if (want == "BUY" and cfg.rsi_buy_min <= m15.rsi <= cfg.rsi_buy_max) or (
        want == "SELL" and cfg.rsi_sell_min <= m15.rsi <= cfg.rsi_sell_max
    ):
        score += 15
        reasons.append(f"RSI M15 ({m15.rsi:.1f}) di zona sehat.")
    else:
        blockers.append(f"RSI M15 ({m15.rsi:.1f}) di luar zona sehat.")

    if (want == "BUY" and m15.macd_hist > 0 and m15.macd_hist >= m15.macd_hist_prev) or (
        want == "SELL" and m15.macd_hist < 0 and m15.macd_hist <= m15.macd_hist_prev
    ):
        score += 10
        reasons.append("MACD histogram searah & berakselerasi mengikuti tren.")
    else:
        blockers.append("MACD histogram belum searah atau mulai menyusut.")

    if (want == "BUY" and m15.ema_fast_slope < -0.05) or (want == "SELL" and m15.ema_fast_slope > 0.05):
        blockers.append("Kemiringan EMA 20 M15 mulai berbalik melawan arah tren.")
    if (want == "BUY" and m15_m.exhaustion_warning == "BULLISH_EXHAUSTION") or (
        want == "SELL" and m15_m.exhaustion_warning == "BEARISH_EXHAUSTION"
    ):
        blockers.append("Tren sedang kelelahan (overextended) — tunggu koreksi terlebih dahulu.")

    direction = want if (score >= 80 and len(blockers) == 0) else "WAIT"
    return StrategyVote("trend_following", STRATEGY_LABELS_ID["trend_following"], direction, score, True, reasons, blockers)


def evaluate_breakout_retest(
    h4: TrendSnapshot,
    h1: TrendSnapshot,
    m15: TrendSnapshot,
    m15_m: ChartMethodsSummary,
    cfg: StrategyConfig,
) -> StrategyVote:
    regime = m15_m.regime.regime
    compat = regime != "CHOPPY_UNTRADABLE"
    reasons: List[str] = []
    blockers: List[str] = []
    score = 0

    pa = m15_m.price_action
    st_ev = m15_m.structure.event
    sr_bo = m15.sr.breakout_status

    cand = None
    if pa.event_type == "BREAKOUT_RETEST_BULL" or st_ev == "BOS_BULLISH" or sr_bo == "BREAKOUT_UP":
        cand = "BUY"
        score += 40
        reasons.append(pa.explanation_id if pa.event_type == "BREAKOUT_RETEST_BULL" else f"Terdeteksi breakout naik ({st_ev}/{sr_bo}).")
    elif pa.event_type == "BREAKOUT_RETEST_BEAR" or st_ev == "BOS_BEARISH" or sr_bo == "BREAKOUT_DOWN":
        cand = "SELL"
        score += 40
        reasons.append(pa.explanation_id if pa.event_type == "BREAKOUT_RETEST_BEAR" else f"Terdeteksi breakout turun ({st_ev}/{sr_bo}).")
    else:
        blockers.append("Belum ada breakout atau breakout+retest terkonfirmasi.")
        return StrategyVote("breakout_retest", STRATEGY_LABELS_ID["breakout_retest"], "WAIT", 0, compat, reasons, blockers)

    # Tolak jika sebenarnya false breakout berlawanan
    if (cand == "BUY" and pa.event_type == "FALSE_BREAKOUT_UP") or (
        cand == "SELL" and pa.event_type == "FALSE_BREAKOUT_DOWN"
    ):
        blockers.append("Ditolak: terdeteksi False Breakout (jebakan).")
        return StrategyVote("breakout_retest", STRATEGY_LABELS_ID["breakout_retest"], "WAIT", 10, compat, reasons, blockers)

    want_t = "BULLISH" if cand == "BUY" else "BEARISH"
    opp_t = "BEARISH" if cand == "BUY" else "BULLISH"

    if h1.trend_direction != opp_t:
        score += 25
        reasons.append(f"H1 ({h1.trend_direction}) tidak melawan breakout {cand}.")
    else:
        blockers.append(f"H1 ({h1.trend_direction}) melawan arah breakout.")

    if h4.trend_direction != opp_t:
        score += 15
        reasons.append(f"H4 ({h4.trend_direction}) mendukung/netral.")
    else:
        blockers.append(f"H4 ({h4.trend_direction}) berlawanan dengan breakout.")

    if (cand == "BUY" and m15.macd > m15.macd_signal) or (cand == "SELL" and m15.macd < m15.macd_signal):
        score += 20
        reasons.append("Momentum MACD mengonfirmasi ekspansi breakout.")
    else:
        blockers.append("Momentum MACD belum mengonfirmasi breakout.")

    direction = cand if (compat and score >= 80 and len(blockers) == 0) else "WAIT"
    return StrategyVote("breakout_retest", STRATEGY_LABELS_ID["breakout_retest"], direction, score, compat, reasons, blockers)


def evaluate_sr_price_action(
    h4: TrendSnapshot,
    h1: TrendSnapshot,
    m15: TrendSnapshot,
    m15_m: ChartMethodsSummary,
    cfg: StrategyConfig,
) -> StrategyVote:
    compat = m15_m.regime.regime != "CHOPPY_UNTRADABLE"
    reasons: List[str] = []
    blockers: List[str] = []
    score = 0

    confirmed_pats = [p for p in m15_m.patterns if p.context_confirmed and p.bias in ("BULLISH", "BEARISH")]
    pa = m15_m.price_action
    sm = m15_m.smart_money
    fm = m15_m.chart_formation

    cand = None
    if sm.event == "LIQUIDITY_SWEEP_LOW":
        cand = "BUY"
        score += 45
        reasons.append(sm.explanation_id)
    elif sm.event == "LIQUIDITY_SWEEP_HIGH":
        cand = "SELL"
        score += 45
        reasons.append(sm.explanation_id)
    elif fm.formation == "DOUBLE_BOTTOM_BULLISH":
        cand = "BUY"
        score += 42
        reasons.append(fm.explanation_id)
    elif fm.formation == "DOUBLE_TOP_BEARISH":
        cand = "SELL"
        score += 42
        reasons.append(fm.explanation_id)
    elif pa.event_type == "FALSE_BREAKOUT_DOWN":
        cand = "BUY"
        score += 40
        reasons.append(pa.explanation_id)
    elif pa.event_type == "FALSE_BREAKOUT_UP":
        cand = "SELL"
        score += 40
        reasons.append(pa.explanation_id)
    elif confirmed_pats:
        strongest = confirmed_pats[0]
        cand = "BUY" if strongest.bias == "BULLISH" else "SELL"
        score += 40 if strongest.strength == "KUAT" else 30
        reasons.append(f"Pola kontekstual {strongest.name} ({strongest.location_note}).")
    else:
        blockers.append("Tidak ada pola candlestick/Liquidity Sweep/Double Top-Bottom terkonfirmasi di zona S/R.")
        return StrategyVote("sr_price_action", STRATEGY_LABELS_ID["sr_price_action"], "WAIT", 0, compat, reasons, blockers)

    want_t = "BULLISH" if cand == "BUY" else "BEARISH"
    opp_t = "BEARISH" if cand == "BUY" else "BULLISH"

    if h1.trend_direction == want_t or m15_m.regime.regime == "SIDEWAYS_RANGE":
        score += 25
        reasons.append(f"Konteks H1 ({h1.trend_direction}) / regime ({m15_m.regime.regime}) sesuai.")
    elif h1.trend_direction == opp_t:
        blockers.append(f"Tren H1 ({h1.trend_direction}) melawan pola Price Action {cand}.")

    if (cand == "BUY" and m15.rsi <= 62.0) or (cand == "SELL" and m15.rsi >= 38.0):
        score += 20
        reasons.append(f"RSI M15 ({m15.rsi:.1f}) tidak jenuh melawan entry.")
    else:
        blockers.append(f"RSI M15 ({m15.rsi:.1f}) sudah jenuh.")

    if (cand == "BUY" and m15.close_price > m15.ema_mid) or (
        cand == "SELL" and m15.close_price < m15.ema_mid
    ) or m15_m.regime.regime == "SIDEWAYS_RANGE":
        score += 15
        reasons.append("Posisi harga terhadap EMA 50/zona range wajar.")
    else:
        blockers.append("Harga masih di sisi berlawanan EMA 50.")

    direction = cand if (compat and score >= 75 and len(blockers) == 0) else "WAIT"
    return StrategyVote("sr_price_action", STRATEGY_LABELS_ID["sr_price_action"], direction, score, compat, reasons, blockers)


def evaluate_momentum_rsi_macd(
    h4: TrendSnapshot,
    h1: TrendSnapshot,
    m15: TrendSnapshot,
    m15_m: ChartMethodsSummary,
    cfg: StrategyConfig,
) -> StrategyVote:
    compat = m15_m.regime.regime in ("TRENDING_BULLISH", "TRENDING_BEARISH")
    reasons: List[str] = []
    blockers: List[str] = []
    score = 0

    if not compat:
        blockers.append("Strategi Momentum membutuhkan pasar trending (bukan sideways/choppy).")
        return StrategyVote("momentum_rsi_macd", STRATEGY_LABELS_ID["momentum_rsi_macd"], "WAIT", 0, False, reasons, blockers)

    cand = "BUY" if m15_m.regime.regime == "TRENDING_BULLISH" else "SELL"
    want_t = "BULLISH" if cand == "BUY" else "BEARISH"

    if (cand == "BUY" and m15.macd > m15.macd_signal and m15.macd_hist > 0 and m15.macd_hist >= m15.macd_hist_prev) or (
        cand == "SELL" and m15.macd < m15.macd_signal and m15.macd_hist < 0 and m15.macd_hist <= m15.macd_hist_prev
    ):
        score += 35
        reasons.append("MACD M15 ekspansi & berakselerasi searah momentum.")
    else:
        blockers.append("MACD M15 belum menunjukkan akselerasi momentum.")

    if (cand == "BUY" and m15.candle_clv < 0.42) or (cand == "SELL" and m15.candle_clv > 0.58):
        blockers.append(f"Kualitas penutupan candle lemah (CLV={m15.candle_clv:.2f} — ada penolakan ekor melawan arah).")

    if (cand == "BUY" and 50.0 <= m15.rsi <= cfg.rsi_buy_max) or (
        cand == "SELL" and cfg.rsi_sell_min <= m15.rsi <= 50.0
    ):
        score += 25
        reasons.append(f"RSI M15 ({m15.rsi:.1f}) berada di zona momentum sehat.")
    else:
        blockers.append(f"RSI M15 ({m15.rsi:.1f}) belum masuk zona momentum atau sudah jenuh.")

    if h1.trend_direction == want_t and h1.momentum_state != "MELEMAH":
        score += 25
        reasons.append(f"H1 mendukung momentum {want_t}.")
    else:
        blockers.append(f"H1 ({h1.trend_direction}, momentum {h1.momentum_state}) belum solid.")

    if m15_m.divergence.status == ("BEARISH_DIVERGENCE" if cand == "BUY" else "BULLISH_DIVERGENCE"):
        blockers.append(f"Ditolak karena {m15_m.divergence.status} melawan arah momentum.")
    else:
        score += 15
        reasons.append("Tidak ada divergensi RSI yang melawan.")

    direction = cand if (score >= 80 and len(blockers) == 0) else "WAIT"
    return StrategyVote("momentum_rsi_macd", STRATEGY_LABELS_ID["momentum_rsi_macd"], direction, score, True, reasons, blockers)


def evaluate_pullback_trend(
    h4: TrendSnapshot,
    h1: TrendSnapshot,
    m15: TrendSnapshot,
    m15_m: ChartMethodsSummary,
    cfg: StrategyConfig,
) -> StrategyVote:
    compat = m15_m.regime.regime in ("TRENDING_BULLISH", "TRENDING_BEARISH")
    reasons: List[str] = []
    blockers: List[str] = []
    score = 0

    pa = m15_m.price_action
    if pa.event_type == "PULLBACK_BULL":
        cand = "BUY"
        score += 40
        reasons.append(pa.explanation_id)
    elif pa.event_type == "PULLBACK_BEAR":
        cand = "SELL"
        score += 40
        reasons.append(pa.explanation_id)
    else:
        # Cek pullback lunak: harga dekat EMA 20 (<= 0.7 ATR) di dalam tren H4 & H1
        dist_ema = abs(m15.close_price - m15.ema_fast)
        if compat and m15.atr > 0 and dist_ema <= 0.7 * m15.atr:
            cand = "BUY" if m15_m.regime.regime == "TRENDING_BULLISH" else "SELL"
            score += 30
            reasons.append("Harga terkoreksi mendekati zona dinamis EMA 20 di dalam tren.")
        else:
            blockers.append("Belum terjadi pullback mendekati zona EMA 20–50.")
            return StrategyVote("pullback_trend", STRATEGY_LABELS_ID["pullback_trend"], "WAIT", 0, compat, reasons, blockers)

    want_t = "BULLISH" if cand == "BUY" else "BEARISH"
    if h4.trend_direction == want_t and h1.trend_direction == want_t:
        score += 35
        reasons.append(f"Tren H4 & H1 kompak {want_t}.")
    else:
        blockers.append(f"H4 ({h4.trend_direction}) & H1 ({h1.trend_direction}) tidak kompak {want_t}.")

    if (cand == "BUY" and 42.0 <= m15.rsi <= 62.0) or (cand == "SELL" and 38.0 <= m15.rsi <= 58.0):
        score += 25
        reasons.append(f"RSI M15 ({m15.rsi:.1f}) ideal untuk pullback.")
    else:
        blockers.append(f"RSI M15 ({m15.rsi:.1f}) tidak berada di rentang pullback sehat.")

    direction = cand if (compat and score >= 80 and len(blockers) == 0) else "WAIT"
    return StrategyVote("pullback_trend", STRATEGY_LABELS_ID["pullback_trend"], direction, score, compat, reasons, blockers)


def evaluate_range_trading(
    h4: TrendSnapshot,
    h1: TrendSnapshot,
    m15: TrendSnapshot,
    m15_m: ChartMethodsSummary,
    cfg: StrategyConfig,
) -> StrategyVote:
    compat = m15_m.regime.regime == "SIDEWAYS_RANGE"
    reasons: List[str] = []
    blockers: List[str] = []
    score = 0

    if not compat:
        blockers.append(f"Range Trading hanya aktif pada regime SIDEWAYS_RANGE (saat ini {m15_m.regime.regime}).")
        return StrategyVote("range_trading", STRATEGY_LABELS_ID["range_trading"], "WAIT", 0, False, reasons, blockers)

    sup = m15.sr.nearest_support
    res = m15.sr.nearest_resistance
    if sup is None or res is None or m15.atr <= 0 or (res - sup) < 2.2 * m15.atr:
        blockers.append("Rentang Support–Resistance terlalu sempit untuk Range Trading.")
        return StrategyVote("range_trading", STRATEGY_LABELS_ID["range_trading"], "WAIT", 10, True, reasons, blockers)

    rng = res - sup
    pos_in_range = (m15.close_price - sup) / rng  # 0 = tepat di support, 1 = tepat di resistance

    if pos_in_range <= 0.28:
        cand = "BUY"
        score += 40
        reasons.append(f"Harga berada di area bawah range (dekat Support {sup:.5f}).")
        if m15.rsi <= 44.0:
            score += 30
            reasons.append(f"RSI M15 ({m15.rsi:.1f}) mendukung pantulan dari area jenuh jual.")
        else:
            blockers.append(f"RSI M15 ({m15.rsi:.1f}) belum cukup rendah untuk pantulan range.")
    elif pos_in_range >= 0.72:
        cand = "SELL"
        score += 40
        reasons.append(f"Harga berada di area atas range (dekat Resistance {res:.5f}).")
        if m15.rsi >= 56.0:
            score += 30
            reasons.append(f"RSI M15 ({m15.rsi:.1f}) mendukung pantulan turun dari area atas.")
        else:
            blockers.append(f"RSI M15 ({m15.rsi:.1f}) belum cukup tinggi untuk pantulan turun.")
    else:
        blockers.append("Harga berada di tengah range — tidak layak membuka posisi Range Trading.")
        return StrategyVote("range_trading", STRATEGY_LABELS_ID["range_trading"], "WAIT", 20, True, reasons, blockers)

    want_b = "BULLISH" if cand == "BUY" else "BEARISH"
    if m15_m.composite_bias == want_b or any(p.bias == want_b for p in m15_m.patterns):
        score += 30
        reasons.append(f"Konfirmasi Price Action/metode grafik mendukung pantulan {cand}.")
    else:
        blockers.append(f"Belum ada konfirmasi candle pantulan {cand} di tepi range.")

    direction = cand if (score >= 80 and len(blockers) == 0) else "WAIT"
    return StrategyVote("range_trading", STRATEGY_LABELS_ID["range_trading"], direction, score, True, reasons, blockers)


def evaluate_all_strategies(
    h4: TrendSnapshot,
    h1: TrendSnapshot,
    m15: TrendSnapshot,
    m15_m: ChartMethodsSummary,
    cfg: StrategyConfig,
) -> List[StrategyVote]:
    """Evaluasi seluruh 6 strategi secara terpisah."""
    return [
        evaluate_trend_following(h4, h1, m15, m15_m, cfg),
        evaluate_breakout_retest(h4, h1, m15, m15_m, cfg),
        evaluate_sr_price_action(h4, h1, m15, m15_m, cfg),
        evaluate_momentum_rsi_macd(h4, h1, m15, m15_m, cfg),
        evaluate_pullback_trend(h4, h1, m15, m15_m, cfg),
        evaluate_range_trading(h4, h1, m15, m15_m, cfg),
    ]


def select_best_strategy_for_regime(
    votes: List[StrategyVote],
    regime: str,
) -> Optional[StrategyVote]:
    """Pilih strategi terbaik yang SESUAI kondisi pasar tanpa mencampur sinyal bertentangan.

    Jika strategi yang cocok pada regime saat ini saling bertentangan (ada BUY dan SELL),
    kembalikan None (memaksa WAIT).
    """
    if regime == "CHOPPY_UNTRADABLE":
        return None

    active = [v for v in votes if v.regime_compatible and v.direction in ("BUY", "SELL")]
    if not active:
        return None

    dirs = {v.direction for v in active}
    if len(dirs) > 1:
        # Konflik antar strategi pada regime yang sama -> jangan memaksa entry!
        return None

    # Urutkan berdasarkan skor bukti tertinggi
    active.sort(key=lambda v: v.score, reverse=True)
    return active[0]
