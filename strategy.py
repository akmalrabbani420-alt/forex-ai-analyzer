"""Mesin sinyal trading multi-timeframe berbasis aturan transparan (BUY / SELL / WAIT).

Prinsip utama:
- H4: filter tren utama.
- H1: konfirmasi arah market.
- M15: pemicu setup entry, struktur EMA/RSI/MACD/ATR, Support/Resistance, dan spread.
- Jika data tidak valid, kedaluwarsa, atau candle belum selesai -> HENTIKAN pembuatan sinyal (WAIT).
- Tidak pernah mengarang persentase probabilitas profit; menampilkan skor & status konfirmasi aturan.
- Membedakan sinyal arah bearish (SELL) pada mode spot vs margin/CFD.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from chart_methods import ChartMethodsSummary, analyze_chart_methods
from config import (
    ANALYSIS_TIMEFRAMES,
    APP_TIMEZONE,
    AUTO_TRADING_ENABLED,
    SAFETY_DISCLAIMER_ID,
    IndicatorConfig,
    RiskConfig,
    StrategyConfig,
    get_pair_spec,
)
from data_feed import MarketDataBundle
from indicators import TrendSnapshot, compute_indicators, summarize_timeframe
from news_calendar import NewsBlackoutResult
from risk_manager import RiskCalculationResult, evaluate_trade_risk
from strategies import (
    StrategyVote,
    evaluate_all_strategies,
    select_best_strategy_for_regime,
)


@dataclass
class SignalResult:
    """Struktur sinyal lengkap memuat 8 elemen wajib + detail rencana risiko."""

    # 1. Pair dan timestamp
    pair: str
    timestamp_utc: Optional[datetime]
    timestamp_wib: str
    # 2. Status BUY, SELL, atau WAIT
    status: str  # "BUY", "SELL", "WAIT"
    # 3. Harga referensi dari data aktual
    reference_price: Optional[float]
    price_source: str
    # 4. Timeframe yang dianalisis
    timeframes_analyzed: List[str]
    # 5. Indikator yang mendukung sinyal
    supporting_indicators: List[str] = field(default_factory=list)
    # 6. Kondisi yang belum terpenuhi
    unmet_conditions: List[str] = field(default_factory=list)
    # 7. Alasan pembatalan setup (invalidasi)
    invalidation_reason: str = ""
    invalidation_price: Optional[float] = None
    # 8. Tingkat keyakinan berbasis skor aturan terukur (BUKAN klaim probabilitas menang!)
    rules_passed: int = 0
    rules_total: int = 7
    confirmation_level: str = "TIDAK VALID"  # "KONFIRMASI KUAT", "KONFIRMASI CUKUP", "BELUM TERPENUHI", "DATA TIDAK VALID"

    # Rencana entry & risiko bersyarat
    entry_price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    risk_reward: Optional[float] = None
    spread_pips: Optional[float] = None
    execution_note: str = ""
    summary_reason_id: str = ""
    snapshots: Dict[str, TrendSnapshot] = field(default_factory=dict)
    chart_methods: Dict[str, ChartMethodsSummary] = field(default_factory=dict)
    early_reversal_alert: str = "NONE"  # "BEARISH_REVERSAL_RISK", "BULLISH_REVERSAL_RISK", "NONE"
    early_reversal_reasons: List[str] = field(default_factory=list)
    decision_mode: str = "responsif"
    market_regime: str = "SIDEWAYS_RANGE"
    selected_strategy: str = "none"
    strategy_votes: List[StrategyVote] = field(default_factory=list)
    evidence_score_100: int = 0  # Skor bukti aturan 0..100 (BUKAN klaim probabilitas menang!)
    processing_ms: float = 0.0
    risk_evaluation: Optional[RiskCalculationResult] = None
    data_valid: bool = True
    disclaimer: str = SAFETY_DISCLAIMER_ID

    @property
    def rule_score_label(self) -> str:
        return f"{self.rules_passed}/{self.rules_total} aturan terpenuhi ({self.confirmation_level})"


_SIGNAL_CACHE: "OrderedDict[Tuple, SignalResult]" = OrderedDict()
_SIGNAL_CACHE_MAX = 64


def clear_signal_cache() -> None:
    """Bersihkan cache hasil sinyal (berguna saat pengujian atau refresh manual)."""
    _SIGNAL_CACHE.clear()


def _format_wib_opt(dt_utc: Optional[datetime]) -> str:
    if dt_utc is None:
        return "Tidak tersedia"
    return dt_utc.astimezone(ZoneInfo(APP_TIMEZONE)).strftime("%Y-%m-%d %H:%M WIB")


def _compute_sl_tp(
    direction: str,
    entry_price: float,
    m15_snap: TrendSnapshot,
    pair: str,
    strategy_cfg: StrategyConfig,
    m15_methods: Optional[ChartMethodsSummary] = None,
) -> tuple[float, float, float]:
    """Hitung Stop Loss berbasis struktur swing + ATR dan Take Profit yang menghormati S/R terdekat."""
    spec = get_pair_spec(pair)
    atr = m15_snap.atr
    min_sl_price = spec.min_sl_pips * spec.pip_size
    atr_sl_dist = max(atr * strategy_cfg.sl_atr_multiplier, min_sl_price)

    swing_low = m15_methods.structure.last_swing_low if m15_methods else None
    swing_high = m15_methods.structure.last_swing_high if m15_methods else None

    if direction == "BUY":
        sl_candidate = entry_price - atr_sl_dist
        # Pertimbangkan Support atau Swing Low terkonfirmasi di bawah entry (dalam rentang 0.6 min_sl .. 2.2 ATR)
        for struct_level in (m15_snap.sr.nearest_support, swing_low):
            if struct_level is not None and struct_level < entry_price:
                dist = entry_price - struct_level
                if min_sl_price * 0.6 <= dist <= atr * 2.2:
                    sl_candidate = min(sl_candidate, struct_level - (0.25 * atr))
        sl_dist = max(entry_price - sl_candidate, min_sl_price)
        stop_loss = entry_price - sl_dist

        ideal_tp = entry_price + (sl_dist * strategy_cfg.target_rr)
        # Hormati Resistance kuat di depan harga: jika ada Resistance sebelum ideal_tp
        # tetapi masih >= min_rr * sl_dist, letakkan TP sedikit di bawah Resistance agar realistis!
        take_profit = ideal_tp
        if m15_snap.sr.nearest_resistance is not None and m15_snap.sr.nearest_resistance > entry_price:
            res_buffer = m15_snap.sr.nearest_resistance - (0.15 * atr)
            if (entry_price + sl_dist * strategy_cfg.min_rr) <= res_buffer < ideal_tp:
                take_profit = res_buffer
    else:
        sl_candidate = entry_price + atr_sl_dist
        for struct_level in (m15_snap.sr.nearest_resistance, swing_high):
            if struct_level is not None and struct_level > entry_price:
                dist = struct_level - entry_price
                if min_sl_price * 0.6 <= dist <= atr * 2.2:
                    sl_candidate = max(sl_candidate, struct_level + (0.25 * atr))
        sl_dist = max(sl_candidate - entry_price, min_sl_price)
        stop_loss = entry_price + sl_dist

        ideal_tp = entry_price - (sl_dist * strategy_cfg.target_rr)
        take_profit = ideal_tp
        if m15_snap.sr.nearest_support is not None and m15_snap.sr.nearest_support < entry_price:
            sup_buffer = m15_snap.sr.nearest_support + (0.15 * atr)
            if ideal_tp < sup_buffer <= (entry_price - sl_dist * strategy_cfg.min_rr):
                take_profit = sup_buffer

    actual_rr = abs(take_profit - entry_price) / sl_dist if sl_dist > 0 else strategy_cfg.target_rr
    return (
        round(stop_loss, spec.digits),
        round(take_profit, spec.digits),
        round(actual_rr, 2),
    )


def generate_signal(
    pair: str,
    mtf_bundles: Dict[str, MarketDataBundle],
    *,
    indicator_cfg: Optional[IndicatorConfig] = None,
    strategy_cfg: Optional[StrategyConfig] = None,
    risk_cfg: Optional[RiskConfig] = None,
    news_blackout: Optional[NewsBlackoutResult] = None,
    used_daily_risk_pct: float = 0.0,
    open_simulated_positions: int = 0,
) -> SignalResult:
    """Hasilkan sinyal analisis terstruktur dari data multi-timeframe (H4, H1, M15)."""
    import time

    t_start = time.perf_counter()
    assert AUTO_TRADING_ENABLED is False, "Keamanan: auto-trading harus selalu nonaktif."

    ind_cfg = indicator_cfg or IndicatorConfig()
    strat_cfg = strategy_cfg or StrategyConfig()
    r_cfg = risk_cfg or RiskConfig()
    spec = get_pair_spec(pair)
    required_tfs = list(ANALYSIS_TIMEFRAMES)

    # 1. Validasi ketat seluruh sumber data terlebih dahulu
    validation_errors: List[str] = []
    sources_seen = set()
    for tf in required_tfs:
        bundle = mtf_bundles.get(tf)
        if bundle is None:
            validation_errors.append(f"Data timeframe {tf} belum tersedia.")
            continue
        sources_seen.add(bundle.source_name)
        if not bundle.quality.is_valid:
            validation_errors.append(
                f"[{tf}] Validasi gagal: {'; '.join(bundle.quality.errors)}"
            )
        elif bundle.quality.is_stale:
            validation_errors.append(
                f"[{tf}] Data terlambat/kedaluwarsa ({bundle.quality.data_age_hours} jam)."
            )

    if len(sources_seen) > 1:
        validation_errors.append(
            f"Sumber data antar timeframe tidak konsisten ({', '.join(sorted(sources_seen))})."
        )

    if validation_errors:
        m15_b = mtf_bundles.get("M15")
        return SignalResult(
            pair=spec.symbol,
            timestamp_utc=m15_b.quality.last_timestamp_utc if m15_b else None,
            timestamp_wib=_format_wib_opt(
                m15_b.quality.last_timestamp_utc if m15_b else None
            ),
            status="WAIT",
            reference_price=None,
            price_source=m15_b.source_name if m15_b else "Tidak tersedia",
            timeframes_analyzed=required_tfs,
            supporting_indicators=[],
            unmet_conditions=validation_errors,
            invalidation_reason="Pembuatan sinyal dihentikan otomatis karena data gagal validasi.",
            rules_passed=0,
            rules_total=7,
            confirmation_level="DATA TIDAK VALID",
            summary_reason_id="Sinyal dihentikan: " + " | ".join(validation_errors),
            data_valid=False,
        )

    # 1b. Cek cache hasil sinyal berbasis fingerprint candle terakhir (respons < 0.5 ms saat rerun UI)
    tf_fps = []
    for tf in required_tfs:
        b = mtf_bundles[tf]
        n_b = len(b.df)
        tf_fps.append(
            (
                tf,
                n_b,
                b.quality.last_timestamp_utc,
                round(float(b.df["close"].iloc[-1]), 6) if n_b > 0 else 0.0,
                b.bid,
                b.ask,
                b.spread_pips,
                b.source_detail,
            )
        )
    sig_cache_key = (
        spec.symbol,
        tuple(tf_fps),
        (
            ind_cfg.ema_fast, ind_cfg.ema_mid, ind_cfg.ema_slow, ind_cfg.rsi_period,
            ind_cfg.macd_fast, ind_cfg.macd_slow, ind_cfg.macd_signal, ind_cfg.atr_period,
        ),
        (
            strat_cfg.target_rr, strat_cfg.min_rr, strat_cfg.account_mode,
            strat_cfg.decision_speed, strat_cfg.sl_atr_multiplier,
            strat_cfg.rsi_buy_min, strat_cfg.rsi_buy_max,
            strat_cfg.rsi_sell_min, strat_cfg.rsi_sell_max,
        ),
        (
            r_cfg.account_balance, r_cfg.account_currency, r_cfg.account_type,
            r_cfg.risk_per_trade_pct, r_cfg.commission_per_lot_usd, r_cfg.slippage_pips,
        ),
        bool(news_blackout.in_blackout) if news_blackout else False,
        news_blackout.reason if (news_blackout and news_blackout.in_blackout) else "",
        round(used_daily_risk_pct, 4),
        int(open_simulated_positions),
    )
    cached_sig = _SIGNAL_CACHE.get(sig_cache_key)
    if cached_sig is not None:
        _SIGNAL_CACHE.move_to_end(sig_cache_key)
        return cached_sig

    # 2. Hitung indikator (zero-copy read-only), ringkasan, & multi-metode baca grafik untuk H4, H1, M15
    snapshots: Dict[str, TrendSnapshot] = {}
    chart_methods: Dict[str, ChartMethodsSummary] = {}
    for tf in required_tfs:
        df_ind = compute_indicators(mtf_bundles[tf].df, ind_cfg, copy=False)
        snap_tf = summarize_timeframe(df_ind, spec.symbol, tf, ind_cfg)
        snapshots[tf] = snap_tf
        chart_methods[tf] = analyze_chart_methods(df_ind, tf, sr=snap_tf.sr)

    h4 = snapshots["H4"]
    h1 = snapshots["H1"]
    m15 = snapshots["M15"]
    m15_methods = chart_methods["M15"]
    h1_methods = chart_methods["H1"]
    m15_bundle = mtf_bundles["M15"]

    # Gabungkan peringatan pembalikan dini dari M15 & H1
    early_rev_alert = m15_methods.early_reversal_warning
    early_rev_reasons = list(m15_methods.early_reversal_reasons)
    if early_rev_alert == "NONE" and h1_methods.early_reversal_warning != "NONE":
        early_rev_alert = h1_methods.early_reversal_warning
        early_rev_reasons = [f"[H1] {r}" for r in h1_methods.early_reversal_reasons]

    ref_price = round(m15.close_price, spec.digits)
    last_ts = m15_bundle.quality.last_timestamp_utc
    spread_pips = m15_bundle.spread_pips
    if spread_pips is None and "spread" in m15_bundle.df.columns:
        valid_sp = m15_bundle.df["spread"].dropna()
        if len(valid_sp) > 0:
            spread_pips = float(valid_sp.iloc[-1])

    supporting: List[str] = []
    unmet: List[str] = []

    # 3. Filter berita ekonomi berdampak tinggi
    if news_blackout is not None and news_blackout.in_blackout:
        return SignalResult(
            pair=spec.symbol,
            timestamp_utc=last_ts,
            timestamp_wib=_format_wib_opt(last_ts),
            status="WAIT",
            reference_price=ref_price,
            price_source=f"{m15_bundle.source_name} ({m15_bundle.source_detail})",
            timeframes_analyzed=required_tfs,
            supporting_indicators=[],
            unmet_conditions=[news_blackout.reason],
            invalidation_reason="Jeda filter risiko aktif menjelang/sesudah rilis berita berdampak tinggi.",
            rules_passed=0,
            rules_total=7,
            confirmation_level="FILTER BERITA AKTIF",
            spread_pips=spread_pips,
            summary_reason_id=f"WAIT — {news_blackout.reason}",
            snapshots=snapshots,
            data_valid=True,
        )

    # 4. Evaluasi arah kandidat berdasarkan H4 (utama) & H1 (konfirmasi)
    candidate_dir: Optional[str] = None
    rules_passed = 0
    rules_total = 7

    # Aturan 1: Tren Utama H4
    if h4.trend_direction in ("BULLISH", "BEARISH"):
        candidate_dir = "BUY" if h4.trend_direction == "BULLISH" else "SELL"
        rules_passed += 1
        supporting.append(
            f"H4 Tren Utama {h4.trend_direction} ({h4.trend_strength}): "
            f"Close {h4.close_price:.{spec.digits}f}, EMA20 {h4.ema_fast:.{spec.digits}f}, "
            f"EMA50 {h4.ema_mid:.{spec.digits}f}, EMA200 {h4.ema_slow:.{spec.digits}f}."
        )
    else:
        unmet.append(
            "Tren utama H4 masih SIDEWAYS (EMA 20/50/200 belum menunjukkan arah yang jelas)."
        )

    # Aturan 2: Konfirmasi Arah H1 selaras H4
    if candidate_dir is not None:
        expected_trend = "BULLISH" if candidate_dir == "BUY" else "BEARISH"
        if h1.trend_direction == expected_trend:
            rules_passed += 1
            supporting.append(
                f"H1 Konfirmasi {h1.trend_direction} ({h1.trend_strength}) selaras dengan tren H4."
            )
        else:
            unmet.append(
                f"H1 ({h1.trend_direction}) bertentangan/belum selaras dengan tren utama H4 ({h4.trend_direction})."
            )
    else:
        unmet.append(f"H1 saat ini {h1.trend_direction}; menunggu arah H4 jelas terlebih dahulu.")

    # Jika H4 & H1 belum menghasilkan arah, gunakan H1 sekadar untuk mengecek kondisi M15 secara informatif
    eval_dir = candidate_dir or (
        "BUY" if h1.trend_direction == "BULLISH" else ("SELL" if h1.trend_direction == "BEARISH" else "BUY")
    )

    # Aturan 3: Struktur EMA M15 & jarak dari EMA 20 (tidak overextended)
    dist_ema20 = abs(m15.close_price - m15.ema_fast)
    not_overextended = (m15.atr > 0) and (
        dist_ema20 <= m15.atr * strat_cfg.pullback_ema_atr_mult * 1.5
    )
    if eval_dir == "BUY":
        m15_ema_ok = (m15.close_price >= m15.ema_mid) and (m15.ema_fast >= m15.ema_mid)
    else:
        m15_ema_ok = (m15.close_price <= m15.ema_mid) and (m15.ema_fast <= m15.ema_mid)

    if candidate_dir is not None and m15_ema_ok and not_overextended:
        rules_passed += 1
        supporting.append(
            f"M15 struktur EMA mendukung {eval_dir} dan harga masih dalam jarak wajar dari EMA 20."
        )
    else:
        if not m15_ema_ok:
            unmet.append(
                f"M15 struktur EMA ({m15.trend_direction}) belum mendukung setup {eval_dir}."
            )
        if not not_overextended:
            unmet.append(
                "Harga M15 terlalu jauh dari EMA 20 (overextended) atau ATR terlalu kecil."
            )

    # Aturan 4: RSI (14) M15 berada di zona sehat
    if eval_dir == "BUY":
        rsi_ok = strat_cfg.rsi_buy_min <= m15.rsi <= strat_cfg.rsi_buy_max
        if rsi_ok and candidate_dir is not None:
            rules_passed += 1
            supporting.append(
                f"M15 RSI(14) = {m15.rsi:.2f} di zona beli sehat ({strat_cfg.rsi_buy_min:.0f}–{strat_cfg.rsi_buy_max:.0f})."
            )
        else:
            unmet.append(
                f"M15 RSI(14) = {m15.rsi:.2f} berada di luar zona beli sehat "
                f"({strat_cfg.rsi_buy_min:.0f}–{strat_cfg.rsi_buy_max:.0f}; status {m15.rsi_zone})."
            )
    else:
        rsi_ok = strat_cfg.rsi_sell_min <= m15.rsi <= strat_cfg.rsi_sell_max
        if rsi_ok and candidate_dir is not None:
            rules_passed += 1
            supporting.append(
                f"M15 RSI(14) = {m15.rsi:.2f} di zona jual sehat ({strat_cfg.rsi_sell_min:.0f}–{strat_cfg.rsi_sell_max:.0f})."
            )
        else:
            unmet.append(
                f"M15 RSI(14) = {m15.rsi:.2f} berada di luar zona jual sehat "
                f"({strat_cfg.rsi_sell_min:.0f}–{strat_cfg.rsi_sell_max:.0f}; status {m15.rsi_zone})."
            )

    # Aturan 5: MACD (12, 26, 9) M15 mendukung momentum
    if eval_dir == "BUY":
        macd_ok = (m15.macd > m15.macd_signal) and (m15.macd_hist > 0)
    else:
        macd_ok = (m15.macd < m15.macd_signal) and (m15.macd_hist < 0)

    if candidate_dir is not None and macd_ok:
        rules_passed += 1
        supporting.append(
            f"M15 MACD mendukung momentum {eval_dir} (MACD {m15.macd:.5f}, Signal {m15.macd_signal:.5f}, Hist {m15.macd_hist:.5f})."
        )
    else:
        unmet.append(
            f"M15 MACD belum mengonfirmasi momentum {eval_dir} (status momentum: {m15.momentum_state})."
        )

    # Aturan 6: Volatilitas ATR & ruang gerak Support/Resistance
    atr_ratio = (m15.atr / m15.close_price) if m15.close_price > 0 else 0.0
    atr_ok = atr_ratio >= strat_cfg.min_atr_ratio and m15.atr > 0
    sr_clearance_ok = True
    sr_note = ""
    if eval_dir == "BUY" and m15.sr.nearest_resistance is not None and m15.atr > 0:
        room = m15.sr.nearest_resistance - m15.close_price
        if room < m15.atr * strat_cfg.sr_clearance_atr_mult:
            sr_clearance_ok = False
            sr_note = (
                f"Harga terlalu dekat dengan Resistance M15 ({m15.sr.nearest_resistance:.{spec.digits}f})."
            )
    elif eval_dir == "SELL" and m15.sr.nearest_support is not None and m15.atr > 0:
        room = m15.close_price - m15.sr.nearest_support
        if room < m15.atr * strat_cfg.sr_clearance_atr_mult:
            sr_clearance_ok = False
            sr_note = (
                f"Harga terlalu dekat dengan Support M15 ({m15.sr.nearest_support:.{spec.digits}f})."
            )

    if candidate_dir is not None and atr_ok and sr_clearance_ok:
        rules_passed += 1
        extra_bo = (
            f" + terdeteksi {m15.sr.breakout_status}"
            if m15.sr.breakout_status != "NONE"
            else ""
        )
        supporting.append(
            f"Volatilitas M15 ATR(14) = {m15.atr_pips:.1f} pips ({m15.volatility_regime}) "
            f"dan ruang Support/Resistance memadai{extra_bo}."
        )
    else:
        if not atr_ok:
            unmet.append(
                f"Volatilitas ATR M15 terlalu rendah ({m15.atr_pips:.1f} pips)."
            )
        if not sr_clearance_ok:
            unmet.append(sr_note)

    # 4b. Evaluasi 6 strategi terpisah + pilih strategi yang cocok dengan Market Regime
    regime_m15 = m15_methods.regime
    regime_h1 = h1_methods.regime
    strategy_votes = evaluate_all_strategies(h4, h1, m15, m15_methods, strat_cfg)
    selected_vote = select_best_strategy_for_regime(strategy_votes, regime_m15.regime)
    selected_strat_key = selected_vote.strategy_key if selected_vote else "none"

    if selected_vote is not None:
        supporting.append(
            f"Strategi cocok regime ({selected_vote.strategy_name}): {selected_vote.direction} "
            f"(skor bukti {selected_vote.score}/100)."
        )

    # Tolak pasar tidak layak ditradingkan (CHOPPY_UNTRADABLE di M15 & H1)
    market_untradable = (not regime_m15.tradable) and (not regime_h1.tradable)
    if market_untradable:
        unmet.append(f"Kondisi pasar tidak layak ditradingkan: {regime_m15.explanation_id}")

    # Jika strategi terpilih dari 6 strategi adalah Range Trading di pasar SIDEWAYS_RANGE,
    # evaluasi level SL/TP mengikuti arah strategi terpilih tersebut
    if candidate_dir is None and selected_vote is not None:
        eval_dir = selected_vote.direction

    # Aturan 7: Spread & Risk Management (Entry, SL berbasis struktur+ATR, TP menghormati S/R)
    entry_price = ref_price
    if eval_dir == "BUY" and m15_bundle.ask is not None:
        entry_price = round(m15_bundle.ask, spec.digits)
    elif eval_dir == "SELL" and m15_bundle.bid is not None:
        entry_price = round(m15_bundle.bid, spec.digits)

    sl_price, tp_price, _ = _compute_sl_tp(
        eval_dir, entry_price, m15, spec.symbol, strat_cfg, m15_methods=m15_methods
    )
    risk_eval = evaluate_trade_risk(
        spec.symbol,
        eval_dir,
        entry_price,
        sl_price,
        tp_price,
        r_cfg,
        spread_pips=spread_pips,
        used_daily_risk_pct=used_daily_risk_pct,
        open_simulated_positions=open_simulated_positions,
    )

    if (candidate_dir is not None or selected_vote is not None) and risk_eval.approved:
        rules_passed += 1
        supporting.append(
            f"Manajemen risiko & spread lolos validasi (RR efektif 1:{risk_eval.effective_rr:.2f}, "
            f"SL {risk_eval.sl_distance_pips:.1f} pips, saran lot simulasi {risk_eval.recommended_lot:.2f})."
        )
    else:
        for rej in risk_eval.rejection_reasons:
            unmet.append(f"Risiko/Spread: {rej}")
        if not risk_eval.rejection_reasons and candidate_dir is None:
            unmet.append("Belum mengevaluasi eksekusi karena arah tren utama belum jelas.")

    # 5. Evaluasi Multi-Metode Baca Grafik (Price Action + Struktur BOS/CHoCH + Divergensi RSI)
    expected_bias = "BULLISH" if eval_dir == "BUY" else "BEARISH"
    if m15_methods.composite_bias == expected_bias:
        supporting.append(f"Multi-Metode Grafik M15 mendukung {eval_dir}: {m15_methods.summary_id}")
    elif m15_methods.composite_bias != "NETRAL":
        unmet.append(f"Multi-Metode Grafik M15 justru condong {m15_methods.composite_bias}: {m15_methods.summary_id}")

    # Peringatan pembalikan dini berlawanan arah, jebakan Liquidity Sweep, Double Top/Bottom, atau kelelahan tren
    opposing_reversal = (
        (eval_dir == "BUY" and early_rev_alert == "BEARISH_REVERSAL_RISK")
        or (eval_dir == "SELL" and early_rev_alert == "BULLISH_REVERSAL_RISK")
    )
    if opposing_reversal:
        unmet.append(
            "Peringatan Pembalikan Dini aktif melawan arah setup: " + "; ".join(early_rev_reasons)
        )

    opposing_smc = (
        (eval_dir == "BUY" and m15_methods.smart_money.event == "LIQUIDITY_SWEEP_HIGH")
        or (eval_dir == "SELL" and m15_methods.smart_money.event == "LIQUIDITY_SWEEP_LOW")
    )
    if opposing_smc:
        unmet.append(f"Jebakan Smart Money: {m15_methods.smart_money.explanation_id}")

    opposing_formation = (
        (eval_dir == "BUY" and m15_methods.chart_formation.formation == "DOUBLE_TOP_BEARISH")
        or (eval_dir == "SELL" and m15_methods.chart_formation.formation == "DOUBLE_BOTTOM_BULLISH")
    )
    if opposing_formation:
        unmet.append(f"Pola Multi-Candle Melawan: {m15_methods.chart_formation.explanation_id}")

    opposing_exhaustion = (
        (eval_dir == "BUY" and m15_methods.exhaustion_warning == "BULLISH_EXHAUSTION")
        or (eval_dir == "SELL" and m15_methods.exhaustion_warning == "BEARISH_EXHAUSTION")
    )
    if opposing_exhaustion:
        unmet.append("Kelelahan tren (overextended >2.2 ATR dari EMA 50) — hindari mengejar pucuk/dasar, tunggu pullback.")

    weak_candle_close = (
        (eval_dir == "BUY" and m15.candle_clv < 0.35)
        or (eval_dir == "SELL" and m15.candle_clv > 0.65)
    )
    if weak_candle_close:
        unmet.append(
            f"Penutupan candle M15 menolak arah {eval_dir} (CLV={m15.candle_clv:.2f}) — tunggu konfirmasi penutupan lebih tegas."
        )

    # Catat bukti pendukung Smart Money / Formasi yang searah
    if (eval_dir == "BUY" and m15_methods.smart_money.bias == "BULLISH") or (
        eval_dir == "SELL" and m15_methods.smart_money.bias == "BEARISH"
    ):
        supporting.append(f"Smart Money M15 searah: {m15_methods.smart_money.explanation_id}")
    if (eval_dir == "BUY" and m15_methods.chart_formation.bias == "BULLISH") or (
        eval_dir == "SELL" and m15_methods.chart_formation.bias == "BEARISH"
    ):
        supporting.append(f"Formasi Grafik M15 searah: {m15_methods.chart_formation.explanation_id}")

    # Cek konflik langsung H4 vs H1 (berlawanan tegas BULLISH vs BEARISH)
    h4_h1_direct_conflict = (
        (h4.trend_direction == "BULLISH" and h1.trend_direction == "BEARISH")
        or (h4.trend_direction == "BEARISH" and h1.trend_direction == "BULLISH")
    )

    # Skor bukti aturan terukur (0..100) — BUKAN persentase probabilitas profit
    evidence_score = int(round((rules_passed / rules_total) * 70))
    if selected_vote is not None and selected_vote.direction == eval_dir:
        evidence_score += int(round(selected_vote.score * 0.2))
    if m15_methods.composite_bias == expected_bias:
        evidence_score += 10
    if (eval_dir == "BUY" and m15_methods.smart_money.bias == "BULLISH") or (
        eval_dir == "SELL" and m15_methods.smart_money.bias == "BEARISH"
    ):
        evidence_score += 5
    hard_block = (
        opposing_reversal
        or opposing_smc
        or opposing_formation
        or opposing_exhaustion
        or weak_candle_close
        or market_untradable
        or h4_h1_direct_conflict
    )
    if hard_block:
        evidence_score = max(0, evidence_score - 35)
    evidence_score = max(0, min(100, evidence_score))

    # 6. Keputusan akhir berdasarkan mode kecepatan keputusan (responsif vs konservatif)
    speed_mode = getattr(strat_cfg, "decision_speed", "responsif").lower()
    if hard_block or not risk_eval.approved:
        final_status = "WAIT"
        confirmation_level = "PASAR CHOPPY (WAIT)" if market_untradable else "BELUM TERPENUHI"
    elif candidate_dir is not None and rules_passed == rules_total:
        final_status = candidate_dir
        confirmation_level = "KONFIRMASI KUAT"
    elif (
        speed_mode == "responsif"
        and (
            # Jalur A: 6-strategi engine menghasilkan setup valid sesuai regime + skor bukti >= 65
            (selected_vote is not None and selected_vote.direction == eval_dir and selected_vote.score >= 80 and evidence_score >= 65)
            # Jalur B: H4 & H1 searah (>=5/7 aturan) + multi-metode M15 mengonfirmasi
            or (candidate_dir is not None and rules_passed >= 5 and m15_methods.composite_bias == expected_bias)
            # Jalur C: H4 sideways, tetapi H1 + M15 + RSI + MACD + Multi-Metode M15 serempak searah
            or (
                h4.trend_direction == "SIDEWAYS"
                and h1.trend_direction == expected_bias
                and m15_ema_ok
                and rsi_ok
                and macd_ok
                and m15_methods.composite_bias == expected_bias
            )
        )
    ):
        final_status = eval_dir
        confirmation_level = (
            f"SETUP TERKONFIRMASI ({selected_vote.strategy_name})"
            if selected_vote is not None
            else "SETUP CEPAT (MULTI-METODE)"
        )
    elif candidate_dir is not None and rules_passed >= 5:
        final_status = "WAIT"
        confirmation_level = "KONFIRMASI PARSIAL (TUNGGU)"
    else:
        final_status = "WAIT"
        confirmation_level = "BELUM TERPENUHI"

    # Alasan invalidasi setup yang jelas
    if eval_dir == "BUY":
        inv_price = sl_price
        invalidation_reason = (
            f"Setup bullish batal jika candle M15/H1 ditutup di bawah {inv_price:.{spec.digits}f} "
            f"(area Stop Loss / di bawah struktur support) atau tren H1 berbalik menjadi BEARISH."
        )
    else:
        inv_price = sl_price
        invalidation_reason = (
            f"Setup bearish batal jika candle M15/H1 ditutup di atas {inv_price:.{spec.digits}f} "
            f"(area Stop Loss / di atas struktur resistance) atau tren H1 berbalik menjadi BULLISH."
        )

    # Pembedaan mode spot vs margin/CFD untuk sinyal SELL
    if final_status == "SELL":
        if strat_cfg.account_mode == "spot":
            execution_note = (
                "Mode Spot: Sinyal SELL menandakan tekanan BEARISH (hindari membeli atau "
                "pertimbangkan menutup posisi beli yang ada) — BUKAN otomatis membuka posisi short."
            )
        else:
            execution_note = (
                "Mode Forex Margin/CFD: Sinyal SELL menandakan kandidat arah bearish. "
                "Aplikasi tidak mengeksekusi order otomatis; verifikasi manual sebelum mengambil keputusan."
            )
    elif final_status == "BUY":
        execution_note = (
            "Kandidat arah bullish memenuhi seluruh aturan teknikal & risiko. "
            "Verifikasi manual di platform broker Anda; aplikasi tidak membuka order otomatis."
        )
    else:
        execution_note = (
            "Status WAIT: Tidak ada setup yang memenuhi seluruh kriteria. "
            "Menunggu konfirmasi lebih aman daripada memaksakan transaksi."
        )

    if final_status == "WAIT":
        summary_reason = (
            f"WAIT pada {spec.symbol} ({rules_passed}/{rules_total} aturan). "
            f"Faktor penghambat utama: {unmet[0] if unmet else 'Kondisi belum sinkron.'}"
        )
    else:
        summary_reason = (
            f"Kandidat {final_status} pada {spec.symbol} ({rules_passed}/{rules_total} aturan terpenuhi). "
            f"Tren H4 & H1 selaras {h4.trend_direction}, momentum M15 terkonfirmasi, "
            f"RR efektif 1:{risk_eval.effective_rr:.2f}."
        )

    result = SignalResult(
        pair=spec.symbol,
        timestamp_utc=last_ts,
        timestamp_wib=_format_wib_opt(last_ts),
        status=final_status,
        reference_price=ref_price,
        price_source=f"{m15_bundle.source_name} | {m15_bundle.source_detail}",
        timeframes_analyzed=required_tfs,
        supporting_indicators=supporting,
        unmet_conditions=unmet,
        invalidation_reason=invalidation_reason,
        invalidation_price=inv_price,
        rules_passed=rules_passed,
        rules_total=rules_total,
        confirmation_level=confirmation_level,
        entry_price=entry_price if final_status in ("BUY", "SELL") else ref_price,
        stop_loss=sl_price,
        take_profit=tp_price,
        risk_reward=risk_eval.effective_rr,
        spread_pips=spread_pips,
        execution_note=execution_note,
        summary_reason_id=summary_reason,
        snapshots=snapshots,
        chart_methods=chart_methods,
        early_reversal_alert=early_rev_alert,
        early_reversal_reasons=early_rev_reasons,
        decision_mode=speed_mode,
        market_regime=regime_m15.regime,
        selected_strategy=selected_strat_key,
        strategy_votes=strategy_votes,
        evidence_score_100=evidence_score,
        processing_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
        risk_evaluation=risk_eval,
        data_valid=True,
    )
    _SIGNAL_CACHE[sig_cache_key] = result
    _SIGNAL_CACHE.move_to_end(sig_cache_key)
    while len(_SIGNAL_CACHE) > _SIGNAL_CACHE_MAX:
        _SIGNAL_CACHE.popitem(last=False)
    return result
