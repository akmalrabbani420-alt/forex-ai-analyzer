"""Modul Trade Setup Planner (Modal IDR/USD Demo & Real) & Live Position Monitor (Close/Hold).

Fitur:
1. Trade Setup Planner:
   - Menerima nominal modal pengguna (misal Rp200.000, Rp1.000.000, atau $100.000 Demo).
   - Menyarankan jenis akun otomatis (CENT untuk modal kecil < $100, STANDARD untuk modal besar).
   - Menghitung otomatis Volume (Lot), Entry, Stop Loss, Take Profit (TP1 1:1.5 & TP2 1:2),
     estimasi kerugian maksimal & potensi profit dalam Rupiah dan USD.
2. Live Position Monitor (Kapan Harus Close Order / Tahan / Geser SL):
   - Menganalisis posisi yang sedang berjalan di MetaTrader 5 (READ-ONLY) bersama indikator
     H4/H1/M15 & berita terkini.
   - Memberikan status jelas: BAHAYA TANPA SL, AMANKAN PROFIT / BREAK-EVEN,
     PERTIMBANGKAN CLOSE LEBIH AWAL, atau TAHAN / MASIH MENUNGGU (HOLD).

Keamanan:
- Tidak mengeksekusi atau menutup order secara otomatis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from config import RiskConfig, SAFETY_DISCLAIMER_ID, get_pair_spec
from data_feed import OpenPositionInfo
from market_news import MarketNewsResult
from risk_manager import calculate_pip_value_per_lot, evaluate_trade_risk
from strategy import SignalResult


@dataclass
class TradeSetupPlan:
    """Rencana setelan MT5 siap baca untuk modal pengguna (Demo / Real, IDR / USD)."""

    pair: str
    account_mode_label: str  # "DEMO" atau "REAL"
    capital_input: float
    capital_currency: str  # "IDR" atau "USD"
    usd_idr_rate: float
    capital_usd: float
    capital_idr: float
    recommended_account_type: str  # "cent" atau "standard"
    account_type_reason_id: str
    direction: str  # "BUY", "SELL", atau "WAIT"
    signal_status_note_id: str
    feasible: bool
    recommended_lot: float
    entry_price: float
    stop_loss: float
    take_profit_1: float  # RR ~1:1.5 (konservatif)
    take_profit_2: float  # RR ~1:2.0 (utama)
    sl_distance_pips: float
    tp1_distance_pips: float
    tp2_distance_pips: float
    risk_pct_target: float
    actual_risk_usd: float
    actual_risk_idr: float
    actual_risk_pct: float
    tp1_reward_usd: float
    tp1_reward_idr: float
    tp2_reward_usd: float
    tp2_reward_idr: float
    effective_rr_tp2: float
    warnings: List[str] = field(default_factory=list)
    rejection_reasons: List[str] = field(default_factory=list)
    step_by_step_mt5_id: List[str] = field(default_factory=list)
    disclaimer: str = SAFETY_DISCLAIMER_ID


@dataclass
class OpenPositionAdvice:
    """Evaluasi posisi trading yang sedang berjalan: Tahan, Geser SL, atau Pertimbangkan Close."""

    ticket: int
    pair: str
    broker_symbol: str
    direction: str
    volume: float
    price_open: float
    price_current: float
    stop_loss: float
    take_profit: float
    profit_usd: float
    profit_idr: float
    floating_r: Optional[float]
    progress_to_tp_pct: Optional[float]
    action_status: str  # "PASANG_SL_DARURAT", "AMANKAN_PROFIT", "PERTIMBANGKAN_CLOSE", "TAHAN_MENUNGGU"
    action_label_id: str
    headline_id: str
    reasons_id: List[str] = field(default_factory=list)
    suggested_sl_adjustment: Optional[float] = None
    next_step_id: str = ""
    disclaimer: str = SAFETY_DISCLAIMER_ID


def build_trade_setup_plan(
    *,
    pair: str,
    signal: SignalResult,
    capital_amount: float,
    capital_currency: str = "IDR",
    usd_idr_rate: float = 16_000.0,
    account_mode: str = "DEMO",
    account_type_override: str = "auto",  # "auto", "cent", "standard"
    risk_pct: float = 0.5,
    simulation_direction: Optional[str] = None,  # None = ikut sinyal; atau "BUY"/"SELL"
    spread_pips: Optional[float] = None,
    commission_per_lot_usd: float = 0.0,
    slippage_pips: float = 0.3,
) -> TradeSetupPlan:
    """Hitung setelan lengkap (Volume, SL, TP1, TP2, risiko Rp & $) dari modal pengguna."""
    spec = get_pair_spec(pair)
    d = spec.digits
    ccy = capital_currency.upper().strip()
    rate = max(float(usd_idr_rate), 1.0)

    if ccy == "IDR":
        cap_idr = float(capital_amount)
        cap_usd = cap_idr / rate
    else:
        cap_usd = float(capital_amount)
        cap_idr = cap_usd * rate

    # Rekomendasi otomatis jenis akun (Cent vs Standard)
    if account_type_override in ("cent", "standard"):
        acct_type = account_type_override
    else:
        acct_type = "cent" if cap_usd < 100.0 else "standard"

    if acct_type == "cent":
        acct_reason = (
            f"Modal setara ${cap_usd:,.2f} (Rp{cap_idr:,.0f}) disarankan memakai **Akun CENT** "
            f"(saldo tampil {cap_usd * 100:,.0f} USC / sen). Di Akun Cent, 0.01 lot memiliki "
            "risiko 100× lebih kecil dibanding Akun Standard sehingga jauh lebih aman untuk modal kecil."
        )
    else:
        acct_reason = (
            f"Modal setara ${cap_usd:,.2f} (Rp{cap_idr:,.0f}) memadai untuk **Akun STANDARD** "
            f"dengan risiko terkendali {risk_pct:.2f}% per transaksi."
        )

    # Tentukan arah rencana
    if simulation_direction in ("BUY", "SELL"):
        planned_dir = simulation_direction
        sig_note = (
            f"Simulasi arah {planned_dir} dipilih manual. Status sinyal sistem saat ini: "
            f"{signal.status} ({signal.rule_score_label})."
        )
    elif signal.status in ("BUY", "SELL"):
        planned_dir = signal.status
        sig_note = f"Mengikuti sinyal sistem aktif: {signal.status} ({signal.rule_score_label})."
    else:
        # Jika sinyal WAIT, gunakan arah tren H4/H1 hanya untuk ilustrasi hitungan angka,
        # tetapi tandai jelas bahwa status pasar masih WAIT!
        h4 = signal.snapshots.get("H4")
        h1 = signal.snapshots.get("H1")
        if h4 and h4.trend_direction == "BEARISH":
            planned_dir = "SELL"
        elif h1 and h1.trend_direction == "BEARISH":
            planned_dir = "SELL"
        else:
            planned_dir = "BUY"
        sig_note = (
            f"Status sinyal sistem saat ini masih **WAIT** ({signal.rule_score_label}). "
            f"Angka {planned_dir} di bawah adalah **simulasi rencana** mengikuti kecenderungan grafik—"
            "jangan terburu-buru entry sebelum konfirmasi terpenuhi."
        )

    ref_price = signal.entry_price or signal.reference_price
    if ref_price is None or ref_price <= 0:
        return TradeSetupPlan(
            pair=spec.symbol,
            account_mode_label=account_mode.upper(),
            capital_input=capital_amount,
            capital_currency=ccy,
            usd_idr_rate=rate,
            capital_usd=round(cap_usd, 2),
            capital_idr=round(cap_idr, 0),
            recommended_account_type=acct_type,
            account_type_reason_id=acct_reason,
            direction="WAIT",
            signal_status_note_id="Data harga belum tersedia atau tidak valid.",
            feasible=False,
            recommended_lot=0.0,
            entry_price=0.0,
            stop_loss=0.0,
            take_profit_1=0.0,
            take_profit_2=0.0,
            sl_distance_pips=0.0,
            tp1_distance_pips=0.0,
            tp2_distance_pips=0.0,
            risk_pct_target=risk_pct,
            actual_risk_usd=0.0,
            actual_risk_idr=0.0,
            actual_risk_pct=0.0,
            tp1_reward_usd=0.0,
            tp1_reward_idr=0.0,
            tp2_reward_usd=0.0,
            tp2_reward_idr=0.0,
            effective_rr_tp2=0.0,
            rejection_reasons=["Harga referensi belum tersedia. Pastikan sumber data valid."],
        )

    # Tentukan jarak SL logis berbasis ATR M15 (atau minimum broker)
    m15 = signal.snapshots.get("M15")
    atr = m15.atr if (m15 and m15.atr > 0) else (spec.min_sl_pips * 1.5 * spec.pip_size)
    sl_dist = max(atr * 1.5, spec.min_sl_pips * spec.pip_size)

    if planned_dir == "BUY":
        sl_price = round(ref_price - sl_dist, d)
        tp1_price = round(ref_price + sl_dist * 1.5, d)
        tp2_price = round(ref_price + sl_dist * 2.0, d)
    else:
        sl_price = round(ref_price + sl_dist, d)
        tp1_price = round(ref_price - sl_dist * 1.5, d)
        tp2_price = round(ref_price - sl_dist * 2.0, d)

    # Jika sinyal sistem memang BUY/SELL dan arahnya sama, pakai SL & TP resmi dari sinyal
    if signal.status == planned_dir and signal.stop_loss and signal.take_profit:
        sl_price = round(signal.stop_loss, d)
        sl_dist = abs(ref_price - sl_price)
        tp1_price = round(
            ref_price + (sl_dist * 1.5 if planned_dir == "BUY" else -sl_dist * 1.5), d
        )
        tp2_price = round(signal.take_profit, d)

    r_cfg = RiskConfig(
        account_balance=max(cap_usd, 0.01),
        account_currency="USD",
        account_type=acct_type,
        risk_per_trade_pct=risk_pct,
        max_daily_risk_pct=max(risk_pct * 3.0, 2.0),
        target_rr=2.0,
        min_rr=1.3,
        commission_per_lot_usd=commission_per_lot_usd,
        slippage_pips=slippage_pips,
    )
    risk_eval = evaluate_trade_risk(
        spec.symbol,
        planned_dir,
        ref_price,
        sl_price,
        tp2_price,
        r_cfg,
        spread_pips=spread_pips if spread_pips is not None else signal.spread_pips,
    )

    warnings = list(risk_eval.warnings)
    rejections = list(risk_eval.rejection_reasons)
    rec_lot = risk_eval.recommended_lot
    actual_risk_usd = risk_eval.actual_risk_amount
    actual_risk_pct = risk_eval.actual_risk_pct
    tp2_reward_usd = risk_eval.potential_reward_amount

    # Jika modal sangat kecil sehingga risk_pct (mis. 0.5% dari Rp200rb = Rp1.000) < 0.01 lot,
    # tampilkan juga simulasi lot minimum 0.01 agar pemula tahu persis risikonya dalam Rupiah!
    pip_val = calculate_pip_value_per_lot(spec.symbol, ref_price, "USD", acct_type)
    sl_pips = abs(ref_price - sl_price) / spec.pip_size
    tp1_pips = abs(tp1_price - ref_price) / spec.pip_size
    tp2_pips = abs(tp2_price - ref_price) / spec.pip_size
    eff_spread = (
        spread_pips
        if spread_pips is not None
        else (signal.spread_pips if signal.spread_pips is not None else spec.default_spread_pips)
    )

    if rec_lot < spec.min_lot:
        min_lot_risk_usd = (sl_pips + eff_spread + slippage_pips) * pip_val * spec.min_lot
        min_lot_risk_pct = (min_lot_risk_usd / cap_usd * 100.0) if cap_usd > 0 else 100.0
        if min_lot_risk_pct <= 5.0:
            # Masih terukur untuk lot terkecil 0.01 di akun Cent, beri peringatan transparan
            rec_lot = spec.min_lot
            actual_risk_usd = min_lot_risk_usd
            actual_risk_pct = min_lot_risk_pct
            tp2_reward_usd = max(0.0, (tp2_pips - eff_spread - slippage_pips) * pip_val * rec_lot)
            rejections = [r for r in rejections if "lebih kecil dari lot minimum" not in r.lower()]
            warnings.append(
                f"Karena modal kecil (${cap_usd:,.2f}), lot minimum broker adalah {spec.min_lot:.2f} lot "
                f"({acct_type.upper()}), sehingga risiko aktual menjadi {actual_risk_pct:.2f}% "
                f"(~Rp{actual_risk_usd * rate:,.0f}) — sedikit di atas target {risk_pct:.2f}%. "
                "Pastikan Anda nyaman dengan nominal risiko tersebut."
            )
        else:
            warnings.append(
                f"Bahkan dengan lot terkecil {spec.min_lot:.2f} ({acct_type.upper()}), risiko mencapai "
                f"~Rp{min_lot_risk_usd * rate:,.0f} ({min_lot_risk_pct:.1f}% dari modal). "
                "Sangat berisiko — sebaiknya gunakan Akun Cent pada pair Forex (seperti EURUSD) atau tambah modal latihan."
            )

    tp1_reward_usd = (
        max(0.0, (tp1_pips - eff_spread - slippage_pips) * pip_val * rec_lot)
        if rec_lot > 0
        else 0.0
    )

    if account_mode.upper() == "REAL" and cap_usd < 25.0:
        warnings.append(
            "Mode Uang Asli modal kecil: anggap modal awal sebagai latihan psikologi (wajib Akun Cent & wajib Stop Loss)."
        )

    feasible = len(rejections) == 0 and rec_lot >= spec.min_lot
    steps = [
        f"1. Pastikan jenis akun di broker Anda adalah **Akun {acct_type.upper()}** ({account_mode.upper()}).",
        f"2. Buka chart **{spec.symbol}** di MetaTrader 5 lalu tekan **`F9` (New Order)**.",
        f"3. Isi **Volume:** `{rec_lot:.2f}` lot.",
        f"4. Isi **Stop Loss (SL):** `{sl_price:.{d}f}` (batas rugi maksimal ~Rp{actual_risk_usd * rate:,.0f} / ${actual_risk_usd:,.2f}).",
        f"5. Isi **Take Profit (TP):** `{tp2_price:.{d}f}` (target 1:2 ~Rp{tp2_reward_usd * rate:,.0f} / ${tp2_reward_usd:,.2f}) "
        f"atau TP1 konservatif `{tp1_price:.{d}f}` (~Rp{tp1_reward_usd * rate:,.0f}).",
        f"6. Hanya klik **`{planned_dir} by Market`** jika status sinyal sistem sudah terkonfirmasi `{planned_dir}` (jangan paksa saat `WAIT`).",
    ]

    return TradeSetupPlan(
        pair=spec.symbol,
        account_mode_label=account_mode.upper(),
        capital_input=capital_amount,
        capital_currency=ccy,
        usd_idr_rate=rate,
        capital_usd=round(cap_usd, 2),
        capital_idr=round(cap_idr, 0),
        recommended_account_type=acct_type,
        account_type_reason_id=acct_reason,
        direction=planned_dir,
        signal_status_note_id=sig_note,
        feasible=feasible,
        recommended_lot=round(rec_lot, 2),
        entry_price=round(ref_price, d),
        stop_loss=sl_price,
        take_profit_1=tp1_price,
        take_profit_2=tp2_price,
        sl_distance_pips=round(sl_pips, 1),
        tp1_distance_pips=round(tp1_pips, 1),
        tp2_distance_pips=round(tp2_pips, 1),
        risk_pct_target=risk_pct,
        actual_risk_usd=round(actual_risk_usd, 2),
        actual_risk_idr=round(actual_risk_usd * rate, 0),
        actual_risk_pct=round(actual_risk_pct, 2),
        tp1_reward_usd=round(tp1_reward_usd, 2),
        tp1_reward_idr=round(tp1_reward_usd * rate, 0),
        tp2_reward_usd=round(tp2_reward_usd, 2),
        tp2_reward_idr=round(tp2_reward_usd * rate, 0),
        effective_rr_tp2=risk_eval.effective_rr,
        warnings=warnings,
        rejection_reasons=rejections,
        step_by_step_mt5_id=steps,
    )


def analyze_open_position(
    pos: OpenPositionInfo,
    signal: Optional[SignalResult],
    news: Optional[MarketNewsResult] = None,
    usd_idr_rate: float = 16_000.0,
) -> OpenPositionAdvice:
    """Evaluasi posisi yang sedang berjalan: kapan harus Close, Geser SL, atau Tetap Tahan."""
    try:
        spec = get_pair_spec(pos.standard_pair)
        d = spec.digits
        pip_size = spec.pip_size
    except ValueError:
        d = 5
        pip_size = 0.0001

    profit_idr = pos.profit_usd * usd_idr_rate
    has_sl = pos.stop_loss > 0
    has_tp = pos.take_profit > 0

    # Hitung R berjalan & progres menuju TP
    floating_r: Optional[float] = None
    progress_pct: Optional[float] = None
    if has_sl:
        risk_dist = (
            (pos.price_open - pos.stop_loss)
            if pos.direction == "BUY"
            else (pos.stop_loss - pos.price_open)
        )
        cur_move = (
            (pos.price_current - pos.price_open)
            if pos.direction == "BUY"
            else (pos.price_open - pos.price_current)
        )
        if risk_dist > 0:
            floating_r = round(cur_move / risk_dist, 2)

    if has_tp:
        tp_dist = (
            (pos.take_profit - pos.price_open)
            if pos.direction == "BUY"
            else (pos.price_open - pos.take_profit)
        )
        cur_move = (
            (pos.price_current - pos.price_open)
            if pos.direction == "BUY"
            else (pos.price_open - pos.price_current)
        )
        if tp_dist > 0:
            progress_pct = round(max(-100.0, min(100.0, (cur_move / tp_dist) * 100.0)), 1)

    h4 = signal.snapshots.get("H4") if (signal and signal.data_valid) else None
    h1 = signal.snapshots.get("H1") if (signal and signal.data_valid) else None
    m15 = signal.snapshots.get("M15") if (signal and signal.data_valid) else None
    news_bias = news.overall_bias if (news and news.connected) else "NETRAL"

    reasons: List[str] = []

    # 1. Prioritas tertinggi: POSISI TANPA STOP LOSS -> Bahaya!
    if not has_sl:
        atr = m15.atr if (m15 and m15.atr > 0) else (pip_size * 25.0)
        emerg_sl = (
            round(pos.price_current - atr * 1.5, d)
            if pos.direction == "BUY"
            else round(pos.price_current + atr * 1.5, d)
        )
        reasons.append("Posisi ini BELUM memiliki Stop Loss (SL = 0), sangat berisiko menguras saldo jika harga berbalik tajam.")
        return OpenPositionAdvice(
            ticket=pos.ticket,
            pair=pos.standard_pair,
            broker_symbol=pos.broker_symbol,
            direction=pos.direction,
            volume=pos.volume,
            price_open=pos.price_open,
            price_current=pos.price_current,
            stop_loss=pos.stop_loss,
            take_profit=pos.take_profit,
            profit_usd=round(pos.profit_usd, 2),
            profit_idr=round(profit_idr, 0),
            floating_r=floating_r,
            progress_to_tp_pct=progress_pct,
            action_status="PASANG_SL_DARURAT",
            action_label_id="🚨 PASANG STOP LOSS SEGERA",
            headline_id=f"Bahaya: Posisi {pos.direction} #{pos.ticket} Belum Ada Stop Loss!",
            reasons_id=reasons,
            suggested_sl_adjustment=emerg_sl,
            next_step_id=(
                f"Di MT5, klik kanan posisi #{pos.ticket} → Modify or Delete → pasang Stop Loss "
                f"minimal di sekitar `{emerg_sl:.{d}f}` (atau sesuaikan di bawah/atas support/resistance terdekat)."
            ),
        )

    # Evaluasi keselarasan tren & momentum terhadap posisi
    want_trend = "BULLISH" if pos.direction == "BUY" else "BEARISH"
    opp_trend = "BEARISH" if pos.direction == "BUY" else "BULLISH"

    trend_against = False
    momentum_against = False
    if h1 is not None:
        if h1.trend_direction == opp_trend:
            trend_against = True
            reasons.append(f"Tren H1 sudah berbalik {h1.trend_direction} (berlawanan dengan posisi {pos.direction} Anda).")
        elif h1.trend_direction == want_trend:
            reasons.append(f"Tren H1 masih mendukung {want_trend}.")
    if m15 is not None:
        if (pos.direction == "BUY" and m15.rsi >= 72) or (pos.direction == "SELL" and m15.rsi <= 28):
            reasons.append(f"RSI M15 ({m15.rsi:.1f}) masuk area jenuh ({m15.rsi_zone}) — rawan koreksi balik.")
        if (pos.direction == "BUY" and m15.macd < m15.macd_signal and m15.macd_hist < 0) or (
            pos.direction == "SELL" and m15.macd > m15.macd_signal and m15.macd_hist > 0
        ):
            momentum_against = True
            reasons.append(f"Momentum MACD M15 sedang melemah/berlawanan ({m15.momentum_state}).")
    if news_bias == opp_trend:
        reasons.append(f"Sentimen berita terbaru cenderung {news_bias} (berlawanan dengan posisi {pos.direction}).")

    # Cek peringatan pembalikan dini dari chart_methods (Price Action / CHoCH / Divergensi / EMA 20)
    early_rev_against = False
    if signal is not None and signal.data_valid:
        if (pos.direction == "BUY" and signal.early_reversal_alert == "BEARISH_REVERSAL_RISK") or (
            pos.direction == "SELL" and signal.early_reversal_alert == "BULLISH_REVERSAL_RISK"
        ):
            early_rev_against = True
            reasons.append(
                "⚡ Peringatan Pembalikan Dini terdeteksi melawan posisi Anda: "
                + "; ".join(signal.early_reversal_reasons[:3])
            )

    # 2a. Perlindungan Profit Dini: sedang PROFIT (>= +0.35R) & muncul tanda pembalikan arah mendadak!
    if pos.profit_usd > 0 and early_rev_against and (floating_r is None or floating_r >= 0.35):
        be_sl = round(pos.price_open, d)
        reasons.insert(
            0,
            f"Posisi sedang profit ${pos.profit_usd:+,.2f} (~Rp{profit_idr:+,.0f}), "
            "tetapi grafik mulai menunjukkan tanda kelelahan/pembalikan arah mendadak.",
        )
        return OpenPositionAdvice(
            ticket=pos.ticket,
            pair=pos.standard_pair,
            broker_symbol=pos.broker_symbol,
            direction=pos.direction,
            volume=pos.volume,
            price_open=pos.price_open,
            price_current=pos.price_current,
            stop_loss=pos.stop_loss,
            take_profit=pos.take_profit,
            profit_usd=round(pos.profit_usd, 2),
            profit_idr=round(profit_idr, 0),
            floating_r=floating_r,
            progress_to_tp_pct=progress_pct,
            action_status="AMANKAN_PROFIT",
            action_label_id="⚡ WASPADA BALIK ARAH — AMANKAN PROFIT SEKARANG",
            headline_id=f"Tanda Pembalikan Terdeteksi Saat Profit ({pos.direction} #{pos.ticket})",
            reasons_id=reasons,
            suggested_sl_adjustment=be_sl,
            next_step_id=(
                f"Agar profit tidak berbalik menjadi rugi seperti kejadian sebelumnya: "
                f"(1) **Segera Close Order** untuk mengunci +${pos.profit_usd:,.2f} sekarang, ATAU "
                f"(2) **Geser SL ke titik Entry (`{be_sl:.{d}f}` / Break-Even)** supaya modal aman 100%!"
            ),
        )

    # 2b. Kasus sedang PROFIT signifikan (>= +1R atau >= 70% menuju TP)
    if pos.profit_usd > 0 and (
        (floating_r is not None and floating_r >= 1.0)
        or (progress_pct is not None and progress_pct >= 70.0)
    ):
        be_sl = round(pos.price_open, d)
        near_tp = progress_pct is not None and progress_pct >= 80.0
        if near_tp or momentum_against or trend_against:
            reasons.insert(
                0,
                f"Posisi sudah profit ${pos.profit_usd:+,.2f} (~Rp{profit_idr:+,.0f}) dan mendekati TP atau momentum mulai melemah.",
            )
            return OpenPositionAdvice(
                ticket=pos.ticket,
                pair=pos.standard_pair,
                broker_symbol=pos.broker_symbol,
                direction=pos.direction,
                volume=pos.volume,
                price_open=pos.price_open,
                price_current=pos.price_current,
                stop_loss=pos.stop_loss,
                take_profit=pos.take_profit,
                profit_usd=round(pos.profit_usd, 2),
                profit_idr=round(profit_idr, 0),
                floating_r=floating_r,
                progress_to_tp_pct=progress_pct,
                action_status="AMANKAN_PROFIT",
                action_label_id="✅ PERTIMBANGKAN CLOSE / KUNCI PROFIT",
                headline_id=f"Waktu Baik Mengamankan Profit ({pos.direction} #{pos.ticket})",
                reasons_id=reasons,
                suggested_sl_adjustment=be_sl,
                next_step_id=(
                    f"Pilihan aman: (1) Klik × di MT5 untuk **Close Order** dan kunci profit sekarang, ATAU "
                    f"(2) Geser SL ke titik Entry (`{be_sl:.{d}f}` / Break-Even) agar posisi bebas risiko sambil menunggu TP."
                ),
            )
        reasons.insert(
            0,
            f"Posisi sudah profit {floating_r:+.2f}R (${pos.profit_usd:+,.2f}). Anda bisa mengamankan modal dengan menggeser SL ke titik masuk.",
        )
        return OpenPositionAdvice(
            ticket=pos.ticket,
            pair=pos.standard_pair,
            broker_symbol=pos.broker_symbol,
            direction=pos.direction,
            volume=pos.volume,
            price_open=pos.price_open,
            price_current=pos.price_current,
            stop_loss=pos.stop_loss,
            take_profit=pos.take_profit,
            profit_usd=round(pos.profit_usd, 2),
            profit_idr=round(profit_idr, 0),
            floating_r=floating_r,
            progress_to_tp_pct=progress_pct,
            action_status="AMANKAN_PROFIT",
            action_label_id="🛡️ GESER SL KE BREAK-EVEN",
            headline_id=f"Profit Berjalan Bagus — Amankan dengan Geser SL ke `{be_sl:.{d}f}`",
            reasons_id=reasons,
            suggested_sl_adjustment=be_sl,
            next_step_id=(
                f"Geser SL ke titik Entry (`{be_sl:.{d}f}`) agar tidak bisa berbalik rugi, lalu biarkan menuju TP (`{pos.take_profit:.{d}f}`)."
            ),
        )

    # 3. Kasus sedang MINUS dan tren H1 + momentum M15 sudah berbalik melawan posisi
    if pos.profit_usd < 0 and trend_against and momentum_against:
        return OpenPositionAdvice(
            ticket=pos.ticket,
            pair=pos.standard_pair,
            broker_symbol=pos.broker_symbol,
            direction=pos.direction,
            volume=pos.volume,
            price_open=pos.price_open,
            price_current=pos.price_current,
            stop_loss=pos.stop_loss,
            take_profit=pos.take_profit,
            profit_usd=round(pos.profit_usd, 2),
            profit_idr=round(profit_idr, 0),
            floating_r=floating_r,
            progress_to_tp_pct=progress_pct,
            action_status="PERTIMBANGKAN_CLOSE",
            action_label_id="⚠️ WASPADA — PERTIMBANGKAN CUT LOSS",
            headline_id=f"Arah Market Berbalik Melawan Posisi {pos.direction} #{pos.ticket}",
            reasons_id=reasons,
            suggested_sl_adjustment=None,
            next_step_id=(
                "Pilihan disiplin: (1) Pertimbangkan **Close lebih awal** untuk menghemat kerugian dibanding menunggu SL penuh, "
                f"ATAU (2) Tetap biarkan SL (`{pos.stop_loss:.{d}f}`) bekerja. **JANGAN PERNAH geser SL menjauh atau tambah posisi baru!**"
            ),
        )

    # 4. Default sehat: SL & TP terpasang, kondisi masih dalam rentang rencana -> TAHAN / MENUNGGU
    if not reasons:
        reasons.append("Posisi masih bergerak normal di antara Entry, Stop Loss, dan Take Profit.")
    reasons.append(
        f"Stop Loss (`{pos.stop_loss:.{d}f}`) "
        + (f"dan Take Profit (`{pos.take_profit:.{d}f}`) sudah terpasang." if has_tp else "sudah terpasang (disarankan juga memasang Take Profit).")
    )
    return OpenPositionAdvice(
        ticket=pos.ticket,
        pair=pos.standard_pair,
        broker_symbol=pos.broker_symbol,
        direction=pos.direction,
        volume=pos.volume,
        price_open=pos.price_open,
        price_current=pos.price_current,
        stop_loss=pos.stop_loss,
        take_profit=pos.take_profit,
        profit_usd=round(pos.profit_usd, 2),
        profit_idr=round(profit_idr, 0),
        floating_r=floating_r,
        progress_to_tp_pct=progress_pct,
        action_status="TAHAN_MENUNGGU",
        action_label_id="⏳ TAHAN / MASIH MENUNGGU (HOLD)",
        headline_id=f"Posisi {pos.direction} #{pos.ticket} Masih Dalam Rencana — Tahan & Pantau",
        reasons_id=reasons,
        suggested_sl_adjustment=None,
        next_step_id=(
            "Biarkan rencana awal bekerja sampai menyentuh TP atau SL. Jangan terburu-buru menutup karena panik sesaat, "
            "dan jangan menggeser SL lebih jauh dari rencana."
        ),
    )
