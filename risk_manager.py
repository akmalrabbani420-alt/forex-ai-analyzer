"""Modul manajemen risiko trading forex (berbasis simulasi, tanpa eksekusi otomatis).

Fitur:
- Risiko awal 0,5% dari saldo simulasi per transaksi (dapat dikonfigurasi).
- Kalkulasi nilai pip sesuai pair, contract size (Standard/Cent), dan mata uang akun.
- Perhitungan ukuran lot sesuai aturan minimum/step lot broker.
- Perhitungan biaya spread, komisi, dan estimasi slippage.
- Validasi minimum jarak Stop Loss, Risk/Reward minimum, batas risiko harian,
  serta batas jumlah posisi simulasi terbuka.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

from config import PairSpec, RiskConfig, get_pair_spec


@dataclass
class RiskCalculationResult:
    """Hasil evaluasi & kalkulasi ukuran posisi secara terukur."""

    approved: bool
    pair: str
    direction: str  # "BUY" atau "SELL"
    entry_price: float
    stop_loss: float
    take_profit: float
    account_balance: float
    account_currency: str
    account_type: str
    risk_pct_target: float
    risk_amount_budget: float
    sl_distance_pips: float
    tp_distance_pips: float
    pip_value_per_standard_lot: float
    recommended_lot: float
    actual_risk_amount: float
    actual_risk_pct: float
    potential_reward_amount: float
    gross_rr: float
    effective_rr: float
    estimated_spread_cost: float
    estimated_commission_cost: float
    estimated_slippage_cost: float
    total_trading_cost: float
    rejection_reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def get_contract_size(spec: PairSpec, account_type: str = "standard") -> float:
    """Ambil contract size sesuai jenis akun (standard vs cent)."""
    if account_type.lower() == "cent":
        return spec.contract_size_cent
    return spec.contract_size_standard


def calculate_pip_value_per_lot(
    pair: str,
    entry_price: float,
    account_currency: str = "USD",
    account_type: str = "standard",
    usd_to_account_rate: float = 1.0,
) -> float:
    """Hitung nilai 1 pip per 1.00 lot dalam mata uang akun.

    Memperhitungkan contract size, satuan pip, dan posisi mata uang akun:
    - Pair xxx/USD pada akun USD: pip_size * contract_size
    - Pair USD/xxx (mis. USDJPY) pada akun USD: (pip_size * contract_size) / entry_price
    - Akun selain USD (mis. IDR): dikalikan kurs usd_to_account_rate yang disediakan.
    """
    if entry_price <= 0:
        raise ValueError("Harga entry harus lebih besar dari 0.")
    spec = get_pair_spec(pair)
    contract_size = get_contract_size(spec, account_type)
    acct_ccy = account_currency.upper().strip()

    if spec.quote_currency == "USD":
        pip_val_usd = spec.pip_size * contract_size
    elif spec.base_currency == "USD":
        pip_val_usd = (spec.pip_size * contract_size) / entry_price
    else:
        # Cross pair fallback konservatif berbasis harga referensi
        pip_val_usd = (spec.pip_size * contract_size) / entry_price

    if acct_ccy == "USD":
        return pip_val_usd
    if usd_to_account_rate <= 0:
        raise ValueError("Kurs konversi USD ke mata uang akun harus > 0.")
    return pip_val_usd * usd_to_account_rate


def round_lot_down(raw_lot: float, lot_step: float) -> float:
    """Bulatkan lot KE BAWAH sesuai lot_step broker agar tidak melampaui batas risiko."""
    if raw_lot <= 0 or lot_step <= 0:
        return 0.0
    steps = math.floor((raw_lot + 1e-12) / lot_step)
    decimals = max(0, int(round(-math.log10(lot_step)))) if lot_step < 1 else 0
    return round(steps * lot_step, decimals)


def evaluate_trade_risk(
    pair: str,
    direction: str,
    entry_price: float,
    stop_loss: float,
    take_profit: float,
    config: Optional[RiskConfig] = None,
    *,
    spread_pips: Optional[float] = None,
    used_daily_risk_pct: float = 0.0,
    open_simulated_positions: int = 0,
    usd_to_account_rate: float = 1.0,
) -> RiskCalculationResult:
    """Validasi logika SL/TP, biaya transaksi, batas harian, dan hitung ukuran lot aman."""
    cfg = config or RiskConfig()
    spec = get_pair_spec(pair)
    side = direction.upper().strip()

    rejections: List[str] = []
    warnings: List[str] = []

    if side not in ("BUY", "SELL"):
        rejections.append(f"Arah transaksi tidak valid: '{direction}'. Harus BUY atau SELL.")

    if cfg.account_balance <= 0 or not math.isfinite(cfg.account_balance):
        rejections.append("Saldo akun simulasi harus angka valid dan lebih besar dari 0.")

    if (
        not all(math.isfinite(x) for x in (entry_price, stop_loss, take_profit))
        or entry_price <= 0
        or stop_loss <= 0
        or take_profit <= 0
    ):
        rejections.append("Harga Entry, Stop Loss, dan Take Profit harus angka valid > 0.")

    # Validasi arah logis SL & TP
    if side == "BUY":
        if stop_loss >= entry_price:
            rejections.append("Untuk posisi BUY, Stop Loss harus berada di BAWAH harga Entry.")
        if take_profit <= entry_price:
            rejections.append("Untuk posisi BUY, Take Profit harus berada di ATAS harga Entry.")
        sl_pips = max(0.0, (entry_price - stop_loss) / spec.pip_size)
        tp_pips = max(0.0, (take_profit - entry_price) / spec.pip_size)
    elif side == "SELL":
        if stop_loss <= entry_price:
            rejections.append("Untuk posisi SELL, Stop Loss harus berada di ATAS harga Entry.")
        if take_profit >= entry_price:
            rejections.append("Untuk posisi SELL, Take Profit harus berada di BAWAH harga Entry.")
        sl_pips = max(0.0, (stop_loss - entry_price) / spec.pip_size)
        tp_pips = max(0.0, (entry_price - take_profit) / spec.pip_size)
    else:
        sl_pips = 0.0
        tp_pips = 0.0

    # Validasi jarak SL minimum broker
    if sl_pips < spec.min_sl_pips:
        rejections.append(
            f"Jarak Stop Loss ({sl_pips:.1f} pips) terlalu sempit; "
            f"minimum aman untuk {spec.symbol} adalah {spec.min_sl_pips:.1f} pips."
        )

    # Validasi batas posisi simulasi terbuka
    if open_simulated_positions >= cfg.max_open_positions:
        rejections.append(
            f"Jumlah posisi simulasi terbuka ({open_simulated_positions}) sudah mencapai "
            f"batas maksimum ({cfg.max_open_positions})."
        )

    # Validasi sisa anggaran risiko harian
    remaining_daily_pct = cfg.max_daily_risk_pct - used_daily_risk_pct
    if remaining_daily_pct <= 0:
        rejections.append(
            f"Batas risiko harian ({cfg.max_daily_risk_pct:.2f}%) sudah tercapai "
            f"(terpakai {used_daily_risk_pct:.2f}%)."
        )
    elif cfg.risk_per_trade_pct > remaining_daily_pct:
        rejections.append(
            f"Risiko per transaksi ({cfg.risk_per_trade_pct:.2f}%) melebihi sisa batas "
            f"risiko harian ({remaining_daily_pct:.2f}%)."
        )

    eff_spread_pips = (
        float(spread_pips) if spread_pips is not None else spec.default_spread_pips
    )
    if eff_spread_pips > spec.max_allowed_spread_pips:
        rejections.append(
            f"Spread aktual ({eff_spread_pips:.2f} pips) melebihi batas maksimum "
            f"({spec.max_allowed_spread_pips:.2f} pips)."
        )

    pip_val_per_lot = (
        calculate_pip_value_per_lot(
            spec.symbol,
            entry_price,
            cfg.account_currency,
            cfg.account_type,
            usd_to_account_rate,
        )
        if entry_price > 0
        else 0.0
    )

    risk_budget = cfg.account_balance * (cfg.risk_per_trade_pct / 100.0)
    commission_per_lot = (
        cfg.commission_per_lot_usd
        if cfg.commission_per_lot_usd > 0
        else spec.default_commission_per_lot_usd
    )
    if cfg.account_currency.upper() != "USD":
        commission_per_lot = commission_per_lot * usd_to_account_rate

    # Total risiko per 1 lot mencakup SL + spread + estimasi slippage + komisi
    total_cost_pips_per_lot = eff_spread_pips + cfg.slippage_pips
    risk_per_lot = (sl_pips + total_cost_pips_per_lot) * pip_val_per_lot + commission_per_lot

    if risk_per_lot > 0 and sl_pips > 0 and len(rejections) == 0:
        raw_lot = risk_budget / risk_per_lot
        rec_lot = round_lot_down(raw_lot, spec.lot_step)
        if rec_lot < spec.min_lot:
            rejections.append(
                f"Ukuran posisi terhitung ({raw_lot:.4f} lot) lebih kecil dari lot minimum "
                f"broker ({spec.min_lot:.2f} lot) untuk risiko {cfg.risk_per_trade_pct:.2f}%. "
                "Pertimbangkan akun Cent atau saldo simulasi lebih memadai."
            )
            rec_lot = 0.0
        elif rec_lot > spec.max_lot:
            warnings.append(
                f"Ukuran lot dibatasi ke maksimum broker ({spec.max_lot:.2f} lot)."
            )
            rec_lot = spec.max_lot
    else:
        rec_lot = 0.0

    # Hitung biaya & R:R kotor vs bersih (efektif setelah spread, slippage, komisi)
    gross_rr = (tp_pips / sl_pips) if sl_pips > 0 else 0.0
    spread_cost = eff_spread_pips * pip_val_per_lot * rec_lot
    slippage_cost = cfg.slippage_pips * pip_val_per_lot * rec_lot
    commission_cost = commission_per_lot * rec_lot
    total_cost = spread_cost + slippage_cost + commission_cost

    # Untuk evaluasi R:R efektif, hitung juga secara per-unit (independen dari lot)
    net_reward_pips = max(0.0, tp_pips - total_cost_pips_per_lot)
    eff_risk_pips = sl_pips + total_cost_pips_per_lot + (
        (commission_per_lot / pip_val_per_lot) if pip_val_per_lot > 0 else 0.0
    )
    effective_rr = (net_reward_pips / eff_risk_pips) if eff_risk_pips > 0 else 0.0

    if sl_pips > 0 and tp_pips > 0 and effective_rr < cfg.min_rr:
        rejections.append(
            f"Risk/Reward efektif setelah biaya ({effective_rr:.2f}) di bawah minimum "
            f"yang disyaratkan (1:{cfg.min_rr:.2f})."
        )

    actual_risk_amount = (sl_pips * pip_val_per_lot * rec_lot) + total_cost if rec_lot > 0 else 0.0
    actual_risk_pct = (
        (actual_risk_amount / cfg.account_balance) * 100.0
        if cfg.account_balance > 0 and rec_lot > 0
        else 0.0
    )
    potential_reward_amount = (
        max(0.0, (tp_pips * pip_val_per_lot * rec_lot) - total_cost) if rec_lot > 0 else 0.0
    )

    if rec_lot > 0 and total_cost > (actual_risk_amount * 0.25):
        warnings.append(
            "Biaya spread/komisi/slippage cukup tinggi (>25% dari total risiko). "
            "Pertimbangkan menunggu spread lebih sempit atau timeframe lebih tinggi."
        )

    return RiskCalculationResult(
        approved=len(rejections) == 0 and rec_lot >= spec.min_lot,
        pair=spec.symbol,
        direction=side,
        entry_price=round(entry_price, spec.digits),
        stop_loss=round(stop_loss, spec.digits),
        take_profit=round(take_profit, spec.digits),
        account_balance=round(cfg.account_balance, 2),
        account_currency=cfg.account_currency.upper(),
        account_type=cfg.account_type.lower(),
        risk_pct_target=cfg.risk_per_trade_pct,
        risk_amount_budget=round(risk_budget, 2),
        sl_distance_pips=round(sl_pips, 2),
        tp_distance_pips=round(tp_pips, 2),
        pip_value_per_standard_lot=round(pip_val_per_lot, 4),
        recommended_lot=rec_lot,
        actual_risk_amount=round(actual_risk_amount, 2),
        actual_risk_pct=round(actual_risk_pct, 3),
        potential_reward_amount=round(potential_reward_amount, 2),
        gross_rr=round(gross_rr, 2),
        effective_rr=round(effective_rr, 2),
        estimated_spread_cost=round(spread_cost, 2),
        estimated_commission_cost=round(commission_cost, 2),
        estimated_slippage_cost=round(slippage_cost, 2),
        total_trading_cost=round(total_cost, 2),
        rejection_reasons=rejections,
        warnings=warnings,
    )
