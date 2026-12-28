"""Pengujian otomatis untuk risk_manager.py (sizing 0,5%, nilai pip, Cent vs Standard, validasi)."""

import pytest

from config import RiskConfig
from risk_manager import calculate_pip_value_per_lot, evaluate_trade_risk


def test_pip_value_eurusd_standard_and_cent():
    std = calculate_pip_value_per_lot("EURUSD", 1.1000, account_currency="USD", account_type="standard")
    cent = calculate_pip_value_per_lot("EURUSD", 1.1000, account_currency="USD", account_type="cent")
    assert std == pytest.approx(10.0, rel=1e-6)
    assert cent == pytest.approx(0.10, rel=1e-6)


def test_pip_value_usdjpy_accounts_for_exchange_rate():
    val = calculate_pip_value_per_lot("USDJPY", 150.0, account_currency="USD", account_type="standard")
    # (0.01 * 100,000) / 150 = 6.6667 USD/pip/lot
    assert val == pytest.approx(1000.0 / 150.0, rel=1e-5)


def test_risk_sizing_default_half_percent_approved():
    cfg = RiskConfig(
        account_balance=10_000.0,
        account_currency="USD",
        account_type="standard",
        risk_per_trade_pct=0.5,  # $50 budget
        target_rr=2.0,
        min_rr=1.5,
        slippage_pips=0.2,
    )
    # EURUSD BUY: Entry 1.1000, SL 1.0980 (20 pips), TP 1.1045 (45 pips)
    res = evaluate_trade_risk("EURUSD", "BUY", 1.1000, 1.0980, 1.1045, cfg, spread_pips=1.0)
    assert res.approved is True
    assert res.recommended_lot >= 0.01
    # Risiko aktual tidak boleh melebihi budget $50 (karena pembulatan lot KE BAWAH)
    assert res.actual_risk_amount <= 50.01
    assert res.effective_rr >= 1.5


def test_rejects_illogical_stop_loss_and_too_tight_sl():
    cfg = RiskConfig(account_balance=10_000.0, risk_per_trade_pct=0.5)
    # BUY tapi SL di ATAS entry -> wajib ditolak
    bad_side = evaluate_trade_risk("EURUSD", "BUY", 1.1000, 1.1020, 1.1040, cfg)
    assert bad_side.approved is False
    assert any("BAWAH" in r for r in bad_side.rejection_reasons)

    # SL terlalu sempit (3 pips < min 10 pips EURUSD) -> wajib ditolak
    tight = evaluate_trade_risk("EURUSD", "BUY", 1.1000, 1.0997, 1.1010, cfg)
    assert tight.approved is False
    assert any("terlalu sempit" in r.lower() for r in tight.rejection_reasons)


def test_rejects_daily_risk_limit_and_max_open_positions():
    cfg = RiskConfig(account_balance=10_000.0, risk_per_trade_pct=0.5, max_daily_risk_pct=2.0, max_open_positions=3)

    over_daily = evaluate_trade_risk(
        "EURUSD", "BUY", 1.1000, 1.0980, 1.1050, cfg, used_daily_risk_pct=1.8
    )
    assert over_daily.approved is False
    assert any("harian" in r.lower() for r in over_daily.rejection_reasons)

    over_pos = evaluate_trade_risk(
        "EURUSD", "BUY", 1.1000, 1.0980, 1.1050, cfg, open_simulated_positions=3
    )
    assert over_pos.approved is False
    assert any("maksimum" in r.lower() for r in over_pos.rejection_reasons)
