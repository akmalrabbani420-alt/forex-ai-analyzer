"""Pengujian otomatis untuk kesiapan Cloud Linux, .gitignore, st.secrets, dan proteksi PIN."""

from pathlib import Path
from unittest.mock import patch

import app as app_module
import config
from data_feed import PublicAPIDataFeed, clear_data_feed_caches


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_requirements_marks_metatrader5_windows_only():
    req_text = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8")
    mt5_lines = [ln.strip() for ln in req_text.splitlines() if "MetaTrader5" in ln]
    assert len(mt5_lines) == 1
    assert 'sys_platform == "win32"' in mt5_lines[0]


def test_gitignore_protects_sensitive_files():
    gi = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    for must_ignore in (".env", ".streamlit/secrets.toml", "*.db", "forex_assistant.db", ".venv/", ".backup_pre_upgrade/"):
        assert must_ignore in gi


def test_cloud_linux_defaults_to_public_api_and_disables_mt5():
    with patch.object(config.sys, "platform", "linux"):
        assert config.is_mt5_runtime_supported() is False
        assert config.is_cloud_environment() is True
        assert config.get_default_data_source_mode() == "public_api"


def test_public_api_falls_back_cleanly_to_csv_when_offline():
    clear_data_feed_caches()
    feed = PublicAPIDataFeed(fallback_to_csv=True)
    with patch("yfinance.Ticker", side_effect=RuntimeError("offline test")):
        bundle = feed.get_ohlcv("EURUSD", "M15", limit=120)
        assert bundle.quality.is_valid is True
        assert "Fallback CSV" in bundle.source_name
        assert len(bundle.df) == 120


def test_optional_pin_verification_constant_time():
    assert app_module._verify_pin_value("123456", "123456") is True
    assert app_module._verify_pin_value(" 123456 ", "123456") is True
    assert app_module._verify_pin_value("000000", "123456") is False


def test_get_secret_reads_env_safely(monkeypatch):
    monkeypatch.setenv("APP_ACCESS_PIN", "987654")
    assert config.get_secret("APP_ACCESS_PIN") == "987654"


def test_binance_vision_btcusd_parsing_and_broker_offset_calibration():
    from datetime import datetime, timedelta, timezone
    from unittest.mock import MagicMock

    clear_data_feed_caches()
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    base_ms = int((now - timedelta(minutes=15 * 60)).timestamp() * 1000)
    fake_klines = []
    for i in range(60):
        open_ms = base_ms + i * 15 * 60 * 1000
        p = 80000.0 + i * 10.0
        fake_klines.append([open_ms, str(p), str(p + 25.0), str(p - 20.0), str(p + 5.0), "12.5"])

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = fake_klines

    feed = PublicAPIDataFeed(fallback_to_csv=False, broker_price_offsets={"BTCUSD": -15.5})
    with patch("requests.get", return_value=mock_resp):
        bundle = feed.get_ohlcv("BTCUSD", "M15", limit=50)

    assert bundle.quality.is_valid is True
    assert "Binance Vision" in bundle.source_name
    assert "Kalibrasi MT5: -15.50" in bundle.source_detail
    # Last closed candle should reflect the -15.5 broker calibration offset
    assert float(bundle.df["close"].iloc[-1]) < 80600.0


def test_manual_journal_auto_diagnosis_and_close_trade_without_mt5(tmp_path):
    from journal import TradingJournalDB

    db = TradingJournalDB(db_path=tmp_path / "test_offline.db")
    # 1. Log already-closed manual trade (no MT5) -> must auto-diagnose
    tid1 = db.log_user_trade(
        pair="XAUUSD",
        timeframe="M15",
        direction="BUY",
        lot_size=0.01,
        planned_entry=3500.0,
        planned_sl=3490.0,
        planned_tp=3520.0,
        actual_entry=3500.0,
        actual_exit=3520.0,
        pnl_usd=20.0,
        account_mode="DEMO",
        mistake_tag="",
        lesson_note="Tunggu konfirmasi H1",
    )
    # 2. Log OPEN manual trade, then close it -> must compute R and auto-diagnose
    tid2 = db.log_user_trade(
        pair="EURUSD",
        timeframe="M15",
        direction="SELL",
        lot_size=0.05,
        planned_entry=1.10000,
        planned_sl=1.10200,
        planned_tp=1.09600,
    )
    r_mult = db.close_user_trade(tid2, actual_exit=1.10200, pnl_usd=-10.0)
    assert r_mult == -1.0

    df = db.list_user_trades()
    assert len(df) == 2
    row1 = df[df["id"] == tid1].iloc[0]
    row2 = df[df["id"] == tid2].iloc[0]
    assert "Profit" in str(row1["auto_diagnosis"])
    assert "Disiplin" in str(row1["mistake_tag"])
    assert "Rugi" in str(row2["auto_diagnosis"])
    assert row2["status"] == "CLOSED"


def test_journal_json_export_import_idempotent_and_mt5_report_parsers(tmp_path):
    from journal import TradingJournalDB, parse_mt5_report_file

    db1 = TradingJournalDB(db_path=tmp_path / "src.db")
    db1.log_user_trade(
        pair="BTCUSD",
        timeframe="M15",
        direction="BUY",
        lot_size=0.01,
        planned_entry=50000.0,
        planned_sl=49500.0,
        planned_tp=51000.0,
        actual_entry=50000.0,
        actual_exit=51000.0,
        pnl_usd=10.0,
    )
    exported = db1.export_journal_json()

    db2 = TradingJournalDB(db_path=tmp_path / "dst.db")
    t1, _ = db2.import_journal_json(exported)
    t2, _ = db2.import_journal_json(exported)
    assert t1 == 1
    assert t2 == 0  # Idempoten, tidak boleh duplikat

    csv_bytes = (
        "Position,Time,Symbol,Type,Volume,Price,S / L,T / P,Time.1,Price.1,Commission,Swap,Profit\n"
        "99001,2026.12.28 10:00:00,XAUUSD.vx,sell,0.02,3588.83,3595.00,3575.00,2026.12.28 11:00:00,3580.00,-0.20,0.00,17.66\n"
    ).encode("utf-8")
    csv_recs = parse_mt5_report_file(csv_bytes, "history.csv", account_mode="DEMO")
    assert len(csv_recs) == 1
    assert csv_recs[0].standard_pair == "XAUUSD"
    assert csv_recs[0].position_id == 99001

    html_bytes = (
        "<html><body><table>"
        "<tr><th>Time</th><th>Position</th><th>Symbol</th><th>Type</th><th>Volume</th><th>Price</th><th>S / L</th><th>T / P</th><th>Time</th><th>Price</th><th>Commission</th><th>Swap</th><th>Profit</th></tr>"
        "<tr><td>2026.12.28 12:00:00</td><td>99002</td><td>BTCUSD.vx</td><td>buy</td><td>0.01</td><td>48100.00</td><td>47800.00</td><td>48700.00</td><td>2026.12.28 13:00:00</td><td>48500.00</td><td>0.00</td><td>0.00</td><td>4.00</td></tr>"
        "</table></body></html>"
    ).encode("utf-8")
    html_recs = parse_mt5_report_file(html_bytes, "ReportHistory.html", account_mode="DEMO")
    assert len(html_recs) == 1
    assert html_recs[0].standard_pair == "BTCUSD"
    assert html_recs[0].position_id == 99002


def test_github_gist_journal_sync_private_push_and_pull(tmp_path):
    from unittest.mock import MagicMock
    from journal import GitHubGistJournalSync, TradingJournalDB

    db_laptop = TradingJournalDB(db_path=tmp_path / "laptop.db")
    db_laptop.log_user_trade(
        pair="EURUSD",
        timeframe="M15",
        direction="BUY",
        lot_size=0.02,
        planned_entry=1.08000,
        planned_sl=1.07800,
        planned_tp=1.08400,
        actual_entry=1.08000,
        actual_exit=1.08400,
        pnl_usd=8.0,
    )

    captured_body = {}

    def fake_post(url, headers=None, json=None, timeout=8):
        captured_body["payload"] = json
        resp = MagicMock()
        resp.status_code = 201
        resp.json.return_value = {"id": "secret_gist_123"}
        return resp

    sync = GitHubGistJournalSync(token="ghp_test_token", gist_id="")
    with patch("requests.post", side_effect=fake_post):
        ok_push, msg_push, new_id = sync.push_to_gist(db_laptop)

    assert ok_push is True
    assert new_id == "secret_gist_123"
    assert captured_body["payload"]["public"] is False  # Wajib PRIVATE!

    # Simulasikan HP/Cloud menarik data dari Private Gist yang sama
    db_phone = TradingJournalDB(db_path=tmp_path / "phone.db")
    mock_get = MagicMock()
    mock_get.status_code = 200
    mock_get.json.return_value = {
        "files": {
            GitHubGistJournalSync.GIST_FILENAME: {
                "content": captured_body["payload"]["files"][GitHubGistJournalSync.GIST_FILENAME]["content"]
            }
        }
    }
    with patch("requests.get", return_value=mock_get):
        ok_pull, _ = sync.pull_from_gist(db_phone)

    assert ok_pull is True
    assert len(db_phone.list_user_trades()) == 1
