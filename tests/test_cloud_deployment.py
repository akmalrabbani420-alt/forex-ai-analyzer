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
