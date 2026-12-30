"""Dashboard utama Streamlit — Forex AI Assistant (Intelligent Trading Analyst).

Antarmuka Bahasa Indonesia dengan 9 halaman lengkap:
1. Overview Market
2. Technical Analysis
3. Trading Signals
4. Risk Calculator
5. Economic Calendar
6. Backtesting
7. Trading Journal
8. AI Assistant
9. Settings & Data Sources

Keamanan:
- Aplikasi ini HANYA untuk analisis, simulasi, dan edukasi.
- Eksekusi order otomatis dinonaktifkan secara permanen (AUTO_TRADING_ENABLED = False).
"""

from __future__ import annotations

import hmac
import importlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import chart_methods as _chart_methods_mod
import data_feed as _data_feed_mod
import indicators as _indicators_mod
import journal as _journal_mod
import strategies as _strategies_mod
import strategy as _strategy_mod

# Pastikan hot-reload Streamlit Cloud selalu memuat modul terbaru saat git push
if not hasattr(_indicators_mod.TrendSnapshot, "candle_clv"):
    _indicators_mod = importlib.reload(_indicators_mod)
if not hasattr(_chart_methods_mod, "detect_smart_money_signals"):
    _chart_methods_mod = importlib.reload(_chart_methods_mod)
if not hasattr(_data_feed_mod, "clear_data_feed_caches") or not hasattr(
    _data_feed_mod.PublicAPIDataFeed, "_fetch_binance_vision_ohlcv"
):
    _data_feed_mod = importlib.reload(_data_feed_mod)
if not hasattr(_journal_mod, "GitHubGistJournalSync") or not hasattr(
    _journal_mod, "parse_mt5_report_file"
):
    _journal_mod = importlib.reload(_journal_mod)
if not hasattr(_strategy_mod, "clear_signal_cache"):
    _strategies_mod = importlib.reload(_strategies_mod)
    _strategy_mod = importlib.reload(_strategy_mod)

from ai_assistant import (
    AssistantContext,
    ExternalLLMAdapter,
    answer_user_question,
    build_initial_ai_greeting,
    get_wib_greeting,
)
from backtest import run_backtest
from config import (
    ALL_PAIRS,
    ANALYSIS_TIMEFRAMES,
    AUTO_TRADING_ENABLED,
    DATA_DIR,
    DB_PATH,
    PRIMARY_PAIRS,
    SAFETY_DISCLAIMER_ID,
    IndicatorConfig,
    NewsConfig,
    RiskConfig,
    StrategyConfig,
    get_default_data_source_mode,
    get_pair_spec,
    get_secret,
    is_cloud_environment,
    is_mt5_runtime_supported,
)
from data_feed import (
    CSVDataFeed,
    DataFeed,
    MarketDataBundle,
    MT5AccountSnapshot,
    MT5DataFeed,
    OpenPositionInfo,
    PublicAPIDataFeed,
    clear_data_feed_caches,
    export_mt5_history_to_csv,
)
from indicators import INDICATOR_EXPLANATIONS_ID, compute_indicators
from journal import GitHubGistJournalSync, TradingJournalDB, parse_mt5_report_file
from market_news import (
    CombinedRecommendation,
    MarketNewsResult,
    combine_technical_and_news,
    fetch_market_news,
)
from news_calendar import (
    CalendarFetchResult,
    check_news_blackout,
    fetch_economic_calendar,
    load_calendar_from_csv,
)
from risk_manager import evaluate_trade_risk
from strategy import SignalResult, clear_signal_cache, generate_signal
from trade_planner import (
    OpenPositionAdvice,
    TradeSetupPlan,
    analyze_open_position,
    build_trade_setup_plan,
)


st.set_page_config(
    page_title="Forex AI Assistant — Intelligent Trading Analyst",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="auto",
)

# Gaya antarmuka modern, responsif di HP (mobile browser) maupun desktop
st.markdown(
    """
    <style>
    .signal-card {
        padding: 1.1rem 1.3rem;
        border-radius: 12px;
        border: 1px solid rgba(128,128,128,0.25);
        margin-bottom: 1rem;
        word-wrap: break-word;
    }
    .sig-buy { background: rgba(16, 185, 129, 0.14); border-left: 6px solid #10b981; }
    .sig-sell { background: rgba(239, 68, 68, 0.14); border-left: 6px solid #ef4444; }
    .sig-wait { background: rgba(245, 158, 11, 0.14); border-left: 6px solid #f59e0b; }
    .welcome-hero {
        padding: 1.15rem 1.4rem;
        border-radius: 14px;
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.16), rgba(56, 189, 248, 0.14));
        border: 1px solid rgba(56, 189, 248, 0.28);
        margin-bottom: 1rem;
    }
    .small-muted { color: #9ca3af; font-size: 0.88rem; }
    @media (max-width: 768px) {
        .block-container {
            padding-top: 1.2rem !important;
            padding-left: 0.8rem !important;
            padding-right: 0.8rem !important;
        }
        .welcome-hero, .signal-card {
            padding: 0.85rem 1rem !important;
        }
        .welcome-hero h3, .signal-card h3 {
            font-size: 1.1rem !important;
        }
        .signal-card h4 {
            font-size: 1.0rem !important;
        }
        button[kind="primary"], button[kind="secondary"] {
            min-height: 42px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _verify_pin_value(entered: str, expected: str) -> bool:
    return hmac.compare_digest(entered.strip().encode("utf-8"), expected.strip().encode("utf-8"))


def _enforce_optional_pin_gate(user_name: str) -> bool:
    """Kunci layar opsional memakai APP_ACCESS_PIN (dari Streamlit Secrets atau .env)."""
    expected_pin = get_secret("APP_ACCESS_PIN", "")
    if not expected_pin:
        return True

    if st.session_state.get("pin_authenticated", False):
        return True

    st.markdown(
        f"""
        <div class="welcome-hero" style="max-width:460px; margin: 2rem auto 1rem auto; text-align:center;">
            <h3 style="margin:0;">🔐 Forex AI Assistant</h3>
            <p style="margin:0.4rem 0 0 0;">Akses Pribadi — <b>{user_name}</b></p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        with st.form("pin_login_form"):
            pin_in = st.text_input(
                "Masukkan PIN / Kata Sandi Akses",
                type="password",
                placeholder="Ketik PIN pribadi Anda...",
            )
            submitted = st.form_submit_button("🔓 Masuk ke Dashboard", type="primary", width="stretch")
            if submitted:
                if _verify_pin_value(pin_in, expected_pin):
                    st.session_state["pin_authenticated"] = True
                    st.rerun()
                else:
                    st.error("PIN salah. Silakan coba lagi.")
        st.caption("Proteksi ini aktif karena `APP_ACCESS_PIN` diatur di Secrets / .env Anda.")
    return False


def _init_session_state() -> None:
    defaults = {
        "data_source_mode": get_default_data_source_mode(),
        "selected_pair": "EURUSD",
        "account_balance": 10_000.0,
        "account_currency": "USD",
        "account_type": "standard",
        "risk_per_trade_pct": 0.5,
        "max_daily_risk_pct": 2.0,
        "max_open_positions": 3,
        "target_rr": 2.0,
        "min_rr": 1.5,
        "commission_per_lot": 0.0,
        "slippage_pips": 0.3,
        "account_mode": "margin_cfd",
        "news_filter_enabled": True,
        "news_before_min": 30,
        "news_after_min": 30,
        "calendar_result": None,
        "news_cache_by_pair": {},
        "news_auto_refresh_min": 5,
        "news_auto_load": True,
        "decision_speed": "responsif",
        "mt5_last_sync_msg": "",
        "planner_capital": 200_000.0,
        "planner_currency": "IDR",
        "planner_usd_idr": 16_000.0,
        "planner_mode": "DEMO",
        "planner_acct_type": "auto",
        "user_display_name": "Rabbani Akmal",
        "chat_history": [],
        "last_backtest": None,
        "custom_csv_files": {},
        "broker_price_offsets": {},
        "gist_initial_pulled": False,
        "gist_sync_status_msg": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _get_configs() -> tuple[IndicatorConfig, StrategyConfig, RiskConfig, NewsConfig]:
    ind_cfg = IndicatorConfig()
    strat_cfg = StrategyConfig(
        target_rr=float(st.session_state["target_rr"]),
        min_rr=float(st.session_state["min_rr"]),
        account_mode=str(st.session_state["account_mode"]),
        decision_speed=str(st.session_state.get("decision_speed", "responsif")),
    )
    risk_cfg = RiskConfig(
        account_balance=float(st.session_state["account_balance"]),
        account_currency=str(st.session_state["account_currency"]),
        account_type=str(st.session_state["account_type"]),
        risk_per_trade_pct=float(st.session_state["risk_per_trade_pct"]),
        max_daily_risk_pct=float(st.session_state["max_daily_risk_pct"]),
        max_open_positions=int(st.session_state["max_open_positions"]),
        target_rr=float(st.session_state["target_rr"]),
        min_rr=float(st.session_state["min_rr"]),
        commission_per_lot_usd=float(st.session_state["commission_per_lot"]),
        slippage_pips=float(st.session_state["slippage_pips"]),
    )
    news_cfg = NewsConfig(
        enabled=bool(st.session_state["news_filter_enabled"]),
        minutes_before_high_impact=int(st.session_state["news_before_min"]),
        minutes_after_high_impact=int(st.session_state["news_after_min"]),
    )
    return ind_cfg, strat_cfg, risk_cfg, news_cfg


def _build_data_feed() -> DataFeed:
    mode = st.session_state["data_source_mode"]
    if mode == "mt5" and is_mt5_runtime_supported():
        return MT5DataFeed(max_age_hours=96.0)
    if mode == "public_api" or (mode == "mt5" and not is_mt5_runtime_supported()):
        return PublicAPIDataFeed(
            max_age_hours=96.0,
            fallback_to_csv=True,
            broker_price_offsets=st.session_state.get("broker_price_offsets", {}),
        )
    return CSVDataFeed(
        data_dir=DATA_DIR,
        custom_files=st.session_state.get("custom_csv_files", {}),
    )


def _get_calendar(news_cfg: NewsConfig, force_refresh: bool = False) -> CalendarFetchResult:
    if force_refresh or st.session_state["calendar_result"] is None:
        st.session_state["calendar_result"] = fetch_economic_calendar(news_cfg, timeout_sec=6)
    return st.session_state["calendar_result"]


def _get_market_news(pair: str, force_refresh: bool = False) -> MarketNewsResult:
    """Ambil berita pasar untuk pair aktif, diperbarui otomatis sesuai interval (default 1 jam)."""
    cache: Dict[str, MarketNewsResult] = st.session_state["news_cache_by_pair"]
    refresh_min = int(st.session_state.get("news_auto_refresh_min", 60))
    existing = cache.get(pair)
    now = datetime.now(timezone.utc)

    need_fetch = force_refresh or existing is None
    if not need_fetch and existing is not None and refresh_min > 0:
        age_min = (now - existing.fetched_at_utc).total_seconds() / 60.0
        if age_min >= refresh_min:
            need_fetch = True

    if need_fetch:
        res = fetch_market_news(pair, max_articles=15, timeout_sec=6, now_utc=now)
        cache[pair] = res
        return res
    return existing  # type: ignore[return-value]


def _render_combined_verdict_card(comb: CombinedRecommendation, news: Optional[MarketNewsResult]) -> None:
    css_cls = (
        "sig-buy"
        if comb.verdict == "BUY"
        else ("sig-sell" if comb.verdict == "SELL" else "sig-wait")
    )
    news_updated = news.fetched_at_wib if news else "Belum dimuat"
    next_upd = (
        news.next_hourly_update_wib(int(st.session_state.get("news_auto_refresh_min", 60)))
        if (news and int(st.session_state.get("news_auto_refresh_min", 60)) > 0)
        else "Manual"
    )
    st.markdown(
        f"""
        <div class="signal-card {css_cls}">
            <h3 style="margin:0;">🧭 {comb.headline_id}</h3>
            <p style="margin:0.4rem 0 0 0;">
                <b>Keputusan Bersyarat:</b> {comb.verdict} &nbsp;|&nbsp;
                <b>Teknikal (H4/H1/M15):</b> {comb.technical_status} &nbsp;|&nbsp;
                <b>Sentimen Berita:</b> {comb.news_bias}
            </p>
            <p style="margin:0.35rem 0 0 0;">{comb.explanation_id}</p>
            <p class="small-muted" style="margin:0.3rem 0 0 0;">
                Berita diperbarui: {news_updated} &nbsp;|&nbsp; Pembaruan otomatis berikutnya: {next_upd}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_position_advice_card(adv: OpenPositionAdvice) -> None:
    css_cls = (
        "sig-buy"
        if adv.action_status == "AMANKAN_PROFIT"
        else ("sig-sell" if adv.action_status in ("PASANG_SL_DARURAT", "PERTIMBANGKAN_CLOSE") else "sig-wait")
    )
    r_txt = f"{adv.floating_r:+.2f}R" if adv.floating_r is not None else "N/A (tanpa SL)"
    prog_txt = f"{adv.progress_to_tp_pct:.0f}% menuju TP" if adv.progress_to_tp_pct is not None else "TP belum dipasang"
    st.markdown(
        f"""
        <div class="signal-card {css_cls}">
            <h4 style="margin:0;">{adv.action_label_id} — #{adv.ticket} {adv.broker_symbol} ({adv.direction} {adv.volume:.2f} lot)</h4>
            <p style="margin:0.35rem 0 0 0;">
                <b>Entry:</b> {adv.price_open} &nbsp;|&nbsp;
                <b>Sekarang:</b> {adv.price_current} &nbsp;|&nbsp;
                <b>SL:</b> {adv.stop_loss if adv.stop_loss > 0 else 'BELUM ADA!'} &nbsp;|&nbsp;
                <b>TP:</b> {adv.take_profit if adv.take_profit > 0 else 'Belum ada'}
            </p>
            <p style="margin:0.3rem 0 0 0;">
                <b>Floating:</b> ${adv.profit_usd:+,.2f} (~Rp{adv.profit_idr:+,.0f}) &nbsp;|&nbsp;
                <b>Satuan R:</b> {r_txt} &nbsp;|&nbsp;
                <b>Progres:</b> {prog_txt}
            </p>
            <p style="margin:0.3rem 0 0 0;"><b>Rekomendasi:</b> {adv.next_step_id}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    for reason in adv.reasons_id:
        st.caption(f"• {reason}")


def _evaluate_mt5_positions(
    feed: DataFeed,
    ind_cfg: IndicatorConfig,
    strat_cfg: StrategyConfig,
    risk_cfg: RiskConfig,
    news_cfg: NewsConfig,
    cal_result: Optional[CalendarFetchResult],
    usd_idr_rate: float,
) -> tuple[MT5AccountSnapshot, list[OpenPositionAdvice]]:
    """Baca posisi aktif dari MT5 (Read-Only) dan analisis status Close / Tahan."""
    if not is_mt5_runtime_supported():
        return (
            MT5AccountSnapshot(
                connected=False,
                status_message=(
                    "Mode Cloud/Linux aktif: koneksi langsung ke aplikasi MT5 desktop hanya "
                    "tersedia saat dijalankan di laptop Windows. Gunakan fitur Simulasi Cek Posisi "
                    "Manual di bawah untuk memantau posisi dari HP!"
                ),
            ),
            [],
        )
    mt5_reader = MT5DataFeed(max_age_hours=96.0)
    acct_snap = mt5_reader.get_account_and_open_positions()
    advice_list: list[OpenPositionAdvice] = []
    if not acct_snap.connected or not acct_snap.positions:
        return acct_snap, advice_list

    for pos in acct_snap.positions:
        pos_signal: Optional[SignalResult] = None
        pos_news: Optional[MarketNewsResult] = None
        try:
            get_pair_spec(pos.standard_pair)
            _, pos_signal = _analyze_pair(
                feed, pos.standard_pair, ind_cfg, strat_cfg, risk_cfg, news_cfg, cal_result
            )
            pos_news = st.session_state["news_cache_by_pair"].get(pos.standard_pair)
        except ValueError:
            pos_signal = None
        advice_list.append(
            analyze_open_position(pos, pos_signal, pos_news, usd_idr_rate=usd_idr_rate)
        )
    return acct_snap, advice_list


def _render_news_list(news: Optional[MarketNewsResult], max_show: int = 8) -> None:
    if news is None:
        st.info("Berita pasar belum dimuat. Klik **Segarkan Berita & Sinyal** di sidebar kiri.")
        return
    if not news.connected:
        st.warning(f"🔴 {news.status_message}")
        return

    n1, n2, n3, n4 = st.columns(4)
    n1.metric("Sentimen Berita", news.overall_bias, f"Skor bobot: {news.weighted_score:+.1f}")
    n2.metric("Berita Bullish (Naik)", news.bullish_count)
    n3.metric("Berita Bearish (Turun)", news.bearish_count)
    n4.metric("Berita Netral", news.neutral_count)
    st.caption(
        f"Sumber aktif: {', '.join(news.sources_used)} | Diperbarui: {news.fetched_at_wib} | "
        f"{news.summary_id}"
    )

    if not news.articles:
        st.info(f"Belum ada berita terbaru yang relevan untuk {news.pair}.")
        return

    for art in news.articles[:max_show]:
        badge = "🟢 BULLISH" if art.sentiment == "BULLISH" else ("🔴 BEARISH" if art.sentiment == "BEARISH" else "⚪ NETRAL")
        link_md = f"[{art.title}]({art.link})" if art.link else art.title
        st.markdown(
            f"**{badge}** — {link_md}  \n"
            f"<span class='small-muted'>🕒 {art.published_wib} ({art.age_label_id()}) | "
            f"Sumber: {art.source} | {art.impact_explanation_id}</span>",
            unsafe_allow_html=True,
        )


def _analyze_pair(
    feed: DataFeed,
    pair: str,
    ind_cfg: IndicatorConfig,
    strat_cfg: StrategyConfig,
    risk_cfg: RiskConfig,
    news_cfg: NewsConfig,
    cal_result: Optional[CalendarFetchResult],
) -> tuple[Dict[str, MarketDataBundle], SignalResult]:
    bundles = feed.get_multi_timeframe(pair, ANALYSIS_TIMEFRAMES, limit=400)
    m15_b = bundles.get("M15")
    ref_time = (
        m15_b.quality.last_timestamp_utc
        if m15_b and m15_b.quality.last_timestamp_utc
        else datetime.now(timezone.utc)
    )
    blackout = (
        check_news_blackout(pair, ref_time, cal_result.events, news_cfg)
        if cal_result and cal_result.connected
        else None
    )
    signal = generate_signal(
        pair,
        bundles,
        indicator_cfg=ind_cfg,
        strategy_cfg=strat_cfg,
        risk_cfg=risk_cfg,
        news_blackout=blackout,
    )
    return bundles, signal


def _build_plotly_chart(bundle: MarketDataBundle, ind_cfg: IndicatorConfig) -> go.Figure:
    spec = get_pair_spec(bundle.pair)
    df_ind = compute_indicators(bundle.df, ind_cfg).tail(160).copy()
    ts_wib = df_ind["timestamp"].dt.tz_convert("Asia/Jakarta")

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.58, 0.21, 0.21],
        subplot_titles=(
            f"{spec.display_name} — Timeframe {bundle.timeframe} (WIB)",
            "RSI (14)",
            "MACD (12, 26, 9)",
        ),
    )

    fig.add_trace(
        go.Candlestick(
            x=ts_wib,
            open=df_ind["open"],
            high=df_ind["high"],
            low=df_ind["low"],
            close=df_ind["close"],
            name="Candlestick",
            increasing_line_color="#10b981",
            decreasing_line_color="#ef4444",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(x=ts_wib, y=df_ind["ema_20"], name="EMA 20", line=dict(color="#38bdf8", width=1.4)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=ts_wib, y=df_ind["ema_50"], name="EMA 50", line=dict(color="#f59e0b", width=1.6)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=ts_wib, y=df_ind["ema_200"], name="EMA 200", line=dict(color="#f43f5e", width=2.0)),
        row=1,
        col=1,
    )

    # RSI
    fig.add_trace(
        go.Scatter(x=ts_wib, y=df_ind["rsi_14"], name="RSI(14)", line=dict(color="#a78bfa", width=1.6)),
        row=2,
        col=1,
    )
    fig.add_hline(y=70, line_dash="dash", line_color="#ef4444", opacity=0.6, row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="#10b981", opacity=0.6, row=2, col=1)
    fig.add_hline(y=50, line_dash="dot", line_color="#6b7280", opacity=0.5, row=2, col=1)

    # MACD
    hist_colors = ["#10b981" if v >= 0 else "#ef4444" for v in df_ind["macd_hist"].fillna(0)]
    fig.add_trace(
        go.Bar(x=ts_wib, y=df_ind["macd_hist"], name="Histogram", marker_color=hist_colors, opacity=0.7),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=ts_wib, y=df_ind["macd"], name="MACD", line=dict(color="#38bdf8", width=1.4)),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=ts_wib, y=df_ind["macd_signal"], name="Signal", line=dict(color="#f97316", width=1.4)),
        row=3,
        col=1,
    )

    fig.update_layout(
        height=720,
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(range=[0, 100], row=2, col=1)
    return fig


def _render_signal_banner(signal: SignalResult) -> None:
    css_cls = (
        "sig-buy"
        if signal.status == "BUY"
        else ("sig-sell" if signal.status == "SELL" else "sig-wait")
    )
    spec = get_pair_spec(signal.pair)
    price_txt = (
        f"{signal.reference_price:.{spec.digits}f}"
        if signal.reference_price is not None
        else "Data tidak tersedia"
    )
    st.markdown(
        f"""
        <div class="signal-card {css_cls}">
            <h3 style="margin:0;">{signal.pair} — Status Sinyal: {signal.status}</h3>
            <p style="margin:0.35rem 0 0 0;">
                <b>Skor Aturan:</b> {signal.rule_score_label} &nbsp;|&nbsp;
                <b>Harga Referensi:</b> {price_txt} &nbsp;|&nbsp;
                <b>Candle Terakhir:</b> {signal.timestamp_wib}
            </p>
            <p class="small-muted" style="margin:0.25rem 0 0 0;">Sumber: {signal.price_source}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    assert AUTO_TRADING_ENABLED is False, "Keamanan: eksekusi otomatis harus nonaktif."
    _init_session_state()

    user_name = str(st.session_state.get("user_display_name", "Rabbani Akmal")).strip() or "Rabbani Akmal"
    if not _enforce_optional_pin_gate(user_name):
        return

    db = TradingJournalDB(DB_PATH)
    gist_sync = GitHubGistJournalSync()
    if (
        gist_sync.is_configured()
        and gist_sync.gist_id
        and not st.session_state.get("gist_initial_pulled", False)
    ):
        _, pull_msg = gist_sync.pull_from_gist(db)
        st.session_state["gist_initial_pulled"] = True
        st.session_state["gist_sync_status_msg"] = pull_msg

    ind_cfg, strat_cfg, risk_cfg, news_cfg = _get_configs()
    mt5_supported = is_mt5_runtime_supported()
    cloud_mode = is_cloud_environment()
    if not mt5_supported and st.session_state["data_source_mode"] == "mt5":
        st.session_state["data_source_mode"] = "public_api"

    feed = _build_data_feed()
    conn_status = feed.get_connection_status()

    # =========================================================================
    # SIDEBAR NAVIGASI
    # =========================================================================
    salut_wib, wish_wib = get_wib_greeting(user_name)

    with st.sidebar:
        st.title("📊 Forex AI Assistant")
        st.caption(f"👋 Welcome, **{user_name}** — Intelligent Trading Analyst")
        if cloud_mode:
            st.caption("☁️ Mode Cloud 24 Jam (Akses HP & Laptop)")
        if get_secret("APP_ACCESS_PIN", ""):
            if st.button("🔒 Kunci / Keluar", width="stretch"):
                st.session_state["pin_authenticated"] = False
                st.rerun()

        page = st.radio(
            "Navigasi Halaman",
            options=[
                "1. Overview Market",
                "2. Technical Analysis",
                "3. Trading Signals & Live Monitor",
                "4. Trade Planner & Risk",
                "5. News & Economic Calendar",
                "6. Backtesting",
                "7. Trading Journal",
                "8. AI Assistant",
                "9. Settings & Data Sources",
            ],
        )

        st.divider()
        selected_pair = st.selectbox(
            "Pair Aktif",
            options=ALL_PAIRS,
            index=ALL_PAIRS.index(st.session_state["selected_pair"]),
            format_func=lambda p: f"{p} {'(Utama)' if p == 'EURUSD' else ''}",
        )
        st.session_state["selected_pair"] = selected_pair

        mode_labels = {
            "public_api": "🌐 API Publik Live (Binance BTC + Yahoo Forex/XAU)",
            "csv": "📁 CSV Historis Lokal",
            "mt5": "💻 MetaTrader 5 Lokal (Read-Only)",
        }
        available_modes = ["public_api", "mt5", "csv"] if mt5_supported else ["public_api", "csv"]
        if st.session_state["data_source_mode"] not in available_modes:
            st.session_state["data_source_mode"] = available_modes[0]
        chosen_mode = st.selectbox(
            "Sumber Data Harga",
            options=available_modes,
            index=available_modes.index(st.session_state["data_source_mode"]),
            format_func=lambda m: mode_labels[m],
        )
        if chosen_mode != st.session_state["data_source_mode"]:
            st.session_state["data_source_mode"] = chosen_mode
            st.rerun()

        speed_labels = {
            "responsif": "⚡ Responsif / Cepat (Multi-Metode)",
            "konservatif": "🛡️ Konservatif (Ketat 7/7)",
        }
        st.session_state["decision_speed"] = st.selectbox(
            "Kecepatan Keputusan Sinyal",
            options=["responsif", "konservatif"],
            index=0 if st.session_state.get("decision_speed", "responsif") == "responsif" else 1,
            format_func=lambda s: speed_labels[s],
        )

        refresh_map = {
            1: "Setiap 1 Menit (Cepat / Live)",
            5: "Setiap 5 Menit (Disarankan MT5)",
            15: "Setiap 15 Menit",
            60: "Setiap 1 Jam",
            0: "Manual Saja",
        }
        cur_ref = int(st.session_state.get("news_auto_refresh_min", 5))
        if cur_ref not in refresh_map:
            cur_ref = 5
        st.session_state["news_auto_refresh_min"] = st.selectbox(
            "Pembaruan Sinyal & Posisi",
            options=[1, 5, 15, 60, 0],
            index=[1, 5, 15, 60, 0].index(cur_ref),
            format_func=lambda m: refresh_map[m],
        )
        force_refresh_now = st.button("🔄 Segarkan Harga, Berita & Sinyal", width="stretch")
        if force_refresh_now:
            clear_data_feed_caches()
            clear_signal_cache()

        if st.session_state["data_source_mode"] == "public_api":
            spec_sb = get_pair_spec(selected_pair)
            cur_offsets: Dict[str, float] = dict(st.session_state.get("broker_price_offsets", {}))
            cur_off_val = float(cur_offsets.get(selected_pair, 0.0))
            with st.expander(
                f"🎯 Kalibrasi Harga MT5 ({selected_pair}: {cur_off_val:+.{spec_sb.digits}f})",
                expanded=False,
            ):
                st.caption(
                    "Jika harga Cloud (mis. XAUUSD Futures Yahoo) sedikit berbeda dari chart MT5 di HP Anda, "
                    "masukkan selisih harga (Harga MT5 − Harga Cloud) agar Entry, SL, dan TP selaras."
                )
                step_val = max(spec_sb.pip_size, 0.0001)
                new_off = st.number_input(
                    f"Selisih Harga MT5 {selected_pair}",
                    value=cur_off_val,
                    step=step_val,
                    format=f"%.{spec_sb.digits}f",
                    key=f"sb_cal_off_{selected_pair}",
                )
                c_cal1, c_cal2 = st.columns(2)
                if c_cal1.button("Terapkan", key=f"btn_apply_cal_{selected_pair}", width="stretch"):
                    if abs(new_off) > 1e-9:
                        cur_offsets[selected_pair] = float(new_off)
                    else:
                        cur_offsets.pop(selected_pair, None)
                    st.session_state["broker_price_offsets"] = cur_offsets
                    clear_data_feed_caches()
                    st.rerun()
                if c_cal2.button("Reset 0", key=f"btn_reset_cal_{selected_pair}", width="stretch"):
                    cur_offsets.pop(selected_pair, None)
                    st.session_state["broker_price_offsets"] = cur_offsets
                    clear_data_feed_caches()
                    st.rerun()

        status_icon = "🟢" if conn_status.connected else "🔴"
        st.info(
            f"{status_icon} **{conn_status.source_name}**\n\n"
            f"{conn_status.detail}\n\n"
            f"Dicek: `{conn_status.checked_at_wib}`"
        )
        st.warning("🔒 Auto-Trading: **NONAKTIF PERMANEN** (Hanya Analisis)")

    # Muat kalender ekonomi & berita pasar per jam
    cal_result: Optional[CalendarFetchResult] = st.session_state.get("calendar_result")
    if force_refresh_now:
        cal_result = _get_calendar(news_cfg, force_refresh=True)

    active_news: Optional[MarketNewsResult] = (
        _get_market_news(selected_pair, force_refresh=force_refresh_now)
        if (st.session_state.get("news_auto_load", True) or force_refresh_now)
        else st.session_state["news_cache_by_pair"].get(selected_pair)
    )

    # Fragment auto-refresh periodik (default 1 jam) agar berita & sinyal segar otomatis saat dashboard terbuka
    refresh_min = int(st.session_state.get("news_auto_refresh_min", 60))
    if refresh_min > 0:
        @st.fragment(run_every=refresh_min * 60)
        def _hourly_refresh_heartbeat() -> None:
            now_hb = datetime.now(timezone.utc)
            cached_n = st.session_state["news_cache_by_pair"].get(selected_pair)
            if cached_n is not None and (now_hb - cached_n.fetched_at_utc).total_seconds() >= (refresh_min * 60 - 5):
                _get_market_news(selected_pair, force_refresh=True)
                st.rerun()

        _hourly_refresh_heartbeat()

    # Analisis pair aktif + kesimpulan gabungan Teknikal + Berita
    bundles, active_signal = _analyze_pair(
        feed, selected_pair, ind_cfg, strat_cfg, risk_cfg, news_cfg, cal_result
    )
    combined_rec = combine_technical_and_news(active_signal, active_news)

    # Baca posisi MT5 berjalan (read-only) jika di halaman yang membutuhkannya
    mt5_acct_snap: Optional[MT5AccountSnapshot] = None
    open_pos_advice: list[OpenPositionAdvice] = []
    if page in (
        "1. Overview Market",
        "3. Trading Signals & Live Monitor",
        "8. AI Assistant",
    ):
        mt5_acct_snap, open_pos_advice = _evaluate_mt5_positions(
            feed,
            ind_cfg,
            strat_cfg,
            risk_cfg,
            news_cfg,
            cal_result,
            float(st.session_state["planner_usd_idr"]),
        )

    # Rencana modal aktif untuk dipakai di Planner & AI Assistant
    active_trade_plan: TradeSetupPlan = build_trade_setup_plan(
        pair=selected_pair,
        signal=active_signal,
        capital_amount=float(st.session_state["planner_capital"]),
        capital_currency=str(st.session_state["planner_currency"]),
        usd_idr_rate=float(st.session_state["planner_usd_idr"]),
        account_mode=str(st.session_state["planner_mode"]),
        account_type_override=str(st.session_state["planner_acct_type"]),
        risk_pct=float(st.session_state["risk_per_trade_pct"]),
    )

    # Kartu sapaan personal + peringatan keamanan di bagian atas
    st.markdown(
        f"""
        <div class="welcome-hero">
            <h3 style="margin:0;">{salut_wib}</h3>
            <p style="margin:0.35rem 0 0 0;">{wish_wib}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(f"⚠️ {SAFETY_DISCLAIMER_ID}")

    # =========================================================================
    # 1. OVERVIEW MARKET
    # =========================================================================
    if page == "1. Overview Market":
        st.header("1. Overview Market")
        st.write(
            "Ringkasan kondisi pasar multi-pair berdasarkan data aktual (H4 tren utama, "
            "H1 konfirmasi arah, M15 setup entry)."
        )

        col_a, col_b, col_c, col_d = st.columns(4)
        col_a.metric("Sumber Data Aktif", conn_status.mode.upper())
        col_b.metric("Status Koneksi", "Terhubung" if conn_status.connected else "Terputus")
        col_c.metric("Sentimen Berita", combined_rec.news_bias)
        col_d.metric("Kesimpulan Gabungan", combined_rec.verdict, combined_rec.alignment_status)

        _render_combined_verdict_card(combined_rec, active_news)
        _render_signal_banner(active_signal)

        if mt5_acct_snap and mt5_acct_snap.connected and open_pos_advice:
            st.subheader(
                f"⏱️ Posisi Berjalan di MT5 Anda ({mt5_acct_snap.account_mode} #{mt5_acct_snap.account_login})"
            )
            for adv in open_pos_advice:
                _render_position_advice_card(adv)

        with st.expander(f"📰 Berita Penggerak Pasar Terbaru — {selected_pair} (Update Tiap Jam)", expanded=True):
            _render_news_list(active_news, max_show=5)

        st.subheader("Pemindaian Pair Forex Utama (EURUSD, GBPUSD, USDJPY)")
        rows = []
        for p in PRIMARY_PAIRS:
            _, sig_p = _analyze_pair(feed, p, ind_cfg, strat_cfg, risk_cfg, news_cfg, cal_result)
            spec_p = get_pair_spec(p)
            h4_s = sig_p.snapshots.get("H4")
            h1_s = sig_p.snapshots.get("H1")
            m15_s = sig_p.snapshots.get("M15")
            rows.append(
                {
                    "Pair": p,
                    "Status": sig_p.status,
                    "Skor Aturan": f"{sig_p.rules_passed}/{sig_p.rules_total}",
                    "Konfirmasi": sig_p.confirmation_level,
                    "Harga Ref": f"{sig_p.reference_price:.{spec_p.digits}f}" if sig_p.reference_price else "-",
                    "Tren H4": h4_s.trend_direction if h4_s else "-",
                    "Tren H1": h1_s.trend_direction if h1_s else "-",
                    "RSI M15": f"{m15_s.rsi:.1f}" if m15_s else "-",
                    "Waktu Candle (WIB)": sig_p.timestamp_wib,
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        if active_signal.data_valid and active_signal.snapshots:
            st.subheader(f"Ringkasan Multi-Timeframe — {selected_pair}")
            tf_cols = st.columns(3)
            for idx, tf in enumerate(ANALYSIS_TIMEFRAMES):
                snap = active_signal.snapshots[tf]
                with tf_cols[idx]:
                    st.markdown(f"**Timeframe {tf}**")
                    st.metric("Arah Tren", snap.trend_direction, f"Kekuatan: {snap.trend_strength}")
                    st.write(
                        f"- RSI(14): `{snap.rsi:.2f}` ({snap.rsi_zone})\n"
                        f"- Momentum MACD: `{snap.momentum_state}`\n"
                        f"- ATR(14): `{snap.atr_pips:.1f} pips` ({snap.volatility_regime})"
                    )

    # =========================================================================
    # 2. TECHNICAL ANALYSIS
    # =========================================================================
    elif page == "2. Technical Analysis":
        st.header(f"2. Technical Analysis — {selected_pair}")
        tf_choice = st.segmented_control(
            "Pilih Timeframe Grafik",
            options=["H4", "H1", "M15"],
            default="M15",
        )
        tf_selected = tf_choice or "M15"
        bundle = bundles.get(tf_selected)

        if bundle is None or not bundle.quality.is_valid:
            st.error(
                "Data grafik tidak valid atau belum tersedia: "
                + ("; ".join(bundle.quality.errors) if bundle else "Bundle kosong.")
            )
        else:
            m1, m2, m3, m4 = st.columns(4)
            snap = active_signal.snapshots.get(tf_selected)
            spec = get_pair_spec(selected_pair)
            m1.metric("Close Terakhir", f"{snap.close_price:.{spec.digits}f}" if snap else "-")
            m2.metric("RSI (14)", f"{snap.rsi:.2f}" if snap else "-", snap.rsi_zone if snap else "")
            m3.metric("ATR (14)", f"{snap.atr_pips:.1f} pips" if snap else "-", snap.volatility_regime if snap else "")
            m4.metric(
                "Spread Aktual",
                f"{bundle.spread_pips:.2f} pips" if bundle.spread_pips is not None else "N/A (CSV/Publik)",
            )

            fig = _build_plotly_chart(bundle, ind_cfg)
            if snap:
                if snap.sr.nearest_support is not None:
                    fig.add_hline(
                        y=snap.sr.nearest_support,
                        line_dash="dot",
                        line_color="#22c55e",
                        annotation_text=f"Support {snap.sr.nearest_support:.{spec.digits}f}",
                        row=1,
                        col=1,
                    )
                if snap.sr.nearest_resistance is not None:
                    fig.add_hline(
                        y=snap.sr.nearest_resistance,
                        line_dash="dot",
                        line_color="#ef4444",
                        annotation_text=f"Resistance {snap.sr.nearest_resistance:.{spec.digits}f}",
                        row=1,
                        col=1,
                    )
            st.plotly_chart(fig, width="stretch")

            st.caption(
                f"Sumber: {bundle.source_name} ({bundle.source_detail}) | "
                f"Candle tertutup terakhir: {bundle.last_candle_time_wib} | "
                f"Total bar: {bundle.quality.row_count}"
            )

            if snap:
                c1, c2 = st.columns(2)
                with c1:
                    st.subheader("Level Support & Resistance Historis")
                    sup_txt = ", ".join(
                        f"`{lv.price:.{spec.digits}f}` ({lv.touches}x)" for lv in snap.sr.supports
                    ) or "Belum terdeteksi"
                    res_txt = ", ".join(
                        f"`{lv.price:.{spec.digits}f}` ({lv.touches}x)" for lv in snap.sr.resistances
                    ) or "Belum terdeteksi"
                    st.write(f"- **Support terdekat:** {sup_txt}")
                    st.write(f"- **Resistance terdekat:** {res_txt}")
                    st.write(f"- **Status Breakout:** `{snap.sr.breakout_status}`")
                with c2:
                    st.subheader("Ringkasan Indikator")
                    st.write(
                        f"- **EMA 20 / 50 / 200:** `{snap.ema_fast:.{spec.digits}f}` / "
                        f"`{snap.ema_mid:.{spec.digits}f}` / `{snap.ema_slow:.{spec.digits}f}`\n"
                        f"- **MACD / Signal / Hist:** `{snap.macd:.5f}` / `{snap.macd_signal:.5f}` / `{snap.macd_hist:.5f}`\n"
                        f"- **Struktur Tren:** `{snap.trend_direction}` ({snap.trend_strength})"
                    )

        with st.expander("📘 Penjelasan Indikator untuk Pemula", expanded=False):
            for title, desc in INDICATOR_EXPLANATIONS_ID.items():
                st.markdown(f"**{title}:** {desc}")

    # =========================================================================
    # 3. TRADING SIGNALS & LIVE MONITOR
    # =========================================================================
    elif page == "3. Trading Signals & Live Monitor":
        st.header(f"3. Trading Signals & Pantau Posisi MT5 — {selected_pair}")

        tab_sig, tab_mon = st.tabs([
            "📡 Sinyal Entry (BUY / SELL / WAIT)",
            "⏱️ Pantau Posisi MT5 (Kapan Harus Close / Tahan?)",
        ])

        with tab_sig:
            _render_combined_verdict_card(combined_rec, active_news)
            _render_signal_banner(active_signal)

            if active_signal.data_valid and active_signal.early_reversal_alert != "NONE":
                st.error(
                    f"⚡ **PERINGATAN PEMBALIKAN DINI ({active_signal.early_reversal_alert}):** "
                    + " | ".join(active_signal.early_reversal_reasons)
                )

            if active_signal.data_valid and active_signal.chart_methods:
                with st.expander("🔬 Analisa Multi-Metode Grafik (Pola Candle, Struktur BOS/CHoCH, & Divergensi RSI)", expanded=True):
                    mc1, mc2, mc3 = st.columns(3)
                    for idx_m, tf_m in enumerate(ANALYSIS_TIMEFRAMES):
                        cm = active_signal.chart_methods.get(tf_m)
                        if cm:
                            with (mc1, mc2, mc3)[idx_m]:
                                st.markdown(f"**Timeframe {tf_m}** — Bias: `{cm.composite_bias}` (`{cm.composite_score:+d}`)")
                                st.write(f"- **Struktur:** `{cm.structure.structure}` (`{cm.structure.event}`)")
                                pat_txt = ", ".join(p.name for p in cm.patterns) if cm.patterns else "Normal"
                                st.write(f"- **Pola Candle:** {pat_txt}")
                                st.write(f"- **Divergensi RSI:** `{cm.divergence.status}`")
                                st.caption(cm.structure.explanation_id)

            spec = get_pair_spec(selected_pair)
            d = spec.digits

            if active_signal.data_valid:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Harga Entry Acuan", f"{active_signal.entry_price:.{d}f}" if active_signal.entry_price else "-")
                c2.metric("Stop Loss (SL)", f"{active_signal.stop_loss:.{d}f}" if active_signal.stop_loss else "-")
                c3.metric("Take Profit (TP)", f"{active_signal.take_profit:.{d}f}" if active_signal.take_profit else "-")
                c4.metric(
                    "Risk / Reward Efektif",
                    f"1 : {active_signal.risk_reward:.2f}" if active_signal.risk_reward else "-",
                )

                st.info(f"**Catatan Eksekusi:** {active_signal.execution_note}")

                col_sup, col_unmet = st.columns(2)
                with col_sup:
                    st.subheader("✅ Indikator & Aturan Pendukung")
                    if active_signal.supporting_indicators:
                        for item in active_signal.supporting_indicators:
                            st.write(f"- {item}")
                    else:
                        st.write("- Belum ada kriteria yang terpenuhi.")

                with col_unmet:
                    st.subheader("⚠️ Kondisi yang Belum Terpenuhi")
                    if active_signal.unmet_conditions:
                        for item in active_signal.unmet_conditions:
                            st.write(f"- {item}")
                    else:
                        st.write("- Seluruh aturan telah terpenuhi.")

                st.subheader("🛑 Alasan Pembatalan Setup (Invalidasi)")
                st.write(active_signal.invalidation_reason)
                st.caption(
                    f"Timeframe dianalisis: {', '.join(active_signal.timeframes_analyzed)} | "
                    f"Skor aturan terukur (bukan klaim probabilitas profit): {active_signal.rule_score_label}"
                )

                if st.button("💾 Simpan Sinyal Ini ke Riwayat Sistem (SQLite)", type="primary"):
                    sig_id = db.save_system_signal(active_signal)
                    st.success(f"Sinyal sistem berhasil disimpan dengan ID #{sig_id}.")
            else:
                st.error("Pembuatan sinyal dihentikan otomatis karena validasi data gagal.")
                for err in active_signal.unmet_conditions:
                    st.write(f"- {err}")

        with tab_mon:
            st.subheader("Pemantau Posisi Berjalan Langsung dari MetaTrader 5 (Read-Only)")
            st.write(
                "Menampilkan status transaksi yang sedang terbuka di MetaTrader 5 Anda beserta "
                "saran objektif apakah **masih menunggu (HOLD)**, **geser SL ke Break-Even**, "
                "atau **pertimbangkan Close Order**. *(Aplikasi tidak menutup order secara otomatis).*"
            )
            if st.button("🔄 Cek Ulang Posisi MT5 Sekarang"):
                st.rerun()

            if mt5_acct_snap is None or not mt5_acct_snap.connected:
                msg = mt5_acct_snap.status_message if mt5_acct_snap else "MT5 belum terhubung."
                st.warning(f"🔴 {msg} Pastikan aplikasi MetaTrader 5 Anda sedang terbuka dan sudah login.")
            else:
                st.success(f"🟢 {mt5_acct_snap.status_message} (Dicek: {mt5_acct_snap.checked_at_wib})")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Mode Akun", f"{mt5_acct_snap.account_mode} #{mt5_acct_snap.account_login}")
                m2.metric("Balance", f"${mt5_acct_snap.balance:,.2f}")
                m3.metric("Equity", f"${mt5_acct_snap.equity:,.2f}")
                m4.metric("Floating PnL", f"${mt5_acct_snap.floating_profit:+,.2f}")

                if not open_pos_advice:
                    st.info("Saat ini **tidak ada posisi trading terbuka** di MetaTrader 5 Anda (status menunggu setup baru).")
                else:
                    for adv in open_pos_advice:
                        _render_position_advice_card(adv)

            with st.expander("🧪 Simulasi Cek Posisi Manual (Jika MT5 Sedang Tutup)", expanded=False):
                sm1, sm2, sm3 = st.columns(3)
                sim_pair = sm1.selectbox("Pair Posisi", ALL_PAIRS, index=ALL_PAIRS.index(selected_pair), key="sim_pos_pair")
                sim_dir = sm1.selectbox("Arah Posisi", ["BUY", "SELL"], key="sim_pos_dir")
                sim_vol = sm1.number_input("Lot", min_value=0.01, value=0.01, step=0.01, key="sim_pos_vol")
                sp_s = get_pair_spec(sim_pair)
                ref_p = active_signal.reference_price or 1.07000
                sim_open = sm2.number_input("Harga Entry Anda", value=float(ref_p), format=f"%.{sp_s.digits}f", key="sim_pos_open")
                sim_cur = sm2.number_input("Harga Sekarang", value=float(ref_p), format=f"%.{sp_s.digits}f", key="sim_pos_cur")
                sim_pnl = sm2.number_input("Floating PnL (USD)", value=0.0, step=1.0, key="sim_pos_pnl")
                sim_sl = sm3.number_input("Stop Loss Terpasang (0 jika belum)", value=0.0, format=f"%.{sp_s.digits}f", key="sim_pos_sl")
                sim_tp = sm3.number_input("Take Profit Terpasang (0 jika belum)", value=0.0, format=f"%.{sp_s.digits}f", key="sim_pos_tp")
                if st.button("Evaluasi Posisi Simulasi"):
                    fake_pos = OpenPositionInfo(
                        ticket=0,
                        broker_symbol=sim_pair,
                        standard_pair=sim_pair,
                        direction=sim_dir,
                        volume=sim_vol,
                        price_open=sim_open,
                        price_current=sim_cur,
                        stop_loss=sim_sl,
                        take_profit=sim_tp,
                        profit_usd=sim_pnl,
                        swap_usd=0.0,
                        opened_at_utc=datetime.now(timezone.utc),
                    )
                    sim_adv = analyze_open_position(
                        fake_pos,
                        active_signal if sim_pair == selected_pair else None,
                        active_news if sim_pair == selected_pair else None,
                        usd_idr_rate=float(st.session_state["planner_usd_idr"]),
                    )
                    _render_position_advice_card(sim_adv)

    # =========================================================================
    # 4. TRADE PLANNER & RISK CALCULATOR
    # =========================================================================
    elif page == "4. Trade Planner & Risk":
        st.header(f"4. Rencana Setelan Modal (Demo & Real) & Kalkulator Risiko — {selected_pair}")

        tab_plan, tab_calc = st.tabs([
            "🎯 Rencana Setelan Modal (mis. Rp200.000)",
            "🧮 Kalkulator Risiko Lanjutan",
        ])

        with tab_plan:
            st.write(
                "Masukkan nominal modal Anda (baik **Akun Demo** maupun **Uang Asli**, Rupiah atau USD). "
                "Sistem otomatis menghitung rekomendasi **Jenis Akun (Cent/Standard), Volume (Lot), "
                "Entry, Stop Loss, Take Profit 1 & 2**, serta estimasi rugi/untung dalam **Rupiah & USD**."
            )

            st.write("**Pilih Cepat Nominal Modal:**")
            p_cols = st.columns(4)
            if p_cols[0].button("Rp200.000 (Real/Cent)", width="stretch"):
                st.session_state["planner_capital"] = 200_000.0
                st.session_state["planner_currency"] = "IDR"
                st.session_state["planner_mode"] = "REAL"
                st.session_state["planner_acct_type"] = "auto"
                st.rerun()
            if p_cols[1].button("Rp500.000 (Real/Cent)", width="stretch"):
                st.session_state["planner_capital"] = 500_000.0
                st.session_state["planner_currency"] = "IDR"
                st.session_state["planner_mode"] = "REAL"
                st.session_state["planner_acct_type"] = "auto"
                st.rerun()
            if p_cols[2].button("Rp1.000.000 (Real/Cent)", width="stretch"):
                st.session_state["planner_capital"] = 1_000_000.0
                st.session_state["planner_currency"] = "IDR"
                st.session_state["planner_mode"] = "REAL"
                st.session_state["planner_acct_type"] = "auto"
                st.rerun()
            if p_cols[3].button("$100.000 (Akun Demo)", width="stretch"):
                st.session_state["planner_capital"] = 100_000.0
                st.session_state["planner_currency"] = "USD"
                st.session_state["planner_mode"] = "DEMO"
                st.session_state["planner_acct_type"] = "standard"
                st.rerun()

            pl1, pl2, pl3 = st.columns(3)
            with pl1:
                st.session_state["planner_mode"] = st.selectbox(
                    "Mode Akun", ["DEMO", "REAL"], index=0 if st.session_state["planner_mode"] == "DEMO" else 1
                )
                st.session_state["planner_currency"] = st.selectbox(
                    "Mata Uang Modal", ["IDR", "USD"], index=0 if st.session_state["planner_currency"] == "IDR" else 1
                )
                st.session_state["planner_capital"] = st.number_input(
                    f"Nominal Modal ({st.session_state['planner_currency']})",
                    min_value=1.0,
                    value=float(st.session_state["planner_capital"]),
                    step=50_000.0 if st.session_state["planner_currency"] == "IDR" else 100.0,
                )
            with pl2:
                st.session_state["planner_usd_idr"] = st.number_input(
                    "Kurs 1 USD ke IDR", min_value=1000.0, value=float(st.session_state["planner_usd_idr"]), step=100.0
                )
                st.session_state["planner_acct_type"] = st.selectbox(
                    "Jenis Akun Broker",
                    ["auto", "cent", "standard"],
                    index=["auto", "cent", "standard"].index(st.session_state["planner_acct_type"]),
                    format_func=lambda x: {"auto": "Otomatis (Cent < $100, Standard >= $100)", "cent": "Akun Cent", "standard": "Akun Standard"}[x],
                )
                plan_risk_pct = st.slider(
                    "Target Risiko per Transaksi (%)",
                    0.2,
                    2.0,
                    float(st.session_state["risk_per_trade_pct"]),
                    0.1,
                )
            with pl3:
                plan_dir_opt = st.selectbox(
                    "Arah Setup",
                    ["Ikuti Sinyal Sistem", "Simulasi BUY", "Simulasi SELL"],
                )
                sim_dir_val = (
                    "BUY" if plan_dir_opt == "Simulasi BUY" else ("SELL" if plan_dir_opt == "Simulasi SELL" else None)
                )

            plan = build_trade_setup_plan(
                pair=selected_pair,
                signal=active_signal,
                capital_amount=float(st.session_state["planner_capital"]),
                capital_currency=str(st.session_state["planner_currency"]),
                usd_idr_rate=float(st.session_state["planner_usd_idr"]),
                account_mode=str(st.session_state["planner_mode"]),
                account_type_override=str(st.session_state["planner_acct_type"]),
                risk_pct=float(plan_risk_pct),
                simulation_direction=sim_dir_val,
            )

            spec_p = get_pair_spec(plan.pair)
            dp = spec_p.digits
            st.divider()
            st.info(f"🏦 **Rekomendasi Jenis Akun:** {plan.account_type_reason_id}")
            if active_signal.status == "WAIT":
                st.warning(f"⏳ {plan.signal_status_note_id}")
            else:
                st.success(f"📡 {plan.signal_status_note_id}")

            for w in plan.warnings:
                st.warning(f"⚠️ {w}")
            for r in plan.rejection_reasons:
                st.error(f"❌ {r}")

            st.subheader(f"📋 Kartu Setelan MT5 Siap Salin — {plan.pair} ({plan.direction})")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Volume (Lot)", f"{plan.recommended_lot:.2f} lot", f"Akun {plan.recommended_account_type.upper()}")
            m2.metric("Entry Acuan", f"{plan.entry_price:.{dp}f}")
            m3.metric("Stop Loss (SL)", f"{plan.stop_loss:.{dp}f}", f"{plan.sl_distance_pips:.1f} pips")
            m4.metric("Take Profit Utama (1:2)", f"{plan.take_profit_2:.{dp}f}", f"TP1: {plan.take_profit_1:.{dp}f}")

            r1, r2, r3 = st.columns(3)
            r1.metric(
                "Batas Rugi Maksimal (jika SL kena)",
                f"Rp{plan.actual_risk_idr:,.0f}",
                f"-${plan.actual_risk_usd:,.2f} ({plan.actual_risk_pct:.2f}% modal)",
            )
            r2.metric(
                "Target Profit TP1 (1 : 1,5)",
                f"+Rp{plan.tp1_reward_idr:,.0f}",
                f"+${plan.tp1_reward_usd:,.2f}",
            )
            r3.metric(
                "Target Profit TP2 (1 : 2)",
                f"+Rp{plan.tp2_reward_idr:,.0f}",
                f"+${plan.tp2_reward_usd:,.2f}",
            )

            with st.expander("📌 Panduan Langkah Demi Langkah Masukkan ke MetaTrader 5", expanded=True):
                for step_line in plan.step_by_step_mt5_id:
                    st.write(step_line)

        with tab_calc:
            st.write(
                "Kalkulator risiko manual untuk menguji angka Entry, Stop Loss, Take Profit, batas risiko harian, "
                "dan biaya spread/komisi/slippage secara bebas."
            )

            spec = get_pair_spec(selected_pair)
            default_entry = active_signal.entry_price or (1.10000 if selected_pair == "EURUSD" else 150.0)
            default_sl = active_signal.stop_loss or (default_entry - 20 * spec.pip_size)
            default_tp = active_signal.take_profit or (default_entry + 40 * spec.pip_size)

            c1, c2, c3 = st.columns(3)
            with c1:
                rc_pair = st.selectbox("Pair", ALL_PAIRS, index=ALL_PAIRS.index(selected_pair))
                rc_dir = st.selectbox("Arah", ["BUY", "SELL"], index=0 if active_signal.status != "SELL" else 1)
                rc_acct_type = st.selectbox(
                    "Jenis Akun",
                    ["standard", "cent"],
                    index=0 if st.session_state["account_type"] == "standard" else 1,
                    help="Untuk modal kecil (mis. Rp200.000 / ~$12), pilih akun Cent.",
                )
                rc_currency = st.selectbox("Mata Uang Akun", ["USD", "IDR"], index=0)
                usd_idr_rate = (
                    st.number_input("Kurs 1 USD ke IDR", value=16000.0, min_value=1000.0, step=100.0, key="rc_rate")
                    if rc_currency == "IDR"
                    else 1.0
                )
            with c2:
                rc_balance = st.number_input(
                    f"Saldo Simulasi ({rc_currency})",
                    min_value=1.0,
                    value=200_000.0 if rc_currency == "IDR" else float(st.session_state["account_balance"]),
                    step=100.0,
                )
                rc_risk_pct = st.number_input(
                    "Risiko per Transaksi (%)", min_value=0.1, max_value=5.0, value=0.5, step=0.1
                )
                rc_daily_limit = st.number_input(
                    "Batas Risiko Harian (%)", min_value=0.5, max_value=10.0, value=2.0, step=0.5
                )
                rc_used_daily = st.number_input(
                    "Risiko Harian Terpakai (%)", min_value=0.0, max_value=10.0, value=0.0, step=0.25
                )
                rc_open_pos = st.number_input("Jumlah Posisi Simulasi Terbuka", min_value=0, max_value=20, value=0)
            with c3:
                spec_rc = get_pair_spec(rc_pair)
                rc_entry = st.number_input("Harga Entry", value=float(default_entry), format=f"%.{spec_rc.digits}f")
                rc_sl = st.number_input("Stop Loss (SL)", value=float(default_sl), format=f"%.{spec_rc.digits}f")
                rc_tp = st.number_input("Take Profit (TP)", value=float(default_tp), format=f"%.{spec_rc.digits}f")
                rc_spread = st.number_input("Spread (pips)", min_value=0.0, value=float(spec_rc.default_spread_pips), step=0.1)
                rc_comm = st.number_input("Komisi per Lot (USD)", min_value=0.0, value=float(st.session_state["commission_per_lot"]), step=0.5)
                rc_slip = st.number_input("Estimasi Slippage (pips)", min_value=0.0, value=0.3, step=0.1)

            custom_rc = RiskConfig(
                account_balance=rc_balance,
                account_currency=rc_currency,
                account_type=rc_acct_type,
                risk_per_trade_pct=rc_risk_pct,
                max_daily_risk_pct=rc_daily_limit,
                max_open_positions=int(st.session_state["max_open_positions"]),
                min_rr=float(st.session_state["min_rr"]),
                commission_per_lot_usd=rc_comm,
                slippage_pips=rc_slip,
            )
            res = evaluate_trade_risk(
                rc_pair,
                rc_dir,
                rc_entry,
                rc_sl,
                rc_tp,
                custom_rc,
                spread_pips=rc_spread,
                used_daily_risk_pct=rc_used_daily,
                open_simulated_positions=int(rc_open_pos),
                usd_to_account_rate=usd_idr_rate,
            )

            st.divider()
            if res.approved:
                st.success("✅ Setup LOLOS validasi manajemen risiko.")
            else:
                st.error("❌ Setup DITOLAK oleh aturan manajemen risiko:")
                for r in res.rejection_reasons:
                    st.write(f"- {r}")

            for w in res.warnings:
                st.warning(w)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Ukuran Lot Disarankan", f"{res.recommended_lot:.2f} lot")
            k2.metric("Risiko Aktual (jika SL kena)", f"{res.actual_risk_amount:,.2f} {res.account_currency}", f"{res.actual_risk_pct:.2f}%")
            k3.metric("Potensi Reward (jika TP kena)", f"{res.potential_reward_amount:,.2f} {res.account_currency}")
            k4.metric("RR Efektif (setelah biaya)", f"1 : {res.effective_rr:.2f}", f"RR Kotor 1:{res.gross_rr:.2f}")

            st.write(
                f"- **Jarak SL / TP:** `{res.sl_distance_pips:.1f} pips` / `{res.tp_distance_pips:.1f} pips`\n"
                f"- **Nilai 1 Pip per 1.00 lot ({res.account_type.upper()}):** `{res.pip_value_per_standard_lot:,.4f} {res.account_currency}`\n"
                f"- **Rincian Estimasi Biaya:** Spread `{res.estimated_spread_cost:,.2f}` + "
                f"Komisi `{res.estimated_commission_cost:,.2f}` + Slippage `{res.estimated_slippage_cost:,.2f}` = "
                f"**`{res.total_trading_cost:,.2f} {res.account_currency}`**"
            )

    # =========================================================================
    # 5. NEWS & ECONOMIC CALENDAR
    # =========================================================================
    elif page == "5. News & Economic Calendar":
        st.header(f"5. Berita Pasar (Update Tiap Jam) & Kalender Ekonomi — {selected_pair}")
        st.write(
            "Menampilkan berita pasar aktual yang memengaruhi kenaikan/penurunan harga (diperbarui tiap jam) "
            "serta kalender ekonomi makro (Suku Bunga, CPI, NFP, Pengangguran, PDB, Bank Sentral) dalam **WIB**."
        )

        tab_news, tab_cal = st.tabs([
            f"📰 Berita Pasar {selected_pair} (Update Tiap Jam)",
            "📅 Kalender Ekonomi Makro (WIB)",
        ])

        with tab_news:
            if st.button(f"🔄 Ambil Berita Terbaru {selected_pair} Sekarang", type="primary"):
                active_news = _get_market_news(selected_pair, force_refresh=True)
                combined_rec = combine_technical_and_news(active_signal, active_news)
            _render_combined_verdict_card(combined_rec, active_news)
            _render_news_list(active_news, max_show=15)

        with tab_cal:
            col_btn1, col_btn2 = st.columns([1, 2])
            with col_btn1:
                if st.button("🔄 Muat / Segarkan Kalender Ekonomi Resmi", type="primary"):
                    cal_result = _get_calendar(news_cfg, force_refresh=True)
            with col_btn2:
                uploaded_cal = st.file_uploader(
                    "Atau unggah CSV kalender ekonomi resmi (kolom: timestamp, currency, title, impact)",
                    type=["csv"],
                )
                if uploaded_cal is not None:
                    tmp_cal = DATA_DIR / "_uploaded_calendar.csv"
                    tmp_cal.write_bytes(uploaded_cal.getvalue())
                    cal_result = load_calendar_from_csv(tmp_cal, source_name=f"CSV Pengguna ({uploaded_cal.name})")
                    st.session_state["calendar_result"] = cal_result

            if cal_result is None:
                st.warning(
                    "Kalender ekonomi belum dimuat. Klik **Muat / Segarkan Kalender Ekonomi Resmi** "
                    "di atas atau unggah file CSV resmi. Sistem tidak pernah mengarang jadwal berita."
                )
            elif not cal_result.connected:
                st.error(f"🔴 {cal_result.status_message}")
                st.caption(f"Sumber yang dicoba: {cal_result.source} | Dicek: {cal_result.fetched_at_wib}")
            else:
                st.success(f"🟢 {cal_result.status_message}")
                st.caption(f"Sumber: {cal_result.source} | Diperbarui: {cal_result.fetched_at_wib}")

                blackout_now = check_news_blackout(
                    selected_pair, datetime.now(timezone.utc), cal_result.events, news_cfg
                )
                if blackout_now.in_blackout:
                    st.error(f"⛔ {blackout_now.reason}")
                else:
                    st.info(
                        f"✅ Status filter risiko untuk **{selected_pair}**: {blackout_now.reason} "
                        f"(Jeda aktif: {news_cfg.minutes_before_high_impact}m sebelum / {news_cfg.minutes_after_high_impact}m sesudah)."
                    )

                f_ccy = st.multiselect(
                    "Filter Mata Uang",
                    options=sorted({e.currency for e in cal_result.events}),
                    default=[c for c in ["USD", "EUR", "GBP", "JPY"] if c in {e.currency for e in cal_result.events}],
                )
                f_imp = st.multiselect("Filter Dampak", ["HIGH", "MEDIUM", "LOW"], default=["HIGH", "MEDIUM"])

                filtered = [
                    {
                        "Waktu (WIB)": e.event_time_wib,
                        "Mata Uang": e.currency,
                        "Dampak": e.impact,
                        "Kategori": e.category,
                        "Agenda": e.title,
                        "Forecast": e.forecast,
                        "Previous": e.previous,
                        "Sumber": e.source,
                    }
                    for e in cal_result.events
                    if (not f_ccy or e.currency in f_ccy) and (not f_imp or e.impact in f_imp)
                ]
                st.dataframe(pd.DataFrame(filtered), width="stretch", hide_index=True)

    # =========================================================================
    # 6. BACKTESTING
    # =========================================================================
    elif page == "6. Backtesting":
        st.header(f"6. Backtesting Kronologis — {selected_pair}")
        st.write(
            "Menguji aturan strategi secara kronologis dengan pemisahan data **Pengembangan (In-Sample)** "
            "dan **Pengujian (Out-of-Sample)**, memperhitungkan spread, komisi, slippage, penundaan eksekusi "
            "open candle berikutnya, serta penanganan SL & TP satu candle secara konservatif (SL dianggap kena lebih dulu)."
        )

        bc1, bc2, bc3 = st.columns(3)
        bt_dev_ratio = bc1.slider("Proporsi Data Pengembangan (In-Sample)", 0.50, 0.80, 0.70, 0.05)
        bt_bars = bc2.number_input("Jumlah Candle M15 untuk Uji", min_value=200, max_value=5000, value=1200, step=100)
        bt_save = bc3.checkbox("Simpan konfigurasi & hasil ke SQLite", value=True)

        if st.button("▶️ Jalankan Backtesting Sekarang", type="primary"):
            with st.spinner("Menjalankan simulasi kronologis bebas look-ahead bias..."):
                m15_bt = feed.get_ohlcv(selected_pair, "M15", limit=int(bt_bars))
                h1_bt = feed.get_ohlcv(selected_pair, "H1", limit=int(bt_bars))
                h4_bt = feed.get_ohlcv(selected_pair, "H4", limit=int(bt_bars))

                if not m15_bt.quality.is_valid:
                    st.error("Backtest dibatalkan karena data M15 gagal validasi: " + "; ".join(m15_bt.quality.errors))
                else:
                    try:
                        bt_res = run_backtest(
                            selected_pair,
                            m15_bt.df,
                            h1_df=h1_bt.df if h1_bt.quality.is_valid else None,
                            h4_df=h4_bt.df if h4_bt.quality.is_valid else None,
                            source_name=f"{m15_bt.source_name} ({m15_bt.source_detail})",
                            dev_ratio=float(bt_dev_ratio),
                            indicator_cfg=ind_cfg,
                            strategy_cfg=strat_cfg,
                            risk_cfg=risk_cfg,
                        )
                        st.session_state["last_backtest"] = bt_res
                        if bt_save:
                            run_id = db.save_backtest_run(
                                pair=bt_res.pair,
                                source_name=bt_res.source_name,
                                config_dict=bt_res.config_summary,
                                dev_metrics=bt_res.dev_metrics.to_dict(),
                                test_metrics=bt_res.test_metrics.to_dict(),
                                baseline_metrics={
                                    "buy_hold_return_pct": bt_res.baseline_buy_hold_return_pct,
                                    "ema_crossover": bt_res.baseline_ema_cross_metrics.to_dict(),
                                },
                            )
                            st.success(f"Backtest selesai & disimpan ke database (Run ID #{run_id}).")
                    except Exception as exc:
                        st.error(f"Gagal menjalankan backtest: {exc}")

        bt_res = st.session_state.get("last_backtest")
        if bt_res is not None:
            st.subheader(f"Hasil Backtesting — {bt_res.pair}")
            st.caption(f"Sumber data: {bt_res.source_name} | Catatan: Hasil historis BUKAN jaminan profit masa depan.")

            comp_df = pd.DataFrame(
                [
                    {
                        "Segmen / Pembanding": bt_res.dev_metrics.segment_name,
                        "Jumlah Trade": bt_res.dev_metrics.total_trades,
                        "Win Rate (%)": bt_res.dev_metrics.win_rate_pct,
                        "Expectancy (USD)": bt_res.dev_metrics.expectancy_usd,
                        "Expectancy (R)": bt_res.dev_metrics.expectancy_r,
                        "Profit Factor": bt_res.dev_metrics.profit_factor,
                        "Max Drawdown (%)": bt_res.dev_metrics.max_drawdown_pct,
                        "Total Return (%)": bt_res.dev_metrics.total_return_pct,
                    },
                    {
                        "Segmen / Pembanding": bt_res.test_metrics.segment_name,
                        "Jumlah Trade": bt_res.test_metrics.total_trades,
                        "Win Rate (%)": bt_res.test_metrics.win_rate_pct,
                        "Expectancy (USD)": bt_res.test_metrics.expectancy_usd,
                        "Expectancy (R)": bt_res.test_metrics.expectancy_r,
                        "Profit Factor": bt_res.test_metrics.profit_factor,
                        "Max Drawdown (%)": bt_res.test_metrics.max_drawdown_pct,
                        "Total Return (%)": bt_res.test_metrics.total_return_pct,
                    },
                    {
                        "Segmen / Pembanding": "Baseline: EMA 20/50 Crossover (Out-of-Sample)",
                        "Jumlah Trade": bt_res.baseline_ema_cross_metrics.total_trades,
                        "Win Rate (%)": bt_res.baseline_ema_cross_metrics.win_rate_pct,
                        "Expectancy (USD)": bt_res.baseline_ema_cross_metrics.expectancy_usd,
                        "Expectancy (R)": bt_res.baseline_ema_cross_metrics.expectancy_r,
                        "Profit Factor": bt_res.baseline_ema_cross_metrics.profit_factor,
                        "Max Drawdown (%)": bt_res.baseline_ema_cross_metrics.max_drawdown_pct,
                        "Total Return (%)": bt_res.baseline_ema_cross_metrics.total_return_pct,
                    },
                    {
                        "Segmen / Pembanding": "Baseline: Buy & Hold (Out-of-Sample)",
                        "Jumlah Trade": 1,
                        "Win Rate (%)": 100.0 if bt_res.baseline_buy_hold_return_pct > 0 else 0.0,
                        "Expectancy (USD)": "-",
                        "Expectancy (R)": "-",
                        "Profit Factor": "-",
                        "Max Drawdown (%)": "-",
                        "Total Return (%)": bt_res.baseline_buy_hold_return_pct,
                    },
                ]
            )
            st.dataframe(comp_df, width="stretch", hide_index=True)

            eq_c1, eq_c2 = st.columns(2)
            with eq_c1:
                if not bt_res.equity_curve_dev.empty:
                    fig_dev = go.Figure(
                        go.Scatter(
                            x=bt_res.equity_curve_dev["timestamp"],
                            y=bt_res.equity_curve_dev["equity"],
                            mode="lines",
                            name="Ekuitas Pengembangan",
                            line=dict(color="#38bdf8"),
                        )
                    )
                    fig_dev.update_layout(title="Kurva Ekuitas — Pengembangan (In-Sample)", template="plotly_dark", height=320)
                    st.plotly_chart(fig_dev, width="stretch")
            with eq_c2:
                if not bt_res.equity_curve_test.empty:
                    fig_test = go.Figure(
                        go.Scatter(
                            x=bt_res.equity_curve_test["timestamp"],
                            y=bt_res.equity_curve_test["equity"],
                            mode="lines",
                            name="Ekuitas Pengujian",
                            line=dict(color="#10b981"),
                        )
                    )
                    fig_test.update_layout(title="Kurva Ekuitas — Pengujian (Out-of-Sample)", template="plotly_dark", height=320)
                    st.plotly_chart(fig_test, width="stretch")

            if bt_res.trades_test:
                with st.expander("Lihat Detail Transaksi Simulasi (Periode Pengujian)", expanded=False):
                    t_rows = [
                        {
                            "#": t.trade_no,
                            "Arah": t.direction,
                            "Entry Time": str(t.entry_time),
                            "Exit Time": str(t.exit_time),
                            "Entry": t.entry_price,
                            "SL": t.stop_loss,
                            "TP": t.take_profit,
                            "Exit": t.exit_price,
                            "Alasan Keluar": t.exit_reason,
                            "Lot": t.lot_size,
                            "PnL ($)": t.pnl_usd,
                            "Hasil (R)": t.r_multiple,
                        }
                        for t in bt_res.trades_test
                    ]
                    st.dataframe(pd.DataFrame(t_rows), width="stretch", hide_index=True)

        runs_df = db.list_backtest_runs(limit=10)
        if not runs_df.empty:
            with st.expander("Riwayat Pengujian Tersimpan di SQLite", expanded=False):
                st.dataframe(runs_df[["id", "run_at_utc", "pair", "source_name"]], width="stretch", hide_index=True)

    # =========================================================================
    # 7. TRADING JOURNAL (BISA TANPA MT5 + AUTO-SYNC MT5 + CLOUD GIST SYNC)
    # =========================================================================
    elif page == "7. Trading Journal":
        st.header("7. Trading Journal & Evaluasi Otomatis")
        st.caption(
            "Jurnal ini dapat diakses dan dipakai penuh 24 jam di HP maupun laptop **meskipun MetaTrader 5 sedang ditutup**."
        )

        # Panel sinkronisasi: di Windows laptop tetap ada Auto-Sync MT5; di Cloud/HP tampilkan Cloud Sync tanpa blokir MT5
        if mt5_supported:
            sync_col1, sync_col2 = st.columns([2, 1])
            with sync_col1:
                sync_days = st.selectbox(
                    "Rentang Histori MT5 yang Disinkronkan",
                    [7, 30, 90],
                    index=1,
                    format_func=lambda x: f"{x} Hari Terakhir",
                )
            with sync_col2:
                manual_sync_btn = st.button(
                    "🔄 Sinkronkan Histori MT5",
                    type="primary",
                    width="stretch",
                )

            if manual_sync_btn:
                mt5_hist_reader = MT5DataFeed(max_age_hours=96.0)
                ok_h, closed_recs, msg_h = mt5_hist_reader.get_closed_trade_history(days=int(sync_days))
                if ok_h:
                    added_cnt, total_cnt = db.sync_mt5_closed_trades(closed_recs, feed=feed, ind_cfg=ind_cfg)
                    extra_cloud = ""
                    if gist_sync.is_configured():
                        ok_p, msg_p, _ = gist_sync.push_to_gist(db)
                        extra_cloud = f" | {msg_p}" if ok_p else f" | (Cloud Sync: {msg_p})"
                    st.session_state["mt5_last_sync_msg"] = (
                        f"🟢 Auto-Sync MT5 berhasil: {added_cnt} transaksi baru ditambahkan & dievaluasi "
                        f"(total {total_cnt} histori ditemukan dalam {sync_days} hari terakhir).{extra_cloud}"
                    )
                else:
                    st.session_state["mt5_last_sync_msg"] = (
                        f"🟡 MT5 sedang tertutup/belum terhubung ({msg_h}). "
                        "Tenang, Trading Journal tetap aktif penuh — Anda tetap bisa melihat histori tersimpan, "
                        "mencatat/menutup trade manual dengan evaluasi otomatis, atau impor laporan MT5 di tab Sync & Impor."
                    )

            if st.session_state.get("mt5_last_sync_msg"):
                st.info(st.session_state["mt5_last_sync_msg"])
            else:
                st.info(
                    "💡 Anda dapat memakai Trading Journal langsung tanpa membuka MT5. "
                    "Jika MT5 laptop sedang terbuka, klik **Sinkronkan Histori MT5** di atas untuk menarik riwayat otomatis."
                )
        else:
            if gist_sync.is_configured():
                c_g1, c_g2 = st.columns([3, 1])
                with c_g1:
                    st.info(
                        st.session_state.get("gist_sync_status_msg")
                        or "☁️ Mode HP/Cloud aktif dengan Private GitHub Gist Sync terhubung (24 jam tanpa perlu membuka MT5)."
                    )
                with c_g2:
                    if st.button("☁️ Tarik Jurnal Cloud", type="primary", width="stretch"):
                        _, pull_msg = gist_sync.pull_from_gist(db)
                        st.session_state["gist_sync_status_msg"] = pull_msg
                        st.rerun()
            else:
                st.info(
                    "📱 **Mode HP/Cloud Aktif (Tanpa Perlu MT5 Terbuka):** Anda bisa langsung mencatat & menutup transaksi "
                    "di tab **Catat Manual** (evaluasi AI otomatis langsung muncul!), mengunggah laporan MT5 (`.csv`/`.html`), "
                    "atau mengaktifkan **Sinkronisasi Cloud 24 Jam (Laptop ↔ HP)** di tab **☁️ Sync & Impor/Backup**."
                )

        analytics = db.get_analytics()

        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Transaksi Tercatat", analytics.total_logged_trades, f"{analytics.open_trades} terbuka")
        a2.metric("Win Rate Pengguna", f"{analytics.win_rate_pct:.1f}%")
        a3.metric("Rata-Rata Hasil (R)", f"{analytics.avg_r_multiple:+.2f}R")
        a4.metric("Total PnL Tercatat", f"${analytics.total_pnl_usd:,.2f}")

        tab_eval, tab_user, tab_sys, tab_sync = st.tabs([
            "🧠 Evaluasi Otomatis",
            "📝 Catat & Tutup Transaksi",
            "🤖 Riwayat Sinyal Sistem",
            "☁️ Sync & Impor/Backup",
        ])

        trades_df = db.list_user_trades()

        with tab_eval:
            st.subheader("Diagnosa & Pembelajaran Otomatis dari Transaksi Anda")
            if trades_df.empty:
                st.info(
                    "Belum ada histori transaksi tersimpan di perangkat ini. Anda tetap bisa menggunakannya **tanpa MT5 terbuka**:\n"
                    "1. Catat transaksi di tab **📝 Catat & Tutup Transaksi** (centang *Transaksi sudah ditutup?* untuk langsung dapat diagnosa otomatis).\n"
                    "2. Atau unggah file Backup JSON / Laporan Histori MT5 (`.csv` / `.html`) di tab **☁️ Sync & Impor/Backup**."
                )
            else:
                if analytics.top_mistakes:
                    st.write("**Ringkasan Pola Evaluasi Terbanyak:**")
                    st.write(" | ".join(f"**{m}** ({c}×)" for m, c in analytics.top_mistakes))
                st.divider()
                for _, row_t in trades_df.head(20).iterrows():
                    pnl_v = float(row_t["pnl_usd"]) if pd.notna(row_t["pnl_usd"]) else 0.0
                    is_open_t = str(row_t.get("status", "CLOSED")).upper() != "CLOSED"
                    css_t = "sig-wait" if is_open_t else ("sig-buy" if pnl_v > 0 else ("sig-sell" if pnl_v < 0 else "sig-wait"))
                    diag_text = str(
                        row_t.get("auto_diagnosis")
                        or row_t.get("lesson_note")
                        or ("Posisi masih terbuka — tutup posisi di tab Catat & Tutup Transaksi untuk melihat evaluasi otomatis." if is_open_t else "Belum ada catatan evaluasi.")
                    )
                    r_val = f"{float(row_t['r_multiple']):+.2f}R" if pd.notna(row_t["r_multiple"]) else "N/A"
                    status_badge = "⏳ TERBUKA" if is_open_t else f"PnL: ${pnl_v:+,.2f} ({r_val})"
                    st.markdown(
                        f"""
                        <div class="signal-card {css_t}">
                            <h4 style="margin:0;">#{row_t['id']} {row_t['pair']} {row_t['direction']} ({row_t['lot_size']} lot) — {status_badge} | Tag: {row_t['mistake_tag'] or 'Menunggu'}</h4>
                            <p style="margin:0.35rem 0 0 0;"><b>Evaluasi:</b> {diag_text}</p>
                            <p class="small-muted" style="margin:0.25rem 0 0 0;">
                                Waktu: {row_t['trade_time_wib']} | Akun: {row_t['account_mode']} |
                                Entry: {row_t['actual_entry']} → Exit: {row_t['actual_exit'] if pd.notna(row_t['actual_exit']) else 'Belum ditutup'} |
                                SL: {row_t['planned_sl']} | TP: {row_t['planned_tp']}
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        with tab_user:
            # Panel cepat untuk menutup transaksi OPEN yang dicatat manual (sangat praktis di HP!)
            if not trades_df.empty:
                open_rows = trades_df[trades_df["status"] != "CLOSED"]
                if not open_rows.empty:
                    with st.expander(f"✅ Tutup Transaksi Terbuka ({len(open_rows)} posisi OPEN)", expanded=True):
                        with st.form("close_open_trade_form"):
                            open_options = [int(x) for x in open_rows["id"].tolist()]
                            open_label_map = {
                                int(r["id"]): f"#{int(r['id'])} — {r['pair']} {r['direction']} {r['lot_size']} lot @ {r['actual_entry']}"
                                for _, r in open_rows.iterrows()
                            }
                            close_id = st.selectbox(
                                "Pilih Transaksi yang Sudah Ditutup di MT5",
                                options=open_options,
                                format_func=lambda tid: open_label_map[tid],
                            )
                            c_cl1, c_cl2 = st.columns(2)
                            sel_row = open_rows[open_rows["id"] == close_id].iloc[0]
                            cl_exit = c_cl1.number_input(
                                "Harga Exit Aktual",
                                value=float(active_signal.reference_price or sel_row["actual_entry"]),
                                format="%.5f",
                            )
                            cl_pnl = c_cl2.number_input(
                                "Hasil PnL Bersih (USD)",
                                value=0.0,
                                step=1.0,
                            )
                            cl_note = st.text_input(
                                "Catatan Tambahan (Opsional)",
                                placeholder="Mis. Kena TP, atau geser SL ke BEP...",
                            )
                            if st.form_submit_button("✅ Tutup & Buat Evaluasi Otomatis", type="primary", width="stretch"):
                                r_out = db.close_user_trade(
                                    trade_id=int(close_id),
                                    actual_exit=float(cl_exit),
                                    pnl_usd=float(cl_pnl),
                                    lesson_note=cl_note,
                                    feed=feed,
                                    ind_cfg=ind_cfg,
                                    auto_diagnose=True,
                                )
                                if gist_sync.is_configured():
                                    gist_sync.push_to_gist(db)
                                r_txt = f"{r_out:+.2f}R" if r_out is not None else "N/A"
                                st.success(f"Transaksi #{close_id} ditutup ({r_txt}) & evaluasi otomatis berhasil dibuat!")
                                st.rerun()

            with st.form("log_trade_form"):
                st.subheader("Catat Transaksi Baru (Demo / Real)")
                f1, f2, f3 = st.columns(3)
                j_pair = f1.selectbox("Pair", ALL_PAIRS, index=ALL_PAIRS.index(selected_pair))
                j_tf = f1.selectbox("Timeframe", ["M15", "H1", "H4"], index=0)
                j_mode = f1.selectbox("Jenis Akun Transaksi", ["DEMO", "REAL"])
                j_dir = f2.selectbox("Arah", ["BUY", "SELL"])
                j_lot = f2.number_input("Lot", min_value=0.01, value=0.01, step=0.01)
                j_entry = f2.number_input("Harga Entry", value=float(active_signal.entry_price or active_signal.reference_price or 1.07000), format="%.5f")
                j_sl = f3.number_input("Stop Loss (SL)", value=float(active_signal.stop_loss or 1.06800), format="%.5f")
                j_tp = f3.number_input("Take Profit (TP)", value=float(active_signal.take_profit or 1.07400), format="%.5f")
                j_exit_on = f3.checkbox("Transaksi sudah ditutup? (Centang untuk langsung dapat evaluasi AI)")
                j_exit = f3.number_input("Harga Exit (jika sudah ditutup)", value=float(j_entry), format="%.5f")
                j_pnl = st.number_input("Hasil PnL (USD, jika sudah ditutup)", value=0.0, step=1.0)
                j_mistake = st.selectbox(
                    "Tag Evaluasi / Kesalahan",
                    [
                        "(Otomatis dari AI)",
                        "Disiplin Sesuai Rencana",
                        "Melawan Tren H4/H1",
                        "Sempat Profit Lalu Berbalik Arah",
                        "Masuk Sebelum Konfirmasi",
                        "Geser/Hapus Stop Loss",
                        "Overlot / Risiko Terlalu Besar",
                        "Tutup Profit Terlalu Cepat",
                        "Trading Saat Berita High Impact",
                    ],
                )
                j_note = st.text_area("Catatan Pembelajaran")

                if st.form_submit_button("💾 Simpan ke Trading Journal", type="primary", width="stretch"):
                    tid = db.log_user_trade(
                        pair=j_pair,
                        timeframe=j_tf,
                        direction=j_dir,
                        lot_size=j_lot,
                        planned_entry=j_entry,
                        planned_sl=j_sl,
                        planned_tp=j_tp,
                        actual_entry=j_entry,
                        actual_exit=j_exit if j_exit_on else None,
                        pnl_usd=j_pnl if j_exit_on else None,
                        account_mode=j_mode,
                        mistake_tag="" if j_mistake == "(Otomatis dari AI)" else j_mistake,
                        lesson_note=j_note,
                        feed=feed,
                        ind_cfg=ind_cfg,
                        auto_diagnose=True,
                    )
                    if gist_sync.is_configured():
                        gist_sync.push_to_gist(db)
                    st.success(f"Transaksi pengguna #{tid} berhasil dicatat! Cek hasil evaluasinya di tab Evaluasi Otomatis.")
                    st.rerun()

            if trades_df.empty:
                st.info("Belum ada transaksi pengguna yang dicatat.")
            else:
                show_cols = [
                    c for c in [
                        "id", "trade_time_wib", "account_mode", "pair", "direction",
                        "lot_size", "actual_entry", "planned_sl", "planned_tp",
                        "actual_exit", "status", "pnl_usd", "r_multiple",
                        "mistake_tag", "auto_diagnosis", "lesson_note",
                    ] if c in trades_df.columns
                ]
                st.dataframe(trades_df[show_cols], width="stretch", hide_index=True)

        with tab_sys:
            sig_df = db.list_system_signals()
            if sig_df.empty:
                st.info(
                    "Belum ada sinyal sistem tersimpan. Simpan sinyal dari halaman **3. Trading Signals & Live Monitor**."
                )
            else:
                st.dataframe(
                    sig_df[
                        [
                            "id",
                            "signal_time_wib",
                            "pair",
                            "status",
                            "reference_price",
                            "stop_loss",
                            "take_profit",
                            "risk_reward",
                            "rules_passed",
                            "rules_total",
                            "confirmation_level",
                            "reason_summary",
                        ]
                    ],
                    width="stretch",
                    hide_index=True,
                )

        with tab_sync:
            st.subheader("A. Backup & Restore Jurnal (Pindah Data Laptop ↔ HP Tanpa MT5)")
            bk_col1, bk_col2 = st.columns(2)
            with bk_col1:
                export_json_str = db.export_journal_json()
                st.download_button(
                    label="⬇️ Download Backup Jurnal (.json)",
                    data=export_json_str.encode("utf-8"),
                    file_name=f"forex_ai_journal_{datetime.now(timezone.utc).strftime('%Y%m%d')}.json",
                    mime="application/json",
                    width="stretch",
                )
                st.caption("Unduh dari laptop, lalu unggah di HP agar seluruh histori MT5 & catatan langsung masuk ke HP.")
            with bk_col2:
                up_json = st.file_uploader(
                    "⬆️ Unggah / Restore Backup Jurnal (.json)",
                    type=["json"],
                    key="journal_json_restore_up",
                )
                if up_json is not None and st.button("Impor Backup JSON Sekarang", width="stretch"):
                    try:
                        t_add, s_add = db.import_journal_json(up_json.getvalue().decode("utf-8"))
                        if gist_sync.is_configured():
                            gist_sync.push_to_gist(db)
                        st.success(f"Berhasil mengimpor +{t_add} transaksi & +{s_add} sinyal baru (anti-duplikat)!")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Gagal membaca file backup JSON: {exc}")

            st.divider()
            st.subheader("B. Unggah Laporan Histori MT5 (.csv / .html)")
            st.caption(
                "Di MT5 laptop: klik tab **History -> klik kanan -> Report -> HTML** (atau ekspor CSV). "
                "Unggah filenya di sini dari HP/laptop — semua transaksi otomatis masuk & didiagnosa tanpa MT5 perlu dibuka!"
            )
            mt5_rep_mode = st.selectbox("Jenis Akun Laporan MT5", ["DEMO", "REAL"], key="mt5_rep_acct_mode")
            up_mt5_rep = st.file_uploader(
                "Pilih file laporan MT5 (.html / .htm / .csv)",
                type=["html", "htm", "csv"],
                key="mt5_report_uploader",
            )
            if up_mt5_rep is not None and st.button("📥 Impor & Diagnosa Laporan MT5", type="primary", width="stretch"):
                recs = parse_mt5_report_file(
                    up_mt5_rep.getvalue(),
                    filename=up_mt5_rep.name,
                    account_mode=mt5_rep_mode,
                )
                if not recs:
                    st.warning("Tidak ditemukan baris transaksi BUY/SELL yang valid untuk pair yang didukung di file tersebut.")
                else:
                    added_r, total_r = db.sync_mt5_closed_trades(recs, feed=feed, ind_cfg=ind_cfg)
                    if gist_sync.is_configured():
                        gist_sync.push_to_gist(db)
                    st.success(
                        f"Berhasil mengimpor +{added_r} transaksi baru dari {total_r} baris laporan MT5 dan membuat evaluasi otomatis!"
                    )
                    st.rerun()

            st.divider()
            st.subheader("C. Sinkronisasi Otomatis 24 Jam Laptop MT5 ↔ HP (Private GitHub Gist)")
            if gist_sync.is_configured():
                st.success(
                    f"🟢 Private GitHub Gist Sync **AKTIF** | Gist ID: `{gist_sync.gist_id or '(Akan dibuat otomatis saat Push pertama)'}`"
                )
                gc1, gc2 = st.columns(2)
                if gc1.button("⬇️ Tarik Data Terbaru dari Cloud Gist", width="stretch"):
                    ok_pull, msg_pull = gist_sync.pull_from_gist(db)
                    st.session_state["gist_sync_status_msg"] = msg_pull
                    if ok_pull:
                        st.success(msg_pull)
                        st.rerun()
                    else:
                        st.error(msg_pull)
                if gc2.button("⬆️ Unggah Jurnal Saat Ini ke Cloud Gist", type="primary", width="stretch"):
                    ok_push, msg_push, _ = gist_sync.push_to_gist(db)
                    st.session_state["gist_sync_status_msg"] = msg_push
                    if ok_push:
                        st.success(msg_push)
                    else:
                        st.error(msg_push)
            else:
                st.info(
                    "Opsional (100% Gratis & Pribadi): Aktifkan agar histori MT5 yang disinkronkan di laptop **otomatis muncul 24 jam di HP** meski laptop & MT5 sedang mati."
                )
                with st.expander("📖 Cara Aktifkan Sinkronisasi 24 Jam Laptop ↔ HP (3 Langkah Mudah)"):
                    st.markdown(
                        "1. Buka GitHub -> **Settings -> Developer settings -> Personal access tokens -> Tokens (classic)** -> buat token baru, centang **hanya `gist`**.\n"
                        "2. Masukkan token tersebut ke file `.env` di laptop (`GITHUB_JOURNAL_TOKEN=...`) dan juga ke **Streamlit Cloud -> App Settings -> Secrets**.\n"
                        "3. Klik **Unggah Jurnal Saat Ini ke Cloud Gist** sekali untuk membuat Gist pribadi (rahasia), lalu tempelkan `GITHUB_JOURNAL_GIST_ID` yang muncul ke `.env` dan Streamlit Secrets."
                    )

    # =========================================================================
    # 8. AI ASSISTANT (MENDALAM + KIRIM SCREENSHOT)
    # =========================================================================
    elif page == "8. AI Assistant":
        st.header("8. AI Assistant (Analis Trading Mendalam + Kirim Screenshot)")
        adapter = ExternalLLMAdapter()
        ext_status = adapter.get_status()
        st.info(f"🤖 **Mode Aktif:** `{ext_status.model}` — {ext_status.notice_id}")

        with st.expander("🔑 Opsional: Cara Mengaktifkan Vision AI Penuh untuk Baca Screenshot", expanded=False):
            st.markdown(
                "Mode Lokal sudah gratis dan langsung membaca angka MT5, posisi berjalan, berita per jam, "
                "serta rencana modal Anda. Jika Anda ingin AI **membaca langsung isi gambar screenshot** "
                "(seperti teks & pola candle dari foto HP/MT5):\n"
                "1. Salin file `.env.example` di folder proyek menjadi `.env`.\n"
                "2. Isi `EXTERNAL_AI_ENABLED=true`, `EXTERNAL_AI_PROVIDER=gemini`, `EXTERNAL_AI_MODEL=gemini-2.5-flash`, "
                "dan tempel API key pribadi Anda pada `EXTERNAL_AI_API_KEY=`.\n"
                "3. Restart dashboard. *(Catatan: biaya/kuota mengikuti akun API penyedia Anda; jangan bagikan API key ke siapa pun.)*"
            )

        quick_questions = [
            "Posisi MT5 saya yang berjalan sekarang sebaiknya di-close atau ditahan?",
            f"Kalau modal 200 ribu di {selected_pair}, lot, SL, dan TP berapa?",
            f"Bagaimana berita terbaru {selected_pair} & lebih baik BUY atau SELL?",
            "Apa perbedaan tren H1 dan H4?",
            "Kapan waktu yang tepat close order atau geser SL ke break-even?",
            "Jelaskan cara baca candlestick, support/resistance, dan breakout vs fakeout!",
        ]
        st.write("**Pertanyaan Cepat:**")
        q_cols = st.columns(3)
        chosen_q = None
        for idx, qq in enumerate(quick_questions):
            if q_cols[idx % 3].button(qq, key=f"quick_q_{idx}", width="stretch"):
                chosen_q = qq

        st.divider()
        uploaded_shot = st.file_uploader(
            "📸 Kirim Screenshot Chart / MT5 (Opsional — PNG/JPG)",
            type=["png", "jpg", "jpeg"],
            key="ai_screenshot_uploader",
        )
        shot_bytes: Optional[bytes] = None
        shot_mime = "image/png"
        if uploaded_shot is not None:
            shot_bytes = uploaded_shot.getvalue()
            shot_mime = uploaded_shot.type or "image/png"
            st.image(shot_bytes, caption=f"Screenshot siap dikirim: {uploaded_shot.name}", width=420)
            if st.button("🔍 Analisa Screenshot Ini Sekarang", type="primary"):
                chosen_q = f"Tolong analisa screenshot chart {selected_pair} ini dan beri saran apakah lebih baik BUY, SELL, WAIT, atau close posisi."

        if not st.session_state["chat_history"]:
            st.session_state["chat_history"].append(
                {"role": "assistant", "content": build_initial_ai_greeting(user_name)}
            )

        for msg in st.session_state["chat_history"]:
            with st.chat_message(msg["role"]):
                if msg.get("image"):
                    st.image(msg["image"], width=360)
                st.markdown(msg["content"])

        user_prompt = st.chat_input(
            "Tanyakan apa saja: kondisi pair, modal 200rb lot berapa, kapan close order, ilmu candlestick/leverage, atau kirim screenshot..."
        )
        final_q = chosen_q or user_prompt

        if final_q:
            st.session_state["chat_history"].append(
                {"role": "user", "content": final_q, "image": shot_bytes}
            )
            with st.chat_message("user"):
                if shot_bytes:
                    st.image(shot_bytes, width=360)
                st.markdown(final_q)

            recent_t_df = db.list_user_trades(limit=5)
            recent_diags: list[str] = []
            if not recent_t_df.empty:
                for _, rt in recent_t_df.iterrows():
                    d_txt = str(rt.get("auto_diagnosis") or rt.get("lesson_note") or "")
                    if d_txt:
                        recent_diags.append(
                            f"{rt['pair']} {rt['direction']} (PnL ${rt['pnl_usd']}): {d_txt}"
                        )

            ctx = AssistantContext(
                signal=active_signal,
                calendar=cal_result,
                journal_analytics=db.get_analytics(),
                data_source_mode=st.session_state["data_source_mode"],
                is_live_connected=conn_status.connected,
                market_news=active_news,
                open_positions_advice=open_pos_advice,
                active_trade_plan=active_trade_plan,
                usd_idr_rate=float(st.session_state["planner_usd_idr"]),
                user_name=user_name,
                recent_trade_diagnoses=recent_diags,
            )
            reply = answer_user_question(
                final_q,
                ctx,
                external_adapter=adapter,
                image_bytes=shot_bytes,
                image_mime=shot_mime,
            )
            st.session_state["chat_history"].append({"role": "assistant", "content": reply})
            with st.chat_message("assistant"):
                st.markdown(reply)

    # =========================================================================
    # 9. SETTINGS & DATA SOURCES
    # =========================================================================
    elif page == "9. Settings & Data Sources":
        st.header("9. Settings & Data Sources")

        st.subheader("A. Pengelolaan Data CSV & Ekspor Data Aktual dari MetaTrader 5")
        c_mt5, c_up = st.columns(2)
        with c_mt5:
            st.write(
                "Ekspor candle historis **aktual** dari aplikasi MetaTrader 5 yang sedang terbuka "
                "di laptop Windows Anda ke folder `data/` agar dapat dipakai untuk mode CSV dan backtesting."
            )
            if not mt5_supported:
                st.info("☁️ Tombol ekspor MT5 dinonaktifkan di server Cloud/Linux (khusus laptop Windows).")
            elif st.button("📥 Ekspor Data Historis Aktual dari MT5 ke CSV"):
                res_exp = export_mt5_history_to_csv(
                    pairs=("EURUSD", "GBPUSD", "USDJPY", "XAUUSD", "BTCUSD"),
                    timeframes=ANALYSIS_TIMEFRAMES,
                    output_dir=DATA_DIR,
                    bars=1500,
                )
                for k, v in res_exp.items():
                    st.write(f"- **{k}:** {v}")
        with c_up:
            up_pair = st.selectbox("Pair untuk CSV Unggahan", ALL_PAIRS, key="up_pair")
            up_tf = st.selectbox("Timeframe CSV", ["M15", "H1", "H4"], key="up_tf")
            up_file = st.file_uploader("Unggah CSV OHLCV (timestamp, open, high, low, close)", type=["csv"])
            if up_file is not None:
                save_path = DATA_DIR / f"{up_pair}_{up_tf}.csv"
                save_path.write_bytes(up_file.getvalue())
                st.success(f"File tersimpan ke `{save_path.name}`. Mode CSV siap membacanya.")

        st.subheader(f"B. Audit Kualitas Data Saat Ini ({selected_pair})")
        audit_rows = []
        for tf, b in bundles.items():
            audit_rows.append(
                {
                    "Timeframe": tf,
                    "Valid": "✅ Ya" if b.quality.is_valid else "❌ Tidak",
                    "Jumlah Bar": b.quality.row_count,
                    "Duplikat": b.quality.duplicate_count,
                    "Celah Candle": b.quality.missing_candle_gaps,
                    "Candle Belum Tutup Dibuang": "Ya" if b.quality.dropped_unclosed_candle else "Tidak",
                    "Data Stale": "Ya" if b.quality.is_stale else "Tidak",
                    "Candle Terakhir (WIB)": b.last_candle_time_wib or "-",
                    "Pesan": "; ".join(b.quality.errors + b.quality.warnings) or "Bersih",
                }
            )
        st.dataframe(pd.DataFrame(audit_rows), width="stretch", hide_index=True)

        st.subheader("C. Kalibrasi Selisih Harga Broker MT5 (Mode HP / Cloud)")
        st.caption(
            "Pada mode Cloud, BTCUSD memakai Binance Vision real-time, sedangkan XAUUSD & Forex memakai Yahoo Finance. "
            "Jika harga XAUUSD di broker MT5 HP Anda berbeda (mis. Futures vs Spot), masukkan harga MT5 sekarang untuk menyelaraskan otomatis."
        )
        cal_c1, cal_c2, cal_c3 = st.columns([1.2, 1.2, 1.0])
        cal_pair = cal_c1.selectbox("Pair untuk Kalibrasi", ALL_PAIRS, index=ALL_PAIRS.index(selected_pair), key="set_cal_pair")
        cal_spec = get_pair_spec(cal_pair)
        cur_pair_off = float(st.session_state.get("broker_price_offsets", {}).get(cal_pair, 0.0))
        ref_now_disp = float(active_signal.reference_price or 0.0) if cal_pair == selected_pair else 0.0
        mt5_target_p = cal_c2.number_input(
            f"Harga {cal_pair} di MT5 Sekarang (0 = pakai offset manual)",
            min_value=0.0,
            value=0.0,
            format=f"%.{cal_spec.digits}f",
            key="set_cal_mt5_price",
        )
        with cal_c3:
            st.write(f"Offset aktif: `{cur_pair_off:+.{cal_spec.digits}f}`")
            if st.button("🎯 Hitung & Samakan", width="stretch", key="set_cal_apply_btn"):
                offsets_s = dict(st.session_state.get("broker_price_offsets", {}))
                if mt5_target_p > 0 and ref_now_disp > 0:
                    raw_cloud_price = ref_now_disp - cur_pair_off
                    offsets_s[cal_pair] = round(mt5_target_p - raw_cloud_price, cal_spec.digits)
                    st.session_state["broker_price_offsets"] = offsets_s
                    clear_data_feed_caches()
                    st.success(f"Kalibrasi {cal_pair} disimpan: {offsets_s[cal_pair]:+.{cal_spec.digits}f}")
                    st.rerun()
                else:
                    st.warning("Pilih pair yang sama dengan Pair Aktif di sidebar dan isi Harga MT5 > 0.")
            if cur_pair_off != 0.0 and st.button("Reset Kalibrasi", width="stretch", key="set_cal_reset_btn"):
                offsets_s = dict(st.session_state.get("broker_price_offsets", {}))
                offsets_s.pop(cal_pair, None)
                st.session_state["broker_price_offsets"] = offsets_s
                clear_data_feed_caches()
                st.rerun()

        st.subheader("D. Pengaturan Profil, Strategi, Risiko & Filter Berita")
        st.session_state["user_display_name"] = st.text_input(
            "Nama Panggilan di Dashboard & AI Assistant",
            value=str(st.session_state.get("user_display_name", "Rabbani Akmal")),
        )
        s1, s2 = st.columns(2)
        with s1:
            st.session_state["account_balance"] = st.number_input(
                "Saldo Simulasi Default (USD)", min_value=10.0, value=float(st.session_state["account_balance"]), step=100.0
            )
            st.session_state["account_type"] = st.selectbox(
                "Jenis Akun Default", ["standard", "cent"], index=0 if st.session_state["account_type"] == "standard" else 1
            )
            st.session_state["risk_per_trade_pct"] = st.slider(
                "Risiko per Transaksi (%)", 0.1, 2.0, float(st.session_state["risk_per_trade_pct"]), 0.1
            )
            st.session_state["target_rr"] = st.slider(
                "Target Risk/Reward", 1.5, 4.0, float(st.session_state["target_rr"]), 0.5
            )
        with s2:
            st.session_state["account_mode"] = st.selectbox(
                "Mode Analisis Arah SELL",
                ["margin_cfd", "spot"],
                index=0 if st.session_state["account_mode"] == "margin_cfd" else 1,
                help="Mode Spot menegaskan bahwa sinyal SELL hanya menunjukkan tekanan bearish, bukan short otomatis.",
            )
            st.session_state["news_filter_enabled"] = st.checkbox(
                "Aktifkan Filter Jeda Berita Berdampak Tinggi", value=bool(st.session_state["news_filter_enabled"])
            )
            st.session_state["news_before_min"] = st.number_input(
                "Jeda Sebelum Berita (menit)", min_value=0, max_value=120, value=int(st.session_state["news_before_min"])
            )
            st.session_state["news_after_min"] = st.number_input(
                "Jeda Sesudah Berita (menit)", min_value=0, max_value=120, value=int(st.session_state["news_after_min"])
            )

        st.subheader("E. Ringkasan Keamanan Sistem")
        st.success(
            "- **Auto-Trading:** NONAKTIF secara permanen di kode (`AUTO_TRADING_ENABLED = False`).\n"
            "- **Eksekusi via AI Chat:** DIBLOKIR.\n"
            "- **Kredensial/API Key:** Tidak disimpan dalam kode sumber atau `.env.example`.\n"
            "- **Validasi Data:** Jika data gagal divalidasi atau kedaluwarsa, pembuatan sinyal otomatis dihentikan (`WAIT`)."
        )


if __name__ == "__main__":
    main()
