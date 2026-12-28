"""Modul Berita Pasar Real-Time (Update Tiap Jam) & Analisis Sentimen Arah Pair.

Prinsip integritas & keamanan:
- Mengambil berita aktual dari feed RSS publik resmi & terdokumentasi
  (Yahoo Finance RSS per instrumen + CNBC Finance Macro RSS) tanpa perlu API key.
- Semua waktu terbit ditampilkan dalam WIB (Asia/Jakarta, UTC+7) beserta sumber & tautan asli.
- Jika jaringan gagal/offline, melaporkan jujur bahwa berita belum terhubung
  dan TIDAK PERNAH mengarang berita palsu.
- Klasifikasi sentimen (BULLISH / BEARISH / NETRAL) berbasis aturan kata kunci finansial
  yang transparan (termasuk hubungan terbalik terhadap penguatan/pelemahan USD pada Forex/Emas).
- Menggabungkan hasil teknikal (strategy.py) + sentimen berita menjadi rekomendasi bersyarat
  BUY / SELL / WAIT (tetap tanpa eksekusi otomatis dan tanpa jaminan profit).
"""

from __future__ import annotations

import html
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import requests

from config import APP_TIMEZONE, SAFETY_DISCLAIMER_ID, get_pair_spec
from strategy import SignalResult


CNBC_FINANCE_RSS = (
    "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10000664"
)

PAIR_RELEVANCE_TERMS: Dict[str, Tuple[str, ...]] = {
    "EURUSD": ("eur", "euro", "ecb", "europe", "eurozone", "dollar", "usd", "fed", "fomc", "powell", "cpi", "inflation", "rate", "treasury", "forex", "currency"),
    "GBPUSD": ("gbp", "pound", "sterling", "boe", "bank of england", "uk", "britain", "dollar", "usd", "fed", "fomc", "cpi", "inflation", "rate", "forex"),
    "USDJPY": ("jpy", "yen", "boj", "bank of japan", "japan", "ueda", "dollar", "usd", "fed", "fomc", "treasury", "yield", "cpi", "rate", "forex"),
    "XAUUSD": ("gold", "xau", "bullion", "precious metal", "safe haven", "dollar", "usd", "fed", "fomc", "inflation", "cpi", "treasury", "yield", "rate"),
    "BTCUSD": ("bitcoin", "btc", "crypto", "cryptocurrency", "etf", "sec", "digital asset", "fed", "rate", "dollar", "risk"),
}

# Kata kunci penguatan / pelemahan langsung pada aset yang diberitakan
DIRECT_BULLISH_TERMS: Tuple[str, ...] = (
    "rally", "rallies", "surge", "surges", "surging", "soar", "soars",
    "jump", "jumps", "climb", "climbs", "gain", "gains", "rise", "rises", "rising",
    "breakout", "record high", "all-time high", "rebound", "rebounds", "bullish",
    "inflow", "inflows", "upgrade", "strong demand", "buying", "higher", "outperform",
)

DIRECT_BEARISH_TERMS: Tuple[str, ...] = (
    "drop", "drops", "fall", "falls", "falling", "plunge", "plunges", "slump", "slumps",
    "tumble", "tumbles", "sink", "sinks", "slide", "slides", "decline", "declines",
    "sell-off", "selloff", "sell off", "crash", "bearish", "outflow", "outflows",
    "downgrade", "weak demand", "retreat", "retreats", "lower", "losses", "underperform",
)

# Kata kunci makro USD (pengaruhnya terbalik untuk EURUSD/GBPUSD/XAUUSD/BTCUSD, searah untuk USDJPY)
USD_STRENGTH_TERMS: Tuple[str, ...] = (
    "hawkish", "rate hike", "hike rates", "higher for longer", "strong dollar",
    "dollar surges", "dollar rallies", "dollar rises", "dollar strengthens",
    "hot inflation", "inflation rises", "yields surge", "yields jump", "strong payroll",
)

USD_WEAKNESS_TERMS: Tuple[str, ...] = (
    "dovish", "rate cut", "cut rates", "cuts rates", "weak dollar",
    "dollar drops", "dollar falls", "dollar weakens", "dollar slides",
    "cooling inflation", "inflation cools", "inflation eases", "yields fall", "yields drop",
)

TAG_RE = re.compile(r"<[^>]+>")


@dataclass
class NewsArticle:
    title: str
    summary: str
    link: str
    source: str
    published_utc: datetime
    sentiment: str  # "BULLISH", "BEARISH", "NETRAL"
    sentiment_score: int
    matched_keywords: List[str] = field(default_factory=list)
    impact_explanation_id: str = ""
    relevant_pair: str = ""

    @property
    def published_wib(self) -> str:
        return self.published_utc.astimezone(ZoneInfo(APP_TIMEZONE)).strftime(
            "%Y-%m-%d %H:%M WIB"
        )

    def age_label_id(self, now_utc: Optional[datetime] = None) -> str:
        now = now_utc or datetime.now(timezone.utc)
        mins = max(0, int((now - self.published_utc).total_seconds() // 60))
        if mins < 60:
            return f"{mins} menit lalu"
        hours = mins // 60
        if hours < 24:
            return f"{hours} jam lalu"
        days = hours // 24
        return f"{days} hari lalu"


@dataclass
class MarketNewsResult:
    pair: str
    connected: bool
    status_message: str
    sources_used: List[str] = field(default_factory=list)
    articles: List[NewsArticle] = field(default_factory=list)
    overall_bias: str = "TIDAK TERSEDIA"  # "BULLISH", "BEARISH", "NETRAL", "TIDAK TERSEDIA"
    bullish_count: int = 0
    bearish_count: int = 0
    neutral_count: int = 0
    weighted_score: float = 0.0
    summary_id: str = ""
    fetched_at_utc: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def fetched_at_wib(self) -> str:
        return self.fetched_at_utc.astimezone(ZoneInfo(APP_TIMEZONE)).strftime(
            "%Y-%m-%d %H:%M:%S WIB"
        )

    def next_hourly_update_wib(self, interval_minutes: int = 60) -> str:
        nxt = self.fetched_at_utc + timedelta(minutes=interval_minutes)
        return nxt.astimezone(ZoneInfo(APP_TIMEZONE)).strftime("%Y-%m-%d %H:%M WIB")


@dataclass
class CombinedRecommendation:
    """Kesimpulan gabungan antara Sinyal Teknikal (H4/H1/M15) dan Sentimen Berita Terkini."""

    pair: str
    verdict: str  # "BUY", "SELL", "WAIT"
    technical_status: str
    news_bias: str
    alignment_status: str
    headline_id: str
    explanation_id: str
    caution_note_id: str
    disclaimer: str = SAFETY_DISCLAIMER_ID


def _clean_html(text: str) -> str:
    stripped = TAG_RE.sub(" ", text or "")
    return re.sub(r"\s+", " ", html.unescape(stripped)).strip()


def _parse_pubdate(raw_date: Optional[str]) -> Optional[datetime]:
    if not raw_date:
        return None
    try:
        dt = parsedate_to_datetime(raw_date.strip())
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def classify_headline_for_pair(
    pair: str,
    title: str,
    summary: str = "",
) -> Tuple[str, int, List[str], str]:
    """Klasifikasikan dampak berita terhadap arah pair (BULLISH / BEARISH / NETRAL) secara transparan."""
    spec = get_pair_spec(pair)
    text = f"{title} {summary}".lower()
    score = 0
    matched: List[str] = []

    # 1. Dampak makro USD (invers untuk quote=USD seperti EURUSD/GBPUSD/XAUUSD/BTCUSD; searah untuk USDJPY)
    usd_is_quote = spec.quote_currency == "USD"
    usd_is_base = spec.base_currency == "USD"

    for kw in USD_STRENGTH_TERMS:
        if kw in text:
            matched.append(f"USD+: '{kw}'")
            if usd_is_quote:
                score -= 2
            elif usd_is_base:
                score += 2

    for kw in USD_WEAKNESS_TERMS:
        if kw in text:
            matched.append(f"USD-: '{kw}'")
            if usd_is_quote:
                score += 2
            elif usd_is_base:
                score -= 2

    # 2. Dampak arah langsung pada judul berita
    title_low = title.lower()
    for kw in DIRECT_BULLISH_TERMS:
        if re.search(rf"\b{re.escape(kw)}\b", title_low):
            # Hindari menghitung ulang jika sudah bagian dari frasa "dollar surges" saat USD adalah quote
            if f"dollar {kw}" in title_low and usd_is_quote:
                continue
            matched.append(f"Naik: '{kw}'")
            score += 1

    for kw in DIRECT_BEARISH_TERMS:
        if re.search(rf"\b{re.escape(kw)}\b", title_low):
            if f"dollar {kw}" in title_low and usd_is_quote:
                continue
            matched.append(f"Turun: '{kw}'")
            score -= 1

    if score >= 1:
        sentiment = "BULLISH"
        explanation = (
            f"Cenderung mendorong {spec.symbol} NAIK berdasarkan kata kunci: "
            f"{', '.join(matched[:4])}."
        )
    elif score <= -1:
        sentiment = "BEARISH"
        explanation = (
            f"Cenderung menekan {spec.symbol} TURUN berdasarkan kata kunci: "
            f"{', '.join(matched[:4])}."
        )
    else:
        sentiment = "NETRAL"
        explanation = (
            "Berita bersifat informatif/campuran tanpa dorongan arah dominan yang jelas."
        )

    return sentiment, score, matched[:6], explanation


def _fetch_rss_items(url: str, source_name: str, timeout_sec: int = 8) -> Tuple[bool, List[dict], str]:
    try:
        resp = requests.get(
            url,
            timeout=timeout_sec,
            headers={"User-Agent": "Mozilla/5.0 (ForexAIAssistant/1.1)"},
        )
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
    except Exception as exc:
        return False, [], f"{source_name} gagal: {exc}"

    items: List[dict] = []
    for item in root.findall(".//item"):
        title = _clean_html(item.findtext("title") or "")
        desc = _clean_html(item.findtext("description") or "")
        link = (item.findtext("link") or "").strip()
        pub_dt = _parse_pubdate(item.findtext("pubDate"))
        if not title or pub_dt is None:
            continue
        items.append(
            {
                "title": title,
                "summary": desc[:260],
                "link": link,
                "source": source_name,
                "published_utc": pub_dt,
            }
        )
    return True, items, ""


def fetch_market_news(
    pair: str,
    *,
    max_articles: int = 15,
    timeout_sec: int = 8,
    now_utc: Optional[datetime] = None,
) -> MarketNewsResult:
    """Ambil berita pasar aktual untuk pair tertentu dari sumber RSS publik resmi."""
    spec = get_pair_spec(pair)
    now = now_utc or datetime.now(timezone.utc)
    sources_used: List[str] = []
    errors: List[str] = []
    raw_items: List[dict] = []

    # 1. Sumber utama khusus instrumen: Yahoo Finance RSS
    if spec.yahoo_ticker:
        yf_url = (
            f"https://feeds.finance.yahoo.com/rss/2.0/headline"
            f"?s={spec.yahoo_ticker}&region=US&lang=en-US"
        )
        ok, items, err = _fetch_rss_items(
            yf_url, f"Yahoo Finance RSS ({spec.yahoo_ticker})", timeout_sec=timeout_sec
        )
        if ok:
            sources_used.append(f"Yahoo Finance RSS ({spec.yahoo_ticker})")
            for it in items:
                it["pair_direct"] = True
                raw_items.append(it)
        elif err:
            errors.append(err)

    # 2. Sumber makro tambahan: CNBC Finance RSS (disaring sesuai relevansi pair)
    ok_cnbc, cnbc_items, err_cnbc = _fetch_rss_items(
        CNBC_FINANCE_RSS, "CNBC Finance RSS", timeout_sec=timeout_sec
    )
    if ok_cnbc:
        sources_used.append("CNBC Finance RSS")
        rel_terms = PAIR_RELEVANCE_TERMS.get(spec.symbol, ())
        for it in cnbc_items:
            blob = f"{it['title']} {it['summary']}".lower()
            if any(term in blob for term in rel_terms):
                it["pair_direct"] = False
                raw_items.append(it)
    elif err_cnbc:
        errors.append(err_cnbc)

    if not sources_used:
        return MarketNewsResult(
            pair=spec.symbol,
            connected=False,
            status_message=(
                "Berita pasar belum terhubung ke sumber RSS ("
                + "; ".join(errors)
                + "). Sistem tidak mengarang berita."
            ),
            sources_used=[],
            articles=[],
            overall_bias="TIDAK TERSEDIA",
            summary_id="Berita pasar belum terhubung. Gunakan analisis teknikal dan periksa koneksi internet.",
            fetched_at_utc=now,
        )

    # Deduplikasi judul & urutkan terbaru dulu
    seen_titles = set()
    articles: List[NewsArticle] = []
    raw_items.sort(key=lambda x: x["published_utc"], reverse=True)

    for it in raw_items:
        norm_title = it["title"].lower().strip()
        if norm_title in seen_titles:
            continue
        seen_titles.add(norm_title)
        sent, sc, kws, expl = classify_headline_for_pair(
            spec.symbol, it["title"], it["summary"]
        )
        articles.append(
            NewsArticle(
                title=it["title"],
                summary=it["summary"],
                link=it["link"],
                source=it["source"],
                published_utc=it["published_utc"],
                sentiment=sent,
                sentiment_score=sc,
                matched_keywords=kws,
                impact_explanation_id=expl,
                relevant_pair=spec.symbol,
            )
        )
        if len(articles) >= max_articles:
            break

    # Hitung agregasi sentimen berbobot kebaruan (berita <= 24 jam berbobot lebih tinggi)
    bull_c = sum(1 for a in articles if a.sentiment == "BULLISH")
    bear_c = sum(1 for a in articles if a.sentiment == "BEARISH")
    neut_c = sum(1 for a in articles if a.sentiment == "NETRAL")

    weighted_sum = 0.0
    for a in articles:
        age_hours = max(0.0, (now - a.published_utc).total_seconds() / 3600.0)
        recency_weight = 1.5 if age_hours <= 6 else (1.0 if age_hours <= 24 else 0.6)
        weighted_sum += a.sentiment_score * recency_weight

    if not articles:
        overall_bias = "NETRAL"
        summary_id = f"Sumber terhubung, namun belum ada berita terbaru khusus {spec.symbol}."
    elif weighted_sum >= 1.5 and bull_c > bear_c:
        overall_bias = "BULLISH"
        summary_id = (
            f"Sentimen berita terkini untuk {spec.symbol} cenderung BULLISH (naik): "
            f"{bull_c} berita positif, {bear_c} negatif, {neut_c} netral."
        )
    elif weighted_sum <= -1.5 and bear_c > bull_c:
        overall_bias = "BEARISH"
        summary_id = (
            f"Sentimen berita terkini untuk {spec.symbol} cenderung BEARISH (turun): "
            f"{bear_c} berita negatif, {bull_c} positif, {neut_c} netral."
        )
    else:
        overall_bias = "NETRAL"
        summary_id = (
            f"Sentimen berita terkini untuk {spec.symbol} cenderung NETRAL/CAMPURAN "
            f"({bull_c} positif, {bear_c} negatif, {neut_c} netral)."
        )

    return MarketNewsResult(
        pair=spec.symbol,
        connected=True,
        status_message=(
            f"Terhubung ke {len(sources_used)} sumber resmi ({len(articles)} berita terbaru untuk {spec.symbol})."
        ),
        sources_used=sources_used,
        articles=articles,
        overall_bias=overall_bias,
        bullish_count=bull_c,
        bearish_count=bear_c,
        neutral_count=neut_c,
        weighted_score=round(weighted_sum, 2),
        summary_id=summary_id,
        fetched_at_utc=now,
    )


def combine_technical_and_news(
    signal: SignalResult,
    news: Optional[MarketNewsResult],
) -> CombinedRecommendation:
    """Gabungkan Sinyal Teknikal (H4/H1/M15) + Sentimen Berita menjadi keputusan bersyarat BUY/SELL/WAIT."""
    pair = signal.pair
    tech = signal.status

    if not signal.data_valid:
        return CombinedRecommendation(
            pair=pair,
            verdict="WAIT",
            technical_status="DATA TIDAK VALID",
            news_bias=news.overall_bias if news else "TIDAK TERSEDIA",
            alignment_status="DATA TIDAK VALID",
            headline_id=f"Lebih Baik WAIT — Data Harga {pair} Belum Valid",
            explanation_id="Sistem menghentikan rekomendasi karena validasi data harga gagal.",
            caution_note_id="Periksa sumber data di halaman Settings & Data Sources.",
        )

    news_bias = news.overall_bias if (news and news.connected) else "TIDAK TERSEDIA"
    news_info = news.summary_id if (news and news.connected) else "Berita pasar belum dimuat/terhubung."

    # Kasus 1: Teknikal BUY
    if tech == "BUY":
        if news_bias == "BEARISH":
            return CombinedRecommendation(
                pair=pair,
                verdict="WAIT",
                technical_status=tech,
                news_bias=news_bias,
                alignment_status="KONFLIK TEKNIKAL vs BERITA",
                headline_id=f"Lebih Baik WAIT — Grafik BUY tetapi Berita Cenderung BEARISH",
                explanation_id=(
                    f"Analisa teknikal ({signal.rule_score_label}) menunjukkan peluang BUY, "
                    f"namun sentimen berita terbaru sedang BEARISH ({news_info}). "
                    "Menunggu lebih aman untuk menghindari lonjakan berlawanan arah."
                ),
                caution_note_id="Konflik antara grafik dan berita meningkatkan risiko tersentuh Stop Loss.",
            )
        aligned_txt = "SELARAS KUAT" if news_bias == "BULLISH" else "TEKNIKAL VALID (BERITA NETRAL/BELUM TERSEDIA)"
        return CombinedRecommendation(
            pair=pair,
            verdict="BUY",
            technical_status=tech,
            news_bias=news_bias,
            alignment_status=aligned_txt,
            headline_id=f"Lebih Condong BUY pada {pair} ({aligned_txt})",
            explanation_id=(
                f"Seluruh aturan teknikal terpenuhi ({signal.rule_score_label}) dan tidak bertentangan "
                f"dengan berita terbaru ({news_info}). Tetap wajib gunakan Stop Loss & risiko 0,5%."
            ),
            caution_note_id=signal.execution_note,
        )

    # Kasus 2: Teknikal SELL
    if tech == "SELL":
        if news_bias == "BULLISH":
            return CombinedRecommendation(
                pair=pair,
                verdict="WAIT",
                technical_status=tech,
                news_bias=news_bias,
                alignment_status="KONFLIK TEKNIKAL vs BERITA",
                headline_id=f"Lebih Baik WAIT — Grafik SELL tetapi Berita Cenderung BULLISH",
                explanation_id=(
                    f"Analisa teknikal ({signal.rule_score_label}) menunjukkan peluang SELL, "
                    f"namun sentimen berita terbaru sedang BULLISH ({news_info}). "
                    "Lebih aman menunggu sampai grafik dan sentimen berita kembali selaras."
                ),
                caution_note_id="Konflik antara grafik dan berita meningkatkan risiko pembalikan mendadak.",
            )
        aligned_txt = "SELARAS KUAT" if news_bias == "BEARISH" else "TEKNIKAL VALID (BERITA NETRAL/BELUM TERSEDIA)"
        return CombinedRecommendation(
            pair=pair,
            verdict="SELL",
            technical_status=tech,
            news_bias=news_bias,
            alignment_status=aligned_txt,
            headline_id=f"Lebih Condong SELL pada {pair} ({aligned_txt})",
            explanation_id=(
                f"Seluruh aturan teknikal bearish terpenuhi ({signal.rule_score_label}) dan tidak bertentangan "
                f"dengan berita terbaru ({news_info}). Tetap wajib gunakan Stop Loss & risiko 0,5%."
            ),
            caution_note_id=signal.execution_note,
        )

    # Kasus 3: Teknikal WAIT -> berita saja TIDAK cukup memaksa BUY/SELL!
    bias_hint = (
        f" Sentimen berita saat ini cenderung {news_bias}, tetapi berita saja TIDAK cukup untuk "
        "masuk posisi tanpa konfirmasi grafik H4/H1/M15."
        if news_bias in ("BULLISH", "BEARISH")
        else ""
    )
    return CombinedRecommendation(
        pair=pair,
        verdict="WAIT",
        technical_status="WAIT",
        news_bias=news_bias,
        alignment_status="MENUNGGU KONFIRMASI TEKNIKAL",
        headline_id=f"Lebih Baik WAIT pada {pair} (Belum Ada Setup Valid)",
        explanation_id=(
            f"Kondisi teknikal masih WAIT ({signal.rule_score_label}). {news_info}{bias_hint}"
        ),
        caution_note_id="Menunggu setup lengkap lebih aman daripada memaksakan BUY atau SELL.",
    )
