"""Modul Kalender Ekonomi & Filter Risiko Berita Berdampak Tinggi.

Prinsip integritas:
- Memantau rilis makro utama: Suku Bunga, Inflasi/CPI, Nonfarm Payrolls (NFP),
  Pengangguran, PDB/GDP, dan Pernyataan Bank Sentral.
- Semua waktu ditampilkan dalam WIB (Asia/Jakarta, UTC+7) dengan sumber yang jelas.
- Jika sumber kalender tidak dapat dijangkau, laporkan jujur bahwa kalender belum terhubung.
  JANGAN PERNAH mengarang jadwal berita palsu.
- Digunakan hanya sebagai filter risiko (jeda sebelum & sesudah berita), bukan jaminan arah harga.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from config import APP_TIMEZONE, NewsConfig, get_pair_spec


KEY_EVENT_KEYWORDS: Tuple[Tuple[str, str], ...] = (
    ("interest rate", "Keputusan Suku Bunga"),
    ("rate decision", "Keputusan Suku Bunga"),
    ("fomc", "Pernyataan Bank Sentral / Suku Bunga"),
    ("ecb press", "Pernyataan Bank Sentral"),
    ("central bank", "Pernyataan Bank Sentral"),
    ("powell", "Pernyataan Bank Sentral"),
    ("lagarde", "Pernyataan Bank Sentral"),
    ("boj", "Pernyataan Bank Sentral"),
    ("boe", "Pernyataan Bank Sentral"),
    ("cpi", "Inflasi / CPI"),
    ("inflation", "Inflasi / CPI"),
    ("pce", "Inflasi / PCE"),
    ("non-farm", "Nonfarm Payrolls (NFP)"),
    ("nonfarm", "Nonfarm Payrolls (NFP)"),
    ("payroll", "Nonfarm Payrolls (NFP)"),
    ("unemployment", "Pengangguran"),
    ("jobless", "Pengangguran"),
    ("gdp", "PDB (GDP)"),
)


@dataclass
class EconomicEvent:
    title: str
    currency: str
    impact: str  # "HIGH", "MEDIUM", "LOW"
    event_time_utc: datetime
    category: str
    source: str
    forecast: str = ""
    previous: str = ""

    @property
    def event_time_wib(self) -> str:
        return self.event_time_utc.astimezone(ZoneInfo(APP_TIMEZONE)).strftime(
            "%Y-%m-%d %H:%M WIB"
        )


@dataclass
class CalendarFetchResult:
    connected: bool
    source: str
    status_message: str
    events: List[EconomicEvent] = field(default_factory=list)
    fetched_at_wib: str = ""


@dataclass
class NewsBlackoutResult:
    in_blackout: bool
    reason: str
    blocking_events: List[EconomicEvent] = field(default_factory=list)


def classify_event_category(title: str) -> str:
    low = title.lower()
    for kw, cat in KEY_EVENT_KEYWORDS:
        if kw in low:
            return cat
    return "Data Ekonomi Lainnya"


def _normalize_impact(raw: str) -> str:
    val = str(raw or "").strip().upper()
    if val in ("HIGH", "3", "RED", "TINGGI"):
        return "HIGH"
    if val in ("MEDIUM", "2", "ORANGE", "SEDANG"):
        return "MEDIUM"
    return "LOW"


_CALENDAR_CACHE: dict[str, tuple[datetime, CalendarFetchResult]] = {}
_CALENDAR_TTL_SECONDS = 900  # 15 menit


def clear_calendar_cache() -> None:
    _CALENDAR_CACHE.clear()


def fetch_economic_calendar(
    config: Optional[NewsConfig] = None,
    timeout_sec: int = 8,
    *,
    force_refresh: bool = False,
) -> CalendarFetchResult:
    """Ambil jadwal kalender ekonomi dari sumber resmi/terdokumentasi (dengan cache TTL 15m)."""
    cfg = config or NewsConfig()
    now_utc = datetime.now(timezone.utc)
    now_wib = now_utc.astimezone(ZoneInfo(APP_TIMEZONE)).strftime(
        "%Y-%m-%d %H:%M:%S WIB"
    )
    url = cfg.calendar_url.strip()
    if not url:
        return CalendarFetchResult(
            connected=False,
            source="Belum dikonfigurasi",
            status_message="Kalender ekonomi belum terhubung (URL sumber belum diisi).",
            events=[],
            fetched_at_wib=now_wib,
        )

    if not force_refresh and url in _CALENDAR_CACHE:
        cached_at, cached_res = _CALENDAR_CACHE[url]
        if (now_utc - cached_at).total_seconds() < _CALENDAR_TTL_SECONDS:
            return cached_res

    try:
        resp = requests.get(
            url,
            timeout=timeout_sec,
            headers={"User-Agent": "ForexAIAssistant/1.0 (Educational Market Analysis)"},
        )
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        return CalendarFetchResult(
            connected=False,
            source=url,
            status_message=(
                f"Kalender ekonomi belum terhubung ke sumber ({exc}). "
                "Sistem tidak membuat jadwal berita buatan."
            ),
            events=[],
            fetched_at_wib=now_wib,
        )

    if not isinstance(payload, list):
        return CalendarFetchResult(
            connected=False,
            source=url,
            status_message="Format respon kalender ekonomi tidak dikenali.",
            events=[],
            fetched_at_wib=now_wib,
        )

    events: List[EconomicEvent] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title", "")).strip()
        currency = str(item.get("country", item.get("currency", ""))).strip().upper()
        date_raw = item.get("date") or item.get("timestamp")
        if not title or not currency or not date_raw:
            continue
        ts = pd.to_datetime(date_raw, utc=True, errors="coerce")
        if pd.isna(ts):
            continue
        events.append(
            EconomicEvent(
                title=title,
                currency=currency,
                impact=_normalize_impact(item.get("impact", "LOW")),
                event_time_utc=ts.to_pydatetime(),
                category=classify_event_category(title),
                source="ForexFactory Public Economic Calendar Feed (faireconomy.media)",
                forecast=str(item.get("forecast", "") or ""),
                previous=str(item.get("previous", "") or ""),
            )
        )

    events.sort(key=lambda e: e.event_time_utc)
    res = CalendarFetchResult(
        connected=True,
        source="ForexFactory Public Economic Calendar Feed (faireconomy.media)",
        status_message=f"Kalender ekonomi terhubung ({len(events)} agenda minggu ini).",
        events=events,
        fetched_at_wib=now_wib,
    )
    _CALENDAR_CACHE[url] = (now_utc, res)
    return res


def load_calendar_from_csv(csv_path: Path, source_name: str = "CSV Kalender Ekonomi") -> CalendarFetchResult:
    """Muat jadwal berita ekonomi dari file CSV resmi yang disediakan pengguna."""
    now_wib = datetime.now(timezone.utc).astimezone(ZoneInfo(APP_TIMEZONE)).strftime(
        "%Y-%m-%d %H:%M:%S WIB"
    )
    if not csv_path.exists():
        return CalendarFetchResult(
            connected=False,
            source=str(csv_path),
            status_message=f"Kalender ekonomi belum terhubung: file {csv_path.name} tidak ditemukan.",
            events=[],
            fetched_at_wib=now_wib,
        )

    df = pd.read_csv(csv_path)
    col_map = {c.strip().lower(): c for c in df.columns}
    required = ("timestamp", "currency", "title", "impact")
    if any(r not in col_map for r in required):
        return CalendarFetchResult(
            connected=False,
            source=source_name,
            status_message=(
                "Format CSV kalender tidak valid. Kolom wajib: timestamp, currency, title, impact."
            ),
            events=[],
            fetched_at_wib=now_wib,
        )

    events: List[EconomicEvent] = []
    for _, row in df.iterrows():
        ts = pd.to_datetime(row[col_map["timestamp"]], utc=True, errors="coerce")
        if pd.isna(ts):
            continue
        title = str(row[col_map["title"]]).strip()
        events.append(
            EconomicEvent(
                title=title,
                currency=str(row[col_map["currency"]]).strip().upper(),
                impact=_normalize_impact(row[col_map["impact"]]),
                event_time_utc=ts.to_pydatetime(),
                category=classify_event_category(title),
                source=str(row[col_map["source"]]) if "source" in col_map else source_name,
                forecast=str(row[col_map["forecast"]]) if "forecast" in col_map else "",
                previous=str(row[col_map["previous"]]) if "previous" in col_map else "",
            )
        )

    events.sort(key=lambda e: e.event_time_utc)
    return CalendarFetchResult(
        connected=True,
        source=source_name,
        status_message=f"Kalender ekonomi dimuat dari CSV ({len(events)} agenda).",
        events=events,
        fetched_at_wib=now_wib,
    )


def check_news_blackout(
    pair: str,
    now_utc: datetime,
    events: List[EconomicEvent],
    config: Optional[NewsConfig] = None,
) -> NewsBlackoutResult:
    """Periksa apakah pair sedang berada di jeda risiko sebelum/sesudah berita berdampak tinggi."""
    cfg = config or NewsConfig()
    if not cfg.enabled or not events:
        return NewsBlackoutResult(
            in_blackout=False,
            reason="Tidak ada berita berdampak tinggi yang memblokir saat ini.",
        )

    spec = get_pair_spec(pair)
    relevant_currencies = {spec.base_currency, spec.quote_currency}
    before_delta = timedelta(minutes=cfg.minutes_before_high_impact)
    after_delta = timedelta(minutes=cfg.minutes_after_high_impact)

    blocking: List[EconomicEvent] = []
    for ev in events:
        if ev.impact != "HIGH":
            continue
        if ev.currency not in relevant_currencies:
            continue
        window_start = ev.event_time_utc - before_delta
        window_end = ev.event_time_utc + after_delta
        if window_start <= now_utc <= window_end:
            blocking.append(ev)

    if blocking:
        first = blocking[0]
        return NewsBlackoutResult(
            in_blackout=True,
            reason=(
                f"Filter risiko berita aktif ({cfg.minutes_before_high_impact}m sebelum / "
                f"{cfg.minutes_after_high_impact}m sesudah): [{first.currency}] {first.title} "
                f"pada {first.event_time_wib} (Sumber: {first.source})."
            ),
            blocking_events=blocking,
        )

    return NewsBlackoutResult(
        in_blackout=False,
        reason="Tidak berada di dalam jendela jeda berita berdampak tinggi.",
    )
