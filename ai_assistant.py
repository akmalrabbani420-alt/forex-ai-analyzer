"""Modul AI Assistant Chat Mendalam berbasis Data Aktual + Dukungan Kirim Screenshot.

Kemampuan:
1. Terhubung ke seluruh data aktual aplikasi:
   - Sinyal multi-timeframe (H4/H1/M15), EMA/RSI/MACD/ATR, Support/Resistance.
   - Berita pasar terbaru (update per jam) & kalender ekonomi WIB.
   - Posisi trading yang sedang berjalan di MT5 (kapan close, geser SL break-even, atau tahan).
   - Kalkulator rencana modal dinamis langsung dari chat (mis. "kalau modal 200 ribu lot berapa?").
   - Evaluasi Trading Journal pengguna.
2. Basis ilmu trading mendalam (Price Action, S/R, Breakout vs Fakeout, EMA/RSI/MACD/ATR,
   Spread, Leverage, Margin Call, Cent vs Standard, Manajemen Risiko, Psikologi Trading).
3. Dukungan Kirim Screenshot Chart:
   - Jika adapter Vision eksternal aktif (Google Gemini API atau OpenAI-compatible Vision API via .env),
     gambar dikirim langsung bersama fakta angka MT5 untuk analisis visual penuh.
   - Pada mode Lokal Gratis (tanpa API key), melakukan pemeriksaan visual dasar gambar (Pillow/NumPy)
     secara jujur (tidak mengarang teks pada gambar) sambil langsung memadukannya dengan data aktual
     MT5 & posisi berjalan Anda.

Keamanan:
- Memblokir tegas segala perintah eksekusi order (BUY/SELL/Close otomatis) lewat chat.
- Tidak mengklaim data real-time jika mode CSV atau sumber terputus.
"""

from __future__ import annotations

import base64
import io
import os
import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import requests
from PIL import Image

from config import AUTO_TRADING_ENABLED, SAFETY_DISCLAIMER_ID, get_pair_spec, get_secret
from journal import JournalAnalytics
from market_news import MarketNewsResult, combine_technical_and_news
from news_calendar import CalendarFetchResult
from strategy import SignalResult
from trade_planner import OpenPositionAdvice, TradeSetupPlan, build_trade_setup_plan


TRADE_EXECUTION_KEYWORDS = (
    "eksekusi buy",
    "eksekusi sell",
    "eksekusi close",
    "buka posisi sekarang",
    "open buy sekarang",
    "open sell sekarang",
    "tutup posisi saya sekarang otomatis",
    "close posisi saya sekarang otomatis",
    "pasang order otomatis",
    "beli sekarang juga",
    "jual sekarang juga",
    "jalankan auto trading",
    "execute order",
    "place order",
)

# Basis pengetahuan trading mendalam untuk pertanyaan edukatif pemula hingga menengah
TRADING_KNOWLEDGE_TOPICS: List[Tuple[Tuple[str, ...], str, str]] = [
    (
        ("candlestick", "lilin", "ekor", "wick", "pin bar", "engulfing", "doji", "price action"),
        "Membaca Candlestick & Price Action",
        (
            "- **Body (badan candle):** menunjukkan selisih harga buka (*open*) dan tutup (*close*). "
            "Badan panjang menandakan dominasi pembeli/penjual yang kuat.\n"
            "- **Wick / Shadow (ekor atas/bawah):** menunjukkan area harga yang sempat dicapai lalu ditolak. "
            "Ekor bawah panjang di area *Support* menandakan pembeli menahan penurunan (*rejection*).\n"
            "- **Pola penting yang sering dipakai bersama tren:**\n"
            "  1. *Bullish/Bearish Engulfing:* candle baru menelan penuh badan candle sebelumnya (tanda dorongan balik kuat).\n"
            "  2. *Pin Bar / Hammer:* badan kecil dengan ekor panjang (tanda penolakan di Support/Resistance).\n"
            "  3. *Doji:* open dan close hampir sama (tanda pasar ragu-ragu / potensi konsolidasi).\n"
            "- **Aturan emas:** Jangan pernah entry hanya dari 1 candle tanpa mengecek arah tren H4/H1 dan area Support/Resistance!"
        ),
    ),
    (
        ("support", "resistance", "breakout", "fakeout", "false break", "retest"),
        "Support, Resistance, Breakout vs Fakeout",
        (
            "- **Support (lantai):** area harga historis tempat tekanan beli sering muncul menahan penurunan.\n"
            "- **Resistance (atap):** area harga historis tempat tekanan jual sering menahan kenaikan.\n"
            "- **Breakout valid:** candle **ditutup penuh** (bukan cuma ekor!) menembus Support/Resistance disertai momentum MACD/volatilitas yang meningkat.\n"
            "- **Fakeout (jebakan breakout):** harga sempat menembus garis sebentar lalu langsung balik masuk ke area lama dan meninggalkan ekor panjang.\n"
            "- **Cara aman menghindari fakeout:** tunggu **candle ditutup sempurna**, atau tunggu harga kembali menyentuh garis bekas tembusan (**retest**) lalu memantul searah."
        ),
    ),
    (
        ("leverage", "margin", "margin call", "stop out", "lot", "cent", "standard", "spread", "swap"),
        "Leverage, Margin, Lot, Spread, & Akun Cent vs Standard",
        (
            "- **Leverage (mis. 1:100 vs 1:5000):** daya ungkit agar modal kecil bisa membuka transaksi besar. "
            "Leverage terlalu ekstrem **tidak memperbesar peluang menang**, justru mempercepat habisnya saldo jika tanpa Stop Loss.\n"
            "- **Akun Standard vs Akun Cent:** Di Standard, 1.00 lot = 100.000 unit (~$10/pip di EURUSD). "
            "Di **Akun Cent**, 1.00 lot = 1.000 unit (~$0,10/pip) dan modal $12,5 (Rp200.000) tampil sebagai **1.250 USC (sen)** — jauh lebih aman untuk modal kecil!\n"
            "- **Spread:** selisih harga Ask (beli) dan Bid (jual) — biaya langsung saat posisi baru dibuka (itulah kenapa posisi baru selalu mulai dari minus kecil).\n"
            "- **Swap:** biaya inap jika posisi dibiarkan terbuka melewati pergantian hari server (pilih akun *Swap-Free* jika sering menahan posisi berhari-hari).\n"
            "- **Margin Call / Stop Out:** peringatan dan penutupan paksa posisi oleh broker saat ekuitas turun terlalu rendah karena kerugian mengambang tanpa SL."
        ),
    ),
    (
        ("psikologi", "emosi", "serakah", "panik", "revenge", "fomo", "disiplin", "martingale", "overlot"),
        "Psikologi Trading & Kebiasaan yang Menghancurkan Akun",
        (
            "- **4 kesalahan fatal pemula:**\n"
            "  1. **Geser / hapus Stop Loss** saat minus berharap harga berbalik.\n"
            "  2. **Averaging / Martingale** (menambah posisi berulang kali saat sedang rugi).\n"
            "  3. **Revenge Trading** (balas dendam memperbesar lot setelah kena SL).\n"
            "  4. **FOMO** (mengejar harga yang sudah melesat jauh dari EMA 20 / saat RSI > 75).\n"
            "- **Kunci bertahan jangka panjang:** batasi risiko **0,5%–1% per transaksi**, terima bahwa kena SL adalah biaya bisnis yang wajar, dan ukur performa lewat **satuan R** (target menang +2R, kalah -1R)."
        ),
    ),
    (
        ("kapan close", "close order", "cut loss", "break even", "trailing", "tahan posisi", "hold"),
        "Panduan Profesional: Kapan Harus Close Order vs Tahan (Hold)?",
        (
            "- **Biarkan (HOLD) jika:** Stop Loss & Take Profit sudah terpasang, tren H4/H1 masih searah posisi Anda, dan harga masih bergerak normal di antara SL dan TP.\n"
            "- **Geser SL ke Break-Even (titik Entry) jika:** posisi sudah profit minimal **+1R** (jarak untung = jarak SL awal). Ini membuat transaksi Anda bebas risiko kerugian!\n"
            "- **Pertimbangkan Close / Kunci Profit jika:** harga mendekati area TP / Resistance kuat (untuk BUY) atau Support kuat (untuk SELL) sementara RSI sudah jenuh (>70 / <30) dan histogram MACD mulai mengecil.\n"
            "- **Pertimbangkan Cut Loss lebih awal jika:** tren H1 + momentum MACD sudah berbalik penuh melawan posisi Anda, atau muncul rilis berita besar berlawanan arah."
        ),
    ),
    (
        ("divergence", "divergensi", "rsi", "macd", "ema", "atr", "multi timeframe", "top down"),
        "Cara Menggabungkan EMA, RSI, MACD, ATR & Multi-Timeframe",
        (
            "- **Top-Down Analysis (H4 → H1 → M15):**\n"
            "  - **H4** = peta besar (menentukan apakah fokus cari BUY atau SELL).\n"
            "  - **H1** = konfirmasi arah agar tidak melawan arus menengah.\n"
            "  - **M15** = mencari titik masuk presisi saat koreksi mendekati EMA 20/50.\n"
            "- **Divergensi RSI/MACD:** saat harga membuat puncak baru yang lebih tinggi, tapi puncak RSI/MACD justru lebih rendah → tanda tenaga naik melemah dan rawan koreksi.\n"
            "- **ATR (14):** digunakan mengukur jarak SL yang sehat (`1,5 × ATR`) agar SL tidak terlalu sempit dan tidak gampang tersentuh noise harian."
        ),
    ),
]


@dataclass
class AssistantContext:
    signal: Optional[SignalResult]
    calendar: Optional[CalendarFetchResult]
    journal_analytics: Optional[JournalAnalytics]
    data_source_mode: str  # "csv", "mt5", "public_api"
    is_live_connected: bool
    market_news: Optional[MarketNewsResult] = None
    open_positions_advice: List[OpenPositionAdvice] = field(default_factory=list)
    active_trade_plan: Optional[TradeSetupPlan] = None
    usd_idr_rate: float = 16_000.0
    user_name: str = "Rabbani Akmal"
    recent_trade_diagnoses: List[str] = field(default_factory=list)


def get_wib_greeting(user_name: str = "Rabbani Akmal") -> Tuple[str, str]:
    """Kembalikan (sapaan_waktu, pesan_penyemangat) sesuai jam WIB saat ini."""
    from datetime import datetime, timezone
    from zoneinfo import ZoneInfo

    hour = datetime.now(timezone.utc).astimezone(ZoneInfo("Asia/Jakarta")).hour
    if 4 <= hour < 11:
        salut = f"Selamat Pagi, {user_name}! ☀️"
        wish = "Semoga analisa pagi ini jernih, sabar menunggu konfirmasi, dan hasilnya bagus ya!"
    elif 11 <= hour < 15:
        salut = f"Selamat Siang, {user_name}! 🌤️"
        wish = "Tetap tenang dan disiplin dengan rencana risiko — semoga hasilnya bagus ya!"
    elif 15 <= hour < 18:
        salut = f"Selamat Sore, {user_name}! 🌇"
        wish = "Menjelang sesi aktif London–New York, tetap jaga Stop Loss dan semoga hasilnya bagus ya!"
    else:
        salut = f"Selamat Malam, {user_name}! 🌙"
        wish = "Semoga sesi analisa malam ini lancar, fokus, dan hasilnya bagus ya — jangan lupa istirahat juga!"
    return salut, wish


def build_initial_ai_greeting(user_name: str = "Rabbani Akmal") -> str:
    """Pesan sapaan pembuka hangat di panel chat AI Assistant."""
    salut, wish = get_wib_greeting(user_name)
    return (
        f"**{salut}** 👋\n\n"
        f"{wish}\n\n"
        "Saya siap membantu menganalisis market, memantau posisi MT5 Anda (*kapan close atau tahan*), "
        "menghitung setelan modal (Demo/Real), membaca berita per jam, atau memeriksa screenshot chart. "
        "Mau kita mulai dari mana hari ini?"
    )


@dataclass
class ScreenshotInspection:
    valid: bool
    width: int = 0
    height: int = 0
    format_name: str = ""
    theme_guess: str = ""
    green_ratio_pct: float = 0.0
    red_ratio_pct: float = 0.0
    summary_id: str = ""


@dataclass
class ExternalAIStatus:
    enabled: bool
    configured: bool
    provider: str
    model: str
    supports_vision: bool
    notice_id: str


def inspect_screenshot_locally(image_bytes: bytes) -> ScreenshotInspection:
    """Periksa properti visual dasar screenshot secara lokal (jujur, tanpa mengarang teks piksel)."""
    try:
        img = Image.open(io.BytesIO(image_bytes))
        fmt = img.format or "IMAGE"
        w, h = img.size
        rgb = img.convert("RGB")
        # Perkecil untuk analisis cepat
        small = rgb.resize((min(w, 400), max(1, int(h * min(w, 400) / max(w, 1)))))
        arr = np.asarray(small, dtype=np.float32)

        brightness = float(arr.mean())
        theme = "Tema Gelap (seperti MT5 Dark Mode)" if brightness < 110 else "Tema Terang"

        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        green_mask = (g > r + 25) & (g > b + 20) & (g > 70)
        red_mask = (r > g + 25) & (r > b + 20) & (r > 70)
        total_px = float(arr.shape[0] * arr.shape[1])
        green_pct = round(float(green_mask.sum()) / total_px * 100.0, 2)
        red_pct = round(float(red_mask.sum()) / total_px * 100.0, 2)

        summary = (
            f"Screenshot diterima ({fmt}, {w}×{h} piksel, {theme}; "
            f"proporsi aksen hijau {green_pct:.2f}% vs merah {red_pct:.2f}%)."
        )
        return ScreenshotInspection(
            valid=True,
            width=w,
            height=h,
            format_name=fmt,
            theme_guess=theme,
            green_ratio_pct=green_pct,
            red_ratio_pct=red_pct,
            summary_id=summary,
        )
    except Exception as exc:
        return ScreenshotInspection(
            valid=False,
            summary_id=f"File gambar tidak dapat dibaca: {exc}",
        )


class ExternalLLMAdapter:
    """Adapter terpisah opsional untuk model AI eksternal (Google Gemini Vision atau OpenAI-compatible).

    Nonaktif secara default. API key hanya dibaca dari environment variable (.env).
    """

    def __init__(self) -> None:
        self.enabled = get_secret("EXTERNAL_AI_ENABLED", "false").lower() == "true"
        self.provider = get_secret("EXTERNAL_AI_PROVIDER", "gemini").strip().lower()
        self.api_key = get_secret("EXTERNAL_AI_API_KEY", "").strip()
        self.base_url = get_secret("EXTERNAL_AI_BASE_URL", "").strip().rstrip("/")
        self.model = get_secret("EXTERNAL_AI_MODEL", "").strip()

    def get_status(self) -> ExternalAIStatus:
        if self.provider == "gemini":
            configured = bool(self.api_key and self.model)
        else:
            configured = bool(self.api_key and self.base_url and self.model)

        if not self.enabled:
            notice = (
                "Mode AI Lokal Mendalam aktif (**GRATIS, tanpa API key**). "
                "Asisten menjawab langsung dari data MT5/CSV, posisi berjalan, berita per jam, "
                "rencana modal IDR/USD, dan basis ilmu trading. "
                "Untuk **membaca teks/pola gambar screenshot secara penuh (Vision AI)**, "
                "Anda dapat mengaktifkan Google Gemini API atau OpenAI Vision secara opsional di file `.env` "
                "(membutuhkan API key pribadi dan mengikuti kuota/tarif penyedia)."
            )
        elif not configured:
            notice = (
                "EXTERNAL_AI_ENABLED=true, tetapi konfigurasi API key/model di `.env` belum lengkap. "
                "Kembali otomatis ke Mode AI Lokal."
            )
        else:
            notice = (
                f"Vision LLM eksternal aktif ({self.provider.upper()} — `{self.model}`). "
                "Biaya/kuota mengikuti akun API Anda."
            )

        return ExternalAIStatus(
            enabled=self.enabled and configured,
            configured=configured,
            provider=self.provider if (self.enabled and configured) else "local",
            model=self.model or "Local Deep Trading Analyst",
            supports_vision=self.enabled and configured,
            notice_id=notice,
        )

    def ask(
        self,
        system_prompt: str,
        user_question: str,
        *,
        image_bytes: Optional[bytes] = None,
        image_mime: str = "image/png",
        timeout_sec: int = 25,
    ) -> Optional[str]:
        if not self.get_status().enabled:
            return None

        try:
            if self.provider == "gemini":
                url = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{self.model}:generateContent?key={self.api_key}"
                )
                parts: List[dict] = [{"text": f"{system_prompt}\n\nPertanyaan Pengguna:\n{user_question}"}]
                if image_bytes:
                    parts.append(
                        {
                            "inline_data": {
                                "mime_type": image_mime,
                                "data": base64.b64encode(image_bytes).decode("ascii"),
                            }
                        }
                    )
                resp = requests.post(
                    url,
                    json={"contents": [{"parts": parts}], "generationConfig": {"temperature": 0.2}},
                    timeout=timeout_sec,
                )
                resp.raise_for_status()
                data = resp.json()
                return str(data["candidates"][0]["content"]["parts"][0]["text"]).strip()

            # OpenAI-compatible Chat Completions (termasuk Vision base64)
            user_content: object
            if image_bytes:
                b64 = base64.b64encode(image_bytes).decode("ascii")
                user_content = [
                    {"type": "text", "text": user_question},
                    {"type": "image_url", "image_url": {"url": f"data:{image_mime};base64,{b64}"}},
                ]
            else:
                user_content = user_question

            resp = requests.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content},
                    ],
                    "temperature": 0.2,
                },
                timeout=timeout_sec,
            )
            resp.raise_for_status()
            data = resp.json()
            return str(data["choices"][0]["message"]["content"]).strip()
        except Exception:
            return None


def _is_trade_execution_request(question: str) -> bool:
    low = question.lower()
    return any(kw in low for kw in TRADE_EXECUTION_KEYWORDS)


def _extract_capital_from_text(question: str) -> Optional[Tuple[float, str]]:
    """Deteksi nominal modal yang disebut di chat (mis. '200 ribu', '1 juta', '500rb', '$100')."""
    low = question.lower().replace(",", ".")

    # Format juta (mis. "1.5 juta", "2 jt")
    m_jt = re.search(r"(\d+(?:\.\d+)?)\s*(?:juta|jt)\b", low)
    if m_jt:
        return float(m_jt.group(1)) * 1_000_000.0, "IDR"

    # Format ribu (mis. "200 ribu", "200rb", "500k")
    m_rb = re.search(r"(\d+(?:\.\d+)?)\s*(?:ribu|rb|k)\b", low)
    if m_rb:
        return float(m_rb.group(1)) * 1_000.0, "IDR"

    # Format Rp eksplisit (mis. "rp 200000" atau "rp200.000")
    m_rp = re.search(r"rp\.?\s*([\d\.]+)", question.lower())
    if m_rp:
        cleaned = m_rp.group(1).replace(".", "")
        if cleaned.isdigit() and int(cleaned) >= 10_000:
            return float(cleaned), "IDR"

    # Format USD (mis. "$50", "100 usd", "200 dollar")
    m_usd1 = re.search(r"\$\s*(\d+(?:\.\d+)?)", low)
    if m_usd1:
        return float(m_usd1.group(1)), "USD"
    m_usd2 = re.search(r"(\d+(?:\.\d+)?)\s*(?:usd|dolar|dollar)\b", low)
    if m_usd2:
        return float(m_usd2.group(1)), "USD"

    return None


def _build_data_freshness_header(ctx: AssistantContext) -> str:
    if ctx.signal is None or not ctx.signal.data_valid:
        return (
            "*(Status Data: Data analisis belum tersedia atau gagal validasi — "
            "asisten tidak mengarang harga.)*"
        )
    if ctx.data_source_mode == "csv":
        return (
            f"*(Status Data: Mode CSV Historis — BUKAN harga real-time live. "
            f"Candle terakhir: {ctx.signal.timestamp_wib} | Sumber: {ctx.signal.price_source})*"
        )
    if not ctx.is_live_connected:
        return "*(Status Data: Sumber data live tidak terhubung — tidak mengklaim data real-time.)*"
    return (
        f"*(Status Data: Terhubung ke {ctx.signal.price_source} | "
        f"Candle tertutup terakhir: {ctx.signal.timestamp_wib})*"
    )


def _match_educational_topic(question: str) -> Optional[Tuple[str, str]]:
    low = question.lower()
    for keywords, title, content in TRADING_KNOWLEDGE_TOPICS:
        if any(kw in low for kw in keywords):
            return title, content
    return None


def answer_user_question(
    question: str,
    ctx: AssistantContext,
    external_adapter: Optional[ExternalLLMAdapter] = None,
    *,
    image_bytes: Optional[bytes] = None,
    image_mime: str = "image/png",
) -> str:
    """Jawab pertanyaan pengguna (teks dan/atau screenshot) berbasis data aktual & ilmu trading."""
    assert AUTO_TRADING_ENABLED is False, "Auto-trading harus tetap nonaktif."

    q = question.strip()
    if not q and not image_bytes:
        return "Silakan ketik pertanyaan Anda atau unggah screenshot chart untuk dianalisis."
    if not q and image_bytes:
        q = "Tolong bantu analisa screenshot chart ini bersama data aktual aplikasi."

    # 1. Blokir mutlak perintah eksekusi order via chat
    if _is_trade_execution_request(q):
        return (
            "Maaf, demi keamanan, **AI Assistant tidak diizinkan mengeksekusi atau menutup order trading** "
            "(auto-trading dikunci mati di aplikasi ini). Saya hanya membantu menganalisis grafik, berita, "
            "posisi berjalan, dan perhitungan lot/SL/TP agar Anda tetap memegang kendali penuh."
        )

    # 1b. Sapaan ramah & apresiasi antara AI dan pengguna
    sig = ctx.signal
    low_clean = re.sub(r"[^\w\s]", "", q.lower()).strip()
    greet_words = {
        "halo", "hallo", "hai", "hi", "hello", "pagi", "selamat pagi",
        "siang", "selamat siang", "sore", "selamat sore", "malam", "selamat malam",
        "assalamualaikum", "p", "tes", "test",
    }
    thanks_words = {"makasih", "terima kasih", "terimakasih", "thanks", "thank you", "mantap", "keren", "oke", "ok", "siap"}
    if not image_bytes and low_clean in greet_words:
        salut, wish = get_wib_greeting(ctx.user_name)
        pair_hint = (
            f"Saat ini pair aktif di dashboard adalah **{sig.pair}** (status: **`{sig.status}`**)."
            if (sig and sig.data_valid)
            else "Silakan pilih sumber data di sidebar agar kita bisa mulai menganalisis."
        )
        return (
            f"**{salut}** 👋\n\n{wish}\n\n{pair_hint} "
            "Ada yang ingin kita cek bareng—posisi MT5 yang sedang berjalan, rencana modal, atau berita terbaru?"
        )
    if not image_bytes and low_clean in thanks_words:
        return (
            f"Sama-sama, **{ctx.user_name}**! 🙌 Tetap tenang, disiplin pada Stop Loss, "
            "dan semoga hasil analisa serta trading-nya bagus ya. Kapan pun butuh cek chart atau berita, tinggal tanya di sini!"
        )

    header = _build_data_freshness_header(ctx)
    sig = ctx.signal
    low = q.lower()

    # Pemeriksaan gambar jika pengguna mengirim screenshot
    img_note = ""
    if image_bytes:
        insp = inspect_screenshot_locally(image_bytes)
        if not insp.valid:
            return f"{header}\n\n⚠️ {insp.summary_id}"
        img_note = f"📸 **{insp.summary_id}**"

    # 2. Jika adapter LLM eksternal aktif & terkonfigurasi -> kirim konteks fakta + gambar (Vision!)
    if external_adapter is not None and external_adapter.get_status().enabled:
        pos_facts = [
            f"#{p.ticket} {p.pair} {p.direction} {p.volume}lot PnL=${p.profit_usd} -> {p.action_label_id}"
            for p in ctx.open_positions_advice
        ]
        h4 = sig.snapshots.get("H4") if sig else None
        h1 = sig.snapshots.get("H1") if sig else None
        m15 = sig.snapshots.get("M15") if sig else None
        fact_sheet = (
            f"Pair: {sig.pair if sig else '-'}, Status Sinyal: {sig.status if sig else '-'}, "
            f"Skor: {sig.rule_score_label if sig else '-'}, Harga Ref: {sig.reference_price if sig else '-'}, "
            f"Waktu: {sig.timestamp_wib if sig else '-'}, Sumber: {sig.price_source if sig else '-'}, "
            f"Entry: {sig.entry_price if sig else '-'}, SL: {sig.stop_loss if sig else '-'}, "
            f"TP: {sig.take_profit if sig else '-'}, RR: {sig.risk_reward if sig else '-'}, "
            f"H4: {h4.trend_direction if h4 else '-'}, H1: {h1.trend_direction if h1 else '-'}, "
            f"M15 RSI: {m15.rsi if m15 else '-'}, "
            f"Sentimen Berita: {ctx.market_news.overall_bias if (ctx.market_news and ctx.market_news.connected) else 'N/A'}, "
            f"Posisi MT5 Aktif: {pos_facts or 'Tidak ada'}"
        )
        sys_prompt = (
            "Anda adalah mentor dan analis forex profesional berbahasa Indonesia yang teliti, jujur, dan ramah pemula. "
            "Jawab berdasarkan fakta terhitung berikut (dan isi gambar screenshot jika dilampirkan). "
            "Jangan mengarang harga atau menjamin profit, selalu tekankan manajemen risiko & Stop Loss, "
            "dan tolak perintah eksekusi order otomatis.\nFAKTA APLIKASI:\n" + fact_sheet
        )
        ext_reply = external_adapter.ask(
            sys_prompt, q, image_bytes=image_bytes, image_mime=image_mime
        )
        if ext_reply:
            return f"{header}\n\n{ext_reply}\n\n_{SAFETY_DISCLAIMER_ID}_"

    # 3. Jika pengguna bertanya ilmu/teori trading murni dan data tidak sedang wajib
    edu_match = _match_educational_topic(q)

    if sig is None or not sig.data_valid:
        if edu_match:
            title, content = edu_match
            return f"{header}\n\n### 📘 {title}\n{content}\n\n_{SAFETY_DISCLAIMER_ID}_"
        err_detail = (
            "; ".join(sig.unmet_conditions)
            if sig and sig.unmet_conditions
            else "Silakan pilih sumber data yang valid di menu Settings & Data Sources."
        )
        return (
            f"{header}\n\n"
            f"Saat ini saya **tidak dapat memberikan analisis harga atau sinyal** karena data belum valid: "
            f"{err_detail}\n\n_{SAFETY_DISCLAIMER_ID}_"
        )

    spec = get_pair_spec(sig.pair)
    d = spec.digits
    h4 = sig.snapshots.get("H4")
    h1 = sig.snapshots.get("H1")
    m15 = sig.snapshots.get("M15")

    # 4. Pertanyaan tentang POSISI BERJALAN / KAPAN CLOSE ORDER / TAHAN (HOLD)
    if any(
        k in low
        for k in (
            "close order", "kapan close", "tutup order", "posisi saya", "posisi berjalan",
            "sedang berjalan", "masih menunggu", "harus close", "cut loss", "tahan atau", "hold atau",
        )
    ):
        parts: List[str] = []
        if img_note:
            parts.append(
                f"{img_note}\n*(Mode AI Lokal tidak membaca teks di piksel screenshot secara otomatis, "
                "tetapi langsung membaca posisi aktif & indikator dari MT5/aplikasi Anda.)*"
            )
        if ctx.open_positions_advice:
            parts.append("### 📡 Evaluasi Posisi Berjalan di MetaTrader 5 Anda")
            for adv in ctx.open_positions_advice:
                r_txt = f"`{adv.floating_r:+.2f}R`" if adv.floating_r is not None else "N/A"
                parts.append(
                    f"**#{adv.ticket} — {adv.broker_symbol} ({adv.direction} {adv.volume:.2f} lot)** → **{adv.action_label_id}**\n"
                    f"- Harga Masuk `{adv.price_open}` → Sekarang `{adv.price_current}` | "
                    f"SL `{adv.stop_loss}` | TP `{adv.take_profit}`\n"
                    f"- Floating: **`${adv.profit_usd:+,.2f}` (~Rp{adv.profit_idr:+,.0f})** | Posisi dalam R: {r_txt}\n"
                    f"- Alasan: {' '.join(adv.reasons_id)}\n"
                    f"- **Langkah disarankan:** {adv.next_step_id}"
                )
        else:
            parts.append(
                "### 📡 Status Posisi Berjalan MT5\n"
                "Saat ini **tidak terdeteksi posisi terbuka** di koneksi MT5 Anda (atau sumber data sedang di mode CSV). "
                "Pastikan **`Sumber Data Harga`** di sidebar disetel ke **`MetaTrader 5 Lokal (Read-Only)`** saat MT5 terbuka "
                "agar saya bisa mengevaluasi posisi Anda secara langsung."
            )
        if edu_match:
            parts.append(f"\n### 📘 {edu_match[0]}\n{edu_match[1]}")
        return f"{header}\n\n" + "\n\n".join(parts) + f"\n\n_{SAFETY_DISCLAIMER_ID}_"

    # 5. Pertanyaan tentang MODAL / NOMINAL (mis. "modal 200 ribu lot berapa, SL berapa, TP berapa?")
    parsed_cap = _extract_capital_from_text(q)
    if parsed_cap is not None or any(
        k in low for k in ("modal", "nominal", "setelan", "volume berapa", "lot berapa", "200 ribu", "200rb")
    ):
        if parsed_cap is not None:
            cap_val, cap_ccy = parsed_cap
            plan = build_trade_setup_plan(
                pair=sig.pair,
                signal=sig,
                capital_amount=cap_val,
                capital_currency=cap_ccy,
                usd_idr_rate=ctx.usd_idr_rate,
                account_mode="REAL" if ("asli" in low or "real" in low) else "DEMO",
                risk_pct=0.5,
            )
        elif ctx.active_trade_plan is not None:
            plan = ctx.active_trade_plan
        else:
            plan = build_trade_setup_plan(
                pair=sig.pair,
                signal=sig,
                capital_amount=200_000.0,
                capital_currency="IDR",
                usd_idr_rate=ctx.usd_idr_rate,
                account_mode="DEMO",
                risk_pct=0.5,
            )

        warn_txt = ("\n- **Catatan:** " + " ".join(plan.warnings)) if plan.warnings else ""
        rej_txt = ("\n- **Penolakan risiko:** " + " ".join(plan.rejection_reasons)) if plan.rejection_reasons else ""
        steps_txt = "\n".join(plan.step_by_step_mt5_id)
        body = (
            f"### 🎯 Rencana Setelan MT5 untuk Modal Rp{plan.capital_idr:,.0f} (~${plan.capital_usd:,.2f}) — {plan.pair}\n"
            f"- **Rekomendasi Jenis Akun:** **`Akun {plan.recommended_account_type.upper()}`** — {plan.account_type_reason_id}\n"
            f"- **Status Sinyal Pasar:** {plan.signal_status_note_id}\n"
            f"- **Volume (Lot) Disarankan:** **`{plan.recommended_lot:.2f} lot ({plan.recommended_account_type.upper()})`**\n"
            f"- **Entry Acuan:** `{plan.entry_price:.{d}f}`\n"
            f"- **Stop Loss (SL):** `{plan.stop_loss:.{d}f}` (`{plan.sl_distance_pips:.1f} pips` → batas rugi maksimal **Rp{plan.actual_risk_idr:,.0f} / ${plan.actual_risk_usd:,.2f}** atau `{plan.actual_risk_pct:.2f}%`)\n"
            f"- **Take Profit 1 (1:1,5):** `{plan.take_profit_1:.{d}f}` (target **+Rp{plan.tp1_reward_idr:,.0f} / +${plan.tp1_reward_usd:,.2f}**)\n"
            f"- **Take Profit 2 (1:2):** `{plan.take_profit_2:.{d}f}` (target **+Rp{plan.tp2_reward_idr:,.0f} / +${plan.tp2_reward_usd:,.2f}**)"
            f"{warn_txt}{rej_txt}\n\n"
            f"**Langkah Masukkan ke MT5:**\n{steps_txt}"
        )
        return f"{header}\n\n{body}\n\n_{SAFETY_DISCLAIMER_ID}_"

    # 6. Pertanyaan tentang jurnal / kenapa transaksi kemarin bisa rugi/berbalik / pembelajaran trading
    if any(k in low for k in ("pelajari", "jurnal", "hasil trading", "kesalahan", "evaluasi", "kenapa bisa", "transaksi kemarin", "histori")):
        ja = ctx.journal_analytics
        diag_block = ""
        if ctx.recent_trade_diagnoses:
            diag_block = "\n\n**Diagnosa Otomatis Transaksi Terbaru (dari Histori MT5):**\n" + "\n".join(
                f"- {d_line}" for d_line in ctx.recent_trade_diagnoses[:5]
            )
        if ja is None or ja.total_logged_trades == 0:
            body = (
                "Belum ada transaksi tercatat di **Trading Journal**.\n\n"
                "Buka halaman **7. Trading Journal** dan klik **Sinkronkan Histori MT5 Otomatis** "
                "agar seluruh riwayat transaksi Anda langsung dicatat dan dievaluasi secara otomatis!"
            )
        else:
            mistake_str = (
                ", ".join(f"**{m}** ({c}x)" for m, c in ja.top_mistakes)
                if ja.top_mistakes
                else "belum ada tag kesalahan yang dicatat"
            )
            body = (
                f"### Evaluasi Objektif Trading Journal Anda\n"
                f"- **Total transaksi dicatat:** {ja.total_logged_trades} ({ja.closed_trades} ditutup, {ja.open_trades} masih terbuka)\n"
                f"- **Win Rate:** {ja.win_rate_pct:.1f}% ({ja.win_count} menang / {ja.loss_count} kalah)\n"
                f"- **Total PnL:** ${ja.total_pnl_usd:,.2f} | **Rata-rata hasil:** `{ja.avg_r_multiple:+.2f}R` (terbaik `{ja.best_r:+.2f}R`, terburuk `{ja.worst_r:+.2f}R`)\n"
                f"- **Pola kesalahan / evaluasi tersering:** {mistake_str}"
                f"{diag_block}\n\n"
                f"**Fokus pembelajaran utama:**\n"
                + (
                    "- Rata-rata R masih negatif/nol. Hindari entry melawan tren H4/H1, dan segera geser SL ke Break-Even saat profit sudah bagus lalu muncul peringatan pembalikan dini!"
                    if ja.avg_r_multiple <= 0
                    else "- Rata-rata R positif! Pertahankan disiplin Stop Loss, Break-Even saat profit, dan ukuran risiko 0,5%."
                )
            )
        return f"{header}\n\n{body}\n\n_{SAFETY_DISCLAIMER_ID}_"

    # 6b. Pertanyaan tentang metode grafik (pola candle, struktur pasar, BOS/CHoCH, pembalikan dini)
    if any(k in low for k in ("metode", "pola candle", "struktur pasar", "choch", "bos", "pembalikan", "tiba tiba turun", "tiba-tiba turun")):
        m15_m = sig.chart_methods.get("M15")
        h1_m = sig.chart_methods.get("H1")
        h4_m = sig.chart_methods.get("H4")
        lines = [f"### 🔬 Analisa Multi-Metode Grafik pada {sig.pair}"]
        for lbl, cm in (("H4", h4_m), ("H1", h1_m), ("M15", m15_m)):
            if cm:
                lines.append(f"- **{cm.summary_id}**")
                if cm.structure.explanation_id:
                    lines.append(f"  - *Struktur {lbl}:* {cm.structure.explanation_id}")
                if cm.divergence.status != "NONE":
                    lines.append(f"  - *Divergensi {lbl}:* {cm.divergence.explanation_id}")
        if sig.early_reversal_alert != "NONE":
            lines.append(
                f"\n⚡ **PERINGATAN PEMBALIKAN DINI ({sig.early_reversal_alert}):** "
                + "; ".join(sig.early_reversal_reasons)
            )
        else:
            lines.append("\n✅ **Peringatan Pembalikan Dini:** Belum ada sinyal pembalikan ekstrem yang aktif.")
        return f"{header}\n\n" + "\n".join(lines) + f"\n\n_{SAFETY_DISCLAIMER_ID}_"

    # 7. Pertanyaan tentang perbedaan H1 dan H4
    if ("h1" in low and "h4" in low) or "perbedaan tren" in low:
        if h4 and h1:
            aligned = h4.trend_direction == h1.trend_direction
            body = (
                f"### Perbandingan Tren H4 vs H1 pada {sig.pair}\n"
                f"- **H4 (Tren Utama):** **{h4.trend_direction}** (kekuatan: {h4.trend_strength}) | "
                f"Close `{h4.close_price:.{d}f}`, EMA20 `{h4.ema_fast:.{d}f}`, EMA50 `{h4.ema_mid:.{d}f}`, EMA200 `{h4.ema_slow:.{d}f}`, RSI `{h4.rsi:.2f}`.\n"
                f"- **H1 (Konfirmasi Arah):** **{h1.trend_direction}** (kekuatan: {h1.trend_strength}) | "
                f"Close `{h1.close_price:.{d}f}`, EMA20 `{h1.ema_fast:.{d}f}`, EMA50 `{h1.ema_mid:.{d}f}`, EMA200 `{h1.ema_slow:.{d}f}`, RSI `{h1.rsi:.2f}`.\n\n"
                f"**Kesimpulan keselarasan:** "
                + (
                    f"H4 dan H1 **SELARAS ({h4.trend_direction})**, sehingga filter arah multi-timeframe terpenuhi."
                    if aligned
                    else f"H4 ({h4.trend_direction}) dan H1 ({h1.trend_direction}) **BELUM SELARAS / BERTENTANGAN**, sehingga sistem memilih lebih berhati-hati (WAIT)."
                )
            )
        else:
            body = "Data H4 atau H1 tidak lengkap."
        return f"{header}\n\n{body}\n\n_{SAFETY_DISCLAIMER_ID}_"

    # 8. Pertanyaan tentang invalidasi setup
    if any(k in low for k in ("invalidasi", "batal", "pembatalan")):
        inv_p = f"`{sig.invalidation_price:.{d}f}`" if sig.invalidation_price else "belum ditetapkan"
        body = (
            f"### Area Invalidasi Setup {sig.pair}\n"
            f"- **Harga referensi saat ini:** `{sig.reference_price:.{d}f}`\n"
            f"- **Level invalidasi / Stop Loss acuan:** {inv_p}\n"
            f"- **Penjelasan:** {sig.invalidation_reason}"
        )
        return f"{header}\n\n{body}\n\n_{SAFETY_DISCLAIMER_ID}_"

    # 9. Pertanyaan tentang risiko jika Stop Loss terkena
    if any(k in low for k in ("risiko", "stop loss", "sl terkena", "rugi")):
        reval = sig.risk_evaluation
        if reval is None:
            body = "Kalkulasi manajemen risiko belum tersedia untuk setup ini."
        else:
            body = (
                f"### Perhitungan Risiko Jika Stop Loss Terkena ({sig.pair})\n"
                f"- **Saldo simulasi:** {reval.account_balance:,.2f} {reval.account_currency} (Akun {reval.account_type.upper()})\n"
                f"- **Target risiko:** `{reval.risk_pct_target:.2f}%` (anggaran maksimum `{reval.risk_amount_budget:,.2f} {reval.account_currency}`)\n"
                f"- **Jarak Stop Loss:** `{reval.sl_distance_pips:.1f} pips` (SL di `{reval.stop_loss:.{d}f}`)\n"
                f"- **Ukuran lot simulasi yang disarankan:** `{reval.recommended_lot:.2f} lot`\n"
                f"- **Estimasi kerugian aktual jika SL terkena:** "
                f"**`{reval.actual_risk_amount:,.2f} {reval.account_currency}` (`{reval.actual_risk_pct:.2f}%`)**\n"
                f"- **Potensi reward jika TP tercapai (`{reval.take_profit:.{d}f}`):** "
                f"`{reval.potential_reward_amount:,.2f} {reval.account_currency}` (RR efektif `1:{reval.effective_rr:.2f}`)"
            )
            if reval.rejection_reasons:
                body += "\n\n**Catatan penolakan risiko:**\n- " + "\n- ".join(reval.rejection_reasons)
        return f"{header}\n\n{body}\n\n_{SAFETY_DISCLAIMER_ID}_"

    # 10. Pertanyaan tentang berita pasar & gabungan BUY atau SELL
    if any(k in low for k in ("berita", "news", "kalender", "suku bunga", "cpi", "nfp", "lebih baik buy", "buy atau sell")):
        comb = combine_technical_and_news(sig, ctx.market_news)
        parts = [
            f"### Rekomendasi Gabungan Teknikal + Berita ({sig.pair})",
            f"- **Keputusan Bersyarat:** **`{comb.verdict}`** — {comb.headline_id}",
            f"- **Teknikal (H4/H1/M15):** `{comb.technical_status}` ({sig.rule_score_label})",
            f"- **Sentimen Berita Terbaru:** `{comb.news_bias}`",
            f"- **Penjelasan:** {comb.explanation_id}",
        ]
        mnews = ctx.market_news
        if mnews is None or not mnews.connected:
            msg_n = mnews.status_message if mnews else "Berita pasar belum dimuat."
            parts.append(f"\n**Status Berita Pasar:** {msg_n}")
        else:
            top_art = mnews.articles[:4]
            if top_art:
                parts.append(f"\n**Berita Terkini ({mnews.fetched_at_wib}):**")
                for a in top_art:
                    parts.append(
                        f"- `[{a.sentiment}]` **{a.title}** (*{a.published_wib}* — {a.source})"
                    )
        cal = ctx.calendar
        if cal is not None and cal.connected:
            high_ev = [e for e in cal.events if e.impact == "HIGH"][:3]
            if high_ev:
                parts.append(f"\n**Agenda Kalender Ekonomi Berdampak Tinggi ({cal.source}):**")
                for e in high_ev:
                    parts.append(f"- **{e.event_time_wib}** | `{e.currency}` | {e.title}")
        body = "\n".join(parts)
        return f"{header}\n\n{body}\n\n_{SAFETY_DISCLAIMER_ID}_"

    # 11. Jika pengguna bertanya ilmu trading (candlestick, leverage, S/R, psikologi, dll.)
    if edu_match and not image_bytes and sig.pair.lower() not in low and "sekarang" not in low:
        title, content = edu_match
        return f"{header}\n\n### 📘 {title}\n{content}\n\n_{SAFETY_DISCLAIMER_ID}_"

    # 12. Default / Pertanyaan kondisi market & screenshot pada Mode Lokal
    comb = combine_technical_and_news(sig, ctx.market_news)
    sup_list = (
        "\n".join(f"- {s}" for s in sig.supporting_indicators)
        if sig.supporting_indicators
        else "- Belum ada indikator yang terkonfirmasi penuh."
    )
    unmet_list = (
        "\n".join(f"- {u}" for u in sig.unmet_conditions)
        if sig.unmet_conditions
        else "- Seluruh aturan strategi terpenuhi."
    )

    screenshot_block = ""
    if img_note:
        screenshot_block = (
            f"{img_note}\n"
            "*(Catatan transparan: pada Mode Lokal Gratis tanpa API Vision, saya tidak menebak teks/angka "
            "di dalam piksel gambar secara manual—saya langsung menggabungkan screenshot Anda dengan data "
            "candle & indikator **aktual** dari aplikasi untuk pair **`"
            f"{sig.pair}`**. Jika ingin AI membaca isi gambar secara penuh seperti chat Vision, "
            "aktifkan `EXTERNAL_AI_PROVIDER=gemini` + `EXTERNAL_AI_API_KEY` di file `.env`.)*\n\n"
        )

    pos_block = ""
    if ctx.open_positions_advice:
        pos_lines = [
            f"- **#{a.ticket} {a.broker_symbol} ({a.direction} {a.volume:.2f} lot):** "
            f"Floating `${a.profit_usd:+,.2f}` → **{a.action_label_id}**"
            for a in ctx.open_positions_advice
        ]
        pos_block = "\n\n**Posisi MT5 Aktif Anda Saat Ini:**\n" + "\n".join(pos_lines)

    edu_block = f"\n\n### 📘 Tambahan Ilmu: {edu_match[0]}\n{edu_match[1]}" if edu_match else ""

    body = (
        f"{screenshot_block}"
        f"### Ringkasan Kondisi {sig.pair} Sekarang\n"
        f"- **Kesimpulan Gabungan (Teknikal + Berita):** **`{comb.verdict}`** — {comb.headline_id}\n"
        f"- **Status Teknikal:** **`{sig.status}`** (`{sig.rule_score_label}`) | **Sentimen Berita:** `{comb.news_bias}`\n"
        f"- **Harga Referensi:** `{sig.reference_price:.{d}f}` | **H4:** `{h4.trend_direction if h4 else '-'}` | "
        f"**H1:** `{h1.trend_direction if h1 else '-'}` | **M15 RSI:** `{m15.rsi if m15 else '-'}`\n"
        f"- **Rencana Level Acuan:** Entry `{sig.entry_price:.{d}f}` | SL `{sig.stop_loss:.{d}f}` | "
        f"TP `{sig.take_profit:.{d}f}` | RR efektif `1:{sig.risk_reward:.2f}`\n\n"
        f"**Indikator yang Mendukung:**\n{sup_list}\n\n"
        f"**Kondisi yang Belum Terpenuhi:**\n{unmet_list}\n\n"
        f"**Invalidasi Setup:** {sig.invalidation_reason}\n"
        f"**Catatan Eksekusi:** {sig.execution_note}"
        f"{pos_block}{edu_block}"
    )
    return f"{header}\n\n{body}\n\n_{SAFETY_DISCLAIMER_ID}_"
