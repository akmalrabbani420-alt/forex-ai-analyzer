# Forex AI Assistant — Intelligent Trading Analyst

Aplikasi asisten analisis trading forex berbasis Python & Streamlit untuk Windows 11.
Dirancang khusus sebagai **alat bantu analisis, manajemen risiko, edukasi, backtesting, dan jurnal trading** — **TANPA eksekusi transaksi otomatis** (`AUTO_TRADING_ENABLED = False`).

> **Peringatan Risiko:** Aplikasi ini tidak menjamin keuntungan. Sinyal yang ditampilkan adalah hasil evaluasi aturan teknikal berbasis data aktual dan bersifat edukatif/bersyarat. Keputusan trading sepenuhnya berada di tangan pengguna.

## Fitur Utama
1. **Sumber Data Tervalidasi (`data_feed.py`)**: Mendukung **CSV Historis Lokal**, **MetaTrader 5 Lokal (Read-Only)**, dan **API Publik (Yahoo Finance)** melalui satu antarmuka yang sama. Tidak pernah mengarang harga pengganti untuk data kosong.
2. **Analisis Teknikal (`indicators.py`)**: EMA 20/50/200, RSI (14), MACD (12,26,9), ATR (14), Support & Resistance historis tanpa *look-ahead bias*, serta penjelasan bahasa Indonesia untuk pemula.
3. **Mesin Sinyal Multi-Timeframe (`strategy.py`)**: H4 (tren utama) + H1 (konfirmasi) + M15 (setup entry) menghasilkan status `BUY`, `SELL`, atau `WAIT` lengkap dengan 8 elemen wajib, invalidasi, dan skor aturan terukur (tanpa mengarang persentase peluang menang).
4. **Manajemen Risiko (`risk_manager.py`)**: Default risiko 0,5% saldo simulasi, target R:R 1:2, dukungan akun Standard & Cent, nilai pip sesuai pair & mata uang akun, biaya spread/komisi/slippage, batas risiko harian, dan batas posisi terbuka.
5. **Berita Pasar Per Jam & Kalender Ekonomi (`market_news.py`, `news_calendar.py`)**: Mengambil berita pasar aktual dari RSS publik resmi (Yahoo Finance RSS & CNBC Finance RSS) dengan pembaruan otomatis tiap jam, klasifikasi sentimen `BULLISH`/`BEARISH`/`NETRAL`, kesimpulan gabungan Teknikal + Berita (`BUY`/`SELL`/`WAIT`), serta kalender ekonomi WIB & filter jeda berita berdampak tinggi. Tidak pernah mengarang berita jika offline.
6. **Backtesting Kronologis (`backtest.py`)**: Pemisahan In-Sample vs Out-of-Sample, bebas *look-ahead bias*, penanganan konservatif SL & TP dalam satu candle (SL dianggap kena duluan), dan pembanding baseline (Buy & Hold + EMA Crossover).
7. **Trading Journal (`journal.py`)**: Database SQLite lokal yang memisahkan `system_signals` dan `user_trades`, lengkap dengan perhitungan satuan R dan catatan kesalahan.
8. **AI Assistant (`ai_assistant.py`)**: Menjawab pertanyaan berdasarkan data aktual aplikasi (mode lokal gratis tanpa API key + adapter LLM eksternal opsional via `.env`) serta memblokir perintah eksekusi order.
9. **Dashboard 9 Halaman (`app.py`)**: Antarmuka Streamlit berbahasa Indonesia dengan grafik interaktif Plotly.

## Cara Menjalankan di Windows 11
1. Klik dua kali file **`jalankan_dashboard.bat`**, atau jalankan lewat PowerShell:
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```
2. Buka browser ke alamat `http://localhost:8501`.

## Menjalankan Pengujian Otomatis (`pytest`)
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## Deploy 24 Jam ke Streamlit Community Cloud (Akses HP & Laptop)
1. Upload proyek ini ke repositori GitHub (file `.env`, `*.db`, `.venv/`, dan `.backup_pre_upgrade/` otomatis diabaikan oleh `.gitignore`).
2. Buka [share.streamlit.io](https://share.streamlit.io) → klik **Create app** → pilih repositori Anda → **Main file path:** `app.py` → **Deploy**.
3. Di menu **App Settings → Secrets**, tambahkan PIN akses pribadi (opsional, disarankan) dan API key Vision AI bila diinginkan:
   ```toml
   APP_ACCESS_PIN = "123456"
   ```
4. `MetaTrader5` hanya diinstal di Windows (`sys_platform == "win32"`). Di server Cloud Linux, aplikasi otomatis memakai **API Publik (Yahoo Finance)** + berita RSS + fallback CSV tanpa error.

## Struktur Proyek
- `app.py` — Dashboard Streamlit 9 halaman
- `config.py` — Konfigurasi pair, indikator, strategi, risiko, & kunci keamanan
- `data_feed.py` — Konektor CSV, MetaTrader 5 (read-only), & API Publik + validasi ketat
- `indicators.py` — EMA, RSI, MACD, ATR, Support/Resistance historis, & edukasi
- `strategy.py` — Mesin sinyal multi-timeframe BUY/SELL/WAIT
- `risk_manager.py` — Kalkulator lot, nilai pip, biaya, & validasi risiko
- `news_calendar.py` — Kalender ekonomi WIB & filter jeda berita berdampak tinggi
- `backtest.py` — Mesin backtesting kronologis bebas *look-ahead bias* + baseline
- `journal.py` — Penyimpanan SQLite terpisah untuk sinyal sistem, jurnal pengguna, & backtest
- `ai_assistant.py` — Panel chat berbasis data aktual + adapter LLM opsional
- `tests/` — Pengujian otomatis (`pytest`)
- `.env.example` — Contoh environment variable (tanpa API key asli)
