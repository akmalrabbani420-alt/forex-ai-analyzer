"""Modul penyimpanan lokal SQLite untuk Sinyal Sistem, Trading Journal Pengguna, dan Backtest.

Prinsip utama:
- Memisahkan secara tegas tabel `system_signals` (sinyal analisis aplikasi)
  dengan `user_trades` (transaksi demo/riil yang dicatat manual oleh pengguna).
- Menghitung hasil dalam satuan R (R-multiple) secara otomatis.
- Menyediakan evaluasi objektif untuk membantu pembelajaran pengguna.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

import pandas as pd

from config import APP_TIMEZONE, DB_PATH, IndicatorConfig, get_pair_spec
from data_feed import ClosedTradeRecord, DataFeed
from indicators import compute_indicators
from strategy import SignalResult


@dataclass
class JournalAnalytics:
    total_logged_trades: int
    closed_trades: int
    open_trades: int
    win_count: int
    loss_count: int
    breakeven_count: int
    win_rate_pct: float
    total_pnl_usd: float
    avg_r_multiple: float
    best_r: float
    worst_r: float
    top_mistakes: List[tuple[str, int]]
    total_system_signals: int


def compute_r_multiple(
    direction: str,
    entry_price: float,
    stop_loss: float,
    exit_price: float,
) -> Optional[float]:
    """Hitung hasil transaksi dalam satuan R = (profit_harga) / (risiko_awal_harga)."""
    side = direction.upper().strip()
    if side == "BUY":
        risk = entry_price - stop_loss
        if risk <= 0:
            return None
        return round((exit_price - entry_price) / risk, 3)
    if side == "SELL":
        risk = stop_loss - entry_price
        if risk <= 0:
            return None
        return round((entry_price - exit_price) / risk, 3)
    return None


def diagnose_closed_trade(
    trade: ClosedTradeRecord,
    *,
    h1_ind: Optional[pd.DataFrame] = None,
    m15_ind: Optional[pd.DataFrame] = None,
) -> tuple[str, str]:
    """Evaluasi otomatis pasca-transaksi: jelaskan KENAPA transaksi menang atau rugi secara objektif."""
    is_win = trade.net_pnl_usd > 0
    is_loss = trade.net_pnl_usd < 0
    duration_min = max(
        0, int((trade.exit_time_utc - trade.entry_time_utc).total_seconds() // 60)
    )
    dur_txt = f"{duration_min} menit" if duration_min < 120 else f"{duration_min / 60.0:.1f} jam"

    notes: List[str] = []
    primary_tag = "Disiplin Sesuai Rencana" if is_win else "Evaluasi Rutin"

    # 1. Cek kelengkapan SL
    if trade.stop_loss <= 0:
        notes.append("Posisi tidak memiliki catatan Stop Loss.")
        if is_loss:
            primary_tag = "Tanpa Stop Loss"

    # 2. Analisa kondisi tren & RSI tepat di saat Entry (jika data historis tersedia)
    fought_trend = False
    overextended_rsi = False
    if h1_ind is not None and len(h1_ind) > 0:
        before_entry = h1_ind[h1_ind["timestamp"] <= trade.entry_time_utc]
        if len(before_entry) > 0:
            row_h1 = before_entry.iloc[-1]
            c_h1 = float(row_h1["close"])
            e50 = float(row_h1["ema_50"])
            e200 = float(row_h1["ema_200"])
            rsi_h1 = float(row_h1["rsi_14"]) if pd.notna(row_h1["rsi_14"]) else 50.0

            h1_is_bull = c_h1 > e50 and e50 > e200
            h1_is_bear = c_h1 < e50 and e50 < e200

            if trade.direction == "SELL" and h1_is_bull:
                fought_trend = True
                notes.append(
                    f"Saat entry SELL, tren H1 sebenarnya sedang BULLISH (harga di atas EMA 50 & EMA 200) — posisi melawan arus utama."
                )
            elif trade.direction == "BUY" and h1_is_bear:
                fought_trend = True
                notes.append(
                    f"Saat entry BUY, tren H1 sebenarnya sedang BEARISH (harga di bawah EMA 50 & EMA 200) — posisi melawan arus utama."
                )

            if trade.direction == "BUY" and rsi_h1 >= 68.0:
                overextended_rsi = True
                notes.append(f"Saat entry BUY, RSI H1 sudah tinggi ({rsi_h1:.1f} — rawan koreksi turun).")
            elif trade.direction == "SELL" and rsi_h1 <= 32.0:
                overextended_rsi = True
                notes.append(f"Saat entry SELL, RSI H1 sudah sangat rendah ({rsi_h1:.1f} — rawan pantulan naik).")

    # 3. Cek apakah harga SEMPAT profit besar lalu berbalik rugi (MFE — Maximum Favorable Excursion)
    reversed_from_profit = False
    if m15_ind is not None and len(m15_ind) > 0 and trade.entry_price > 0:
        during = m15_ind[
            (m15_ind["timestamp"] >= trade.entry_time_utc)
            & (m15_ind["timestamp"] <= trade.exit_time_utc)
        ]
        if len(during) >= 2:
            if trade.direction == "BUY":
                best_price = float(during["high"].max())
                fav_move = best_price - trade.entry_price
            else:
                best_price = float(during["low"].min())
                fav_move = trade.entry_price - best_price

            sl_dist = abs(trade.entry_price - trade.stop_loss) if trade.stop_loss > 0 else 0.0
            if is_loss and sl_dist > 0 and fav_move >= sl_dist * 0.5:
                reversed_from_profit = True
                mfe_r = fav_move / sl_dist
                notes.append(
                    f"Harga sebenarnya SEMPAT bergerak searah profit hingga sekitar +{mfe_r:.1f}R "
                    f"(puncak/lembah {best_price:.2f}), lalu berbalik arah hingga menyentuh {trade.close_reason}. "
                    "Pembelajaran: geser SL ke titik Entry (Break-Even) atau amankan profit saat momentum mulai melemah!"
                )

    # 4. Susun kesimpulan & tag utama
    if is_win:
        if trade.close_reason == "TP":
            primary_tag = "Disiplin Sesuai Rencana (Kena TP)"
            summary = (
                f"Profit +${trade.net_pnl_usd:,.2f} dalam {dur_txt} (kena Take Profit). "
                "Eksekusi bagus dan disiplin mengikuti target. "
                + (" ".join(notes) if notes else "Pertahankan manajemen risiko dan pola entry searah tren seperti ini.")
            )
        else:
            primary_tag = "Kunci Profit Manual"
            summary = (
                f"Profit +${trade.net_pnl_usd:,.2f} dalam {dur_txt} (tutup manual). "
                + (" ".join(notes) if notes else "Keputusan mengunci profit sebelum harga berbalik sangat baik; tetap evaluasi apakah rasio R sudah optimal.")
            )
    elif is_loss:
        if fought_trend:
            primary_tag = "Melawan Tren H4/H1"
        elif reversed_from_profit:
            primary_tag = "Sempat Profit Lalu Berbalik Arah"
        elif overextended_rsi:
            primary_tag = "Masuk Saat RSI Jenuh"
        elif trade.close_reason == "SL":
            primary_tag = "Kena SL Terukur (Risiko Terjaga)"
        else:
            primary_tag = "Cut Loss Manual"

        if not notes:
            notes.append(
                f"Posisi ditutup via {trade.close_reason} dengan hasil ${trade.net_pnl_usd:,.2f} "
                f"(durasi {dur_txt}). Selama Stop Loss terpasang, kerugian tetap terkendali."
            )
        summary = (
            f"Rugi ${trade.net_pnl_usd:,.2f} (durasi {dur_txt}, tutup via {trade.close_reason}). "
            + " ".join(notes)
        )
    else:
        primary_tag = "Break-Even (Impas)"
        summary = f"Transaksi ditutup impas ($0.00) setelah {dur_txt}."

    return primary_tag, summary


class TradingJournalDB:
    """Antarmuka SQLite untuk menyimpan sinyal sistem, jurnal pengguna, dan hasil backtest."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS system_signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at_utc TEXT NOT NULL,
                    signal_time_wib TEXT NOT NULL,
                    pair TEXT NOT NULL,
                    timeframes TEXT NOT NULL,
                    status TEXT NOT NULL,
                    reference_price REAL,
                    entry_price REAL,
                    stop_loss REAL,
                    take_profit REAL,
                    risk_reward REAL,
                    rules_passed INTEGER NOT NULL,
                    rules_total INTEGER NOT NULL,
                    confirmation_level TEXT NOT NULL,
                    price_source TEXT NOT NULL,
                    indicators_json TEXT NOT NULL,
                    reason_summary TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS user_trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    recorded_at_utc TEXT NOT NULL,
                    trade_time_wib TEXT NOT NULL,
                    linked_signal_id INTEGER,
                    account_mode TEXT NOT NULL DEFAULT 'DEMO',
                    pair TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    lot_size REAL NOT NULL,
                    planned_entry REAL NOT NULL,
                    planned_sl REAL NOT NULL,
                    planned_tp REAL NOT NULL,
                    actual_entry REAL NOT NULL,
                    actual_exit REAL,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    pnl_usd REAL,
                    r_multiple REAL,
                    mistake_tag TEXT DEFAULT '',
                    lesson_note TEXT DEFAULT '',
                    mt5_position_id INTEGER,
                    auto_diagnosis TEXT DEFAULT '',
                    FOREIGN KEY (linked_signal_id) REFERENCES system_signals(id)
                );

                CREATE TABLE IF NOT EXISTS backtest_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_at_utc TEXT NOT NULL,
                    pair TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    dev_metrics_json TEXT NOT NULL,
                    test_metrics_json TEXT NOT NULL,
                    baseline_metrics_json TEXT NOT NULL
                );
                """
            )
            # Migrasi aman untuk database lama yang belum memiliki kolom mt5_position_id / auto_diagnosis
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(user_trades)").fetchall()
            }
            if "mt5_position_id" not in cols:
                conn.execute("ALTER TABLE user_trades ADD COLUMN mt5_position_id INTEGER")
            if "auto_diagnosis" not in cols:
                conn.execute("ALTER TABLE user_trades ADD COLUMN auto_diagnosis TEXT DEFAULT ''")

    def save_system_signal(self, signal: SignalResult) -> int:
        """Simpan sinyal hasil analisis sistem ke tabel system_signals."""
        now_utc = datetime.now(timezone.utc).isoformat()
        ind_payload: Dict[str, Any] = {}
        for tf, snap in signal.snapshots.items():
            ind_payload[tf] = {
                "close": snap.close_price,
                "ema_20": round(snap.ema_fast, 5),
                "ema_50": round(snap.ema_mid, 5),
                "ema_200": round(snap.ema_slow, 5),
                "rsi_14": snap.rsi,
                "macd": round(snap.macd, 6),
                "macd_signal": round(snap.macd_signal, 6),
                "atr_pips": snap.atr_pips,
                "trend": snap.trend_direction,
            }

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO system_signals (
                    created_at_utc, signal_time_wib, pair, timeframes, status,
                    reference_price, entry_price, stop_loss, take_profit, risk_reward,
                    rules_passed, rules_total, confirmation_level, price_source,
                    indicators_json, reason_summary
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_utc,
                    signal.timestamp_wib,
                    signal.pair,
                    ",".join(signal.timeframes_analyzed),
                    signal.status,
                    signal.reference_price,
                    signal.entry_price,
                    signal.stop_loss,
                    signal.take_profit,
                    signal.risk_reward,
                    signal.rules_passed,
                    signal.rules_total,
                    signal.confirmation_level,
                    signal.price_source,
                    json.dumps(ind_payload, ensure_ascii=False),
                    signal.summary_reason_id,
                ),
            )
            return int(cur.lastrowid)

    def list_system_signals(self, limit: int = 100) -> pd.DataFrame:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM system_signals ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame([dict(r) for r in rows])

    def log_user_trade(
        self,
        *,
        pair: str,
        timeframe: str,
        direction: str,
        lot_size: float,
        planned_entry: float,
        planned_sl: float,
        planned_tp: float,
        actual_entry: Optional[float] = None,
        actual_exit: Optional[float] = None,
        pnl_usd: Optional[float] = None,
        account_mode: str = "DEMO",
        linked_signal_id: Optional[int] = None,
        mistake_tag: str = "",
        lesson_note: str = "",
        trade_time_wib: Optional[str] = None,
    ) -> int:
        """Catat transaksi manual pengguna (terpisah dari tabel sinyal sistem)."""
        spec = get_pair_spec(pair)
        side = direction.upper().strip()
        if side not in ("BUY", "SELL"):
            raise ValueError("Arah transaksi harus BUY atau SELL.")

        now_utc = datetime.now(timezone.utc)
        t_wib = trade_time_wib or now_utc.astimezone(ZoneInfo(APP_TIMEZONE)).strftime(
            "%Y-%m-%d %H:%M WIB"
        )
        entry_val = actual_entry if actual_entry is not None else planned_entry
        status = "CLOSED" if actual_exit is not None else "OPEN"
        r_mult = (
            compute_r_multiple(side, entry_val, planned_sl, actual_exit)
            if actual_exit is not None
            else None
        )

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO user_trades (
                    recorded_at_utc, trade_time_wib, linked_signal_id, account_mode,
                    pair, timeframe, direction, lot_size,
                    planned_entry, planned_sl, planned_tp,
                    actual_entry, actual_exit, status, pnl_usd, r_multiple,
                    mistake_tag, lesson_note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_utc.isoformat(),
                    t_wib,
                    linked_signal_id,
                    account_mode.upper(),
                    spec.symbol,
                    timeframe,
                    side,
                    float(lot_size),
                    float(planned_entry),
                    float(planned_sl),
                    float(planned_tp),
                    float(entry_val),
                    float(actual_exit) if actual_exit is not None else None,
                    status,
                    float(pnl_usd) if pnl_usd is not None else None,
                    r_mult,
                    mistake_tag.strip(),
                    lesson_note.strip(),
                ),
            )
            return int(cur.lastrowid)

    def close_user_trade(
        self,
        trade_id: int,
        actual_exit: float,
        pnl_usd: float,
        mistake_tag: str = "",
        lesson_note: str = "",
    ) -> Optional[float]:
        """Tutup catatan transaksi pengguna dan hitung R-multiple secara otomatis."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT direction, actual_entry, planned_sl FROM user_trades WHERE id = ?",
                (trade_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Transaksi dengan ID {trade_id} tidak ditemukan.")

            r_mult = compute_r_multiple(
                row["direction"],
                float(row["actual_entry"]),
                float(row["planned_sl"]),
                float(actual_exit),
            )
            conn.execute(
                """
                UPDATE user_trades
                SET actual_exit = ?, pnl_usd = ?, r_multiple = ?, status = 'CLOSED',
                    mistake_tag = CASE WHEN ? != '' THEN ? ELSE mistake_tag END,
                    lesson_note = CASE WHEN ? != '' THEN ? ELSE lesson_note END
                WHERE id = ?
                """,
                (
                    float(actual_exit),
                    float(pnl_usd),
                    r_mult,
                    mistake_tag.strip(),
                    mistake_tag.strip(),
                    lesson_note.strip(),
                    lesson_note.strip(),
                    trade_id,
                ),
            )
            return r_mult

    def list_user_trades(self, limit: int = 200) -> pd.DataFrame:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM user_trades ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame([dict(r) for r in rows])

    def sync_mt5_closed_trades(
        self,
        closed_trades: List[ClosedTradeRecord],
        feed: Optional[DataFeed] = None,
        ind_cfg: Optional[IndicatorConfig] = None,
    ) -> tuple[int, int]:
        """Sinkronisasi otomatis histori transaksi tertutup MT5 ke user_trades + evaluasi otomatis.

        Idempoten: menggunakan mt5_position_id agar transaksi yang sama tidak pernah tercatat ganda.
        """
        if not closed_trades:
            return 0, 0

        cfg = ind_cfg or IndicatorConfig()
        with self._connect() as conn:
            existing_ids = {
                int(r["mt5_position_id"])
                for r in conn.execute(
                    "SELECT mt5_position_id FROM user_trades WHERE mt5_position_id IS NOT NULL"
                ).fetchall()
            }

        # Cache data H1 & M15 per pair agar sinkronisasi cepat
        candle_cache: Dict[str, tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]] = {}
        added = 0

        for tr in closed_trades:
            if tr.position_id in existing_ids:
                continue

            h1_ind: Optional[pd.DataFrame] = None
            m15_ind: Optional[pd.DataFrame] = None
            if feed is not None:
                if tr.standard_pair not in candle_cache:
                    try:
                        b_h1 = feed.get_ohlcv(tr.standard_pair, "H1", limit=800)
                        b_m15 = feed.get_ohlcv(tr.standard_pair, "M15", limit=1500)
                        h1_df = compute_indicators(b_h1.df, cfg) if b_h1.quality.is_valid else None
                        m15_df = compute_indicators(b_m15.df, cfg) if b_m15.quality.is_valid else None
                        candle_cache[tr.standard_pair] = (h1_df, m15_df)
                    except Exception:
                        candle_cache[tr.standard_pair] = (None, None)
                h1_ind, m15_ind = candle_cache[tr.standard_pair]

            tag, diagnosis = diagnose_closed_trade(tr, h1_ind=h1_ind, m15_ind=m15_ind)
            r_mult = (
                compute_r_multiple(tr.direction, tr.entry_price, tr.stop_loss, tr.exit_price)
                if tr.stop_loss > 0
                else None
            )

            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO user_trades (
                        recorded_at_utc, trade_time_wib, linked_signal_id, account_mode,
                        pair, timeframe, direction, lot_size,
                        planned_entry, planned_sl, planned_tp,
                        actual_entry, actual_exit, status, pnl_usd, r_multiple,
                        mistake_tag, lesson_note, mt5_position_id, auto_diagnosis
                    ) VALUES (?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'CLOSED', ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        datetime.now(timezone.utc).isoformat(),
                        tr.exit_time_wib,
                        tr.account_mode,
                        tr.standard_pair,
                        "MT5-Auto",
                        tr.direction,
                        tr.volume,
                        tr.entry_price,
                        tr.stop_loss,
                        tr.take_profit,
                        tr.entry_price,
                        tr.exit_price,
                        tr.net_pnl_usd,
                        r_mult,
                        tag,
                        f"[Auto-Sync MT5 #{tr.position_id} | Tutup via {tr.close_reason}] {diagnosis}",
                        tr.position_id,
                        diagnosis,
                    ),
                )
            added += 1

        return added, len(closed_trades)

    def save_backtest_run(
        self,
        *,
        pair: str,
        source_name: str,
        config_dict: Dict[str, Any],
        dev_metrics: Dict[str, Any],
        test_metrics: Dict[str, Any],
        baseline_metrics: Dict[str, Any],
    ) -> int:
        now_utc = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO backtest_runs (
                    run_at_utc, pair, source_name, config_json,
                    dev_metrics_json, test_metrics_json, baseline_metrics_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_utc,
                    pair,
                    source_name,
                    json.dumps(config_dict, ensure_ascii=False),
                    json.dumps(dev_metrics, ensure_ascii=False),
                    json.dumps(test_metrics, ensure_ascii=False),
                    json.dumps(baseline_metrics, ensure_ascii=False),
                ),
            )
            return int(cur.lastrowid)

    def list_backtest_runs(self, limit: int = 50) -> pd.DataFrame:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM backtest_runs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame([dict(r) for r in rows])

    def get_analytics(self) -> JournalAnalytics:
        trades_df = self.list_user_trades(limit=1000)
        signals_df = self.list_system_signals(limit=1000)

        if trades_df.empty:
            return JournalAnalytics(
                total_logged_trades=0,
                closed_trades=0,
                open_trades=0,
                win_count=0,
                loss_count=0,
                breakeven_count=0,
                win_rate_pct=0.0,
                total_pnl_usd=0.0,
                avg_r_multiple=0.0,
                best_r=0.0,
                worst_r=0.0,
                top_mistakes=[],
                total_system_signals=len(signals_df),
            )

        closed = trades_df[trades_df["status"] == "CLOSED"]
        open_count = int((trades_df["status"] != "CLOSED").sum())
        pnl_series = closed["pnl_usd"].dropna()
        r_series = closed["r_multiple"].dropna()

        win_count = int((pnl_series > 0).sum())
        loss_count = int((pnl_series < 0).sum())
        be_count = int((pnl_series == 0).sum())
        win_rate = (win_count / len(closed) * 100.0) if len(closed) > 0 else 0.0

        mistakes = (
            trades_df["mistake_tag"]
            .fillna("")
            .astype(str)
            .str.strip()
        )
        mistakes = mistakes[mistakes != ""]
        top_mistakes = [
            (str(k), int(v)) for k, v in mistakes.value_counts().head(5).items()
        ]

        return JournalAnalytics(
            total_logged_trades=len(trades_df),
            closed_trades=len(closed),
            open_trades=open_count,
            win_count=win_count,
            loss_count=loss_count,
            breakeven_count=be_count,
            win_rate_pct=round(win_rate, 2),
            total_pnl_usd=round(float(pnl_series.sum()), 2) if len(pnl_series) else 0.0,
            avg_r_multiple=round(float(r_series.mean()), 3) if len(r_series) else 0.0,
            best_r=round(float(r_series.max()), 3) if len(r_series) else 0.0,
            worst_r=round(float(r_series.min()), 3) if len(r_series) else 0.0,
            top_mistakes=top_mistakes,
            total_system_signals=len(signals_df),
        )
