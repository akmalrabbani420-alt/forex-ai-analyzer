"""Modul penyimpanan lokal SQLite untuk Sinyal Sistem, Trading Journal Pengguna, dan Backtest.

Prinsip utama:
- Memisahkan secara tegas tabel `system_signals` (sinyal analisis aplikasi)
  dengan `user_trades` (transaksi demo/riil yang dicatat manual oleh pengguna).
- Menghitung hasil dalam satuan R (R-multiple) secara otomatis.
- Menyediakan evaluasi objektif untuk membantu pembelajaran pengguna.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

from config import APP_TIMEZONE, DB_PATH, IndicatorConfig, get_pair_spec, get_secret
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

    def _diagnose_manual_trade(
        self,
        *,
        pair: str,
        direction: str,
        lot_size: float,
        entry_price: float,
        exit_price: float,
        planned_sl: float,
        planned_tp: float,
        pnl_usd: Optional[float],
        account_mode: str,
        feed: Optional[DataFeed] = None,
        ind_cfg: Optional[IndicatorConfig] = None,
    ) -> Tuple[str, str]:
        """Jalankan diagnosa otomatis untuk transaksi manual (berfungsi penuh tanpa MT5 terbuka)."""
        spec = get_pair_spec(pair)
        side = direction.upper().strip()
        if pnl_usd is None:
            price_diff = (exit_price - entry_price) if side == "BUY" else (entry_price - exit_price)
            inferred_pnl = round(price_diff / spec.pip_size, 2)
        else:
            inferred_pnl = float(pnl_usd)

        close_reason = "MANUAL"
        tol = spec.pip_size * 1.5
        if planned_tp > 0:
            if (side == "BUY" and exit_price >= planned_tp - tol) or (
                side == "SELL" and exit_price <= planned_tp + tol
            ):
                close_reason = "TP"
        if close_reason == "MANUAL" and planned_sl > 0:
            if (side == "BUY" and exit_price <= planned_sl + tol) or (
                side == "SELL" and exit_price >= planned_sl - tol
            ):
                close_reason = "SL"

        now_utc = datetime.now(timezone.utc)
        rec = ClosedTradeRecord(
            position_id=0,
            broker_symbol=spec.symbol,
            standard_pair=spec.symbol,
            direction=side,
            volume=float(lot_size),
            entry_price=float(entry_price),
            exit_price=float(exit_price),
            stop_loss=float(planned_sl),
            take_profit=float(planned_tp),
            entry_time_utc=now_utc,
            exit_time_utc=now_utc,
            profit_usd=inferred_pnl,
            commission_usd=0.0,
            swap_usd=0.0,
            net_pnl_usd=inferred_pnl,
            close_reason=close_reason,
            account_mode=account_mode.upper(),
        )

        h1_ind: Optional[pd.DataFrame] = None
        m15_ind: Optional[pd.DataFrame] = None
        if feed is not None:
            cfg = ind_cfg or IndicatorConfig()
            try:
                b_h1 = feed.get_ohlcv(spec.symbol, "H1", limit=300)
                if b_h1.quality.is_valid:
                    h1_ind = compute_indicators(b_h1.df, cfg)
                b_m15 = feed.get_ohlcv(spec.symbol, "M15", limit=300)
                if b_m15.quality.is_valid:
                    m15_ind = compute_indicators(b_m15.df, cfg)
            except Exception:
                h1_ind, m15_ind = None, None

        return diagnose_closed_trade(rec, h1_ind=h1_ind, m15_ind=m15_ind)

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
        feed: Optional[DataFeed] = None,
        ind_cfg: Optional[IndicatorConfig] = None,
        auto_diagnose: bool = True,
    ) -> int:
        """Catat transaksi manual pengguna (terpisah dari tabel sinyal sistem) + diagnosa otomatis tanpa perlu MT5."""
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

        final_tag = mistake_tag.strip()
        auto_diag = ""
        if actual_exit is not None and auto_diagnose:
            diag_tag, diag_summary = self._diagnose_manual_trade(
                pair=spec.symbol,
                direction=side,
                lot_size=lot_size,
                entry_price=entry_val,
                exit_price=actual_exit,
                planned_sl=planned_sl,
                planned_tp=planned_tp,
                pnl_usd=pnl_usd,
                account_mode=account_mode,
                feed=feed,
                ind_cfg=ind_cfg,
            )
            auto_diag = diag_summary
            if not final_tag:
                final_tag = diag_tag

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO user_trades (
                    recorded_at_utc, trade_time_wib, linked_signal_id, account_mode,
                    pair, timeframe, direction, lot_size,
                    planned_entry, planned_sl, planned_tp,
                    actual_entry, actual_exit, status, pnl_usd, r_multiple,
                    mistake_tag, lesson_note, auto_diagnosis
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    final_tag,
                    lesson_note.strip(),
                    auto_diag,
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
        feed: Optional[DataFeed] = None,
        ind_cfg: Optional[IndicatorConfig] = None,
        auto_diagnose: bool = True,
    ) -> Optional[float]:
        """Tutup catatan transaksi pengguna, hitung R-multiple, dan buat evaluasi otomatis tanpa perlu MT5."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT pair, direction, lot_size, actual_entry, planned_sl, planned_tp, account_mode, mistake_tag
                FROM user_trades WHERE id = ?
                """,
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

            auto_diag = ""
            resolved_tag = mistake_tag.strip()
            if auto_diagnose:
                diag_tag, diag_summary = self._diagnose_manual_trade(
                    pair=str(row["pair"]),
                    direction=str(row["direction"]),
                    lot_size=float(row["lot_size"]),
                    entry_price=float(row["actual_entry"]),
                    exit_price=float(actual_exit),
                    planned_sl=float(row["planned_sl"]),
                    planned_tp=float(row["planned_tp"]),
                    pnl_usd=float(pnl_usd),
                    account_mode=str(row["account_mode"] or "DEMO"),
                    feed=feed,
                    ind_cfg=ind_cfg,
                )
                auto_diag = diag_summary
                if not resolved_tag and not str(row["mistake_tag"] or "").strip():
                    resolved_tag = diag_tag

            conn.execute(
                """
                UPDATE user_trades
                SET actual_exit = ?, pnl_usd = ?, r_multiple = ?, status = 'CLOSED',
                    mistake_tag = CASE WHEN ? != '' THEN ? ELSE mistake_tag END,
                    lesson_note = CASE WHEN ? != '' THEN ? ELSE lesson_note END,
                    auto_diagnosis = CASE WHEN ? != '' THEN ? ELSE auto_diagnosis END
                WHERE id = ?
                """,
                (
                    float(actual_exit),
                    float(pnl_usd),
                    r_mult,
                    resolved_tag,
                    resolved_tag,
                    lesson_note.strip(),
                    lesson_note.strip(),
                    auto_diag,
                    auto_diag,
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

    def export_journal_json(self, limit: int = 1000) -> str:
        """Ekspor seluruh user_trades dan system_signals ke format JSON untuk backup & Cloud Sync."""
        with self._connect() as conn:
            trades = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM user_trades ORDER BY id ASC LIMIT ?", (limit,)
                ).fetchall()
            ]
            signals = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM system_signals ORDER BY id ASC LIMIT ?", (limit,)
                ).fetchall()
            ]
        payload = {
            "version": 1,
            "exported_at_utc": datetime.now(timezone.utc).isoformat(),
            "user_trades": trades,
            "system_signals": signals,
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def import_journal_json(self, raw_json: str) -> Tuple[int, int]:
        """Impor/gabung jurnal dari JSON secara idempoten (aman dipanggil berulang tanpa duplikat)."""
        data = json.loads(raw_json)
        if not isinstance(data, dict):
            raise ValueError("Format JSON backup jurnal tidak valid.")

        trades_in = data.get("user_trades", []) or []
        signals_in = data.get("system_signals", []) or []

        trades_added = 0
        signals_added = 0

        with self._connect() as conn:
            existing_mt5_ids = {
                int(r["mt5_position_id"])
                for r in conn.execute(
                    "SELECT mt5_position_id FROM user_trades WHERE mt5_position_id IS NOT NULL"
                ).fetchall()
            }
            existing_trade_fps = {
                (
                    str(r["trade_time_wib"] or ""),
                    str(r["pair"] or ""),
                    str(r["direction"] or ""),
                    round(float(r["actual_entry"] or 0.0), 5),
                    round(float(r["lot_size"] or 0.0), 4),
                    str(r["status"] or ""),
                )
                for r in conn.execute(
                    "SELECT trade_time_wib, pair, direction, actual_entry, lot_size, status FROM user_trades"
                ).fetchall()
            }
            existing_sig_fps = {
                (
                    str(r["signal_time_wib"] or ""),
                    str(r["pair"] or ""),
                    str(r["status"] or ""),
                    round(float(r["reference_price"] or 0.0), 5),
                )
                for r in conn.execute(
                    "SELECT signal_time_wib, pair, status, reference_price FROM system_signals"
                ).fetchall()
            }

            for t in trades_in:
                if not isinstance(t, dict) or not t.get("pair") or not t.get("direction"):
                    continue
                mt5_pid = t.get("mt5_position_id")
                if mt5_pid is not None:
                    try:
                        mt5_pid = int(mt5_pid)
                    except (TypeError, ValueError):
                        mt5_pid = None
                if mt5_pid is not None and mt5_pid in existing_mt5_ids:
                    continue

                fp = (
                    str(t.get("trade_time_wib") or ""),
                    str(t.get("pair") or ""),
                    str(t.get("direction") or ""),
                    round(float(t.get("actual_entry") or t.get("planned_entry") or 0.0), 5),
                    round(float(t.get("lot_size") or 0.0), 4),
                    str(t.get("status") or "CLOSED"),
                )
                if fp in existing_trade_fps:
                    continue

                conn.execute(
                    """
                    INSERT INTO user_trades (
                        recorded_at_utc, trade_time_wib, linked_signal_id, account_mode,
                        pair, timeframe, direction, lot_size,
                        planned_entry, planned_sl, planned_tp,
                        actual_entry, actual_exit, status, pnl_usd, r_multiple,
                        mistake_tag, lesson_note, mt5_position_id, auto_diagnosis
                    ) VALUES (?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(t.get("recorded_at_utc") or datetime.now(timezone.utc).isoformat()),
                        str(t.get("trade_time_wib") or ""),
                        str(t.get("account_mode") or "DEMO"),
                        str(t.get("pair") or ""),
                        str(t.get("timeframe") or "M15"),
                        str(t.get("direction") or "BUY"),
                        float(t.get("lot_size") or 0.01),
                        float(t.get("planned_entry") or 0.0),
                        float(t.get("planned_sl") or 0.0),
                        float(t.get("planned_tp") or 0.0),
                        float(t.get("actual_entry") or t.get("planned_entry") or 0.0),
                        float(t["actual_exit"]) if t.get("actual_exit") is not None else None,
                        str(t.get("status") or "CLOSED"),
                        float(t["pnl_usd"]) if t.get("pnl_usd") is not None else None,
                        float(t["r_multiple"]) if t.get("r_multiple") is not None else None,
                        str(t.get("mistake_tag") or ""),
                        str(t.get("lesson_note") or ""),
                        mt5_pid,
                        str(t.get("auto_diagnosis") or ""),
                    ),
                )
                if mt5_pid is not None:
                    existing_mt5_ids.add(mt5_pid)
                existing_trade_fps.add(fp)
                trades_added += 1

            for s in signals_in:
                if not isinstance(s, dict) or not s.get("pair") or not s.get("status"):
                    continue
                sfp = (
                    str(s.get("signal_time_wib") or ""),
                    str(s.get("pair") or ""),
                    str(s.get("status") or ""),
                    round(float(s.get("reference_price") or 0.0), 5),
                )
                if sfp in existing_sig_fps:
                    continue
                conn.execute(
                    """
                    INSERT INTO system_signals (
                        created_at_utc, signal_time_wib, pair, timeframes, status,
                        reference_price, entry_price, stop_loss, take_profit, risk_reward,
                        rules_passed, rules_total, confirmation_level, price_source,
                        indicators_json, reason_summary
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(s.get("created_at_utc") or datetime.now(timezone.utc).isoformat()),
                        str(s.get("signal_time_wib") or ""),
                        str(s.get("pair") or ""),
                        str(s.get("timeframes") or "H4,H1,M15"),
                        str(s.get("status") or "WAIT"),
                        float(s["reference_price"]) if s.get("reference_price") is not None else None,
                        float(s["entry_price"]) if s.get("entry_price") is not None else None,
                        float(s["stop_loss"]) if s.get("stop_loss") is not None else None,
                        float(s["take_profit"]) if s.get("take_profit") is not None else None,
                        float(s["risk_reward"]) if s.get("risk_reward") is not None else None,
                        int(s.get("rules_passed") or 0),
                        int(s.get("rules_total") or 7),
                        str(s.get("confirmation_level") or ""),
                        str(s.get("price_source") or ""),
                        str(s.get("indicators_json") or "{}"),
                        str(s.get("reason_summary") or ""),
                    ),
                )
                existing_sig_fps.add(sfp)
                signals_added += 1

        return trades_added, signals_added


class _SimpleHTMLTableParser(HTMLParser):
    """Parser ringan bawaan Python untuk membaca tabel HTML laporan histori MT5 tanpa dependensi tambahan."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: List[List[str]] = []
        self._in_cell = False
        self._cur_row: List[str] = []
        self._cur_cell: List[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t == "tr":
            self._cur_row = []
        elif t in ("td", "th"):
            self._in_cell = True
            self._cur_cell = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("td", "th") and self._in_cell:
            self._in_cell = False
            self._cur_row.append("".join(self._cur_cell).strip())
        elif t == "tr" and self._cur_row:
            self.rows.append(self._cur_row)
            self._cur_row = []

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cur_cell.append(data)


def _normalize_mt5_symbol_to_pair(raw_sym: str) -> Optional[str]:
    clean = re.sub(r"[^A-Z0-9.]", "", str(raw_sym or "").upper())
    base = clean.split(".")[0]
    if base == "GOLD":
        base = "XAUUSD"
    for cand in ("EURUSD", "GBPUSD", "USDJPY", "XAUUSD", "BTCUSD"):
        if base.startswith(cand):
            return cand
    return None


def _parse_float_safe(val: Any, default: float = 0.0) -> float:
    txt = str(val or "").strip().replace(" ", "").replace(",", "")
    if not txt or txt == "-":
        return default
    try:
        return float(txt)
    except ValueError:
        return default


def _parse_dt_utc(val: Any) -> datetime:
    txt = str(val or "").strip()
    for fmt in (
        "%Y.%m.%d %H:%M:%S",
        "%Y.%m.%d %H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%d.%m.%Y %H:%M:%S",
    ):
        try:
            return datetime.strptime(txt, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    ts = pd.to_datetime(txt, utc=True, errors="coerce")
    if pd.notna(ts):
        return ts.to_pydatetime()
    return datetime.now(timezone.utc)


def _deterministic_position_id(key_str: str) -> int:
    digest = hashlib.sha256(key_str.encode("utf-8")).hexdigest()[:10]
    return int(digest, 16)


def parse_mt5_report_file(
    file_bytes: bytes,
    filename: str = "report.csv",
    account_mode: str = "DEMO",
) -> List[ClosedTradeRecord]:
    """Parse file ekspor laporan histori MT5 (.csv atau .html) agar bisa diunggah dari HP/Cloud tanpa MT5 terbuka."""
    if not file_bytes:
        return []

    lower_name = filename.lower()
    text = ""
    for enc in ("utf-8-sig", "utf-16", "latin-1"):
        try:
            text = file_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if not text:
        return []

    records: List[ClosedTradeRecord] = []

    if lower_name.endswith((".html", ".htm")) or "<table" in text.lower():
        parser = _SimpleHTMLTableParser()
        parser.feed(text)
        header_idx: Optional[Dict[str, int]] = None
        for row in parser.rows:
            norm = [c.lower().strip() for c in row]
            if "symbol" in norm and "type" in norm and "profit" in norm:
                header_idx = {}
                for idx, col in enumerate(norm):
                    # Catat kemunculan pertama dan kedua untuk kolom berulang seperti Time / Price
                    if col not in header_idx:
                        header_idx[col] = idx
                    elif f"{col}_2" not in header_idx:
                        header_idx[f"{col}_2"] = idx
                continue
            if header_idx is None:
                continue
            if len(row) < 6:
                # Section baru di laporan HTML MT5 (mis. Orders / Deals) -> reset header
                if any(k in " ".join(norm) for k in ("orders", "deals", "balance", "results")):
                    header_idx = None
                continue

            side_raw = row[header_idx["type"]].upper().strip() if header_idx["type"] < len(row) else ""
            if side_raw not in ("BUY", "SELL"):
                continue
            sym_raw = row[header_idx["symbol"]].strip() if header_idx["symbol"] < len(row) else ""
            std_pair = _normalize_mt5_symbol_to_pair(sym_raw)
            if std_pair is None:
                continue

            entry_idx = header_idx.get("price", -1)
            exit_idx = header_idx.get("price_2", entry_idx)
            time_idx = header_idx.get("time", -1)
            time2_idx = header_idx.get("time_2", time_idx)
            vol_idx = header_idx.get("volume", -1)
            sl_idx = header_idx.get("s / l", header_idx.get("sl", -1))
            tp_idx = header_idx.get("t / p", header_idx.get("tp", -1))
            prof_idx = header_idx.get("profit", -1)
            comm_idx = header_idx.get("commission", -1)
            swap_idx = header_idx.get("swap", -1)
            pos_idx = header_idx.get("position", header_idx.get("ticket", -1))

            entry_p = _parse_float_safe(row[entry_idx] if 0 <= entry_idx < len(row) else 0.0)
            exit_p = _parse_float_safe(row[exit_idx] if 0 <= exit_idx < len(row) else entry_p)
            if entry_p <= 0 or exit_p <= 0:
                continue

            vol_raw = str(row[vol_idx] if 0 <= vol_idx < len(row) else "0.01").split("/")[0]
            volume = max(0.01, _parse_float_safe(vol_raw, 0.01))
            sl_p = _parse_float_safe(row[sl_idx] if 0 <= sl_idx < len(row) else 0.0)
            tp_p = _parse_float_safe(row[tp_idx] if 0 <= tp_idx < len(row) else 0.0)
            profit = _parse_float_safe(row[prof_idx] if 0 <= prof_idx < len(row) else 0.0)
            comm = _parse_float_safe(row[comm_idx] if 0 <= comm_idx < len(row) else 0.0)
            swap = _parse_float_safe(row[swap_idx] if 0 <= swap_idx < len(row) else 0.0)
            t_in = _parse_dt_utc(row[time_idx] if 0 <= time_idx < len(row) else "")
            t_out = _parse_dt_utc(row[time2_idx] if 0 <= time2_idx < len(row) else "")

            raw_pid = row[pos_idx].strip() if 0 <= pos_idx < len(row) else ""
            pid = int(raw_pid) if raw_pid.isdigit() else _deterministic_position_id(
                f"{std_pair}|{side_raw}|{entry_p}|{exit_p}|{t_out.isoformat()}|{profit}"
            )
            records.append(
                ClosedTradeRecord(
                    position_id=pid,
                    broker_symbol=sym_raw,
                    standard_pair=std_pair,
                    direction=side_raw,
                    volume=volume,
                    entry_price=entry_p,
                    exit_price=exit_p,
                    stop_loss=sl_p,
                    take_profit=tp_p,
                    entry_time_utc=t_in,
                    exit_time_utc=t_out,
                    profit_usd=round(profit, 2),
                    commission_usd=round(comm, 2),
                    swap_usd=round(swap, 2),
                    net_pnl_usd=round(profit + comm + swap, 2),
                    close_reason="MANUAL",
                    account_mode=account_mode.upper(),
                )
            )
        return records

    # Mode CSV (koma / titik koma / tab)
    df = pd.read_csv(io.StringIO(text), sep=None, engine="python")
    col_map = {str(c).strip().lower(): c for c in df.columns}
    sym_col = next((col_map[k] for k in ("symbol", "pair", "instrument") if k in col_map), None)
    dir_col = next((col_map[k] for k in ("type", "direction", "side") if k in col_map), None)
    if sym_col is None or dir_col is None:
        return []

    entry_col = next((col_map[k] for k in ("entry_price", "open_price", "price", "actual_entry") if k in col_map), None)
    exit_col = next((col_map[k] for k in ("exit_price", "close_price", "price.1", "actual_exit") if k in col_map), None)
    sl_col = next((col_map[k] for k in ("sl", "s / l", "stop_loss", "planned_sl") if k in col_map), None)
    tp_col = next((col_map[k] for k in ("tp", "t / p", "take_profit", "planned_tp") if k in col_map), None)
    vol_col = next((col_map[k] for k in ("volume", "lot", "lot_size", "lots") if k in col_map), None)
    prof_col = next((col_map[k] for k in ("profit", "pnl_usd", "net_pnl", "pnl") if k in col_map), None)
    comm_col = col_map.get("commission")
    swap_col = col_map.get("swap")
    tin_col = next((col_map[k] for k in ("open_time", "entry_time", "time") if k in col_map), None)
    tout_col = next((col_map[k] for k in ("close_time", "exit_time", "time.1", "trade_time_wib") if k in col_map), None)
    pid_col = next((col_map[k] for k in ("position", "position_id", "ticket", "mt5_position_id") if k in col_map), None)

    for _, r in df.iterrows():
        side_raw = str(r.get(dir_col, "")).upper().strip()
        if side_raw not in ("BUY", "SELL"):
            continue
        sym_raw = str(r.get(sym_col, "")).strip()
        std_pair = _normalize_mt5_symbol_to_pair(sym_raw)
        if std_pair is None:
            continue
        entry_p = _parse_float_safe(r.get(entry_col) if entry_col else 0.0)
        exit_p = _parse_float_safe(r.get(exit_col) if exit_col else entry_p)
        if entry_p <= 0 or exit_p <= 0:
            continue
        volume = max(0.01, _parse_float_safe(r.get(vol_col) if vol_col else 0.01, 0.01))
        sl_p = _parse_float_safe(r.get(sl_col) if sl_col else 0.0)
        tp_p = _parse_float_safe(r.get(tp_col) if tp_col else 0.0)
        profit = _parse_float_safe(r.get(prof_col) if prof_col else 0.0)
        comm = _parse_float_safe(r.get(comm_col) if comm_col else 0.0)
        swap = _parse_float_safe(r.get(swap_col) if swap_col else 0.0)
        t_in = _parse_dt_utc(r.get(tin_col) if tin_col else "")
        t_out = _parse_dt_utc(r.get(tout_col) if tout_col else "")

        raw_pid = str(r.get(pid_col, "")).strip() if pid_col else ""
        pid = int(raw_pid) if raw_pid.isdigit() else _deterministic_position_id(
            f"{std_pair}|{side_raw}|{entry_p}|{exit_p}|{t_out.isoformat()}|{profit}"
        )
        records.append(
            ClosedTradeRecord(
                position_id=pid,
                broker_symbol=sym_raw,
                standard_pair=std_pair,
                direction=side_raw,
                volume=volume,
                entry_price=entry_p,
                exit_price=exit_p,
                stop_loss=sl_p,
                take_profit=tp_p,
                entry_time_utc=t_in,
                exit_time_utc=t_out,
                profit_usd=round(profit, 2),
                commission_usd=round(comm, 2),
                swap_usd=round(swap, 2),
                net_pnl_usd=round(profit + comm + swap, 2),
                close_reason="MANUAL",
                account_mode=account_mode.upper(),
            )
        )
    return records


class GitHubGistJournalSync:
    """Sinkronisasi opsional Trading Journal 24 jam via Private GitHub Gist (gratis, aman, tanpa repo publik).

    Membutuhkan konfigurasi di `.env` (laptop) dan `st.secrets` (Streamlit Cloud):
    - GITHUB_JOURNAL_TOKEN  : Personal Access Token GitHub dengan izin `gist` saja.
    - GITHUB_JOURNAL_GIST_ID: ID Gist rahasia (Secret Gist). Jika kosong saat push pertama, dibuat otomatis.
    """

    GIST_FILENAME = "forex_ai_journal_sync.json"
    API_BASE = "https://api.github.com/gists"

    def __init__(
        self,
        token: Optional[str] = None,
        gist_id: Optional[str] = None,
    ) -> None:
        self.token = (token if token is not None else get_secret("GITHUB_JOURNAL_TOKEN", "")).strip()
        self.gist_id = (gist_id if gist_id is not None else get_secret("GITHUB_JOURNAL_GIST_ID", "")).strip()

    def is_configured(self) -> bool:
        return bool(self.token)

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }

    def pull_from_gist(self, db: TradingJournalDB, timeout_sec: int = 8) -> Tuple[bool, str]:
        """Unduh & gabungkan histori jurnal dari Private GitHub Gist ke SQLite lokal/Cloud."""
        if not self.token:
            return False, "Cloud Sync Gist belum dikonfigurasi (GITHUB_JOURNAL_TOKEN kosong)."
        if not self.gist_id:
            return False, "GITHUB_JOURNAL_GIST_ID belum diisi. Lakukan Push pertama untuk membuat Gist pribadi."

        try:
            import requests

            resp = requests.get(
                f"{self.API_BASE}/{self.gist_id}",
                headers=self._headers(),
                timeout=timeout_sec,
            )
            if resp.status_code != 200:
                return False, f"Gagal membaca Gist (HTTP {resp.status_code}). Cek token & Gist ID Anda."
            payload = resp.json()
            files = payload.get("files") or {}
            entry = files.get(self.GIST_FILENAME)
            if not entry or not entry.get("content"):
                return True, "Gist pribadi terhubung, tetapi belum ada data jurnal tersimpan."
            t_added, s_added = db.import_journal_json(str(entry["content"]))
            return True, (
                f"☁️ Sinkronisasi Cloud Gist berhasil: +{t_added} transaksi & +{s_added} sinyal baru dimuat."
            )
        except Exception as exc:
            return False, f"Gagal menarik Cloud Sync Gist: {exc}"

    def push_to_gist(self, db: TradingJournalDB, timeout_sec: int = 8) -> Tuple[bool, str, str]:
        """Unggah seluruh jurnal terbaru ke Private GitHub Gist. Mengembalikan (ok, pesan, gist_id)."""
        if not self.token:
            return False, "Cloud Sync Gist belum dikonfigurasi (GITHUB_JOURNAL_TOKEN kosong).", ""

        try:
            import requests

            content_json = db.export_journal_json()
            body = {
                "description": "Forex AI Assistant — Private Trading Journal Cloud Sync",
                "public": False,
                "files": {self.GIST_FILENAME: {"content": content_json}},
            }
            if self.gist_id:
                resp = requests.patch(
                    f"{self.API_BASE}/{self.gist_id}",
                    headers=self._headers(),
                    json={"files": body["files"]},
                    timeout=timeout_sec,
                )
                if resp.status_code not in (200, 201):
                    return False, f"Gagal memperbarui Gist (HTTP {resp.status_code}).", self.gist_id
                return True, "☁️ Jurnal berhasil diunggah ke Private GitHub Gist (siap diakses 24 jam di HP!).", self.gist_id

            resp = requests.post(
                self.API_BASE,
                headers=self._headers(),
                json=body,
                timeout=timeout_sec,
            )
            if resp.status_code not in (200, 201):
                return False, f"Gagal membuat Gist pribadi baru (HTTP {resp.status_code}).", ""
            new_id = str(resp.json().get("id") or "")
            self.gist_id = new_id
            return (
                True,
                f"☁️ Private Gist baru dibuat! Simpan ID ini di .env & Streamlit Secrets: GITHUB_JOURNAL_GIST_ID={new_id}",
                new_id,
            )
        except Exception as exc:
            return False, f"Gagal mengunggah Cloud Sync Gist: {exc}", self.gist_id
