@echo off
chcp 65001 >nul
title Forex AI Assistant — Rabbani Akmal
cd /d "%~dp0"
cls
echo ========================================================================
echo.
echo      Selamat Datang, Rabbani Akmal!
echo      FOREX AI ASSISTANT — INTELLIGENT TRADING ANALYST
echo.
echo      "Semoga analisa hari ini tenang, disiplin dengan Stop Loss,
echo       dan hasilnya bagus ya!"
echo.
echo ========================================================================
echo.
echo  [*] Memulai server dashboard lokal...
echo  [*] Akses di browser: http://localhost:8501
echo  [*] Mode Keamanan   : ANALISIS & EDUKASI (Auto-Trading NONAKTIF)
echo  [*] Biarkan jendela ini tetap terbuka selama dashboard digunakan.
echo.
".venv\Scripts\python.exe" -m streamlit run app.py
pause
