@echo off
title Smart Farming Assistant - Backend
cd /d "%~dp0backend"
set PYTHONUNBUFFERED=1
set MPLCONFIGDIR=%TEMP%

echo =====================================================================
echo  Smart Farming Assistant - FastAPI Backend Server
echo  Serving models on: http://127.0.0.1:8000
echo =====================================================================

REM Free port 8000 if an old ghost process is holding it
for /f "tokens=5" %%a in ('netstat -aon ^| findstr :8000 ^| findstr LISTENING 2^>nul') do (
    echo Freeing port 8000 from stale process %%a...
    taskkill /F /PID %%a >nul 2>&1
)

echo Loading and warming ML models into memory...
"..\.venv\Scripts\python.exe" -m uvicorn app.main:app --port 8000 --host 127.0.0.1
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo Server stopped with error.
    pause
)
