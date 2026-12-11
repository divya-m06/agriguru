@echo off
title Smart Farming Assistant - Backend
cd /d "%~dp0backend"
set PYTHONUNBUFFERED=1
set MPLCONFIGDIR=%TEMP%

echo =====================================================================
echo  Smart Farming Assistant - FastAPI Backend Server
echo  Serving models on: http://127.0.0.1:8000
echo =====================================================================

if not exist "..\.venv\Scripts\python.exe" (
    echo The virtual environment is missing. See README.md, "Setup", to create .venv.
    pause
    exit /b 1
)

REM Do not kill other programs: just explain when port 8000 is taken.
netstat -aon | findstr ":8000 " | findstr LISTENING >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    echo Port 8000 is already in use. Close the other backend window ^(or the program using port 8000^) and try again.
    pause
    exit /b 1
)

echo Loading and warming ML models into memory...
"..\.venv\Scripts\python.exe" -m uvicorn app.main:app --port 8000 --host 127.0.0.1
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo Server stopped with error.
    pause
)
