@echo off
title Smart Farming Assistant - Frontend
cd /d "%~dp0frontend"
echo =====================================================================
echo  Smart Farming Assistant - Vite Web Client
echo  Serving UI on: http://localhost:5173
echo =====================================================================
npm run dev
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo Frontend stopped with error.
    pause
)
