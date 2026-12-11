@echo off
echo =====================================================================
echo  Starting Smart Farming Assistant (Backend + Frontend)
echo =====================================================================
echo.
echo Launching Backend server in a new window...
start "Smart Farming Assistant - Backend" cmd /c "%~dp0start_backend.bat"

echo Launching Frontend dev server in a new window...
start "Smart Farming Assistant - Frontend" cmd /c "%~dp0start_frontend.bat"

echo.
echo Both servers have been launched!
echo - Backend:  http://127.0.0.1:8000 (API & Swagger Docs at /docs)
echo - Frontend: http://localhost:5173
echo.
echo Keep both terminal windows open while using the application.
timeout /t 5
