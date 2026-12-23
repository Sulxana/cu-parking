@echo off
rem Starts CU Parking and shows the QR codes for the phones. Close this window to stop it.
cd /d "%~dp0"
".venv\Scripts\python.exe" backend\app.py --open
if errorlevel 1 pause
