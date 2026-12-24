@echo off
rem Only if start.bat does not find the Arduino by itself: choose its port by hand.
cd /d "%~dp0"
".venv\Scripts\python.exe" -m serial.tools.list_ports -v
set "CU_GATE_PORT="
set /p "CU_GATE_PORT=Arduino port (COM11, Enter = find it, off = without the barrier): "
if not defined CU_GATE_PORT set "CU_GATE_PORT=auto"
".venv\Scripts\python.exe" backend\app.py --open
if errorlevel 1 pause
