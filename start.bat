@echo off
cd /d "%~dp0"
set PY=python
python --version >nul 2>nul || set PY=py -3
%PY% --version >nul 2>nul || (echo Python is needed. Install it from https://www.python.org/downloads/ then try again. & pause & exit /b 1)
%PY% start.py
pause
