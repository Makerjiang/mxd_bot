@echo off
setlocal
cd /d "%~dp0"
if exist "%~dp0venv\Scripts\python.exe" (
  set "PY=%~dp0venv\Scripts\python.exe"
) else (
  set "PY=python"
)
"%PY%" -u run_bot.py
pause
endlocal
