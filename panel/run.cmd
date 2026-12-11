@echo off
rem Start the model panel without a console window.
setlocal
cd /d "%~dp0.."
where pythonw >nul 2>nul
if errorlevel 1 (
  echo pythonw was not found on PATH.
  pause
  exit /b 1
)
start "" pythonw -m panel
endlocal
