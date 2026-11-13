@echo off
rem One launcher for all local models. Restarts the supervisor proxy on port 8090,
rem then follows the proxy and model logs in this window.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0serve.ps1" %*
if errorlevel 1 exit /b %errorlevel%
if "%~1"=="" (
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0serve.ps1" -Action logs
  pause
)
