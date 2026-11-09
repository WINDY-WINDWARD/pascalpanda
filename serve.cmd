@echo off
rem One launcher for all local models. Starts the supervisor proxy on port 8090.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0serve.ps1" %*
if "%~1"=="" pause
