<#
.SYNOPSIS
    Starts the local llama.cpp proxy if it is not already listening.

.DESCRIPTION
    The proxy holds no model. It starts llama-server when a model request
    arrives and stops it after the idle period.

.EXAMPLE
    .\scripts\llama-proxy-start.ps1
#>
[CmdletBinding()]
param(
    [int]$Port = 8090,
    [int]$TimeoutSeconds = 20
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$proxyScript = Join-Path $root "tools\llama-autostart.mjs"
$logDir = Join-Path $root "logs"

function Test-Proxy {
    try {
        $health = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2
        return ($health.status -eq "ok" -and $health.proxy -eq $true)
    } catch {
        return $false
    }
}

if (Test-Proxy) {
    Write-Host "Proxy already running on http://127.0.0.1:$Port"
    exit 0
}

if (-not (Test-Path $proxyScript)) {
    throw "Proxy script not found: $proxyScript"
}

New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$node = (Get-Command node -ErrorAction Stop).Source
$outLog = Join-Path $logDir "llama-proxy.out.log"
$errLog = Join-Path $logDir "llama-proxy.err.log"

$env:LLAMA_PROXY_PORT = "$Port"
Start-Process -FilePath $node `
    -ArgumentList @("`"$proxyScript`"") `
    -WorkingDirectory $root `
    -WindowStyle Hidden `
    -RedirectStandardOutput $outLog `
    -RedirectStandardError $errLog | Out-Null

$deadline = (Get-Date).AddSeconds($TimeoutSeconds)
while ((Get-Date) -lt $deadline) {
    if (Test-Proxy) {
        $health = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2
        Write-Host "Proxy listening on http://127.0.0.1:$Port (pid $($health.proxyPid))"
        Write-Host "No model is loaded. The first request starts one."
        exit 0
    }
    Start-Sleep -Milliseconds 500
}

Write-Host "Proxy did not become healthy within $TimeoutSeconds seconds."
if (Test-Path $errLog) {
    Get-Content $errLog -Tail 15 | ForEach-Object { Write-Host "  $_" }
}
exit 1
