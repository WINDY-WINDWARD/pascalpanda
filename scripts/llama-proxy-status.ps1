<#
.SYNOPSIS
    Shows the state of the local llama.cpp proxy and the loaded model.

.EXAMPLE
    .\scripts\llama-proxy-status.ps1
#>
[CmdletBinding()]
param(
    [int]$Port = 8090
)

$ErrorActionPreference = "Continue"

$root = Split-Path -Parent $PSScriptRoot
$pidFile = Join-Path $root "logs\llama-autostart.pid"

$health = $null
try {
    $health = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 3
} catch {
    $health = $null
}

if ($health -and $health.status -eq "ok") {
    Write-Host "Proxy:   listening on http://127.0.0.1:$Port"
    Write-Host "State:   $($health.state)"
    if ($health.model) {
        Write-Host "Model:   $($health.model)"
        Write-Host "Child:   pid $($health.childPid)"
    } else {
        Write-Host "Model:   none loaded"
    }
    Write-Host "Active:  $($health.activeRequests) request(s)"
    Write-Host "Idle:    stops after $($health.idleSeconds) s without requests"
} else {
    Write-Host "Proxy:   not running on port $Port"
}

if (Test-Path $pidFile) {
    try {
        $state = Get-Content $pidFile -Raw | ConvertFrom-Json
        Write-Host "Pidfile: proxy=$($state.proxyPid) child=$($state.childPid) model=$($state.model)"
    } catch {
        Write-Host "Pidfile: unreadable"
    }
}

$gpu = & nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>$null
if ($LASTEXITCODE -eq 0 -and $gpu) {
    Write-Host "GPU:     $gpu"
}

$servers = Get-Process llama-server -ErrorAction SilentlyContinue
if ($servers) {
    Write-Host "llama-server processes: $($servers.Count)"
    $servers | ForEach-Object { Write-Host "  pid $($_.Id) started $($_.StartTime)" }
} else {
    Write-Host "llama-server processes: none"
}
