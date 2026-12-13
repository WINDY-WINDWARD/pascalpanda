<#
.SYNOPSIS
    Stops the local llama.cpp proxy and any llama-server it started.

.EXAMPLE
    .\scripts\llama-proxy-stop.ps1
#>
[CmdletBinding()]
param(
    [int]$Port = 8090,
    [int]$TimeoutSeconds = 25
)

$ErrorActionPreference = "Continue"

$root = Split-Path -Parent $PSScriptRoot
$pidFile = Join-Path $root "logs\llama-autostart.pid"

$stopped = $false
try {
    Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$Port/shutdown" -TimeoutSec 5 | Out-Null
    $stopped = $true
} catch {
    Write-Host "Proxy did not answer on port $Port. Cleaning up by process."
}

$deadline = (Get-Date).AddSeconds($TimeoutSeconds)
while ((Get-Date) -lt $deadline) {
    $listening = Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue
    if (-not $listening) { break }
    Start-Sleep -Milliseconds 500
}

if (Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue) {
    $owner = (Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue | Select-Object -First 1).OwningProcess
    if ($owner) {
        Stop-Process -Id $owner -Force -ErrorAction SilentlyContinue
        Write-Host "Stopped proxy process $owner"
    }
}

if (Test-Path $pidFile) {
    try {
        $state = Get-Content $pidFile -Raw | ConvertFrom-Json
        if ($state.childPid) {
            $child = Get-Process -Id $state.childPid -ErrorAction SilentlyContinue
            if ($child) {
                & taskkill /PID $state.childPid /T /F | Out-Null
                Write-Host "Stopped llama-server process $($state.childPid)"
            }
        }
    } catch {
        # pidfile is optional
    }
    Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
}

# Belt-and-braces: kill any remaining llama-server even when the pidfile is
# missing or stale, so the GPU model is offloaded and VRAM frees.
$strays = Get-Process -Name 'llama-server' -ErrorAction SilentlyContinue
foreach ($stray in $strays) {
    Stop-Process -Id $stray.Id -Force -ErrorAction SilentlyContinue
    Write-Host "Stopped llama-server process $($stray.Id)"
}
$gpuFreeBy = (Get-Date).AddSeconds($TimeoutSeconds)
while ((Get-Date) -lt $gpuFreeBy) {
    if (-not (Get-Process -Name 'llama-server' -ErrorAction SilentlyContinue)) { break }
    Start-Sleep -Milliseconds 500
}

if ($stopped) {
    Write-Host "Proxy stopped."
} else {
    Write-Host "Cleanup complete."
}
exit 0
