<#
.SYNOPSIS
    One launcher for every local model in the desk folder.

.DESCRIPTION
    Starts the llama.cpp supervisor proxy on port 8090. The proxy serves
    /v1/models with all profiles and starts, swaps, and stops the model on
    demand. BLM Terminal and OpenCode connect to the same endpoint.

.EXAMPLE
    .\serve.ps1                  Start the proxy (models load on first request)
    .\serve.ps1 -Action list     List profiles and check model files
    .\serve.ps1 -Action status   Proxy health plus served model ids
    .\serve.ps1 -Action stop     Stop the proxy and its child server
    .\serve.ps1 -Action preload -Model blm-finetuned
#>

param(
    [ValidateSet("start", "status", "stop", "list", "preload")]
    [string]$Action = "start",
    [string]$Model = "",
    [int]$Port = 8090
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$proxyScript = Join-Path $root "tools\llama-autostart.mjs"
$profilesPath = Join-Path $root "tools\llama-profiles.json"
$logDir = Join-Path $root "logs"
$healthUrl = "http://127.0.0.1:$Port/health"
$modelsUrl = "http://127.0.0.1:$Port/v1/models"

function Test-Proxy {
    try {
        $h = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 2
        return ($h.status -eq "ok" -and $h.proxy -eq $true)
    } catch {
        return $false
    }
}

function Start-Proxy {
    if (Test-Proxy) {
        Write-Host "Proxy already running on http://127.0.0.1:$Port"
        return
    }
    if (-not (Test-Path $proxyScript)) { throw "Proxy script not found: $proxyScript" }
    $node = (Get-Command node -ErrorAction Stop).Source
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    $outLog = Join-Path $logDir "llama-proxy.out.log"
    $errLog = Join-Path $logDir "llama-proxy.err.log"
    $env:LLAMA_PROXY_PORT = "$Port"
    Start-Process -FilePath $node -ArgumentList @("`"$proxyScript`"") `
        -WorkingDirectory $root -WindowStyle Hidden `
        -RedirectStandardOutput $outLog -RedirectStandardError $errLog | Out-Null

    $deadline = (Get-Date).AddSeconds(25)
    while ((Get-Date) -lt $deadline) {
        if (Test-Proxy) {
            Write-Host "Proxy listening on http://127.0.0.1:$Port"
            return
        }
        Start-Sleep -Milliseconds 500
    }
    Write-Host "Proxy did not become healthy within 25 s." -ForegroundColor Red
    Get-Content $errLog -Tail 15 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host "  $_" }
    throw "proxy start failed"
}

function Get-Models {
    $cfg = Get-Content $profilesPath -Raw | ConvertFrom-Json
    $homePath = $cfg.home
    if (-not $homePath) { $homePath = $root }
    foreach ($prop in $cfg.models.PSObject.Properties) {
        $entry = $prop.Value
        $file = $entry.file
        if (-not [System.IO.Path]::IsPathRooted($file)) {
            $file = Join-Path $homePath $file
        }
        [pscustomobject]@{ Id = $prop.Name; Name = $entry.name; Path = $file; Exists = (Test-Path $file) }
    }
}

switch ($Action) {
    "list" {
        Get-Models | Format-Table -AutoSize
    }
    "status" {
        if (-not (Test-Proxy)) {
            Write-Host "Proxy is not running. Start it with: .\serve.ps1"
            exit 1
        }
        $h = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 3
        Write-Host "state: $($h.state)  model: $($h.model)  childPid: $($h.childPid)"
        Write-Host "idle stop: $($h.idleSeconds) s  active requests: $($h.activeRequests)"
        Write-Host "models:"
        (Invoke-RestMethod -Uri $modelsUrl -TimeoutSec 3).data | ForEach-Object { Write-Host "  $($_.id)" }
    }
    "stop" {
        if (-not (Test-Proxy)) {
            Write-Host "Proxy is not running."
            exit 0
        }
        Invoke-RestMethod -Uri "http://127.0.0.1:$Port/shutdown" -Method Post -TimeoutSec 10 | Out-Null
        $deadline = (Get-Date).AddSeconds(20)
        while ((Get-Date) -lt $deadline -and (Test-Proxy)) { Start-Sleep -Milliseconds 500 }
        if (Test-Proxy) { Write-Host "Proxy did not stop." -ForegroundColor Red; exit 1 }
        Write-Host "Proxy stopped."
    }
    "preload" {
        if (-not $Model) { throw "-Model is required for preload. Use -Action list to see ids." }
        Start-Proxy
        $body = @{
            model      = $Model
            messages   = @(@{ role = "user"; content = "ping" })
            max_tokens = 1
            stream     = $false
        } | ConvertTo-Json -Depth 5
        Write-Host "Loading $Model ..."
        Invoke-RestMethod -Uri "http://127.0.0.1:$Port/v1/chat/completions" -Method Post `
            -Body $body -ContentType "application/json" -TimeoutSec 600 | Out-Null
        $h = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 3
        Write-Host "Ready: model $($h.model) (pid $($h.childPid))"
    }
    default {
        Start-Proxy
        Write-Host ""
        Write-Host "Endpoint for BLM Terminal and OpenCode: http://127.0.0.1:$Port/v1" -ForegroundColor Green
        Write-Host "Models:"
        (Invoke-RestMethod -Uri $modelsUrl -TimeoutSec 5).data | ForEach-Object { Write-Host "  $($_.id)" }
        Write-Host ""
        Write-Host "The first request loads a model. Idle stop is 900 s."
    }
}
