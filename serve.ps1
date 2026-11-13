<#
.SYNOPSIS
    One launcher for every local model in the desk folder.

.DESCRIPTION
    Starts the llama.cpp supervisor proxy on port 8090. The proxy serves
    /v1/models with all profiles and starts, swaps, and stops the model on
    demand. BLM Terminal and OpenCode connect to the same endpoint.

    A plain launch restarts the proxy: an existing proxy is stopped first,
    then a fresh one starts. Use -Action preload to load a model.

.EXAMPLE
    .\serve.ps1                  Restart the proxy (models load on first request)
    .\serve.ps1 -Action list     List profiles and check model files
    .\serve.ps1 -Action status   Proxy health plus served model ids
    .\serve.ps1 -Action stop     Stop the proxy and its child server
    .\serve.ps1 -Action logs     Follow proxy and model logs in this window
    .\serve.ps1 -Action preload -Model blm-finetuned
#>

param(
    [ValidateSet("start", "status", "stop", "list", "logs", "preload")]
    [string]$Action = "start",
    [string]$Model = "",
    [int]$Port = 8090
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$proxyScript = Join-Path $root "tools\llama-autostart.mjs"
$profilesPath = Join-Path $root "tools\llama-profiles.json"
$logDir = Join-Path $root "logs"
$pidFile = Join-Path $logDir "llama-autostart.pid"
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

function Get-ProxyPids {
    $result = @{ proxyPid = $null; childPid = $null }
    if (Test-Path $pidFile) {
        try {
            $data = Get-Content $pidFile -Raw | ConvertFrom-Json
            $result.proxyPid = $data.proxyPid
            $result.childPid = $data.childPid
        } catch { }
    }
    return $result
}

function Stop-Proxy {
    $pids = Get-ProxyPids
    if (Test-Proxy) {
        Write-Host "Stopping proxy ..."
        try {
            Invoke-RestMethod -Uri "http://127.0.0.1:$Port/shutdown" -Method Post -TimeoutSec 10 | Out-Null
        } catch { }
        $deadline = (Get-Date).AddSeconds(25)
        while ((Get-Date) -lt $deadline -and (Test-Proxy)) { Start-Sleep -Milliseconds 500 }
    }

    # Force any leftover supervisor or child process from the pid file.
    foreach ($pidValue in @($pids.proxyPid, $pids.childPid)) {
        if ($pidValue) {
            $proc = Get-Process -Id $pidValue -ErrorAction SilentlyContinue
            if ($proc) {
                Write-Host "Force stopping pid $pidValue ($($proc.ProcessName))"
                Stop-Process -Id $pidValue -Force -ErrorAction SilentlyContinue
            }
        }
    }
    Start-Sleep -Milliseconds 700

    $deadline = (Get-Date).AddSeconds(20)
    while ((Get-Date) -lt $deadline -and (Test-Proxy)) { Start-Sleep -Milliseconds 500 }
    if (Test-Proxy) { throw "proxy did not stop" }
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

function Follow-Logs {
    Write-Host "Watching proxy and model logs. Ctrl+C stops watching; the proxy keeps running." -ForegroundColor Cyan
    Write-Host "  proxy: $logDir\llama-proxy.out.log"
    Write-Host "  model: $logDir\llama-server-<id>.log"
    Write-Host ""
    $offsets = @{}
    $initialBytes = 8192
    while ($true) {
        $proxyOut = Join-Path $logDir "llama-proxy.out.log"
        $proxyErr = Join-Path $logDir "llama-proxy.err.log"
        $files = @()
        if (Test-Path $proxyOut) { $files += $proxyOut }
        if (Test-Path $proxyErr) { $files += $proxyErr }
        $files += @(Get-ChildItem $logDir -Filter "llama-server-*.log" -File -ErrorAction SilentlyContinue |
            Select-Object -ExpandProperty FullName)
        foreach ($f in $files) {
            $len = (Get-Item $f).Length
            if (-not $offsets.ContainsKey($f)) {
                $offsets[$f] = [Math]::Max(0, $len - $initialBytes)
            } elseif ($len -lt $offsets[$f]) {
                $offsets[$f] = 0
            }
            if ($len -gt $offsets[$f]) {
                $stream = [System.IO.File]::Open($f, [System.IO.FileMode]::Open,
                    [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
                try {
                    $stream.Seek($offsets[$f], [System.IO.SeekOrigin]::Begin) | Out-Null
                    $reader = New-Object System.IO.StreamReader($stream)
                    $chunk = $reader.ReadToEnd()
                    $reader.Dispose()
                } finally {
                    $stream.Dispose()
                }
                $offsets[$f] = $len
                $name = [System.IO.Path]::GetFileNameWithoutExtension($f)
                $tag = $name -replace '^llama-proxy\.out$', 'proxy' -replace '^llama-proxy\.err$', 'proxy-err' -replace '^llama-server-', 'model '
                foreach ($line in ($chunk -split "`r?`n")) {
                    if ($line.Trim().Length -gt 0) { Write-Host "[$tag] $line" }
                }
            }
        }
        Start-Sleep -Milliseconds 500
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
    "logs" {
        Follow-Logs
    }
    "stop" {
        if (-not (Test-Proxy) -and -not (Test-Path $pidFile)) {
            Write-Host "Proxy is not running."
            exit 0
        }
        Stop-Proxy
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
        if (Test-Proxy -or (Test-Path $pidFile)) {
            Write-Host "Restarting proxy with $($MyInvocation.MyCommand.Name) ..."
            Stop-Proxy
        }
        Start-Proxy
        Write-Host ""
        Write-Host "Endpoint for BLM Terminal and OpenCode: http://127.0.0.1:$Port/v1" -ForegroundColor Green
        Write-Host "Models:"
        (Invoke-RestMethod -Uri $modelsUrl -TimeoutSec 5).data | ForEach-Object { Write-Host "  $($_.id)" }
        Write-Host ""
        Write-Host "The first request loads a model. Idle stop is 900 s."
    }
}
