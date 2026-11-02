<#
.SYNOPSIS
    Runs OpenCode with the local llama.cpp proxy available.

.DESCRIPTION
    Starts the proxy when port 8090 is free, runs OpenCode with all arguments,
    and stops the proxy on exit only when this script started it.

.EXAMPLE
    .\oc.ps1
.EXAMPLE
    .\oc.ps1 run --model local/gemma-4-12b "Reply with exactly OK"
#>
[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CliArgs
)

$ErrorActionPreference = "Stop"

$root = $PSScriptRoot
$startScript = Join-Path $root "scripts\llama-proxy-start.ps1"
$stopScript = Join-Path $root "scripts\llama-proxy-stop.ps1"
$startedHere = $false

function Test-Proxy {
    try {
        $health = Invoke-RestMethod -Uri "http://127.0.0.1:8090/health" -TimeoutSec 2
        return ($health.status -eq "ok" -and $health.proxy -eq $true)
    } catch {
        return $false
    }
}

if (-not (Test-Proxy)) {
    try {
        & $startScript | Out-Null
        $startedHere = $true
    } catch {
        Write-Warning "Local proxy did not start: $($_.Exception.Message)"
        Write-Warning "Cloud models still work. Local models will fail until the proxy runs."
    }
}

$exitCode = 0
try {
    & opencode @CliArgs
    $exitCode = $LASTEXITCODE
} finally {
    if ($startedHere) {
        & $stopScript | Out-Null
    }
}

exit $exitCode
