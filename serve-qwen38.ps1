<#
.SYNOPSIS
    Starts llama-server for Qwen3.8-27B on Windows 11.
#>
[CmdletBinding()]
param(
    [string]$Model = "DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF/Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-IQ2_M.gguf",
    [int]$Context = 131072,
    [int]$Ngl = 42,
    [string]$KvType = "q4_0",
    [int]$UBatch = 512,
    [int]$Batch = 2048,
    [int]$SpecDepth = 2,
    [object]$SpecPMin = $null,
    [int]$Threads = 8,
    [int]$Port = 8080,
    [switch]$MtP,
    [string[]]$Extra = @(),
    [switch]$Quiet
)

$ErrorActionPreference = "Stop"

$workspaceRoot = $PSScriptRoot
if (-not $workspaceRoot) {
    $workspaceRoot = (Get-Location).Path
}

# 1. Resolve llama-server.exe
$binDir = Join-Path $workspaceRoot "bin"
$serverExe = $null

if (Test-Path $binDir) {
    $found = Get-ChildItem -Path $binDir -Filter "llama-server.exe" -Recurse -File -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($found) {
        $serverExe = $found.FullName
    }
}

if (-not $serverExe) {
    $directCandidate = Join-Path $binDir "llama-b11981\llama-server.exe"
    if (Test-Path $directCandidate) {
        $serverExe = $directCandidate
    }
}

if (-not $serverExe -and -not $Quiet) {
    throw "llama-server.exe was not found under: $binDir"
}

if (-not $serverExe) {
    $serverExe = Join-Path $binDir "llama-b11981\llama-server.exe"
}

# 2. Resolve Model path
$resolvedModelPath = $Model
if (-not (Test-Path $resolvedModelPath)) {
    $candidate = Join-Path $workspaceRoot $Model
    if (Test-Path $candidate) {
        $resolvedModelPath = $candidate
    } else {
        $matched = Get-ChildItem -Path $workspaceRoot -Filter "*$Model*" -Recurse -File -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($matched) {
            $resolvedModelPath = $matched.FullName
        } elseif (-not $Quiet) {
            throw "Model file not found matching '$Model' in $workspaceRoot"
        } else {
            $resolvedModelPath = Join-Path $workspaceRoot $Model
        }
    }
}

# 3. Check port availability
if (-not $Quiet) {
    $portBusy = $false
    try {
        $tcpClient = New-Object System.Net.Sockets.TcpClient
        $iar = $tcpClient.BeginConnect("127.0.0.1", $Port, $null, $null)
        if ($iar.AsyncWaitHandle.WaitOne(300, $false) -and $tcpClient.Connected) {
            $tcpClient.EndConnect($iar)
            $portBusy = $true
        }
        $tcpClient.Close()
    } catch {
        $portBusy = $false
    }
    if ($portBusy) {
        throw "Port $Port is already in use on 127.0.0.1"
    }
}

# 4. Compose arguments
$argList = @(
    "-m", $resolvedModelPath,
    "-c", $Context,
    "-ngl", $Ngl,
    "-fa", "on",
    "--cache-type-k", $KvType,
    "--cache-type-v", $KvType,
    "-b", $Batch,
    "-ub", $UBatch,
    "-t", $Threads,
    "-tb", 8,
    "--parallel", 1,
    "--jinja",
    "--host", "127.0.0.1",
    "--port", $Port
)

if ($MtP) {
    $argList += @("--spec-type", "draft-mtp", "--spec-draft-n-max", $SpecDepth)
    if ($null -ne $SpecPMin -and [string]$SpecPMin -ne "") {
        $argList += @("--spec-draft-p-min", $SpecPMin)
    }
}

if ($Extra -and $Extra.Count -gt 0) {
    $argList += $Extra
}

$quotedArgs = foreach ($a in $argList) {
    $s = [string]$a
    if ($s -match '[\s"]') { '"' + ($s -replace '"', '\"') + '"' } else { $s }
}
$argString = $quotedArgs -join ' '
$cmdLine = "`"$serverExe`" $argString"
$url = "http://127.0.0.1:$Port"

# Output details
Write-Host "Server executable: $serverExe"
Write-Host "Target URL: $url"
Write-Host "Command line:"
Write-Host $cmdLine

if ($Quiet) {
    return
}

# 5. Launch process with per-child environment, then restore the caller session
$logsDir = Join-Path $workspaceRoot "logs"
if (-not (Test-Path $logsDir)) {
    New-Item -ItemType Directory -Path $logsDir -Force | Out-Null
}

$stdoutLog = Join-Path $logsDir "serve-$Port.out.log"
$stderrLog = Join-Path $logsDir "serve-$Port.err.log"
$prevGraphOpt = $env:GGML_CUDA_GRAPH_OPT
$prevModuleLoading = $env:CUDA_MODULE_LOADING
try {
    # The child inherits these at process creation.
    $env:GGML_CUDA_GRAPH_OPT = "1"
    $env:CUDA_MODULE_LOADING = "LAZY"
    $proc = Start-Process -FilePath $serverExe -ArgumentList $argString -NoNewWindow -PassThru `
        -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog
} finally {
    # Restore the caller session; assigning $null removes the variable.
    $env:GGML_CUDA_GRAPH_OPT = $prevGraphOpt
    $env:CUDA_MODULE_LOADING = $prevModuleLoading
}

Write-Host "Process id: $($proc.Id)"
Write-Host "stdout: $stdoutLog"
Write-Host "stderr: $stderrLog"
Write-Host "Press Ctrl+C to stop."
$proc.WaitForExit()
Write-Host "llama-server exited with code $($proc.ExitCode)"
exit $proc.ExitCode
