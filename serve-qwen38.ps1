<#
.SYNOPSIS
    Starts llama-server for Qwen3.8-27B on Windows 11.
#>
[CmdletBinding()]
param(
    [string]$Model = "Qwen3.8-27B-UD-IQ2_XXS.gguf",
    [int]$Context = 131072,
    [int]$Ngl = 99,
    [string]$KvType = "q4_0",
    [int]$UBatch = 512,
    [int]$Batch = 2048,
    [int]$SpecDepth = 2,
    [object]$SpecPMin = $null,
    [int]$Threads = 8,
    [int]$Port = 8080,
    [switch]$MtP = $true,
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
    $modelsDir = Join-Path $workspaceRoot "models"
    $candidate = Join-Path $modelsDir $Model
    if (Test-Path $candidate) {
        $resolvedModelPath = $candidate
    } else {
        $matched = Get-ChildItem -Path $modelsDir -Filter "*$Model*" -Recurse -File -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($matched) {
            $resolvedModelPath = $matched.FullName
        } elseif (-not $Quiet) {
            throw "Model file not found matching '$Model' in $modelsDir"
        } else {
            $resolvedModelPath = Join-Path $modelsDir $Model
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

if ($MtP.ToBool()) {
    $argList += @("--spec-type", "draft-mtp", "--spec-draft-n-max", $SpecDepth)
    if ($null -ne $SpecPMin -and [string]$SpecPMin -ne "") {
        $argList += @("--spec-draft-p-min", $SpecPMin)
    }
}

if ($Extra -and $Extra.Count -gt 0) {
    $argList += $Extra
}

$argString = $argList -join " "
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

# 5. Launch process and tee logs
$logsDir = Join-Path $workspaceRoot "logs"
if (-not (Test-Path $logsDir)) {
    New-Item -ItemType Directory -Path $logsDir -Force | Out-Null
}

$logFilePath = Join-Path $logsDir "serve-$Port.log"
Write-Host "Streaming logs to console and $logFilePath ..."

# Child process inherits these; avoids cmd.exe quoting problems on paths with spaces.
$env:GGML_CUDA_GRAPH_OPT = "1"
$env:CUDA_MODULE_LOADING = "LAZY"

& $serverExe @argList 2>&1 | Tee-Object -FilePath $logFilePath
