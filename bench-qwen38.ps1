<#
.SYNOPSIS
    Benchmarks llama-server completion endpoint across specified prompt depths.
#>
[CmdletBinding()]
param(
    [string]$BaseUrl = "http://127.0.0.1:8080",
    [int[]]$Depths = @(1024, 8192, 32768, 110000),
    [int]$GenTokens = 200,
    [int]$Runs = 1,
    [int]$TimeoutSec = 7200,
    [string]$OutFile = "",
    [switch]$Quiet
)

$ErrorActionPreference = "Stop"

$workspaceRoot = $PSScriptRoot
if (-not $workspaceRoot) {
    $workspaceRoot = (Get-Location).Path
}

$timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
if (-not $OutFile) {
    $logsDir = Join-Path $workspaceRoot "logs"
    if (-not (Test-Path $logsDir)) {
        New-Item -ItemType Directory -Path $logsDir -Force | Out-Null
    }
    $OutFile = Join-Path $logsDir "bench-$timestamp.json"
}

function Get-GpuVramUsedMb {
    try {
        $smiOut = & nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null
        if ($LASTEXITCODE -eq 0 -and $smiOut) {
            return [double]($smiOut.Trim().Split("`n")[0].Trim())
        }
    } catch {
        Write-Verbose "nvidia-smi query failed: $($_.Exception.Message)"
    }
    return $null
}

if ($Quiet) {
    Write-Host "Benchmark configuration (Quiet mode):"
    Write-Host "  BaseUrl:    $BaseUrl"
    Write-Host "  Depths:     $($Depths -join ', ')"
    Write-Host "  GenTokens:  $GenTokens"
    Write-Host "  Runs:       $Runs"
    Write-Host "  OutFile:    $OutFile"
    Write-Host "  Token rule: Approx 4 chars per token"
    return
}

# Ensure base URL has no trailing slash
$cleanBaseUrl = $BaseUrl.TrimEnd('/')

# Query model properties
Write-Host "Querying /props from $cleanBaseUrl/props ..."
$propsUri = "$cleanBaseUrl/props"
$modelNCtx = "Unknown"
try {
    $propsResp = Invoke-RestMethod -Uri $propsUri -Method Get -TimeoutSec 10
    if ($propsResp.default_generation_settings -and $propsResp.default_generation_settings.n_ctx) {
        $modelNCtx = $propsResp.default_generation_settings.n_ctx
    } elseif ($propsResp.n_ctx) {
        $modelNCtx = $propsResp.n_ctx
    }
} catch {
    $warnMsg = $_.Exception.Message
    Write-Warning "Could not fetch /props from ${cleanBaseUrl}: $warnMsg"
}

Write-Host "Model n_ctx reported: $modelNCtx"

$vramBefore = Get-GpuVramUsedMb
if ($null -ne $vramBefore) {
    Write-Host "GPU VRAM used before run: $vramBefore MB"
}

# Varied filler. One repeated sentence inflates MTP draft acceptance and misreports
# decode speed, so sentences rotate and each block carries a unique index marker.
$fillerSentences = @(
    "Memory bandwidth, not arithmetic, sets the pace of single stream token generation on older graphics cards.",
    "The cache hierarchy decides how much of each weight read survives the trip from VRAM to the arithmetic units.",
    "A dense model reads every parameter once per forward pass, so file size maps almost directly to milliseconds.",
    "Quantization trades numerical range for fewer bytes, and the loss shows up first in long reasoning traces.",
    "Speculative decoding pays only when the draft head guesses tokens the target model would also choose.",
    "Context length grows the cache linearly, while attention cost grows with depth on every generated token.",
    "Prefill is compute bound and decode is bandwidth bound, which is why the two numbers move independently.",
    "Pascal silicon lacks tensor cores, so integer dot product instructions carry the matrix multiplication load.",
    "A clean desktop leaves more room for weights, because every resident window costs dedicated video memory.",
    "Measure at depth, not at the first token, because the cache read dominates once the window fills.",
    "Prompt caching turns a repeated question into a cheap request and leaves only new tokens to process.",
    "Thermal headroom and power limits shift clocks, so record the same configuration twice before trusting a delta."
)
$questionSuffix = "`n`nQuestion: Based on the above background, write a concise summary of the key benchmark objectives."
$suffixTokens = [int][Math]::Ceiling($questionSuffix.Length / 4.0)

function New-FillerText {
    param([int]$TargetChars, [string[]]$Sentences)
    if ($TargetChars -le 0) { return "" }
    $sb = New-Object System.Text.StringBuilder
    $i = 0
    while ($sb.Length -lt $TargetChars) {
        [void]$sb.Append($Sentences[$i % $Sentences.Count])
        [void]$sb.Append(" [$($i + 1)] ")
        $i++
    }
    return $sb.ToString().Substring(0, [Math]::Min($TargetChars, $sb.Length))
}

function Get-PromptTokenCount {
    param([string]$Text, [string]$BaseUrl, [int]$TimeoutSec)
    try {
        $body = @{ content = $Text } | ConvertTo-Json -Compress
        $r = Invoke-RestMethod -Uri "$BaseUrl/tokenize" -Method Post -Body $body -ContentType "application/json" -TimeoutSec $TimeoutSec
        if ($r -and $r.tokens) { return [int]$r.tokens.Count }
        return $null
    } catch {
        Write-Verbose "Server /tokenize unavailable: $($_.Exception.Message)"
        return $null
    }
}

# Leave room for generation and a safety margin inside the slot context.
$tokenBudget = 130800
$parsedCtx = 0
if ([int]::TryParse([string]$modelNCtx, [ref]$parsedCtx) -and $parsedCtx -gt 0) {
    $tokenBudget = $parsedCtx - $GenTokens - 64
}

$resultsList = @()
$maxVramDuring = $vramBefore

# Table header
Write-Host ""
("{0,-10} {1,-10} {2,-15} {3,-18} {4,-18} {5,-10}" -f "Target", "Run", "PromptTokens", "PromptTok/s", "PredictTok/s", "VRAM(MB)")
Write-Host ("-" * 86)

foreach ($targetDepth in $Depths) {
    $neededTokens = [Math]::Min($targetDepth, $tokenBudget) - $suffixTokens
    if ($neededTokens -lt 0) {
        $neededTokens = 0
    }

    # Grow the filler, ask the server for the exact token count, shrink if needed.
    $charsPerToken = 4.0
    $estimatedTokens = $null
    $promptText = $null
    for ($attempt = 0; $attempt -lt 5; $attempt++) {
        $targetChars = [int]($neededTokens * $charsPerToken)
        $promptText = (New-FillerText -TargetChars $targetChars -Sentences $fillerSentences) + $questionSuffix
        $exact = Get-PromptTokenCount -Text $promptText -BaseUrl $cleanBaseUrl -TimeoutSec $TimeoutSec
        if ($null -eq $exact) { break }
        $estimatedTokens = $exact
        if ($exact -le $tokenBudget) { break }
        $charsPerToken = [Math]::Max(2.0, $charsPerToken * ($tokenBudget / [double]$exact) * 0.97)
    }
    if ($null -ne $estimatedTokens -and $estimatedTokens -gt $tokenBudget) {
        Write-Error "Depth $targetDepth tokenizes to $estimatedTokens tokens, above budget $tokenBudget. Refusing to send it."
        exit 1
    }

    for ($run = 1; $run -le $Runs; $run++) {
        $requestBody = @{
            prompt = $promptText
            n_predict = $GenTokens
            temperature = 0
            stream = $false
            cache_prompt = $false
        } | ConvertTo-Json -Compress

        $completionUri = "$cleanBaseUrl/completion"
        
        $vramPreCall = Get-GpuVramUsedMb
        if ($null -ne $vramPreCall -and ($null -eq $maxVramDuring -or $vramPreCall -gt $maxVramDuring)) {
            $maxVramDuring = $vramPreCall
        }

        try {
            $resp = Invoke-RestMethod -Uri $completionUri -Method Post -Body $requestBody -ContentType "application/json" -TimeoutSec $TimeoutSec
        } catch {
            Write-Error "Request to $completionUri failed: $($_.Exception.Message)"
            exit 1
        }

        if (-not $resp.timings -or $null -eq $resp.timings.prompt_per_second -or $null -eq $resp.timings.predicted_per_second) {
            Write-Error "Response missing timings block or throughput metrics: $(ConvertTo-Json $resp -Depth 3)"
            exit 1
        }

        $vramPostCall = Get-GpuVramUsedMb
        if ($null -ne $vramPostCall -and ($null -eq $maxVramDuring -or $vramPostCall -gt $maxVramDuring)) {
            $maxVramDuring = $vramPostCall
        }

        $promptTokens = $resp.timings.prompt_n
        $promptTokPerSec = [double]$resp.timings.prompt_per_second
        $predictTokPerSec = [double]$resp.timings.predicted_per_second

        if ([int]$promptTokens -gt $tokenBudget) {
            Write-Error "Server processed $promptTokens prompt tokens, above budget $tokenBudget. The context was overrun; the number is invalid."
            exit 1
        }

        ("{0,-10} {1,-10} {2,-15} {3,-18:N2} {4,-18:N2} {5,-10}" -f $targetDepth, $run, $promptTokens, $promptTokPerSec, $predictTokPerSec, $(if ($vramPostCall) { $vramPostCall } else { "N/A" }))

        $record = @{
            depth_target = $targetDepth
            run = $run
            prompt_n = $promptTokens
            prompt_per_second = $promptTokPerSec
            predicted_per_second = $predictTokPerSec
            predicted_n = $resp.timings.predicted_n
            vram_mb = $vramPostCall
        }
        $resultsList += $record
    }
}

# Save JSON results
$fullOutput = @{
    timestamp = $timestamp
    base_url = $cleanBaseUrl
    model_n_ctx = $modelNCtx
    gen_tokens = $GenTokens
    vram_before_mb = $vramBefore
    max_vram_during_mb = $maxVramDuring
    records = $resultsList
}

$fullOutput | ConvertTo-Json -Depth 5 | Set-Content -Path $OutFile -Encoding UTF8
Write-Host ""
Write-Host "Detailed benchmark results saved to $OutFile"

# Append Markdown table to results.md
$resultsMdPath = Join-Path $workspaceRoot "results.md"
if (Test-Path $resultsMdPath) {
    $configString = "Depths=[$($Depths -join ',')], GenTokens=$GenTokens, Runs=$Runs, ModelCtx=$modelNCtx"
    $sb = New-Object System.Text.StringBuilder
    [void]$sb.AppendLine()
    [void]$sb.AppendLine("### Benchmark Run: $timestamp ($configString)")
    [void]$sb.AppendLine()
    [void]$sb.AppendLine("| Target Depth | Run | Prompt Tokens | Prompt tok/s | Decode tok/s | VRAM (MB) |")
    [void]$sb.AppendLine("|:---|:---|:---|:---|:---|:---|")
    foreach ($rec in $resultsList) {
        $pTokS = "{0:N2}" -f $rec.prompt_per_second
        $dTokS = "{0:N2}" -f $rec.predicted_per_second
        $vStr = if ($rec.vram_mb) { "$($rec.vram_mb)" } else { "N/A" }
        [void]$sb.AppendLine("| $($rec.depth_target) | $($rec.run) | $($rec.prompt_n) | $pTokS | $dTokS | $vStr |")
    }
    [void]$sb.AppendLine()
    [System.IO.File]::AppendAllText($resultsMdPath, $sb.ToString(), [System.Text.Encoding]::UTF8)
    Write-Host "Appended benchmark run results to $resultsMdPath"
}
