<#
.SYNOPSIS
    Measures reasoning-on throughput for developer-style prompts.

.DESCRIPTION
    Sends fixed coding prompts to llama-server's OpenAI-compatible endpoint with
    thinking enabled at a chosen reasoning effort, and reports time, tokens and
    whether the model produced an actual answer after thinking.
#>
[CmdletBinding()]
param(
    [string]$BaseUrl = "http://127.0.0.1:8080",
    [ValidateSet("low", "medium", "high", "xhigh")][string]$Effort = "medium",
    [int]$MaxTokens = 1536,
    [string]$OutFile = "",
    [switch]$Quiet
)

$ErrorActionPreference = "Stop"

if (-not $OutFile) {
    $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
    $OutFile = Join-Path (Get-Location).Path "logs\reason-$Effort-$stamp.json"
}

if ($Quiet) {
    Write-Host "reason-bench configuration (Quiet mode):"
    Write-Host "  BaseUrl:    $BaseUrl"
    Write-Host "  Effort:     $Effort"
    Write-Host "  MaxTokens:  $MaxTokens"
    Write-Host "  OutFile:    $OutFile"
    return
}

$clean = $BaseUrl.TrimEnd('/')
$uri = "$clean/v1/chat/completions"

$prompts = @(
    @{ id = "py_parse"; text = "Write a Python function that reads a CSV file, filters rows where score > 80, and returns the top 3 by score. Include type hints and a docstring. Output only the code." },
    @{ id = "refactor"; text = "Refactor this JavaScript to async/await and add error handling: function load(url){return fetch(url).then(r=>r.json()).then(d=>d.items)}. Output only the code." },
    @{ id = "sql";      text = "Write a SQL query returning each department's average salary and the employee count, only for departments with more than 5 employees, ordered by average salary descending. Output only the SQL." },
    @{ id = "debug";    text = "This Python raises KeyError intermittently: cfg = data['options']['retry']. Explain the cause in two sentences and give the minimal safe replacement. Output only the explanation and code." }
)

$results = @()
Write-Host ("Effort = {0}, max_tokens = {1}" -f $Effort, $MaxTokens)
Write-Host ("{0,-10} {1,10} {2,10} {3,8} {4,9} {5,8} {6,8}" -f "prompt","reason_ch","answer_ch","tokens","seconds","tok/s","status")
Write-Host ("-" * 74)

foreach ($p in $prompts) {
    $body = @{
        model       = "local"
        messages    = @(@{ role = "user"; content = $p.text })
        max_tokens  = $MaxTokens
        temperature = 0.7
        top_p       = 0.8
        presence_penalty = 1.5
        stream      = $false
        chat_template_kwargs = @{
            enable_thinking    = $true
            reasoning_effort   = $Effort
            preserve_thinking  = $false
        }
    } | ConvertTo-Json -Depth 8 -Compress

    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    try {
        $r = Invoke-RestMethod -Uri $uri -Method Post -Body $body -ContentType "application/json" -TimeoutSec 3600
    } catch {
        Write-Host ("{0,-10} REQUEST FAILED: {1}" -f $p.id, $_.Exception.Message)
        continue
    }
    $sw.Stop()

    $reason = ""
    if ($null -ne $r.choices[0].message.reasoning_content) { $reason = [string]$r.choices[0].message.reasoning_content }
    $answer = ""
    if ($null -ne $r.choices[0].message.content) { $answer = [string]$r.choices[0].message.content }
    $tokens = 0
    if ($null -ne $r.usage.completion_tokens) { $tokens = [int]$r.usage.completion_tokens }

    $secs = $sw.Elapsed.TotalSeconds
    $tps = 0.0
    if ($secs -gt 0) { $tps = $tokens / $secs }
    $status = "ok"
    if ([string]::IsNullOrWhiteSpace($answer)) { $status = "EMPTY" }

    Write-Host ("{0,-10} {1,10} {2,10} {3,8} {4,9:N1} {5,8:N2} {6,8}" -f $p.id, $reason.Length, $answer.Length, $tokens, $secs, $tps, $status)

    $results += @{
        id                = $p.id
        reasoning_chars   = $reason.Length
        answer_chars      = $answer.Length
        completion_tokens = $tokens
        seconds           = [math]::Round($secs, 2)
        tokens_per_second = [math]::Round($tps, 2)
        status            = $status
        answer_preview    = if ($answer.Length -gt 240) { $answer.Substring(0, 240) } else { $answer }
    }
}

$summary = @{
    timestamp  = Get-Date -Format o
    effort     = $Effort
    max_tokens = $MaxTokens
    results    = $results
}
$dir = Split-Path -Parent $OutFile
if ($dir -and -not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
$summary | ConvertTo-Json -Depth 6 | Set-Content -Path $OutFile -Encoding UTF8

$okCount    = ($results | Where-Object { $_.status -eq "ok" }).Count
$emptyCount = ($results | Where-Object { $_.status -eq "EMPTY" }).Count
$totalTokens = 0
$totalSecs = 0.0
foreach ($rec in $results) {
    $totalTokens += [int]$rec.completion_tokens
    $totalSecs   += [double]$rec.seconds
}
Write-Host ""
Write-Host ("answers ok: {0}/{1}   empty: {2}" -f $okCount, $results.Count, $emptyCount)
if ($totalSecs -gt 0) {
    Write-Host ("aggregate: {0} tokens in {1:N1}s = {2:N2} tok/s" -f $totalTokens, $totalSecs, ($totalTokens / $totalSecs))
}
Write-Host "saved: $OutFile"
if ($emptyCount -gt 0) { exit 1 }
