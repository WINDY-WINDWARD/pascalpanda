<#
.SYNOPSIS
    Evaluates llama-server completion endpoint across 10 fixed prompts for split-K validation.

.DESCRIPTION
    Runs 10 fixed prompts under 60 tokens against llama-server native POST /completion.
    Bypasses model chat templates by submitting raw prompts directly to /completion.
    Saves metrics and outputs to a JSON file.
    Designed for Windows PowerShell 5.1.

.EXAMPLE
    # Step 1: Run baseline evaluation (existing vec path)
    powershell -NoProfile -File .\scripts\eval-splitk.ps1 -Tag "baseline"

.EXAMPLE
    # Step 2: Run split-K evaluation (server started with GGML_FATTN_SPLITK=1)
    powershell -NoProfile -File .\scripts\eval-splitk.ps1 -Tag "splitk"
#>
[CmdletBinding()]
param(
    [string]$BaseUrl = "http://127.0.0.1:8080",
    [string]$OutDir = "logs\eval",
    [string]$Tag = "run",
    [switch]$Quiet
)

$ErrorActionPreference = "Stop"

if ($Quiet) {
    Write-Host "eval-splitk configuration (Quiet mode):"
    Write-Host "  BaseUrl: $BaseUrl"
    Write-Host "  OutDir:  $OutDir"
    Write-Host "  Tag:     $Tag"
    return
}

# 10 fixed prompts covering required domains (all kept under 60 tokens)
$prompts = @(
    @{
        id = "python_func"
        prompt = "Write a Python function named `fibonacci` that returns the n-th Fibonacci number using recursion with memoization."
    },
    @{
        id = "bash_oneliner"
        prompt = "Write a bash one-liner to find all .log files in /var/log modified in the last 24 hours and count their lines."
    },
    @{
        id = "json_tool_call"
        prompt = "Output a JSON tool call object with function name 'get_weather', arguments 'city'='Boston' and 'unit'='celsius'."
    },
    @{
        id = "prose_summary"
        prompt = "Summarize the primary purpose of an operating system kernel in exactly two complete sentences."
    },
    @{
        id = "arithmetic_chain"
        prompt = "Calculate step by step: (125 * 4) + (360 / 6) - (45 * 2). Provide intermediate numbers and final result."
    },
    @{
        id = "code_refactor"
        prompt = "Refactor this JavaScript snippet to modern arrow syntax: function add(a, b) { return a + b; }"
    },
    @{
        id = "regex"
        prompt = "Write a regular expression to match valid IPv4 addresses in standard dotted-quad decimal format."
    },
    @{
        id = "sql_query"
        prompt = "Write an ANSI SQL query to retrieve employee names and salaries for employees earning over 80000, ordered by salary desc."
    },
    @{
        id = "unit_test"
        prompt = "Write a Python unittest test case verifying that string method .upper() converts lowercase characters."
    },
    @{
        id = "list_sorting"
        prompt = "Sort this list of words in ascending alphabetical order: cherry, apple, date, banana, elderberry."
    }
)

$cleanBaseUrl = $BaseUrl.TrimEnd('/')
$endpoint = "$cleanBaseUrl/completion"

$resolvedOutDir = $OutDir
if (-not [System.IO.Path]::IsPathRooted($resolvedOutDir)) {
    $resolvedOutDir = Join-Path (Get-Location).Path $OutDir
}

if (-not (Test-Path $resolvedOutDir)) {
    New-Item -ItemType Directory -Path $resolvedOutDir -Force | Out-Null
}

$results = @()
$tableRows = @()

foreach ($p in $prompts) {
    # Note: Bypassing model chat template by sending prompt directly to raw /completion
    $body = @{
        prompt = $p.prompt
        n_predict = 200
        temperature = 0
        top_k = 1
        samplers = @("temperature")
        cache_prompt = $false
        stream = $false
    }

    $jsonBody = $body | ConvertTo-Json -Depth 5 -Compress

    try {
        $response = Invoke-RestMethod -Uri $endpoint -Method Post -Body $jsonBody -ContentType "application/json" -TimeoutSec 120
    } catch {
        Write-Error "Request failed for prompt '$($p.id)': $_"
        exit 1
    }

    $content = $response.content
    if ([string]::IsNullOrEmpty($content)) {
        Write-Error "Empty content returned for prompt '$($p.id)'"
        exit 1
    }

    $promptN = 0
    $predictedN = 0
    $predPerSec = 0.0

    if ($response.timings) {
        if ($null -ne $response.timings.prompt_n) {
            $promptN = [int]$response.timings.prompt_n
        }
        if ($null -ne $response.timings.predicted_n) {
            $predictedN = [int]$response.timings.predicted_n
        }
        if ($null -ne $response.timings.predicted_per_second) {
            $predPerSec = [double]$response.timings.predicted_per_second
        }
    }

    $results += @{
        id = $p.id
        prompt_n = $promptN
        predicted_n = $predictedN
        predicted_per_second = $predPerSec
        content = $content
    }

    $preview = $content.Replace("`r", " ").Replace("`n", " ")
    if ($preview.Length -gt 60) {
        $preview = $preview.Substring(0, 60)
    }

    $tableRows += [PSCustomObject]@{
        Id = $p.id
        "Predicted tok/s" = [Math]::Round($predPerSec, 2)
        "Output (first 60 chars)" = $preview
    }
}

$outFile = Join-Path $resolvedOutDir "$Tag.json"
$results | ConvertTo-Json -Depth 5 | Set-Content -Path $outFile -Encoding UTF8

$tableRows | Format-Table -AutoSize | Out-String | Write-Host
Write-Host "Results saved to: $outFile"
