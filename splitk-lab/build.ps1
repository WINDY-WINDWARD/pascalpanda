# Build the split-KV kernel lab for sm_61.
# Run from any shell:  powershell -NoProfile -File .\splitk-lab\build.ps1
$ErrorActionPreference = "Stop"
$vcvars = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
$cuda   = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
$here   = Split-Path -Parent $MyInvocation.MyCommand.Path

$cmd = @"
call "$vcvars" >nul
set "PATH=$cuda\bin;%PATH%"
cd /d "$here"
nvcc -O3 -arch=sm_61 -std=c++17 -lineinfo -Xcompiler "/O2" -o bench.exe bench.cu splitk.cu
"@
$tmp = Join-Path $env:TEMP "splitk-build.cmd"
Set-Content -Path $tmp -Value $cmd -Encoding ASCII
& cmd.exe /c $tmp
if ($LASTEXITCODE -ne 0) { throw "nvcc failed with exit code $LASTEXITCODE" }
Write-Host "built: $(Join-Path $here 'bench.exe')"
