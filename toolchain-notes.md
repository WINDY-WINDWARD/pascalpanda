# Toolchain Installation Notes

## Target Environment
- Host: Windows 11 Pro build 26300
- GPU: NVIDIA GeForce GTX 1080 Ti (Architecture: Pascal, Compute Capability `sm_61`)
- Display Driver: 582.78 (Preserved intact)
- CUDA Toolkit Target: 12.6.3 (Pascal `sm_61` supported)

## Installed Versions & Paths
- Visual Studio 2022 Build Tools: v17.14.42 (MSVC Compiler v19.44.35229)
  Path: `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools`
- CUDA Toolkit: v12.6.3 (V12.6.85)
  Path: `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6`
- CMake: v4.4.4 / v3.31.6-msvc6
  Path: `C:\Program Files\CMake\bin\cmake.exe`
- Ninja: v1.13.2
  Path: `C:\Users\<you>\AppData\Local\Microsoft\WinGet\Packages\Ninja-build.Ninja_Microsoft.Winget.Source_8wekyb3d8bbwe\ninja.exe`

## Working Environment Invocation
```cmd
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\nvvm\bin;%PATH%" && call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
```
Or with full user PATH refresh:
```cmd
for /f "tokens=2*" %a in ('reg query "HKCU\Environment" /v Path') do @set "PATH=%b;%PATH%" & call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
```
