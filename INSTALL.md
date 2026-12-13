# INSTALL.md

Setup for PascalPanda on a bare Windows machine.

This file is written for a human and for an agent. Every step has a command and
a check. Run the check before you go to the next step.

Reference machine: Windows 11, GTX 1080 Ti (11 GB), Ryzen 7 2700, 24 GB RAM.

## Before you start

| Requirement | Minimum | Check |
|---|---|---|
| Windows | 10 or 11 | `[System.Environment]::OSVersion.VersionString` |
| NVIDIA driver | Any driver with CUDA 12 support | `nvidia-smi` |
| GPU VRAM | 8 GB | `nvidia-smi --query-gpu=memory.total --format=csv` |
| Node.js | 18 | `node --version` |
| Python | 3.10 | `python --version` |
| Disk | 15 GB free | `Get-PSDrive C` |
| RAM | 16 GB | `Get-CimInstance Win32_ComputerSystem` |

If a check fails, install the missing item and run the check again. Do not
continue with a failed check.

The engine needs no npm packages. The proxy uses only Node built-ins.

## Step 1: Get the repository

```powershell
git clone <this-repo> pascalpanda
cd pascalpanda
```

Check: `Test-Path tools\llama-autostart.mjs` returns `True`.

## Step 2: Create the working folders

`models/`, `bin/` and `logs/` are ignored by git. Create them:

```powershell
New-Item -ItemType Directory -Force models, bin, logs | Out-Null
```

Check: `Get-ChildItem -Directory | Select-Object Name` lists `bin`, `logs`,
`models`.

## Step 3: Install llama.cpp

PascalPanda uses two builds. They can differ in backend but must come from the
same release when you compare them.

The reference release is `b12977`.

### 3a. CUDA build

```powershell
$v = "b12977"
$base = "https://github.com/ggml-org/llama.cpp/releases/download/$v"
Invoke-WebRequest "$base/llama-$v-bin-win-cuda-12.4-x64.zip" -OutFile "$env:TEMP\cuda.zip"
Expand-Archive "$env:TEMP\cuda.zip" -DestinationPath bin\llama-cuda -Force
```

### 3b. CUDA runtime DLLs

The CUDA zip does not contain the CUDA runtime. Get the matching bundle:

```powershell
Invoke-WebRequest "$base/cudart-llama-bin-win-cuda-12.4-x64.zip" -OutFile "$env:TEMP\cudart.zip"
Expand-Archive "$env:TEMP\cudart.zip" -DestinationPath bin\llama-cuda -Force
```

If you already have the CUDA toolkit, you can copy `cudart64_12.dll`,
`cublas64_12.dll` and `cublasLt64_12.dll` from
`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x\bin` instead.

### 3c. Vulkan build

```powershell
Invoke-WebRequest "$base/llama-$v-bin-win-vulkan-x64.zip" -OutFile "$env:TEMP\vulkan.zip"
Expand-Archive "$env:TEMP\vulkan.zip" -DestinationPath bin\llama-vulkan -Force
```

The Vulkan build needs a current NVIDIA driver. It does not need the CUDA
toolkit.

### Check

```powershell
.\bin\llama-cuda\llama-bench.exe --help | Select-String "CUDA devices"
.\bin\llama-vulkan\llama-bench.exe --help | Select-String "Vulkan"
```

Both commands must name your GPU. If the CUDA command reports a missing DLL,
repeat step 3b.

## Step 4: Download a model

The reference model is ZAYA1.5-8B. It fits the 11 GB card at the full 131k
window with q4_0 KV.

```powershell
python -m pip install --user "huggingface_hub[cli]"
hf download Zyphra/ZAYA1.5-8B-Diffusion-GGUF `
  --include "Zaya1.5-8B-Diffusion-Q5_K_M.gguf" `
  --local-dir models\zaya15
```

If `hf` is not on the path, use `huggingface-cli` in place of `hf`.

Without the Hugging Face CLI:

```powershell
Invoke-WebRequest `
  "https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion-GGUF/resolve/main/Zaya1.5-8B-Diffusion-Q5_K_M.gguf" `
  -OutFile models\zaya15\Zaya1.5-8B-Diffusion-Q5_K_M.gguf
```

### Check

```powershell
(Get-Item models\zaya15\Zaya1.5-8B-Diffusion-Q5_K_M.gguf).Length
(Get-FileHash -Algorithm SHA256 models\zaya15\Zaya1.5-8B-Diffusion-Q5_K_M.gguf).Hash
```

Expected size: `6478222432` bytes.

Expected SHA256:
`0ECFCF02A03B5820E16F7BCFC152E863D9C73D86330BA91EC375EF82A36CA267`

If the hash does not match, delete the file and download it again. Do not load a
corrupt model.

## Step 5: Point the profiles at your checkout

Open `tools/llama-profiles.json`.

1. `home` is optional. If you omit it, the proxy uses the repository root. To
   use a different folder, set it to an absolute path with forward slashes.

```json
"home": "C:/Users/<you>/pascalpanda",
```

2. Set `server.exe` to the CUDA binary.

```json
"server": {
  "exe": "bin/llama-cuda/llama-server.exe",
  "host": "127.0.0.1",
  "port": 8081
}
```

3. Delete the profiles that reference models you do not have. Keep at least one.

4. Check that every remaining `file` path exists under `home`, or under the
   repository root when `home` is absent.

5. Set `defaultModel` to the id you kept.

```json
"defaultModel": "zaya15-8b",
```

### Check

```powershell
node tools/llama-autostart.mjs --check
```

Every line must start with `ok`. Fix every `MISSING` line before you continue.

## Step 6: Start the proxy

```powershell
.\scripts\llama-proxy-start.ps1
```

Expected output: `Proxy listening on http://127.0.0.1:8090`.

The proxy starts with no model loaded. The first request loads one.

### Check

```powershell
curl.exe http://127.0.0.1:8090/health
curl.exe http://127.0.0.1:8090/v1/models
```

`/health` must return `"status":"ok"`. `/v1/models` must list your profile ids.
Neither call loads weights.

## Step 7: Load a model and send one request

```powershell
.\serve.ps1 -Action preload -Model zaya15-8b
```

A load takes 30 to 90 seconds from a cold disk. The card must show about
9,000 MiB in use when the load is done.

```powershell
$body = @{
  model      = "zaya15-8b"
  messages   = @(@{ role = "user"; content = "Reply with exactly OK" })
  max_tokens = 64
} | ConvertTo-Json -Depth 5

Invoke-RestMethod http://127.0.0.1:8090/v1/chat/completions `
  -Method Post -ContentType "application/json" -Body $body
```

Expected: a JSON response with non-empty `content`.

If the content is empty and the model has reasoning, add
`"chat_template_kwargs":{"enable_thinking":false}` to the request. See the
troubleshooting table.

## Step 8: Install the panel (optional)

```powershell
python -m pip install -r panel\requirements.txt
panel\run.cmd
```

The window lists every profile. Closing the window hides it to the tray. Quit
from the tray menu to unload the model.

### Check

The panel shows the loaded model, its speed, and the VRAM in use. The model
switches when you pick another row.

## Step 9: Connect a client (optional)

Any OpenAI-compatible client works.

```powershell
$env:OPENAI_BASE_URL = "http://127.0.0.1:8090/v1"
$env:OPENAI_API_KEY  = "local"
$env:OPENAI_MODEL    = "zaya15-8b"
```

For a second machine on the LAN:

1. Bind the proxy to all interfaces. This is the default: `"bindHost": "0.0.0.0"`.
2. Allow port 8090 on **Private** networks in Windows Firewall.
3. Press **Copy key** in the panel. Use that key as the bearer token.

The key is generated on first start and stored at
`%USERPROFILE%\.config\llama-panel\llama.key`. It is never in the repository.

### Check

From the other machine:

```bash
curl http://<this-pc>:8090/v1/models -H "Authorization: Bearer <key>"
```

A request without the key must return 401.

## Ports

| Port | Bound to | Purpose |
|---|---|---|
| 8081 | 127.0.0.1 | `llama-server`, started by the proxy |
| 8083 | 127.0.0.1 | Benchmark harness |
| 8090 | 0.0.0.0 | Proxy. OpenAI-compatible. Key required off loopback |

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `LLAMA_HOME` | `home` in the profile file | Checkout that holds `bin/` and models |
| `LLAMA_PROXY_PORT` | 8090 | Proxy port |
| `LLAMA_SERVER_PORT` | 8081 | Server port |
| `LLAMA_BIND_HOST` | 0.0.0.0 | Proxy bind address |
| `LLAMA_IDLE_SECONDS` | 900 | Idle time before the server stops |
| `LLAMA_START_TIMEOUT_SECONDS` | 300 | Wait for a model load |
| `LLAMA_KEY_FILE` | `~/.config/llama-panel/llama.key` | Bearer key path |

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `Proxy did not become healthy` | Port 8090 is owned by another program | `.\scripts\llama-proxy-stop.ps1`, then start again |
| `llama-server missing` | `server.exe` path is wrong | Fix `server.exe` in the profile file. Run `--check` |
| `ggml-cuda.dll` will not load | CUDA runtime DLLs are absent | Repeat step 3b |
| `CUDA error: out of memory` | Context or KV type is too large | Lower `context`, or set `--cache-type-k q4_0` |
| Load hangs for minutes | Cold disk and a large model | Wait. The timeout is 300 seconds |
| Empty answer | Reasoning budget hit with no hand-off | Add `--reasoning-budget-message`, or disable thinking |
| Panel is blank | Proxy is not running | `.\scripts\llama-proxy-start.ps1` |
| LAN request returns 401 | Key is missing or wrong | Use the key from **Copy key** |
| Decode is very slow | CUDA path on a Pascal card | Try the Vulkan binary for that profile |

## Checklist for an agent

Run these in order. Report the output of each. Do not claim success without the
output.

1. `node --version` — 18 or later.
2. `python --version` — 3.10 or later.
3. `nvidia-smi` — one GPU, 8 GB or more.
4. `Test-Path bin\llama-cuda\llama-server.exe` — `True`.
5. `Test-Path bin\llama-vulkan\llama-server.exe` — `True`.
6. `.\bin\llama-cuda\llama-bench.exe --help` — names the GPU.
7. `node tools/llama-autostart.mjs --check` — every line is `ok`.
8. `curl.exe http://127.0.0.1:8090/health` — `"status":"ok"`.
9. `curl.exe http://127.0.0.1:8090/v1/models` — lists the profile ids.
10. One chat request — non-empty `content`.

If step 6 fails, the binary cannot see the card. Stop and fix the driver or the
runtime DLLs.

## Next

- Read [AGENTS.md](AGENTS.md) before you change a profile or a backend.
- Read [docs/vulkan-findings.md](docs/vulkan-findings.md) before you choose a
  backend.
