# AGENTS.md

Instructions for an AI agent that works on PascalPanda.

Read this file first. Read [INSTALL.md](INSTALL.md) before you change the
environment. Read [docs/vulkan-findings.md](docs/vulkan-findings.md) before you
change a backend or a benchmark.

## What this project is

PascalPanda is a local LLM engine for Windows. It has three parts:

1. A supervisor proxy in `tools/llama-autostart.mjs`. It serves one
   OpenAI-compatible endpoint on port 8090.
2. A profile file in `tools/llama-profiles.json`. It describes every model.
3. A Tkinter panel in `panel/`. It controls the proxy and shows live numbers.

The proxy starts `llama-server` on demand, swaps the model, and stops the server
after an idle period. It never holds weights itself.

## Hard constraints

| Constraint | Value |
|---|---|
| GPU | One card. The reference card is a GTX 1080 Ti, 11,264 MiB, sm_61. |
| Models resident | **One.** Never start two `llama-server` processes. |
| Proxy port | 8090. Bound to `0.0.0.0`. Bearer key required off loopback. |
| Server port | 8081. Bound to `127.0.0.1`. |
| Benchmark port | 8083. Used by `tools/zaya-bench.py`. |
| Key file | `%USERPROFILE%\.config\llama-panel\llama.key` |
| Node | 18 or later. No npm packages. |
| Python | 3.10 or later. |

Before you run any GPU work, stop the old process:

```powershell
Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force
```

Two server processes will both try to load weights and one will fail on VRAM.

## Do not commit

These paths are ignored and must stay ignored:

- `models/` and `*.gguf` — weights
- `bin/` and `*.exe`, `*.dll` — llama.cpp builds
- `logs/` — run output
- `.worktrees/` — agent worktrees

Do not add a model file, a build or a log to git. Do not remove these rules from
`.gitignore`.

## Commands

| Task | Command |
|---|---|
| Validate profiles and paths | `node tools/llama-autostart.mjs --check` |
| Start the proxy in the foreground | `node tools/llama-autostart.mjs` |
| Start the proxy hidden | `.\scripts\llama-proxy-start.ps1` |
| Show proxy state | `.\scripts\llama-proxy-status.ps1` |
| Stop the proxy and the server | `.\scripts\llama-proxy-stop.ps1` |
| List profiles and check files | `.\serve.ps1 -Action list` |
| Preload one model | `.\serve.ps1 -Action preload -Model zaya15-8b` |
| Follow the logs | `.\serve.ps1 -Action logs` |
| Start the panel | `panel\run.cmd` |
| List served models | `curl.exe http://127.0.0.1:8090/v1/models` |
| Health | `curl.exe http://127.0.0.1:8090/health` |

The proxy also has control endpoints for the panel:

| Endpoint | Method | Purpose |
|---|---|---|
| `/control/state` | GET | Current model, state, VRAM, timings |
| `/control/load` | POST | Load a model by id |
| `/control/unload` | POST | Stop the server |
| `/control/log` | GET | Tail the server log |
| `/control/gpu` | GET | GPU memory and utilisation |
| `/control/key` | GET | LAN bearer key |

## Profile schema

Each entry in `models` has these fields:

| Field | Required | Meaning |
|---|---|---|
| `name` | yes | Human label shown in the panel |
| `file` | yes | Model path, relative to `home` |
| `context` | yes | Context window in tokens |
| `vramMiB` | no | Budget shown in the panel |
| `exe` | no | Pins this profile to one runtime. Leave it out to follow the toggle |
| `args` | no | Extra `llama-server` flags |

`home` at the top of the file is optional. If it is absent, the proxy uses the
repository root. It points at the checkout that holds `bin/` and the model files.
`LLAMA_HOME` overrides it.

`backends` maps a name to a runtime binary. The panel shows one button per entry.
`defaultBackend` picks the start-up runtime. `LLAMA_BACKEND` overrides it.

## How to add a model

1. Put the GGUF under `models/<name>/`. Do not add it to git.
2. Add a profile to `tools/llama-profiles.json`. Copy an existing entry.
3. Choose the backend. See the rule below.
4. Run `node tools/llama-autostart.mjs --check`. Fix every error it reports.
5. Load it once with `.\serve.ps1 -Action preload -Model <id>`.
6. Send one chat request. Confirm the answer is not empty.
7. Record the measured decode and prefill rate in `results.md`.

If the model uses reasoning, set `--reasoning on` and a
`--reasoning-budget-message`. Without the message, a budgeted run can return
empty content.

## Backend rule

Measured on the reference card. See `docs/vulkan-findings.md`.

| Situation | Backend |
|---|---|
| Decode matters more than prefill | **Vulkan** |
| Cold long prompt matters more than decode | **CUDA** |
| Unusual ops: convolution, SSM, MoE gather | **Vulkan**, the gain is largest |
| Plain dense model | Measure both. CUDA usually wins prefill. |
| Unknown model | Measure both before you choose |

Never assume. Run `python tools/vulkan-vs-cuda.py --only <name>`.

Vulkan decodes faster and prefills slower on every model measured so far. The
runtime is a single toggle, not a per-profile field: `backends` at the top of
`tools/llama-profiles.json` lists the binaries, and the panel sets the active
one through `POST /control/backend`. Do not pin a profile unless it genuinely
cannot run on one of the backends.

## Benchmark protocol

1. Stop every `llama-server` process.
2. Use the official b12977 builds when you compare backends. Mixing build
   versions invalidates the comparison.
3. Use the same flags on both sides. Only the binary changes.
4. Run each configuration at least twice. Report the spread.
5. Record VRAM and free RAM with the rate. A fast run that nearly fails is not a
   result.
6. Write the raw JSON to `logs/`. Add a summary row to `results.md`.
7. State the context depth. A 512-token `llama-bench` number is not a 131k
   number.

Do not run two benchmarks at once. Do not benchmark while a model server is
loaded.

## Style

All output and all documentation use ASD-STE100 Simplified Technical English.

- Keep descriptive sentences to 25 words or fewer.
- Keep procedural sentences to 20 words or fewer.
- Use active voice. Name the actor.
- Do not use semicolons.
- Write one instruction per sentence.
- Do not use marketing words: robust, seamless, powerful, blazing.

Code follows the style of the file you edit. The proxy is plain ESM with no
dependencies. The panel is Tkinter. The scripts are PowerShell and Python.

## Git

- Work in a git worktree at `.worktrees/<short-name>`. It is already ignored.
- Cut the branch from the default branch.
- Do not commit to the default branch from the primary checkout.
- Ask before you merge, push or remove a worktree.
- `models/`, `bin/` and `logs/` do not exist in a worktree. Run GPU work from
  the primary checkout.

## Gotchas

| Symptom | Cause | Fix |
|---|---|---|
| Proxy exits at start | Another program owns port 8090 | `.\scripts\llama-proxy-stop.ps1`, then retry |
| Empty model answer | Reasoning budget hit with no hand-off message | Add `--reasoning-budget-message` |
| CUDA decode near CPU speed | Expected on Pascal for some architectures | Try the Vulkan binary |
| `ggml-cuda.dll` will not load | CUDA runtime DLLs missing | Copy `cudart64_12`, `cublas64_12`, `cublasLt64_12` next to the exe |
| Model swap hangs | Old server still holds VRAM | Wait for VRAM below 2000 MiB, or kill the process |
| Vulkan prefill very slow | Known. Prefill plateaus at `-ub 512` | Accept it, or use the CUDA profile |
| Panel shows a dim rate | No request in flight | The dim value is the last rate, not a live one |

## Definition of done

Before you report a change as complete:

1. `node --check tools/llama-autostart.mjs` passes.
2. `node tools/llama-autostart.mjs --check` reports every path as ok.
3. `python -m json.tool tools/llama-profiles.json` passes.
4. `python -m py_compile` passes on every changed Python file.
5. The panel opens with `panel\run.cmd` and shows the new profile.
6. One chat request returns non-empty content.
7. The verification output is pasted in the report. A claim is not evidence.
