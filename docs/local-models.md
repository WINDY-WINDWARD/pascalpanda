# Local models in OpenCode

OpenCode communicates with one local endpoint. A supervisor process starts and
stops `llama-server` on demand.

```
OpenCode -> http://127.0.0.1:8090/v1 -> llama-autostart.mjs -> llama-server 127.0.0.1:8081
```

OpenCode and the supervisor start independently. Any start order works.

## Models

| OpenCode ID | File | Context | VRAM | Reasoning |
|---|---|---|---|---|
| `local/gemma-4-12b` | `culturerevolt/gemma-4-12b-heretic-abliterated-GGUF/gemma-4-12b-heretic-Q4_K_M.gguf` | 204800 (200k) | 9750 MiB | on (budget 8192) |
| `local/qwen3.8-27b` | `DavidAU/Qwen3.8-27B-TURBO-.../Qwen3.8-27B-TurboFCFusion-...-IQ2_M.gguf` | 131072 (128k) | 10774 MiB | medium (budget 8192) |
| `local/ornith-9b` | `models/ornith-9b/Ornith-1.5-9B-uncensored.Q4_K_M.gguf` | 122880 (120k) | 9000 MiB | on (budget 32768, vision) |

The system loads only one model at a time. The GPU has 11 GB of VRAM. A model
swap is required to switch models. A request for a second model waits for active
requests to finish. Then the supervisor swaps the model.

## Commands

```powershell
.\scripts\llama-proxy-start.ps1     # start the supervisor, no model loaded
.\scripts\llama-proxy-status.ps1    # show port, state, model, child pid, VRAM
.\scripts\llama-proxy-stop.ps1      # stop the model and the supervisor
.\oc.ps1                            # start supervisor if needed, run opencode, stop on exit
```

If the script `oc.ps1` started the supervisor, it stops the supervisor on exit.
If the supervisor was already running, `oc.ps1` leaves it running.

## Lifecycle

1. The supervisor listens on port 8090 with no model loaded.
2. A request specifies a model.
3. If that model is not loaded, the supervisor stops the current model.
4. The supervisor waits until VRAM decreases below 2000 MiB.
5. The supervisor starts `llama-server` with the model profile flags.
6. The supervisor polls the `/health` endpoint until ready.
7. The supervisor forwards the request and streams the response.
8. If no request arrives within 900 seconds, the supervisor stops `llama-server`.
9. The supervisor process remains active.

The supervisor answers `GET /v1/models` from the profile configuration.
Requests to list models do not load weights.

## Server flags

Common flags:

```
-fa on --cache-type-k q4_0 --cache-type-v q4_0
-b 2048 -ub 512 -t 8 -tb 8 --parallel 1 --jinja
```

Model-specific flags:

- Gemma 12B uses `-ngl 99`, `-c 204800`, `--reasoning on`, `--reasoning-budget 8192`,
  and `--reasoning-budget-message "\n\nOK, I have enough to answer now.\n"`.
- Qwen 27B uses `-ngl 42`, `-c 131072`, `--reasoning on`, `--reasoning-effort medium`,
  `--reasoning-budget 8192`, and `--reasoning-budget-message "\n\nI have thought enough. Stop reasoning and write the final answer now.\n"`.
- Ornith 9B uses `-ngl 99`, `-c 122880`, `--reasoning on`, `--reasoning-budget 32768`,
  and `--mmproj models/ornith-9b/Ornith-1.5-9B-uncensored.mmproj-Q8_0.gguf` for vision.

The budget hand-off message is mandatory for Gemma and Qwen. If you omit the
message, budgeted runs return empty content. Ornith uses a 32768 budget and
finished the coding test below it.

## Configuration files

| File | Purpose |
|---|---|
| `tools/llama-profiles.json` | Model paths, ports, flags, idle timeout |
| `~/.config/opencode/opencode.jsonc` | `providers.local` block with the models |

The `llama-profiles.json` file contains a `home` field. The field points to the
directory with the binary files and model files.

Override settings with environment variables:

| Variable | Default |
|---|---|
| `LLAMA_HOME` | `home` in the profile file |
| `LLAMA_PROXY_PORT` | 8090 |
| `LLAMA_SERVER_PORT` | 8081 |
| `LLAMA_IDLE_SECONDS` | 900 |
| `LLAMA_START_TIMEOUT_SECONDS` | 300 |

## Measured on this machine

Hardware: GTX 1080 Ti (11 GB VRAM), Ryzen 7 2700 CPU, 24 GB RAM.

| Check | Result |
|---|---|
| Gemma-4-12B cold start to healthy | 14 s |
| Gemma-4-12B at 200k context (`-c 204800`) | 9750 MiB peak VRAM, fully in GPU memory |
| Gemma-4-12B generation speed | ~470 tok/s prefill, 22.6 tok/s decode |
| Qwen3.8-27B cold start to healthy | 13 s |
| Qwen3.8-27B at 128k context (`-ngl 42`) | 10774 MiB peak VRAM, partial offload |
| Qwen3.8-27B generation speed | ~151 tok/s prefill, 2.89 tok/s decode |
| Ornith-1.5-9B at 120k context (`-c 122880`) | 8600 MiB peak VRAM, fully in GPU memory |
| Ornith-1.5-9B generation speed | 200k depth 6.87 tok/s; live 120k agent 13.4 tok/s |
| Ornith-1.5-9B coding test | Working MP4 and MP3 downloader, independent verifier exit 0 |
| Model swap between models | under 25 s, one process at a time |
| Idle stop | child exits, VRAM returns to baseline |

Gemma-4-12B is the primary fast model. Qwen3.8-27B is the secondary deep reasoning model. Ornith-1.5-9B is the current coding model at 120k context.

## Qwen4-35B-A3B (evaluation)

Qwen4 needs the `bin/llama-b13019-mix` runtime. The `bin/llama-b11981` runtime
does not load Qwen4. Keep the engram file on the C: SSD.

Files: `models/qwen4-35b/<quant>/Qwen4-35B-A3B-...-00001-of-00002.gguf`. The
`-00002-of-00002.gguf` file is the shared 11.5GB engram. The three quant
folders share it by hardlink.

Required flags: `-lm mmap -lzm on -ot per_layer_token_embd=CPU`.

### Heretic build (uncensored)

`qwen4-heretic` is `OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF`,
quantised as `GSQ-RCO-IQ3_XXS`. The base weights are abliterated, so the model
refuses less and adds no new persona.

Source pinned to commit `a31d2884817f3a887bf3df014d9ac4106a287b18`.
Weights shard 1 sha256: `f2fdd94c127873cd47c515b8b8308128ded47bd54f48775e4516400815996891`.

The engram is byte-identical to the base Qwen4 engram, so the Heretic folder
hardlinks the existing `...-00002-of-00002.gguf` file. One engram serves every
quant of both models.

| Field | Value |
|---|---|
| Folder | `models/qwen4-heretic/IQ3_XXS/` |
| Profile | `qwen4-heretic` |
| Config | `-ncmoe 25`, otherwise the same flags as `qwen4-35b-quality` |
| State | `-ncmoe 25` is scaled from the IQ3 run and is **not measured yet** |

Integrity: the downloaded shard matches the publisher's LFS sha256 exactly, so
no bytes were appended. Architecture matches the base model: `qwen4exp`,
41 layers, 256 experts. The embedded chat template differs from the base model
by one hunk of 17 lines, all of it reasoning-tag placement. No injected text.

| Quant | Config | 200k prefill tok/s | 200k decode tok/s | Peak VRAM |
|:---|:---|---:|---:|---:|
| UD-IQ2_XXS | `-ncmoe 20` | 103.8 | 13.6 | 10622 MiB |
| UD-IQ3_XXS | `-ncmoe 28` | 78.4 | 11.1 | 10803 MiB |
| UD-IQ4_XS | `-ncmoe 30` | 65.3 | 10.8 | 10430 MiB |
| UD-IQ2_XXS | `-cmoe --moe-cache-mib 5600 --moe-cache-cpu-share 0` | 126.1 | 16.8 | 10108 MiB |

Test conditions: 199,982 prompt tokens, 64 generated tokens, MTP depth 2, KV
cache q4_0. IQ3 and IQ4 leave less than 1GB of free RAM. Close other
applications first.

The GPU-all row is the fastest measured config. All expert math runs on the
GPU. The host copy of the experts stays in RAM, and the card holds the hottest
5600 MiB of them. It gives 21.5% more prefill and 23.8% more decode than
`-ncmoe 20`, with 4.41 GiB of free RAM.

Use `serve-qwen4-gpu.ps1` to start this profile. Set 5000 MiB for daily work,
because 5600 MiB leaves only 1090 MiB of VRAM free.

`--moe-cache-mib auto` does not select a size. It needs `--fit on`, and the Qwen4
profile uses `-fit off`. Always give an explicit MiB value.

## Troubleshooting

| Symptom | Cause | Solution |
|---|---|---|
| Connection refused | Supervisor is not running | Run `.\scripts\llama-proxy-start.ps1`. |
| Unknown model error | Profile key differs from `modelID` | Match the identifiers in both configuration files. |
| Server exited during start | Incorrect flag or missing file | Inspect the file `logs/llama-server-<id>.log`. |
