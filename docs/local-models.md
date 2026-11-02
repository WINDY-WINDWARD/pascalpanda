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
| `local/gemma-4-12b` | `culturerevolt/gemma-4-12b-heretic-abliterated-GGUF/gemma-4-12b-heretic-Q4_K_M.gguf` | 204800 (200k) | 9750 MiB | on (budget 2048) |
| `local/qwen3.8-27b` | `DavidAU/Qwen3.8-27B-TURBO-.../Qwen3.8-27B-TurboFCFusion-...-IQ2_M.gguf` | 131072 (128k) | 10774 MiB | medium (budget 1024) |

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

- Gemma 12B uses `-ngl 99`, `-c 204800`, `--reasoning on`, `--reasoning-budget 2048`,
  and `--reasoning-budget-message "\n\nOK, I have enough to answer now.\n"`.
- Qwen 27B uses `-ngl 42`, `-c 131072`, `--reasoning on`, `--reasoning-effort medium`,
  `--reasoning-budget 1024`, and `--reasoning-budget-message "\n\nI have thought enough. Stop reasoning and write the final answer now.\n"`.

The budget hand-off message is mandatory. If you omit the message, budgeted runs
return empty content.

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
| Model swap between models | under 25 s, one process at a time |
| Idle stop | child exits, VRAM returns to baseline |

Gemma-4-12B is the primary fast model. Qwen3.8-27B is the secondary deep reasoning model.

## Troubleshooting

| Symptom | Cause | Solution |
|---|---|---|
| Connection refused | Supervisor is not running | Run `.\scripts\llama-proxy-start.ps1`. |
| Unknown model error | Profile key differs from `modelID` | Match the identifiers in both configuration files. |
| Server exited during start | Incorrect flag or missing file | Inspect the file `logs/llama-server-<id>.log`. |
