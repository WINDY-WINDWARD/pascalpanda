# Local models in OpenCode

OpenCode talks to one local endpoint. A supervisor process starts and stops
`llama-server` on demand.

```
OpenCode -> http://127.0.0.1:8090/v1 -> llama-autostart.mjs -> llama-server 127.0.0.1:8081
```

OpenCode and the supervisor start independently. Any start order works.

## Models

| OpenCode ID | File | VRAM at 128k | Reasoning |
|---|---|---|---|
| `local/crow-9b` | `Crownelius/Crow-9B-HERETIC-4.6/Qwen3.5-9B-heretic-v2.Q4_K_M.gguf` | 7914 MiB | high (default) |
| `local/qwen3.8-27b` | `models/Qwen3.8-27B-UD-IQ2_XXS.gguf` | 10909 MiB | medium (default) |
| `local/gemma-4-e4b` | `lmstudio-community/gemma-4-E4B-it-GGUF/gemma-4-E4B-it-Q4_K_M.gguf` | 5335 MiB | none |

Only one model is loaded at a time. The GPU has 11 GB, so a swap is required.
A request for a second model waits for the active request, then swaps.

## Commands

```powershell
.\scripts\llama-proxy-start.ps1     # start the supervisor, no model
.\scripts\llama-proxy-status.ps1    # port, state, model, child pid, VRAM
.\scripts\llama-proxy-stop.ps1      # stop the model and the supervisor
.\oc.ps1                            # start supervisor if needed, run opencode, stop on exit
```

`oc.ps1` stops the supervisor only when it started it. If the supervisor was
already running, `oc.ps1` leaves it running.

## Lifecycle

1. The supervisor listens on port 8090 and holds no model.
2. A request names a model. If that model is not loaded, the supervisor stops the
   current one and waits for VRAM to drop.
3. The supervisor starts `llama-server` with the profile flags.
4. It waits for `/health`, then forwards the request and streams the reply.
5. After 900 s with no active request, it stops `llama-server`. The supervisor
   stays up.

`GET /v1/models` is answered from the profile list. Opening `/models` in
OpenCode does not load weights.

## Server flags

All profiles:

```
-c 131072 -ngl 99 -fa on --cache-type-k q4_0 --cache-type-v q4_0
-b 2048 -ub 512 -t 8 -tb 8 --parallel 1 --jinja
```

Qwen profiles add:

```
--reasoning on --reasoning-effort <level> --reasoning-budget 2048
--reasoning-budget-message "I have thought enough. Stop reasoning and write the final answer now."
```

The budget message is required. Without it, a budgeted run returns empty
`content`.

Gemma has no thinking mode and gets no reasoning flags.

## Configuration files

| File | Purpose |
|---|---|
| `tools/llama-profiles.json` | Model paths, ports, flags, idle timeout |
| `~/.config/opencode/opencode.jsonc` | `providers.local` block with the three models |

`llama-profiles.json` has a `home` field. It points at the checkout that holds
`bin/` and the model files, so the supervisor also works from a git worktree.

Override with environment variables:

| Variable | Default |
|---|---|
| `LLAMA_HOME` | `home` in the profile file |
| `LLAMA_PROXY_PORT` | 8090 |
| `LLAMA_SERVER_PORT` | 8081 |
| `LLAMA_IDLE_SECONDS` | 900 |
| `LLAMA_START_TIMEOUT_SECONDS` | 240 |

## Measured on this machine

GTX 1080 Ti, 11 GB, Ryzen 7 2700. OpenCode 2.2.2.

| Check | Result |
|---|---|
| Crow-9B cold start to first answer | 8.8 s |
| Crow-9B OpenCode turn (8,238 prompt tokens) | 17 s, 753 tok/s prefill, 30 tok/s decode |
| Qwen3.8-27B 4,777-token prompt | 145 s, 45.6 tok/s prefill, 7.2 tok/s decode |
| Qwen3.8-27B OpenCode turn (8,243 prompt tokens) | 528 s |
| Gemma-4-E4B cold start to first answer | 17 s |
| Model swap 27B to Crow | under 20 s, one process at a time |
| Idle stop (tested at 5 s) | child exits, VRAM returns to about 930 MiB |
| `oc.ps1` with the proxy already running | proxy survives OpenCode exit |
| `oc.ps1` with no proxy | proxy starts, then stops on exit |

The 27B is the slow path. Use Crow-9B for interactive work.

## Add a model

1. Add an entry to `tools/llama-profiles.json` with `file`, `context`, and `args`.
2. Add a matching model to `providers.local.models` in `opencode.jsonc` with
   `modelID` equal to the profile key.
3. Run `node tools/llama-autostart.mjs --check` to confirm the paths.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `connection refused` on a local model | Supervisor not running | `.\scripts\llama-proxy-start.ps1` |
| `unknown model` in the reply | Profile key and `modelID` differ | Make them equal |
| `llama-server exited during startup` | Bad flag or missing file | Read `logs/llama-server-<id>.log` |
| Swap takes a long time | VRAM not released yet | Wait. The supervisor polls `nvidia-smi` |
| Model loads on every turn | Idle timeout too short for your workflow | Raise `idleSeconds` |

Logs:

- `logs/llama-proxy.out.log`
- `logs/llama-proxy.err.log`
- `logs/llama-server-<model>.log`
