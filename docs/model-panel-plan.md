# Model panel — implementation plan

Status tracker for the local model control panel and the Qwen4 serving switch.

Worktree: `.worktrees/panel` on branch `feat/model-panel`.
The proxy keeps `home` pointed at the primary checkout, so `bin/` and `models/`
still resolve while this worktree holds only code.

## Goal

One place to see what model is loaded, swap it, and stop the server, with live
speed and memory numbers. The desktop app is Tkinter so it costs about 40 MB.
External devices use only the OpenAI-compatible endpoint with a key.

## Decisions already made

| Topic | Decision |
|---|---|
| Runtime | `bin/llama-b13019-mix` (only build that loads Qwen4 and still runs the others) |
| Default model | `UD-IQ2_XXS`, `-cmoe --moe-cache-mib 5000`, 204800 context |
| Quality model | `UD-IQ3_XXS`, `-ncmoe 28`, 204800 context |
| Panel shell | Tkinter + pystray + Pillow. Not Electron |
| Panel RAM | about 40 MB |
| Exposed port | 8090 only, `/v1/*` needs a Bearer key from non-loopback |
| Control routes | loopback only |
| Key file | `~/.config/llama-panel/llama.key`, outside the repo |
| Metrics source | llama-server `/metrics`, verified on this build |
| Compaction | OpenCode `buffer: 40%`. Hermes `threshold_tokens: 122880` |

## Progress

### Step 1 — serving profiles and harness configs
- [x] `tools/llama-profiles.json`: server exe to `b13019-mix`
- [x] `tools/llama-profiles.json`: add `-fit off` and `--metrics` to `commonArgs`
- [x] `tools/llama-profiles.json`: add `proxy.bindHost`
- [x] `tools/llama-profiles.json`: add `qwen4-35b` profile
- [x] `tools/llama-profiles.json`: add `qwen4-35b-quality` profile
- [x] OpenCode: add `qwen4-35b` model
- [x] OpenCode: add `compaction` block
- [x] Hermes: add `local-llama` custom provider
- [x] Hermes: set `threshold_tokens: 122880`
- [x] Verify: proxy starts and loads Qwen4 (15.11 tok/s decode, MTP 4/4)

### Step 2 — proxy control and auth
- [x] `GET /control/state` — state, model, child pid, uptime, metrics, gpu
- [x] `POST /control/load` — preload a model
- [x] `POST /control/unload` — stop the child, keep the proxy
- [x] `GET /control/log` — tail the current child log
- [x] `GET /control/gpu` — nvidia-smi sample
- [x] `GET /control/key` — key and its file, loopback only
- [x] `/v1/*` Bearer auth for non-loopback callers
- [x] Loopback guard on `/control/*`, `/health`, `/shutdown`
- [x] Parse `/metrics` into a metrics object
- [x] Verify: 401 without a key, 401 with a wrong key, 200 with the right key, 403 for remote control

### Step 3 — panel core
- [x] `panel/theme.py` — tokens, DPI scale, font resolution
- [x] `panel/draw.py` — Pillow asset renderer and cache
- [x] `panel/control.py` — proxy client, supervision, psutil memory
- [x] `panel/app.py` — window, canvas rack, readout strip, sparkline, log
- [x] Verify: window renders, six model rows, log fills, memory bars move

### Step 4 — tray and polish
- [x] `panel/tray.py` — pystray icon and the thread-safe queue
- [x] Close hides to tray, Quit exits fully
- [x] Single-instance lock
- [x] Confirm before unloading a model with requests in flight
- [x] Proxy crash recovery banner (the panel restarts it within one poll)
- [ ] Firewall banner when the LAN bind is blocked (Windows shows its own dialog)
- [x] Verify: close, restore, quit, restart (close hides, restore works, proxy restarts in 2 s)

### Verified limitations

- The tray icon itself cannot be captured by a screenshot test. pystray starts
  without an error and the menu actions post to the panel queue.
- `pystray` runs its own message loop, so it is loaded after the window exists.

### Step 5 — handoff
- [x] `panel/run.cmd` launcher with `pythonw`
- [ ] Merge to `main` after review
- [ ] Report worktree path, branch, and uncommitted files

## Verification log

| Check | Result |
|---|---|
| Proxy loads `qwen4-35b` from the new profile | pass, 15.11 tok/s decode, MTP 4/4 |
| `/control/state` returns gpu, metrics, profiles | pass |
| `/control/load` returns `{"ok":true}` | pass |
| LAN `/v1/models` without a key | 401 |
| LAN `/v1/models` with a wrong key | 401 |
| LAN `/v1/models` with the right key | 200 |
| LAN `/control/state` | 403 |
| Panel window renders | pass, reviewed by screenshot |
| Log panel fills from `/control/log` | pass |
| Live decode shows after a chat | 17.5 tok/s, prefill 39.5, MTP 42/71 |
| Throughput survives an idle gap | pass, shown muted as the last value |
| A request without `model` keeps the loaded model | fixed, no surprise swap |

## Metric map

Verified against `b13019-mix`:

| Metric | Display |
|---|---|
| `predicted_tokens_seconds` | decode tok/s |
| `prompt_tokens_seconds` | prefill tok/s |
| `prompt_tokens_total` | prompt tokens |
| `prompt_tokens_cached_total` | prompt tokens reused from cache |
| `n_tokens_max` | largest sequence, so context used |
| `spec_decode_num_accepted_tokens_total` | MTP numerator |
| `spec_decode_num_draft_tokens_total` | MTP denominator |

Derived: cache hit percentage, MTP accept percentage, context used against the
configured window.

This build has no KV-cache metric. Context used comes from `n_tokens_max` and
is labelled that way.

## Icon

`panel/assets/panda.png` is the Twemoji panda (U+1F43C), CC-BY 4.0. It is the
window icon, the tray icon and the mark beside the title. Attribution is in
`panel/assets/ATTRIBUTION.md`.

## Design tokens
| Token | Value |
|---|---|
| Surface | `#17181A` |
| Recessed | `#1F2124` |
| Rule | `#2C2F33` |
| Text | `#E8E6E1` |
| Muted | `#8B8F96` |
| Live amber | `#E8A33D` |
| Fault | `#D9584B` |

Concentric radii 16 / 12 / 8. Press scale 0.96. One moving element: the 60 s
decode sparkline. The load beam is a quiet 2px line.

## Out of scope

- Rewriting the Node proxy in Python
- Any new benchmark run
- HTTPS on the LAN
- Packaged exe
