<p align="center">
  <img src="panel/assets/panda.png" width="96" alt="PascalPanda panda logo">
</p>

<h1 align="center">PascalPanda</h1>

<p align="center">
  <b>A local LLM engine for Pascal GPUs.</b><br>
  One endpoint. Many models. The right backend for each model.
</p>

<p align="center">
  <a href="INSTALL.md"><img alt="Install" src="https://img.shields.io/badge/install-INSTALL.md-2ea44f"></a>
  <img alt="Platform" src="https://img.shields.io/badge/platform-Windows%2011-0078D4">
  <img alt="Node" src="https://img.shields.io/badge/node-%3E%3D18-339933">
  <img alt="Python" src="https://img.shields.io/badge/python-%3E%3D3.10-3776AB">
  <img alt="llama.cpp" src="https://img.shields.io/badge/llama.cpp-b12977-000000">
  <img alt="GPU" src="https://img.shields.io/badge/GPU-Pascal%20sm__61-76B900">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-blue">
</p>

---

## The result that started this

On a GTX 1080 Ti, the Vulkan build of llama.cpp decodes **5.06x faster than the
CUDA build** on ZAYA1.5-8B. CUDA decode is 11.84 tok/s. CPU-only decode is
12.52 tok/s.

| Model | CUDA tg | Vulkan tg | Decode gain | CUDA pp | Vulkan pp |
|---|---:|---:|---:|---:|---:|
| ZAYA1.5-8B | 11.84 | **59.89** | **5.06x** | 2,864 | 460 |
| Qwen4 35B-A3B IQ2 | 8.73 | **17.03** | **1.95x** | 315 | 141 |
| Inkling 2 Mini Q3 | 8.80 | **13.32** | **1.51x** | 268 | 93 |
| Gemma 4 12B Q4 | 25.59 | **31.37** | **1.23x** | 571 | 235 |
| Qwen3.8-27B IQ2 | 2.33 | **2.70** | **1.16x** | 182 | 48 |

`tg` is decode tokens per second. `pp` is prefill tokens per second. The figures
come from a 512-token prompt in `llama-bench`, so they compare backends, not
absolute speed at depth.

Three facts make this useful:

1. **Vulkan wins decode on every model tested.** The gain is largest on unusual
   architectures and smallest on plain dense models.
2. **CUDA wins prefill on every model tested**, by 2.2x to 6.2x.
3. **The build is not the cause.** The official CUDA build at the same commit as
   the Vulkan build gives 13.41 tok/s, against 14.01 for the custom build.

So the engine does not pick one backend. It picks per model and per workload.

The full lab notebook, with every failed tuning attempt and every raw number, is
in **[docs/vulkan-findings.md](docs/vulkan-findings.md)**.

## Claims and evidence

Every claim below comes from a run on the reference machine. The raw output is in
`logs/` on that machine and in the lab notebook.

| # | Claim | Evidence | Scope |
|---|---|---|---|
| 1 | Vulkan decodes 5.06x faster than CUDA on ZAYA1.5-8B | 59.89 against 11.84 tok/s, `llama-bench -p 512 -n 128` | One GTX 1080 Ti, Windows 11, b12977 |
| 2 | Vulkan decodes faster on all five models tested | 1.16x to 5.06x, same flags on both sides | Same |
| 3 | CUDA prefills 2.2x to 6.2x faster | pp512: 2,864 against 460 on ZAYA | Same |
| 4 | The custom CUDA build is not the cause | Official CUDA b12977 gives 13.41 tok/s, against 14.01 for the custom build | Same |
| 5 | CUDA decode is near CPU decode on ZAYA | CPU-only 12.52 tok/s, CUDA 14.01 tok/s | Custom build, `-ngl 0` |
| 6 | The full 131k window fits in 11 GB | q4_0 KV, peak 9,048 MiB, 5.07 GiB RAM free | ZAYA Q5_K_M |
| 7 | Vulkan q4_0 is the best ZAYA config at depth | 174 prefill, 28.81 decode, 130,893 tokens | Same |

### Not claimed

| Tempting claim | Why not |
|---|---|
| "Vulkan is faster on Pascal" | Five models on one card. Dense models gain the least. |
| "CUDA is broken" | The official build shows the same result. It is a tuning gap, not a fault. |
| "The cause is the FP16 rate" | That is a hypothesis. The changelog supports it. Nothing measures it. |
| "5x at every depth" | It is 2.1x at 120k on ZAYA. The 5x figure is short context. |
| "These are absolute speeds" | The table compares backends. Absolute speed depends on depth and quant. |

If you can reproduce or refute a claim, open an issue. See
[CONTRIBUTORS.md](CONTRIBUTORS.md).

The backend gap is reported upstream:
[llama.cpp#34604](https://github.com/ggml-org/llama.cpp/issues/34604).

## What it does

| Piece | Job |
|---|---|
| **Supervisor proxy** | Serves one OpenAI-compatible endpoint on `:8090`. Starts, swaps and stops `llama-server` on demand. |
| **Profiles** | One JSON file. Each model carries its own flags, context, VRAM budget and runtime binary. |
| **Panel** | A Tkinter window with a tray icon. Load, unload, watch speed and VRAM, copy the LAN key. |
| **Benchmarks** | Scripts that measure prefill, decode, VRAM and quality at depth. |

## How it works

```
client -> http://127.0.0.1:8090/v1 -> llama-autostart.mjs
                                            |
                  +-------------------------+-------------------------+
                  |                                                   |
        bin/llama-b13019-mix/                              bin/llama-vulkan/
        llama-server.exe  (CUDA)                           llama-server.exe  (Vulkan)
                  |                                                   |
                  +----------------- one model at a time --------------+
```

The proxy holds no weights. The first request for a model starts the server. A
request for a different model waits for the active request, then swaps. After
900 idle seconds the server stops and the VRAM returns.

Only one model is resident at a time. The card has 11 GB.

## Quick start

```powershell
git clone <this-repo> pascalpanda
cd pascalpanda
node tools/llama-autostart.mjs --check     # validate profiles and paths
.\serve.ps1                                 # start the proxy on :8090
curl.exe http://127.0.0.1:8090/v1/models
```

The proxy starts with no model loaded. Send a chat request and the model loads.

The complete setup, including the llama.cpp binaries and a model download, is in
**[INSTALL.md](INSTALL.md)**.

## Using it from an editor or agent

Point any OpenAI-compatible client at the proxy:

```powershell
$env:OPENAI_BASE_URL = "http://127.0.0.1:8090/v1"
$env:OPENAI_API_KEY  = "local"
$env:OPENAI_MODEL    = "gemma-4-12b"
```

The model ID is the profile key in `tools/llama-profiles.json`. The proxy answers
`GET /v1/models` without loading weights, so a client can list every profile.

For a second machine on the same LAN, press **Copy key** in the panel. The proxy
binds `0.0.0.0` and requires a bearer key for non-loopback clients.

## Profiles

| Profile | Model | Context | Notes |
|---|---|---:|---|
| `gemma-4-12b` | Gemma 4 12B Heretic Q4_K_M | 200k | Fast general model. Reasoning on. |
| `qwen4-35b` | Qwen4 35B-A3B IQ2_XXS | 200k | MoE. GPU expert cache. |
| `qwen4-35b-quality` | Qwen4 35B-A3B IQ3_XXS | 200k | Higher quality, expert layers split. |
| `qwen4-heretic` | Qwen4 35B-A3B Heretic IQ3_XXS | 200k | Uncensored build. |
| `zaya15-8b` | ZAYA1.5-8B Diffusion Q5_K_M | 131k | 5x decode on Vulkan. Best agent model on this card. |
| `qwen3.8-27b` | Qwen3.8-27B IQ2_M | 128k | Deep reasoning. |
| `inkling-2-mini` | Inkling 2 Mini Q3_K_XL | 32k | Looped MoE. |
| `ornith-9b` | Ornith 1.5 9B Q4_K_M | 120k | Vision, via `--mmproj`. |

## Choosing the backend

The panel has a **CUDA | VULKAN** toggle in the header. Pick the runtime first,
then pick the model. Every profile uses the selected runtime.

The choice is stored on the proxy and applies at the next model load. A model
that is already loaded keeps its runtime until you reload it.

| Runtime | When to pick it |
|---|---|
| **Vulkan** | Decode matters. Faster on all five models tested, up to 5.06x. |
| **CUDA** | Prefill matters. 2.2x to 6.2x faster on a cold long prompt. |

A profile can still pin its own binary with `"exe"`, but the shipped profiles do
not, so the toggle controls everything.

Each profile also carries `vramMiB`, so the panel can show the budget before a
swap.

## Benchmark scripts

| Script | Purpose |
|---|---|
| `tools/vulkan-vs-cuda.py` | Compare backends on every model on disk. |
| `tools/zaya-bench.py` | Measure prefill, decode and VRAM at a chosen depth. |
| `tools/mini-swe-bench.py` | Run the mini SWE coding suite. |
| `tools/leetcode-bench.py` | Run the LeetCode coding suite. |

Example:

```powershell
python tools/vulkan-vs-cuda.py --backends cuda_official,vulkan --out logs/vs.json
python tools/zaya-bench.py --name vk-131k --exe bin/llama-vulkan/llama-server.exe `
  --ctx 131072 --depth 130900 --kv q4_0 --out logs/zaya-vk-131k.json
```

Stop `llama-server` before you run a benchmark. Two processes cannot share the
card.

## Repository layout

```
panel/                     Tkinter panel, tray icon, theme, control client
tools/llama-autostart.mjs  Supervisor proxy
tools/llama-profiles.json  Model profiles
tools/*.py                 Benchmarks
scripts/                   Proxy start, stop, status, evaluation
docs/                      Lab notebooks and model notes
models/                    Model weights (not tracked)
bin/                       llama.cpp builds (not tracked)
logs/                      Run output (not tracked)
```

## Docs

| Document | Contents |
|---|---|
| [INSTALL.md](INSTALL.md) | Setup from a bare Windows machine. Written for agents. |
| [AGENTS.md](AGENTS.md) | Rules for an agent that works on this repository. |
| [CONTRIBUTORS.md](CONTRIBUTORS.md) | How to contribute, and what to measure. |
| [docs/vulkan-findings.md](docs/vulkan-findings.md) | The backend comparison, in full. |
| [docs/local-models.md](docs/local-models.md) | Model notes, flags and pinned commits. |
| [docs/model-matrix.md](docs/model-matrix.md) | Model, quant and context matrix. |
| [results.md](results.md) | Benchmark results, in order of run. |
| [panel/README.md](panel/README.md) | Panel usage and LAN access. |

## Requirements

- Windows 10 or 11.
- An NVIDIA GPU with 8 GB or more VRAM. The numbers here come from a GTX 1080 Ti.
- Node 18 or later. The proxy uses no npm packages.
- Python 3.10 or later for the panel and the benchmarks.
- About 15 GB of disk for one 12B model and the llama.cpp builds.

The engine is not tied to Pascal. It also runs on newer cards. The backend
choice is the part that is tuned for Pascal.

## Credits

- [llama.cpp](https://github.com/ggml-org/llama.cpp) does the inference.
- The panda icon is U+1F43C from [Twemoji](https://github.com/jdecked/twemoji),
  CC-BY 4.0. See [panel/assets/ATTRIBUTION.md](panel/assets/ATTRIBUTION.md).

## License

MIT. See [LICENSE](LICENSE).
