# Qwen3.8-27B Serving and Benchmark Results

## Environment
- OS: Windows 11 Pro 64-bit
- Shell: Windows PowerShell 5.1
- CPU: AMD Ryzen 7 2700 (8 Cores, 16 Threads)
- RAM: 24 GB DDR4
- GPU: NVIDIA GeForce GTX 1080 Ti (11 GB VRAM, sm_61)
- Llama.cpp Binary: `bin\llama-b11981\llama-server.exe` (CUDA 12.4 build)
- Serving Engine: `llama-server` with `--jinja`, flash attention (`-fa on`), `--parallel 1`

## Configurations Tested
- Model: `Qwen3.8-27B-UD-IQ2_XXS.gguf`
- Context Window (`-c`): 131072
- GPU Offload Layers (`-ngl`): 99
- KV Cache Quantization: `--cache-type-k q4_0 --cache-type-v q4_0`
- Batch / UBatch: `-b 2048 -ub 512`
- Threads: `-t 8 -tb 8`
- Speculative Decoding: `--spec-type draft-mtp --spec-draft-n-max 2` (MtP switch enabled)
- Environment Variables: `GGML_CUDA_GRAPH_OPT=1`, `CUDA_MODULE_LOADING=LAZY`

## Measured Matrix (Depth x Prompt/Decode Throughput)
Prompt length estimation rule: ~4 English characters per token (`characters / 4`).
Evaluation endpoint: `/completion` (`cache_prompt: false`, `temperature: 0`, `n_predict: 200`).
Throughput timings are extracted directly from the engine's `timings.prompt_per_second` and `timings.predicted_per_second`.

| Target Depth | Prompt Tokens (Actual) | Prompt Throughput (tok/s) | Decode Throughput (tok/s) | Decode Tokens |
|:---|:---|:---|:---|:---|
| 1,024 | TBD | TBD | TBD | 200 |
| 8,192 | TBD | TBD | TBD | 200 |
| 32,768 | TBD | TBD | TBD | 200 |
| 110,000 | TBD | TBD | TBD | 200 |

## VRAM Usage
- GPU Baseline VRAM Used: TBD MB
- Active Model Weights VRAM: TBD MB
- Peak Inference VRAM (at 110k context): TBD MB
- Host RAM Spill / Dedicated Limit: 11264 MB Dedicated VRAM (Host RAM spill checked via nvidia-smi / Task Manager)

## Gate A/B Verdicts
- **Gate A (Context Capacity & Stability)**
  - Acceptance Criterion: Context allocated = 131072 without OOM or crash.
  - Acceptance Criterion: No host memory spill (fits within 11 GB VRAM budget).
  - Status: PENDING RUN

- **Gate B (Throughput & Latency)**
  - Acceptance Criterion: Prefill throughput >= 150 tok/s at 32k depth.
  - Acceptance Criterion: Decode throughput >= 10 tok/s at >= 110k depth over 200 generated tokens.
  - Status: PENDING RUN

## Decision
- Deployment Decision: PENDING MEASUREMENT
- Notes / Recommendations: Execute `serve-qwen38.ps1` followed by `bench-qwen38.ps1` once model weights and binary unzipping are complete.

### Benchmark Run: 20261029-172340 (Depths=[110000], GenTokens=200, Runs=1, ModelCtx=131072)

| Target Depth | Run | Prompt Tokens | Prompt tok/s | Decode tok/s | VRAM (MB) |
|:---|:---|:---|:---|:---|:---|
| 110000 | 1 | 97129 | 41.50 | 3.22 | 10928 |


## Mini SWE Bench (5 coding tasks, hidden tests, one trial)

Full method and limits: `docs/mini-swe-results.md`.
Harness: `tools/mini-swe-bench.py`. Summary: `tools/mini-swe-summary.py`.

| Rank | Model | Pass | Steps | Wall s | Decode tok/s |
|:---|:---|:---|:---|:---|:---|
| 1 | gemma-4-12b (Q4_K_M) | 5/5 | 11 | 70 | 26.1 |
| 2 | gemma-e2b (Q4_K_M) | 3/5 | 16 | 203 | 46.7 |
| 3 | inkling-2-mini (UD-Q3_K_XL) | 3/5 | 30 | 427 | 10.5 |
| 4 | qwen3.8-27b (IQ2_M) | 3/5 | 21 | 553 | 3.0 |
| 5 | ornith-9b (Q4_K_M) | 2/5 | 30 | 131 | 37.4 |
| 6 | qwen3.8-4b (Q4_K_M) | 1/5 | 17 | 125 | 52.3 |

Verdict: Gemma 4 12B Q4_K_M wins on quality and on time. Qwen3.8-27B at IQ2_M
loses to it on both, so the 2-bit quant is not worth its 3 tok/s decode.

### Benchmark Run: 20261211-181143 (Depths=[4096], GenTokens=64, Runs=1, ModelCtx=204800)

| Target Depth | Run | Prompt Tokens | Prompt tok/s | Decode tok/s | VRAM (MB) |
|:---|:---|:---|:---|:---|:---|
| 4096 | 1 | 3447 | 140.80 | 16.35 | 10691 |


### Benchmark Run: 20261211-181222 (Depths=[200000], GenTokens=64, Runs=1, ModelCtx=204800)

| Target Depth | Run | Prompt Tokens | Prompt tok/s | Decode tok/s | VRAM (MB) |
|:---|:---|:---|:---|:---|:---|
| 200000 | 1 | 177305 | 108.24 | 10.87 | 10642 |

The run above reached 177,305 prompt tokens, not 200,000. The exact-depth runs
below replace it.

### Qwen4-35B-A3B at 200k depth (2026-12-11)

Runtime: `bin/llama-b13019-mix` (CUDA 12 legacy, sm_61). Each run uses a fresh
server, one 64-token generation, and a cold prefill of the full depth.

Flags: `-ngl 99 -c 204800 -fa on -ub 128 -b 2048 -ctk q4_0 -ctv q4_0`
`-lm mmap -lzm on -ot per_layer_token_embd=CPU -t 8 -tb 8`
`--spec-type draft-mtp --spec-draft-n-max 2`.

| Quant | Config | Prompt Tokens | Prefill tok/s | Decode tok/s | MTP accept | Peak VRAM (MB) | Min free RAM |
|:---|:---|---:|---:|---:|---:|---:|---:|
| UD-IQ2_XXS | `-ncmoe 20` | 199982 | 103.78 | 13.57 | 37/50 | 10622 | 4.95 GiB |
| UD-IQ3_XXS | `-ncmoe 28` | 199982 | 78.41 | 11.15 | 37/51 | 10803 | 0.89 GiB |
| UD-IQ4_XS | `-ncmoe 30` | 199982 | 65.27 | 10.82 | 35/55 | 10430 | 0.17 GiB |
| UD-IQ2_XXS | `-cmoe --moe-cache-mib 5600 --moe-cache-cpu-share 0` | 199982 | 126.10 | 16.80 | 35/54 | 10108 | 4.41 GiB |

All four fit in 11GB VRAM plus 24GB RAM. IQ3 and IQ4 leave less than 1GB of
free RAM, so close other applications before use. Source JSON:
`logs/qwen4-<quant>-200k.json`, `logs/qwen4-IQ2-gpuall-cache5600-200k.json`.

The GPU-all row is the fastest 200k config measured on this card. All expert
math runs on the GPU. The host copy of the experts stays in RAM, and the card
holds the hottest 5600 MiB. Against `-ncmoe 20` it is 21.5% faster on prefill
and 23.8% faster on decode. The MTP accept rate is lower (35/54 against 37/50),
so the gain comes from GPU compute, not from speculation.

Cache size note: 5600 MiB leaves only 1090 MiB of VRAM free at load. That is
too tight for other windows on the desktop. Use 5000 MiB for daily work.

