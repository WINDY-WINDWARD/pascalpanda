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

