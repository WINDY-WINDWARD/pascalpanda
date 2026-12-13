# Vulkan vs CUDA on Pascal: five models, one rule

Lab notebook for a backend comparison on a GTX 1080 Ti. It records every
configuration that was tried, the numbers measured, and the one result that
changes how this machine should run local models.

Date: 13 December 2026.

## Headline

On this card, llama.cpp's Vulkan backend decodes faster than CUDA on all five
models tested, from 1.16x on dense Qwen3.8 to **5.06x** on ZAYA1.5-8B.

On ZAYA, CUDA decode is 11.84 tok/s. CPU-only decode is 12.52 tok/s. The CUDA
path buys nothing over the CPU on that model.

Vulkan loses prefill everywhere, by 2.2x to 6.2x. So the rule is per workload:

> Vulkan for decode. CUDA for prefill.

The ZAYA figure was confirmed against the official CUDA build at the same commit
as the Vulkan build, so a custom build is not the cause.

## Hardware

| Item | Value |
|---|---|
| GPU | GTX 1080 Ti, 11,264 MiB, sm_61 (Pascal, no tensor cores) |
| CPU | Ryzen 7 2700, 8C/16T, Zen+ |
| RAM | 24 GB DDR4-3000, dual channel |
| Link | PCIe 3.0 x16, about 12 GB/s measured |
| OS | Windows 11 |
| CUDA build | `bin/llama-b13019-mix` (CUDA 12.8, sm 50-61) |
| Vulkan build | `bin/llama-vulkan` (b12977, ggml-vulkan) |

## Model

`Zyphra/ZAYA1.5-8B-Diffusion`, quant `Q5_K_M`, from
`Zyphra/ZAYA1.5-8B-Diffusion-GGUF` at commit `6f93f2b4b308c3337f4b2bd29a1c5627e3115c6a`.

| Property | Value |
|---|---|
| File | 6,478,222,432 bytes, sha256 `0ecfcf02…a267` (verified) |
| Params | 8.84B total, 1.29B active (0.75B excluding embedding) |
| Layers | 40, each: grouped conv attention + SSM conv + top-1 of 16 experts |
| Context | 131,072 |
| KV | 40 KiB/token bf16, 2 KV heads at 128 dim |
| Active weight bytes/token | about 1.03 GiB at Q5_K |

The layer is unusual. From the GGUF header:

```
cca_conv_grp.weight (128, 128, 10, 2)   grouped convolution, kernel 10
ssm_conv1d.weight   (2, 1280)           state-space conv
ffn_gate_up_exps    (2048, 4096, 16)    16 experts
ffn_down_exps       (2048, 2048, 16)
```

## What was measured

### Context fit

| Config | Result |
|---|---|
| Q5_K_M, `-c 131072`, `-ctk/-ctv q8_0` | Loads. 10,542 MiB used, 566 MiB free |
| Q5_K_M, full 130,893-token prompt | Works. Peak 10,527 MiB |
| Q6_K (7.4 GB) at 131k | Not downloaded. Arithmetic says 10.38 GiB with q8_0 KV, too tight |

The full 131k window fits on the 11 GB card with q8_0 KV. That was the first
surprise.

### CUDA numbers

Server measurements, `-ngl 99 -fa on -ub 512 -b 2048 -t 8 -tb 8`, q8_0 KV.

| Depth | Prefill tok/s | Decode tok/s | Peak VRAM |
|---:|---:|---:|---:|
| 8,003 | 1,636 | 12.60 | 10,471 |
| 119,995 | 373 | 12.32 | 10,548 |
| 130,893 | 336 | 12.87 | 10,527 |

llama-bench, `-p 512 -n 128 -r 3`:

| Variant | pp512 | tg128 |
|---|---:|---:|
| baseline, fa 1, t8 | 3,128 | **14.01** |
| fa 0 | 3,095 | 13.08 |
| t16 | 3,086 | 13.34 |
| `GGML_CUDA_FORCE_MMQ=1` | 3,119 | 13.26 |
| `GGML_CUDA_DISABLE_FUSION=1` | 2,774 | 11.63 |
| `-ngl 0` (CPU only, t8) | — | 12.52 |
| tg64 @ d120000, q8_0 | — | 12.39 |
| tg64 @ d120000, q4_0 | — | 12.33 |

Two facts stand out.

1. **CPU-only is almost as fast as the GPU.** 12.52 against 14.01. The card buys
   about 12 percent on this model.
2. **Context does not matter.** 12.6 at 8k, 12.3 at 120k. Decode is not
   bandwidth-bound and not attention-bound. It is per-layer latency.

A 0.75B-active model reading 1.03 GiB per token at 484 GB/s should reach roughly
470 tok/s. It reaches 14. That is 3 percent of the arithmetic peak and 3 percent
of the bandwidth ceiling.

### The Vulkan result

Same model, same flags, `bin/llama-vulkan/llama-bench.exe`:

| Depth | CUDA decode | Vulkan decode | Gain |
|---|---:|---:|---:|
| 0 (tg128) | 14.01 | **64.31** | **4.6x** |
| 120,000 (tg64), q8_0 | 12.39 | **26.41** | **2.1x** |
| 120,000 (tg64), q4_0 | 12.33 | **29.76** | **2.4x** |

Vulkan loses on prefill:

| Depth | CUDA prefill | Vulkan prefill |
|---|---:|---:|
| 512 tokens | 3,128 | 457 |
| 512 tokens at d120000 | — | 111 |

Server at the full window, Vulkan:

| KV | Depth | Prefill tok/s | Decode tok/s | Peak VRAM | Min free RAM |
|---|---:|---:|---:|---:|---:|
| q8_0 | 130,893 | 160 | 25.37 | 10,604 MiB | 2.69 GiB |
| **q4_0** | **130,893** | **174** | **28.81** | **9,048 MiB** | **5.07 GiB** |

q4_0 KV is better on every axis here: more prefill, more decode, 1.5 GiB less
VRAM, and 2.4 GiB more free RAM. Use q4_0.

### Control test: the build is not the cause

The first comparison was unfair: the CUDA binary was a custom `cuda12-legacy`
mix build, the Vulkan binary an official release. A reader could say the mix
build was the problem.

The official CUDA build at the same commit as the Vulkan build (b12977) was
downloaded and tested:

| Backend | Build | pp512 | tg128 |
|---|---|---:|---:|
| CUDA, custom mix | b13019-mix | 3,128 | 14.01 |
| **CUDA, official** | **b12977** | **2,757** | **13.41** |
| Vulkan, official | b12977 | 457 | **64.31** |

Official CUDA is 13.41 against the mix build's 14.01, so the custom build was
not hiding a fast path. The gap is real and it is the backend, not the build.

Ubatch sweep on Vulkan, `-p 512 -n 64`:

| ub | pp512 | tg64 |
|---:|---:|---:|
| 256 | 280 | 61.05 |
| 512 | 451 | 61.08 |
| 1024 | 452 | 63.39 |
| 2048 | 441 | 59.66 |

Prefill plateaus at 512. More ubatch does not recover the CUDA prefill speed.

## Cross-model sweep

Same flags on both backends, `-p 512 -n 128 -r 2`, official b12977 CUDA against
official b12977 Vulkan. Short context, no depth.

| Model | CUDA tg | Vulkan tg | Decode gain | CUDA pp | Vulkan pp | Prefill ratio |
|---|---:|---:|---:|---:|---:|---:|
| ZAYA1.5-8B | 11.84 | **59.89** | **5.06x** | 2,864 | 460 | 0.16x |
| Qwen4 IQ2 | 8.73 | **17.03** | **1.95x** | 315 | 141 | 0.45x |
| Inkling 2 Mini | 8.80 | **13.32** | **1.51x** | 268 | 93 | 0.35x |
| Gemma 4 12B | 25.59 | **31.37** | **1.23x** | 571 | 235 | 0.41x |
| Qwen3.8-27B | 2.33 | **2.70** | **1.16x** | 182 | 48 | 0.26x |

Two things to read from this.

1. **Vulkan wins decode on every model**, including dense Gemma. It is not a
   ZAYA-only effect.
2. **Vulkan loses prefill everywhere**, by 2.2x to 6.2x. That is the cost.

The decode gain tracks how unusual the architecture is:

| Architecture | Gain | Why |
|---|---:|---|
| ZAYA, conv + SSM | 5.06x | Every layer is a grouped conv and an SSM conv |
| Qwen4, MoE | 1.95x | Expert routing and gather |
| Inkling, looped MoE | 1.51x | Three passes over the same weights |
| Gemma 4, dense | 1.23x | Plain attention and FFN, CUDA is competent here |
| Qwen3.8, dense hybrid | 1.16x | Closest to plain dense |

The more the model leans on ops that CUDA's Pascal path handles badly, the bigger
Vulkan's win.

Absolute numbers in this table are for comparison only. They come from a
512-token prompt in `llama-bench`, not from the long-context runs, and the Qwen4
figure is lower than the 19.24 tok/s measured earlier at 8k depth in the server.
Use `results.md` for absolute Qwen4 numbers.

### Verdict

| Workload | Backend | Reason |
|---|---|---|
| ZAYA, any use | **Vulkan** | 5x decode, and its prefill is slow on both |
| Gemma 4 12B, interactive | **Vulkan** | 1.23x decode, and Gemma prompts are short |
| Qwen4, many short turns | **Vulkan** | 1.95x decode wins if the prefix is cached |
| Qwen4, one cold 200k prompt | **CUDA** | 2.2x faster prefill, and decode is only a few tokens |
| Qwen3.8-27B | **CUDA** | 1.16x decode is not worth 3.8x slower prefill |
| Inkling 2 Mini | **Vulkan** | 1.51x decode, no downside worth naming |

The rule: **Vulkan for decode, CUDA for prefill.** Pick per model and per
workload, not globally. The proxy now supports that through a per-profile `exe`
field.

## Why this happens

The CUDA path is not using the card. Three pieces of evidence:

1. CPU-only decode is within 12 percent of CUDA decode.
2. Changing KV type does not move CUDA decode (12.39 against 12.33), so it is not
   memory-bound.
3. Changing context does not move it either, so it is not attention-bound.

Two effects stack.

The first is general. Vulkan's mat-vec path is simply faster than CUDA's on this
card for every model tested, dense ones included. The gain is small on plain
attention (1.16x) and grows with every unusual op in the layer.

The second is ZAYA-specific. Its layer is a grouped convolution with kernel 10,
an SSM convolution, and top-1 MoE routing. The `zaya1` architecture landed
upstream on 18 November, and the CUDA kernels for it are new and tuned for newer
silicon.

Pascal also runs FP16 arithmetic at 1/64 of FP32. Any path that uses half
precision for these small ops loses badly on this card, while Vulkan shaders use
FP32.

The changelog supports this. Between the two builds:

| Backend | Work landed |
|---|---|
| Vulkan | `SSM_SCAN optimizations and coopmat2`, `improve CONV_2D/3D performance`, `kv rows for Flash Attention`, `hoist K-quant dequant in mul_mat_vecq` |
| CUDA | `optimize mmvq nwarps for Pascal DP4A` (one tweak) |

The Vulkan backend got exactly the three kernels this model needs. CUDA got one
Pascal tweak that made no measurable difference here.

### Fusion is ruled out

Issue #32229 reports that the CUDA mmvq fusion path costs 20 to 36 percent on
Pascal, and #30334 reports that the fusion check misses sm_61. That would have
been the obvious explanation, so it was tested:

| Setting | pp512 | tg128 |
|---|---:|---:|
| default | 2,864 | 11.84 |
| `GGML_CUDA_DISABLE_FUSION=1` | 2,774 | 11.63 |

The difference is inside the run-to-run spread. Fusion is not the cause of the
4x gap. Reported upstream as
[llama.cpp#34604](https://github.com/ggml-org/llama.cpp/issues/34604).

## The trade

At 131k context:

| | CUDA | Vulkan q4_0 |
|---|---:|---:|
| Cold prefill of 131k | 6.5 min | 12.5 min |
| Decode | 12.9 tok/s | 28.8 tok/s |
| Peak VRAM | 10,527 MiB | 9,048 MiB |
| Min free RAM | 8.9 GiB | 5.1 GiB |

A typical agent turn adds about 2k tokens and decodes about 500:

| Step | CUDA | Vulkan q4_0 |
|---|---:|---:|
| 2k prefill | 5.4 s | 11.5 s |
| 500 decode | 41 s | 17 s |
| **Total** | **46 s** | **29 s** |

Vulkan wins per turn. CUDA wins on a cold long prompt.

## Architecture coverage of the Vulkan build

All five architectures on disk are present in `bin/llama-vulkan/llama.dll`:

| Architecture | Model |
|---|---|
| `zaya1` | ZAYA1.5-8B |
| `qwen4exp` | Qwen4-35B-A3B and its Heretic build |
| `gemma4` | Gemma 4 12B |
| `qwen35` | Qwen3.8-27B |
| `inkling2_loop` | Inkling 2 Mini |

So one binary covers every model on disk. No second Vulkan download is needed.

## What is still open

| Question | Status |
|---|---|
| Does Vulkan hold its decode gain at long context on the other models? | Untested. Only ZAYA was measured at 130k |
| Is the gain the same on Linux or on newer drivers? | Untested. One Windows machine only |
| Does the Vulkan build beat CUDA on other Pascal cards? | Untested. One 1080 Ti only |
| Is the prefill gap a bug or a tuning limit? | Unknown. Prefill plateaus at ub 512 |
| Does a newer Vulkan build close the prefill gap? | Untested |

The Qwen4 200k depth test is the next one worth running. If Vulkan holds 1.95x
at depth, Qwen4 is a clear Vulkan model. If the gain shrinks to nothing, it stays
on CUDA for long prompts.

## Reproduce

```bash
# CUDA
bin/llama-b13019-mix/llama-bench.exe -m models/zaya15/Zaya1.5-8B-Diffusion-Q5_K_M.gguf \
  -ngl 99 -p 512 -n 128 -r 3 -fa 1 -t 8

# Vulkan
bin/llama-vulkan/llama-bench.exe -m models/zaya15/Zaya1.5-8B-Diffusion-Q5_K_M.gguf \
  -ngl 99 -p 512 -n 128 -r 3 -fa 1 -t 8

# Full window through the harness
python tools/zaya-bench.py --name vk-131k-q4 --exe bin/llama-vulkan/llama-server.exe \
  --ctx 131072 --depth 130900 --kv q4_0 --ub 512
```

## Source files

| File | Contents |
|---|---|
| `tools/zaya-bench.py` | Server harness with `--exe`, `--ctx`, `--depth`, `--kv`, `--load-only` |
| `tools/vulkan-vs-cuda.py` | Cross-model backend comparison |
| `logs/zaya-q5-8k-q8-ub512.json` | CUDA 8k |
| `logs/zaya-q5-131k-q8-ub512.json` | CUDA 120k |
| `logs/zaya-q5-131k-full.json` | CUDA 130.9k |
| `logs/zaya-vk-131k.json` | Vulkan 130.9k, q8_0 |
| `logs/zaya-vk-131k-q4.json` | Vulkan 130.9k, q4_0 (best config) |
| `logs/zaya-*.log` | Raw llama-server logs |
