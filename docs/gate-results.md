# Gate results — Qwen3.8-27B on GTX 1080 Ti (11 GB, sm_61)

Hardware: GTX 1080 Ti 11264 MiB, Ryzen 7 2700 (8C/16T), 24 GB DDR4-2933, Windows 11 26300, driver 582.78.
Runtime: llama.cpp b11981, official `win-cuda-12.4` build. `ggml-cuda.dll` contains 146 `sm_61` SASS entries.

## Toolchain facts

| Item | Result |
|---|---|
| CUDA build choice | CUDA 13 drops Pascal. Only the `cuda-12.4` asset is usable. |
| Flash attention | Mandatory. `-fa off` cannot create a context at 32k or 128k with q4_0 KV. |
| `-ngl` | Must be explicit (`99`). Omitting it triggers auto-fit, which misplaces layers and collapses decode. |

## Config matrix, 684-token prompt, `-c 8192`, `-ngl 99`

| KV type | FA | Decode tok/s | VRAM MiB |
|---|---|---|---|
| q4_0 | on | 14.81 | 8387 |
| f16 | on | 15.40 | 8751 |
| f16 | off | 14.97 | 9114 |

At short context the KV type costs almost nothing. FA costs nothing measurable.

## 128k context

| Config | Result |
|---|---|
| `-c 131072 -ngl 99 -fa on -ctk q4_0 -ctv q4_0` | Loads. 10909 MiB. Decode **11.48 tok/s** at 93% GPU util. Prefill 201-220 tok/s. |
| Same, without `-ngl` (auto-fit) | Loads at 10105 MiB, decode **1.33 tok/s**. Auto-fit misplacement. Do not use. |
| `-c 131072 -fa off` | Context creation fails. |

## Model files

| File | Bytes | Blocks | `nextn_predict_layers` | MTP |
|---|---|---|---|---|
| `Qwen3.8-27B-UD-IQ2_XXS.gguf` (Unsloth) | 7,266,070,528 | 64 | 0 | **absent** |
| `Qwen3.8-27B-Q2.5-XYZ-v2.gguf` (quimmedes) | 9,232,561,792 | 65 | 1 | present, 4 tensors |
| local `Qwen3.8-27B-Q4_K_M.gguf` (lmstudio-community) | 16.76 GB | 65 | 1 | present |

The Unsloth IQ2_XXS card implies an MTP head, but the file has none. Speculative decoding requires the XYZ or local file.

## RotorQuant fork findings

Fork: `jtrefon/llama.cpp-turboq-mtp`, HEAD `4efd34b` (2026-09-25), parent `Indras-Mirror/llama.cpp-turboq-mtp`.

| Claim | Reality |
|---|---|
| Base predates `qwen35` | False. `qwen35` and `qwen35_mtp` are present. MTP flag is `--spec-type mtp`. |
| Needs no patch | False. `fattn.cu:340-343` registers `FATTN_VEC_CASES_ALL_D(PLANAR3_0, PLANAR3_0)` and iso3/planar4/iso4, but `template-instances/` ships no planar or iso file. Link will fail. |
| Kernel support is absent | False. `fattn-planar-iso.cuh` provides `vec_dot_fattn_vec_KQ_planar3_0` and the V dequant, and `fattn-common.cuh:7` includes it. Only the instantiations are missing. |
| Suggested patch is sufficient | False. Deleting the registrations makes planar3/iso3 hit `GGML_ABORT("fatal error")`; the KV type becomes unusable. |
| Unblocking work | Add `fattn-vec-instance-planar3-planar3.cu` and `...iso3-iso3.cu` (D = 64, 128, 256) modelled on `fattn-vec-instance-q4_0-q4_0.cu`, register both in `ggml/src/ggml-cuda/CMakeLists.txt`, then build with `-DCMAKE_CUDA_ARCHITECTURES=61`. D=256 is mandatory: Qwen3.8 attention head_dim is 256. |

## Depth wall (the decisive measurement)

Decode cost grows linearly with resident context. Measured with q4_0 KV, `-c 131072`, `-ngl 99`, FA on:

| Tool | Depth (tokens) | Decode tok/s | s/token |
|---|---|---|---|
| b11981 mainline | 548 | 11.48 | 0.0871 |
| b11981 mainline | 1364 | 10.97 | 0.0912 |
| b11981 mainline | 97,129 | **3.22** | 0.3106 |
| fork 4efd34b | 1194 | 13.54 | 0.0738 |
| fork 4efd34b | 4764 | 11.92 | 0.0839 |

Slope: ~2.8-2.9 microseconds per second of token time per 1,000 tokens of depth, identical in both binaries. The fork has a 20% better constant (0.0738 vs 0.0912), no better slope.

At 97k depth the attention term is ~283 ms/token. Reconstructed as FLOPs: 16 full-attention layers x 24 heads x 256 head_dim x 97k x 2 (QK plus AV) = 38 GFLOP, executed at ~135 GFLOPS. That is 1.2% of the card's FP32 peak.

Not paging: `\GPU Adapter Memory(*)\Shared Usage` stays flat at ~465 MB during decode. The weights are resident.

## RotorQuant at runtime (fork binary, same model, depth 4764)

| KV type | Prefill tok/s | Decode tok/s |
|---|---|---|
| q4_0 | 215.5 | 11.92 |
| planar3_0 | 58.1 | **2.08** |
| q8_0 | 5.8 | 2.02 |

`planar3_0` runs but is 5.7x slower in decode. The 3-bit centroid lookup plus inverse Givens rotation per element costs more than the bytes it saves. `q8_0` at 128k needs 4.25 GiB of KV, overflows VRAM and lands KV in host memory, which explains its 2 tok/s. Neither is a candidate.

Value of planar3 at 128k on this model: KV drops from 2.13 GiB to 1.47 GiB. 128k already fits at 10909 MiB, so the gain is headroom, not a new tier.

## Recommended command (verified working)

Mainline b11981, IQ2_XXS, full 128k, no speculation:

```
bin\llama-b11981\llama-server.exe ^
  -m models\Qwen3.8-27B-UD-IQ2_XXS.gguf ^
  -c 131072 -ngl 99 -fa on ^
  --cache-type-k q4_0 --cache-type-v q4_0 ^
  -b 2048 -ub 512 -t 8 -tb 8 --parallel 1 --jinja ^
  --host 127.0.0.1 --port 8080
```

Rules learned the hard way:

- `-ngl 99` must be explicit. Omitting it lets auto-fit place layers badly, which drops decode from 11.5 to 1.3 tok/s.
- `-fa on` is not optional. Without it the context cannot be created with quantized KV.
- `-ub 512` keeps the compute buffer small enough to leave room for the 128k KV cache.
- Do not add `--spec-type` unless the GGUF carries `nextn_predict_layers = 1`.


## MTP is impossible at 128k on this card

Speculative decoding needs a GGUF that carries the `nextn` head. Audit of every file on disk:

| File | GiB | `nextn_predict_layers` | Fits at 128k |
|---|---|---|---|
| `Qwen3.8-27B-UD-IQ2_XXS` | 6.77 | 0 | yes |
| `Qwen3.8-27B-Q1Q-XYZ-v2` | 6.15 | 0 | yes |
| `Qwen3.8-27B-Q2.5-XYZ-v2` | 8.60 | 1 | no, needs ~2.3 GiB offload |
| `Qwen3.8-27B-Q4_K_M` (local) | 15.66 | 1 | no |

Full residency at 128k allows weights up to about 7.2 GiB. Every file with an MTP head is larger than that. Measured consequence of forcing the combination: `Q2.5 + MTP + -ngl 48` gave **1.04 tok/s**, with the log showing 4.78 s of draft generation for 29 drafts, because each drafted token re-walks the CPU-resident layers.

## Achievable decode at depth (q4_0 KV, 128k allocation, fork binary)

Fit from the measured line `t(d) = 0.0738 + 0.00283 * d/1000` seconds per token:

| Resident context | Decode tok/s |
|---|---|
| 548 | 13.9 |
| 8,192 | 10.4 |
| 16,384 | 8.4 |
| 32,768 | 6.1 |
| 65,536 | 3.9 |
| 97,129 | 3.2 (measured) |

## What would actually reach the goal

Target: 10 tok/s at 97k depth means 100 ms per token, of which ~74 ms is weight reading. Attention must therefore finish in ~26 ms. One token costs 38 GFLOP of attention at that depth, so the kernel must sustain ~1.5 TFLOPS.

The card proves it can: the same FA kernels reach 3.1 TFLOPS in prefill at batch 512. Batch-1 decode reaches 0.135 TFLOPS because each head has a single query and the sequence loop is serial inside one warp, with no split over the KV axis.

The work required is a split-KV flash-decoding kernel for sm_61 with D=256 and q4_0 K/V, plus the partial-softmax reduction. That is a kernel project, not a configuration change, and it is the only remaining path to the stated goal on this hardware.

# Split-KV progress log

## What was tried

| Attempt | Result |
|---|---|
| `ngram-mod` speculation (no MTP head needed) | **No effect.** Log shows `#gen drafts = 0`; decode 12.09 vs 11.92 baseline. Not applicable to this workload. |
| Enable llama.cpp's own stream-K in the vec path (`launch_fattn(..., stream_k=true)`) | **Slower.** 8.81 tok/s vs 11.92 at 4.8k, 9.51 vs 13.54 at 0.5k. The heuristic that disables it on Pascal is correct: the fixup cost outweighs the added parallelism at this occupancy. Reverted. |
| Purpose-built split-KV kernel (`splitk-lab/`) | **3.1x faster per layer, exact.** Details below. |

## The lab kernel

One CTA per (query head, split), KV range per split, online softmax, FP32 partials, log-sum-exp merge. 256 threads, one output dim per thread.

Correctness: max absolute error vs a double-precision CPU reference is 3e-7 across 8k / 32k / 97k and splits {4, 8, 16, 32}, including lengths not divisible by the split count.

| n_kv | Splits | Partial | Merge | TFLOPS | Read rate |
|---|---|---|---|---|---|
| 8192 | 16 | 0.542 ms | 0.012 ms | 0.363 | 102 GB/s |
| 32768 | 16 | 1.882 ms | 0.013 ms | 0.425 | 120 GB/s |
| 97000 | 32 | 5.627 ms | 0.020 ms | 0.422 | 119 GB/s |

Projection at 97k: 16 layers x 5.65 ms = 90 ms, plus 74 ms of weight reads = 164 ms/token = **6.1 tok/s**, versus 3.2 today.

## Why it is not yet 10 tok/s

Target needs 1.6 ms per layer (1.47 TFLOPS). The kernel is instruction-bound in the nibble dequant: each q4_0 value costs 4-5 instructions (byte load, nibble extract, half convert, FMA) to produce 2 FLOPs, capping efficiency near 12% of FP32 peak. Occupancy is not the limit (removing the launch-bounds cap changed 0.346 to 0.363), and bandwidth is not the limit (119 of 484 GB/s).

Next optimisations, in order of expected value:

1. `dp4a` int8 dot product for QK (sm_61 has it). Quantise q to int8 per head, unpack k nibbles to int8, 4 MACs per instruction. Halves the instruction cost of 50% of the work.
2. Vectorised nibble load: one `uint32` yields 8 values via `__byte_perm` instead of 8 byte loads.
3. 16-position tiles with shared-memory staging to halve sync frequency.

Expected ceiling after all three: 1.0-1.5 TFLOPS, which is 8-10 tok/s. The target sits on the line, not comfortably past it.
