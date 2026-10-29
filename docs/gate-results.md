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
