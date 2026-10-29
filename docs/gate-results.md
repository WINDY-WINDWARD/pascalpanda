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

Value of planar3 at 128k on this model: KV drops from 2.13 GiB to 1.47 GiB. 128k already fits at 10909 MiB, so the gain is headroom, not a new tier.
