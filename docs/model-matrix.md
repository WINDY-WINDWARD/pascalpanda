# Optimization matrix across local models

Hardware: NVIDIA GeForce GTX 1080 Ti (11 GiB VRAM), AMD Ryzen 7 2700, 24 GiB RAM.
Runtime: llama.cpp b11981 with CUDA support.

## Optimizations by model

| Optimization | Gemma-4-12B | Qwen3.8-27B Turbo FCFusion |
|---|---|---|
| GPU layers (`-ngl`) | `-ngl 99` (all 48 layers in VRAM) | `-ngl 42` (partial offload, 23 CPU layers) |
| Context length (`-c`) | 204800 (200k context) | 131072 (128k context) |
| Flash attention (`-fa on`) | Required | Required |
| KV cache quantization | `q4_0` (mandatory for 200k in VRAM) | `q4_0` (mandatory for 128k) |
| Reasoning budget message | Hand-off message required | Hand-off message required |
| Batch and micro-batch | `-b 2048 -ub 512` | `-b 2048 -ub 512` |
| Speculative decoding (MTP) | Not applicable | Disabled (slows decode from 2.89 to 0.82 tok/s) |
| Speculative decoding (n-gram) | Disabled (slows decode from 22.57 to 19.37 tok/s) | Disabled (slows decode to 1.07 tok/s) |

## Measured throughput and memory

| Model | Size | Context | Offload | Peak VRAM | Prefill | Decode |
|---|---|---|---|---|---|---|
| Gemma-4-12B Q4_K_M | 6.87 GiB | 204800 (200k) | Full (`-ngl 99`) | 9750 MiB | 470 tok/s | 22.57 tok/s |
| Qwen3.8-27B IQ2_M | 11.29 GiB | 131072 (128k) | Partial (`-ngl 42`) | 10774 MiB | 151 tok/s | 2.89 tok/s |

## Why speculative decoding regressed performance

1. The Qwen model contains an MTP head. It achieved a 76% draft acceptance rate.
   However, verifying draft tokens through the 23 CPU-resident layers was slow.
   Generation speed dropped from 2.89 tok/s to 0.82 tok/s.
2. N-gram cache speculative decoding added verification overhead on both models.
   Generation speed on Gemma dropped from 22.57 tok/s to 19.37 tok/s.
3. Speculative decoding remains disabled for both models on this hardware.

## Qwen layer offload boundaries

The Qwen model size (11.29 GiB) exceeds total GPU memory (11.0 GiB).

| Configuration | Prefill | Decode | VRAM | Behavior |
|---|---|---|---|---|
| `-c 131072 -ngl 37` | 140 tok/s | 2.03 tok/s | 10500 MiB | CPU layers limit throughput |
| **`-c 131072 -ngl 42`** | **151 tok/s** | **2.89 tok/s** | **10774 MiB** | **Optimal stable allocation** |
| `-c 131072 -ngl 44` | 129 tok/s | 1.06 tok/s | 10973 MiB | Windows WDDM paging starts |
| `-c 32768 -ngl 47` | 173 tok/s | 3.13 tok/s | 9610 MiB | Unused VRAM headroom |
| `-c 32768 -ngl 53` | 196 tok/s | 4.25 tok/s | 10512 MiB | Higher decode, small context |
| `-c 32768 -ngl 57` | 63 tok/s | 5.12 tok/s | 10863 MiB | Prefill collapses from paging |

Setting `-ngl 42` avoids GPU shared memory paging and preserves the 128k context window.

## Reasoning budget configuration

When reasoning budget limits apply without a budget hand-off message, the model terminates
thought generation and returns an empty `content` field.

Apply the hand-off message parameter to resolve this issue:

```
--reasoning on
--reasoning-budget <tokens>
--reasoning-budget-message "\n\nOK, I have enough to answer now.\n"
```

The message notifies the model when the token budget expires. The model then generates
the final answer in the `content` field.
