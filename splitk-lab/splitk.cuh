#pragma once

#include <cuda_runtime.h>
#include <cstdint>

// q4_0 block: 32 values, one half scale, 16 bytes of nibbles.
// Matches ggml block_q4_0 exactly (18 bytes, 2-byte aligned).
struct block_q4_0_lab {
    uint16_t d;
    uint8_t  qs[16];
};

// One CTA per (query head, split). See docs/splitk-interface.md.
void splitk_partial_launch(const float        * q,
                           const void         * k_cache,
                           const void         * v_cache,
                           float2             * partial_stats,
                           float              * partial_acc,
                           int n_q_heads, int n_kv_heads, int D,
                           int n_kv, int n_splits,
                           cudaStream_t stream);

void splitk_merge_launch(const float2 * partial_stats,
                         const float  * partial_acc,
                         float        * out,
                         int n_q_heads, int D, int n_splits,
                         cudaStream_t stream);
