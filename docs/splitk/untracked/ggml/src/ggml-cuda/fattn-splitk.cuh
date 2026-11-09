#pragma once

#include "common.cuh"

// Split-KV attention frozen interface contract.
// Scope: D = 256, K and V both q4_0, FP32 accumulation, single query token (decode).

void splitk_partial_launch(
    const float  * q,             // [n_q_heads][D], FP32, already scaled
    const void   * k_cache,       // q4_0, layout per interface contract
    const void   * v_cache,       // q4_0, layout per interface contract
    float2       * partial_stats, // [n_splits][n_q_heads]  -> (running max, running sum)
    float        * partial_acc,   // [n_splits][n_q_heads][D]
    int n_q_heads, int n_kv_heads, int D,
    int n_kv, int n_splits, float scale,
    cudaStream_t stream);

void splitk_merge_launch(
    const float2 * partial_stats,
    const float  * partial_acc,
    float        * out,           // [n_q_heads][D], FP32
    int n_q_heads, int D, int n_splits,
    cudaStream_t stream);

bool splitk_supported(const ggml_tensor * Q, const ggml_tensor * K, const ggml_tensor * V, const ggml_tensor * dst);

void splitk_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
