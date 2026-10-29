#include "splitk.cuh"
#include <vector>
#include <cmath>
#include <limits>
#include <algorithm>
#include <iostream>

// Helper to dequantize a block_q4_0 into 32 floats (or doubles)
static inline void dequant_block(const block_q4_0& b, double* out) {
    // b.d is half (16-bit float)
    // We can cast half to float using cuda_fp16.h __half2float or bit manipulation
    float scale = __half2float(b.d);
    for (int i = 0; i < 16; ++i) {
        uint8_t byte_val = b.qs[i];
        int v0 = byte_val & 0x0F;
        int v1 = byte_val >> 4;
        out[i]      = (double)((v0 - 8) * scale);
        out[i + 16] = (double)((v1 - 8) * scale);
    }
}

// Compute reference decode attention in double precision on CPU
// q: [n_q_heads][D]
// k_cache: block_q4_0 with index: ((kv_head * n_kv) + pos) * (D / 32) + block
// v_cache: block_q4_0 with same index
// out: [n_q_heads][D]
void reference_attention(
    const float* q,
    const void* k_cache,
    const void* v_cache,
    float* out,
    int n_q_heads, int n_kv_heads, int D,
    int n_kv)
{
    const block_q4_0* k_blocks = (const block_q4_0*)k_cache;
    const block_q4_0* v_blocks = (const block_q4_0*)v_cache;
    const int blocks_per_row = D / 32;
    const int gqa_ratio = n_q_heads / n_kv_heads;

    std::vector<double> k_row(D);
    std::vector<double> v_row(D);
    std::vector<double> scores(n_kv);

    for (int qh = 0; qh < n_q_heads; ++qh) {
        int kv_head = qh / gqa_ratio;
        const float* q_h = q + qh * D;

        // 1. Compute scores: score[pos] = sum_{d} q[d] * k[pos, d]
        double max_score = -1e30;
        for (int pos = 0; pos < n_kv; ++pos) {
            int row_idx = ((kv_head * n_kv) + pos) * blocks_per_row;
            for (int b = 0; b < blocks_per_row; ++b) {
                dequant_block(k_blocks[row_idx + b], &k_row[b * 32]);
            }
            double dot = 0.0;
            for (int d = 0; d < D; ++d) {
                dot += (double)q_h[d] * k_row[d];
            }
            scores[pos] = dot;
            if (dot > max_score) {
                max_score = dot;
            }
        }

        // 2. Softmax
        double sum_exp = 0.0;
        for (int pos = 0; pos < n_kv; ++pos) {
            scores[pos] = std::exp(scores[pos] - max_score);
            sum_exp += scores[pos];
        }
        double inv_sum = 1.0 / sum_exp;
        for (int pos = 0; pos < n_kv; ++pos) {
            scores[pos] *= inv_sum;
        }

        // 3. Accumulate V
        std::vector<double> acc(D, 0.0);
        for (int pos = 0; pos < n_kv; ++pos) {
            double p = scores[pos];
            int row_idx = ((kv_head * n_kv) + pos) * blocks_per_row;
            for (int b = 0; b < blocks_per_row; ++b) {
                dequant_block(v_blocks[row_idx + b], &v_row[b * 32]);
            }
            for (int d = 0; d < D; ++d) {
                acc[d] += p * v_row[d];
            }
        }

        float* out_h = out + qh * D;
        for (int d = 0; d < D; ++d) {
            out_h[d] = (float)acc[d];
        }
    }
}
