#include "splitk.cuh"

#include <cuda_fp16.h>
#include <math_constants.h>

// D = 256 fixed: 8 q4_0 blocks per row, 256 threads per CTA.

__device__ __forceinline__ float q4_0_value(const block_q4_0_lab * row, int elem) {
    const int blk  = elem >> 5;
    const int off  = elem & 31;
    const uint8_t packed = row[blk].qs[off >> 1];
    const int nib = (off & 1) ? (packed >> 4) : (packed & 0x0F);
    const float d = __half2float(*reinterpret_cast<const __half *>(&row[blk].d));
    return (float) (nib - 8) * d;
}

__global__ __launch_bounds__(256, 2)
void k_splitk_partial(const float        * __restrict__ q,
                      const block_q4_0_lab * __restrict__ K,
                      const block_q4_0_lab * __restrict__ V,
                      float2             * __restrict__ stats,
                      float              * __restrict__ acc,
                      int n_q_heads, int n_kv_heads, int n_kv, int n_splits, int chunk) {

    const int split = blockIdx.x;
    const int h     = blockIdx.y;
    const int group = n_q_heads / n_kv_heads;
    const int kvh   = h / group;

    const int start = split * chunk;
    const int end   = min(start + chunk, n_kv);

    const int tid  = threadIdx.x;      // 0..255, owns output dim tid
    const int lane = tid & 31;
    const int warp = tid >> 5;         // 0..7

    __shared__ float s_q[256];
    __shared__ float s_score[8];
    __shared__ float s_p[8];

    s_q[tid] = q[h * 256 + tid];
    __syncthreads();

    float a = 0.0f;
    float m = -CUDART_INF_F;
    float l = 0.0f;

    const size_t kvbase = (size_t) kvh * n_kv;

    if (start >= end) {
        if (tid == 0) stats[split * n_q_heads + h] = make_float2(-CUDART_INF_F, 0.0f);
        acc[((size_t) split * n_q_heads + h) * 256 + tid] = 0.0f;
        return;
    }

    for (int base = start; base < end; base += 8) {
        const int npos = min(8, end - base);

        // --- QK: warp `w` scores position base + w ---
        if (warp < npos) {
            const int pos = base + warp;
            const block_q4_0_lab * krow = K + (kvbase + pos) * 8;
            float sum = 0.0f;
            #pragma unroll
            for (int i = lane; i < 256; i += 32) {
                sum += s_q[i] * q4_0_value(krow, i);
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
            if (lane == 0) s_score[warp] = sum;
        }
        __syncthreads();

        // --- online softmax update for this thread's dim ---
        float mx = -CUDART_INF_F;
        for (int j = 0; j < npos; ++j) mx = fmaxf(mx, s_score[j]);
        const float mnew = fmaxf(m, mx);
        const float so   = __expf(m - mnew);

        // The weights are identical for every thread: compute them once.
        if (tid < 8 && tid < npos) s_p[tid] = __expf(s_score[tid] - mnew);
        __syncthreads();

        float psum = 0.0f;
        float add  = 0.0f;
        for (int j = 0; j < npos; ++j) {
            const float p = s_p[j];
            psum += p;
            const block_q4_0_lab * vrow = V + (kvbase + base + j) * 8;
            add += p * q4_0_value(vrow, tid);
        }

        a = a * so + add;
        l = l * so + psum;
        m = mnew;
        __syncthreads();
    }

    if (tid == 0) stats[split * n_q_heads + h] = make_float2(m, l);
    acc[((size_t) split * n_q_heads + h) * 256 + tid] = a;
}

__global__ __launch_bounds__(256)
void k_splitk_merge(const float2 * __restrict__ stats,
                    const float  * __restrict__ acc,
                    float        * __restrict__ out,
                    int n_q_heads, int n_splits) {

    const int h   = blockIdx.x;
    const int tid = threadIdx.x;

    float M = -CUDART_INF_F;
    for (int s = 0; s < n_splits; ++s) M = fmaxf(M, stats[s * n_q_heads + h].x);

    float L = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float2 st = stats[s * n_q_heads + h];
        if (st.y > 0.0f) L += st.y * __expf(st.x - M);
    }

    float a = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float2 st = stats[s * n_q_heads + h];
        if (st.y <= 0.0f) continue;
        const float w = __expf(st.x - M) / L;
        a += acc[((size_t) s * n_q_heads + h) * 256 + tid] * w;
    }
    out[h * 256 + tid] = a;
}

void splitk_partial_launch(const float * q, const void * k_cache, const void * v_cache,
                           float2 * partial_stats, float * partial_acc,
                           int n_q_heads, int n_kv_heads, int D,
                           int n_kv, int n_splits, cudaStream_t stream) {
    (void) D; // fixed at 256
    const int chunk = (n_kv + n_splits - 1) / n_splits;
    dim3 grid(n_splits, n_q_heads, 1);
    k_splitk_partial<<<grid, 256, 0, stream>>>(
        q,
        reinterpret_cast<const block_q4_0_lab *>(k_cache),
        reinterpret_cast<const block_q4_0_lab *>(v_cache),
        partial_stats, partial_acc,
        n_q_heads, n_kv_heads, n_kv, n_splits, chunk);
}

void splitk_merge_launch(const float2 * partial_stats, const float * partial_acc,
                         float * out, int n_q_heads, int D, int n_splits, cudaStream_t stream) {
    (void) D;
    k_splitk_merge<<<n_q_heads, 256, 0, stream>>>(
        partial_stats, partial_acc, out, n_q_heads, n_splits);
}
