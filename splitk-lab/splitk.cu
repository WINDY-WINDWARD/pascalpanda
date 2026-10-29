#include "splitk.cuh"

#include <cuda_fp16.h>
#include <math_constants.h>

// v2: D = 256 fixed. 256 threads.
//  - QK via int8 dp4a (sm_61) with a per-head quantisation scale.
//  - 16 positions per iteration, K/V rows staged into shared memory with
//    vectorised 16-byte copies.
//  - V accumulation stays FP32, one output dim per thread.
// Set SPLITK_USE_DP4A to 0 to fall back to FP32 QK with the same staging.

#ifndef SPLITK_USE_DP4A
#define SPLITK_USE_DP4A 1
#endif

#define D_DIM   256
#define ROW_B   144          // 8 q4_0 blocks * 18 bytes
#define TILE    16           // positions per iteration

__device__ __forceinline__ float h2f(uint16_t u) {
    return __half2float(__ushort_as_half(u));
}

// 8 nibbles starting at byte `bo` inside a staged row -> 8 int8 values (nib - 8).
__device__ __forceinline__ void unpack8(const uint8_t * __restrict__ row, int bo, int * w0, int * w1) {
    // bo is even but not necessarily 4-byte aligned: use two aligned 16-bit loads.
    const uint16_t * p = reinterpret_cast<const uint16_t *>(row + bo);
    const uint32_t u = (uint32_t) p[0] | ((uint32_t) p[1] << 16);
    int v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = (int)((u >> (4 * i)) & 0xF) - 8;
    *w0 = (v[0] & 0xFF) | ((v[1] & 0xFF) << 8) | ((v[2] & 0xFF) << 16) | ((v[3] & 0xFF) << 24);
    *w1 = (v[4] & 0xFF) | ((v[5] & 0xFF) << 8) | ((v[6] & 0xFF) << 16) | ((v[7] & 0xFF) << 24);
}

__global__ __launch_bounds__(256)
void k_splitk_partial_v2(const float        * __restrict__ q,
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

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;          // 0..7

    __shared__ __align__(16) uint8_t s_k[TILE * ROW_B];
    __shared__ __align__(16) uint8_t s_v[TILE * ROW_B];
    __shared__ float   s_kd[TILE * 8];
    __shared__ float   s_vd[TILE * 8];
    __shared__ float   s_score[TILE];
    __shared__ float   s_p[TILE];
    __shared__ __align__(16) int8_t s_q8[D_DIM];
    __shared__ float   s_qscale;
    __shared__ float   s_red[8];

    // ---- quantise q for this head (int8, one scale) ----
    {
        const float qv = q[h * D_DIM + tid];
        float mx = fabsf(qv);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, o));
        if (lane == 0) s_red[warp] = mx;
        __syncthreads();
        if (tid == 0) {
            float m = 0.0f;
            for (int i = 0; i < 8; ++i) m = fmaxf(m, s_red[i]);
            s_qscale = (m > 0.0f) ? (m / 127.0f) : 1.0f;
        }
        __syncthreads();
        float qn = qv / s_qscale;
        qn = fminf(127.0f, fmaxf(-127.0f, qn));
        s_q8[tid] = (int8_t) lrintf(qn);
    }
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

    for (int base = start; base < end; base += TILE) {
        const int npos = min(TILE, end - base);

        // ---- stage K/V rows (144 B each) with 16-byte copies ----
        for (int t = tid; t < TILE * 9; t += 256) {
            const int row = t / 9, part = t % 9;
            if (row < npos) {
                *reinterpret_cast<uint4 *>(s_k + row * ROW_B + part * 16) =
                    *reinterpret_cast<const uint4 *>(reinterpret_cast<const uint8_t *>(K + (kvbase + base + row) * 8) + part * 16);
                *reinterpret_cast<uint4 *>(s_v + row * ROW_B + part * 16) =
                    *reinterpret_cast<const uint4 *>(reinterpret_cast<const uint8_t *>(V + (kvbase + base + row) * 8) + part * 16);
            }
        }
        // block scales
        for (int t = tid; t < TILE * 8; t += 256) {
            const int row = t / 8, blk = t % 8;
            if (row < npos) {
                const block_q4_0_lab * kr = K + (kvbase + base + row) * 8;
                const block_q4_0_lab * vr = V + (kvbase + base + row) * 8;
                s_kd[row * 8 + blk] = h2f(kr[blk].d);
                s_vd[row * 8 + blk] = h2f(vr[blk].d);
            }
        }
        __syncthreads();

        // ---- QK: warp w scores positions 2w and 2w+1 ----
        #pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            const int local = warp * 2 + rep;
            if (local < npos) {
                const int blk = lane >> 2;           // 8 dims live in one 32-block
                const int bo  = 2 + (lane & 3) * 4;  // 4 bytes = 8 nibbles
                int w0, w1;
                unpack8(s_k + local * ROW_B + blk * 18, bo, &w0, &w1);
                const uint32_t qa = *reinterpret_cast<const uint32_t *>(s_q8 + lane * 8);
                const uint32_t qb = *reinterpret_cast<const uint32_t *>(s_q8 + lane * 8 + 4);
#if SPLITK_USE_DP4A
                int sum = __dp4a(w0, (int) qa, 0);
                sum = __dp4a(w1, (int) qb, sum);
#else
                float sum = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sum += (float) ((int8_t)((qa >> (8 * i)) & 0xFF)) * (float) ((int8_t)((w0 >> (8 * i)) & 0xFF));
                    sum += (float) ((int8_t)((qb >> (8 * i)) & 0xFF)) * (float) ((int8_t)((w1 >> (8 * i)) & 0xFF));
                }
#endif
                float fs = (float) sum * s_qscale;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) fs += __shfl_down_sync(0xffffffffu, fs, o);
                if (lane == 0) s_score[local] = fs * s_kd[local * 8 + warp];
            }
        }
        __syncthreads();

        // ---- softmax weights, computed once ----
        float mx = -CUDART_INF_F;
        for (int j = 0; j < npos; ++j) mx = fmaxf(mx, s_score[j]);
        const float mnew = fmaxf(m, mx);
        const float so   = __expf(m - mnew);
        if (tid < TILE && tid < npos) s_p[tid] = __expf(s_score[tid] - mnew);
        __syncthreads();

        // ---- V accumulation, one dim per thread ----
        const int vblk = tid >> 5;
        const int vbo  = 2 + ((tid & 31) >> 1);
        const int vsh  = ((tid & 1) ? 4 : 0);
        float psum = 0.0f, add = 0.0f;
        for (int j = 0; j < npos; ++j) {
            const float p = s_p[j];
            psum += p;
            const int nib = (s_v[j * ROW_B + vblk * 18 + vbo] >> vsh) & 0xF;
            add += p * (float) (nib - 8) * s_vd[j * 8 + vblk];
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
void k_splitk_merge_v2(const float2 * __restrict__ stats,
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
    (void) D;
    const int chunk = (n_kv + n_splits - 1) / n_splits;
    dim3 grid(n_splits, n_q_heads, 1);
    k_splitk_partial_v2<<<grid, 256, 0, stream>>>(
        q,
        reinterpret_cast<const block_q4_0_lab *>(k_cache),
        reinterpret_cast<const block_q4_0_lab *>(v_cache),
        partial_stats, partial_acc,
        n_q_heads, n_kv_heads, n_kv, n_splits, chunk);
}

void splitk_merge_launch(const float2 * partial_stats, const float * partial_acc,
                         float * out, int n_q_heads, int D, int n_splits, cudaStream_t stream) {
    (void) D;
    k_splitk_merge_v2<<<n_q_heads, 256, 0, stream>>>(
        partial_stats, partial_acc, out, n_q_heads, n_splits);
}

