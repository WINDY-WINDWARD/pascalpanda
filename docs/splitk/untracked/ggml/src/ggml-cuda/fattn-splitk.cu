#include "fattn-splitk.cuh"
#include "fattn-vec.cuh"

#include <cuda_fp16.h>
#include <math_constants.h>

// Split-KV (Flash-Decoding) attention for decode on Pascal.
// One CTA per (query head, split). QK via int8 dp4a, V accumulation in FP32,
// log-sum-exp merge. See docs/splitk-interface.md in the workspace.

#define SK_D      256
#define SK_ROW    144   // 8 q4_0 blocks * 18 bytes
#define SK_TILE   16

__device__ __forceinline__ float sk_h2f(uint16_t u) {
    return __half2float(__ushort_as_half(u));
}

__device__ __forceinline__ void sk_unpack8(const uint8_t * __restrict__ row, int bo, int * w0, int * w1) {
    const uint16_t * p = reinterpret_cast<const uint16_t *>(row + bo);
    const uint32_t u = (uint32_t) p[0] | ((uint32_t) p[1] << 16);
    int v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = (int) ((u >> (4 * i)) & 0xF) - 8;
    *w0 = (v[0] & 0xFF) | ((v[1] & 0xFF) << 8) | ((v[2] & 0xFF) << 16) | ((v[3] & 0xFF) << 24);
    *w1 = (v[4] & 0xFF) | ((v[5] & 0xFF) << 8) | ((v[6] & 0xFF) << 16) | ((v[7] & 0xFF) << 24);
}

__global__ __launch_bounds__(256)
void k_splitk_partial(const float * __restrict__ q,
                      const block_q4_0 * __restrict__ K,
                      const block_q4_0 * __restrict__ V,
                      float2 * __restrict__ stats,
                      float  * __restrict__ acc,
                      int n_q_heads, int n_kv_heads, int n_kv, int n_splits, int chunk,
                      float scale) {

    const int split = blockIdx.x;
    const int h     = blockIdx.y;
    const int group = n_q_heads / n_kv_heads;
    const int kvh   = h / group;

    const int start = split * chunk;
    const int end   = min(start + chunk, n_kv);

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ __align__(16) uint8_t s_k[SK_TILE * SK_ROW];
    __shared__ __align__(16) uint8_t s_v[SK_TILE * SK_ROW];
    __shared__ float s_kd[SK_TILE * 8];
    __shared__ float s_vd[SK_TILE * 8];
    __shared__ float s_score[SK_TILE];
    __shared__ float s_p[SK_TILE];
    __shared__ __align__(16) int8_t s_q8[SK_D];
    __shared__ float s_qscale;
    __shared__ float s_red[8];

    {
        const float qv = q[h * SK_D + tid];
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
        float qn = fminf(127.0f, fmaxf(-127.0f, qv / s_qscale));
        s_q8[tid] = (int8_t) lrintf(qn);
    }
    __syncthreads();

    float a = 0.0f;
    float m = -CUDART_INF_F;
    float l = 0.0f;

    const size_t kvbase = (size_t) kvh * n_kv;

    if (start >= end) {
        if (tid == 0) stats[split * n_q_heads + h] = make_float2(-CUDART_INF_F, 0.0f);
        acc[((size_t) split * n_q_heads + h) * SK_D + tid] = 0.0f;
        return;
    }

    for (int base = start; base < end; base += SK_TILE) {
        const int npos = min(SK_TILE, end - base);

        for (int t = tid; t < SK_TILE * 9; t += 256) {
            const int row = t / 9, part = t % 9;
            if (row < npos) {
                *reinterpret_cast<uint4 *>(s_k + row * SK_ROW + part * 16) =
                    *reinterpret_cast<const uint4 *>(reinterpret_cast<const uint8_t *>(K + (kvbase + base + row) * 8) + part * 16);
                *reinterpret_cast<uint4 *>(s_v + row * SK_ROW + part * 16) =
                    *reinterpret_cast<const uint4 *>(reinterpret_cast<const uint8_t *>(V + (kvbase + base + row) * 8) + part * 16);
            }
        }
        for (int t = tid; t < SK_TILE * 8; t += 256) {
            const int row = t / 8, blk = t % 8;
            if (row < npos) {
                s_kd[row * 8 + blk] = sk_h2f(K[(kvbase + base + row) * 8 + blk].d);
                s_vd[row * 8 + blk] = sk_h2f(V[(kvbase + base + row) * 8 + blk].d);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            const int local = warp * 2 + rep;
            if (local < npos) {
                const int blk = lane >> 2;
                const int bo  = 2 + (lane & 3) * 4;
                int w0, w1;
                sk_unpack8(s_k + local * SK_ROW + blk * 18, bo, &w0, &w1);
                const uint32_t qa = *reinterpret_cast<const uint32_t *>(s_q8 + lane * 8);
                const uint32_t qb = *reinterpret_cast<const uint32_t *>(s_q8 + lane * 8 + 4);
                int sum = __dp4a(w0, (int) qa, 0);
                sum = __dp4a(w1, (int) qb, sum);
                float fs = (float) sum * s_qscale;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) fs += __shfl_down_sync(0xffffffffu, fs, o);
                if (lane == 0) s_score[local] = fs * s_kd[local * 8 + warp] * scale;
            }
        }
        __syncthreads();

        float mx = -CUDART_INF_F;
        for (int j = 0; j < npos; ++j) mx = fmaxf(mx, s_score[j]);
        const float mnew = fmaxf(m, mx);
        const float so   = __expf(m - mnew);
        if (tid < SK_TILE && tid < npos) s_p[tid] = __expf(s_score[tid] - mnew);
        __syncthreads();

        const int vblk = tid >> 5;
        const int vbo  = 2 + ((tid & 31) >> 1);
        const int vsh  = ((tid & 1) ? 4 : 0);
        float psum = 0.0f, add = 0.0f;
        for (int j = 0; j < npos; ++j) {
            const float p = s_p[j];
            psum += p;
            const int nib = (s_v[j * SK_ROW + vblk * 18 + vbo] >> vsh) & 0xF;
            add += p * (float) (nib - 8) * s_vd[j * 8 + vblk];
        }

        a = a * so + add;
        l = l * so + psum;
        m = mnew;
        __syncthreads();
    }

    if (tid == 0) stats[split * n_q_heads + h] = make_float2(m, l);
    acc[((size_t) split * n_q_heads + h) * SK_D + tid] = a;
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
        a += acc[((size_t) s * n_q_heads + h) * SK_D + tid] * (__expf(st.x - M) / L);
    }
    out[h * SK_D + tid] = a;
}

void splitk_partial_launch(const float * q, const void * k_cache, const void * v_cache,
                           float2 * partial_stats, float * partial_acc,
                           int n_q_heads, int n_kv_heads, int D,
                           int n_kv, int n_splits, float scale, cudaStream_t stream) {
    GGML_ASSERT(D == SK_D);
    const int chunk = (n_kv + n_splits - 1) / n_splits;
    dim3 grid(n_splits, n_q_heads, 1);
    k_splitk_partial<<<grid, 256, 0, stream>>>(
        q,
        reinterpret_cast<const block_q4_0 *>(k_cache),
        reinterpret_cast<const block_q4_0 *>(v_cache),
        partial_stats, partial_acc,
        n_q_heads, n_kv_heads, n_kv, n_splits, chunk, scale);
    CUDA_CHECK(cudaGetLastError());
}

void splitk_merge_launch(const float2 * partial_stats, const float * partial_acc,
                         float * out, int n_q_heads, int D, int n_splits, cudaStream_t stream) {
    GGML_ASSERT(D == SK_D);
    k_splitk_merge<<<n_q_heads, 256, 0, stream>>>(
        partial_stats, partial_acc, out, n_q_heads, n_splits);
    CUDA_CHECK(cudaGetLastError());
}

bool splitk_supported(const ggml_tensor * Q, const ggml_tensor * K, const ggml_tensor * V, const ggml_tensor * dst) {
    if (Q->ne[0] != SK_D || K->type != GGML_TYPE_Q4_0 || V->type != GGML_TYPE_Q4_0) return false;
    if (Q->ne[1] != 1 || Q->ne[3] != 1 || dst->type != GGML_TYPE_F32) return false;
    if (K->ne[1] <= 8192) return false;
    if (Q->ne[2] % K->ne[2] != 0) return false;
    // The kernel assumes tightly packed q4_0 rows and no alibi/softcap.
    if (K->nb[1] != SK_ROW || V->nb[1] != SK_ROW) return false;
    if (K->nb[2] != SK_ROW * K->ne[1] || V->nb[2] != SK_ROW * V->ne[1]) return false;
    if (Q->nb[0] != sizeof(float) || Q->nb[1] != SK_D * sizeof(float)) return false;
    float max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) return false;
    return true;
}

void splitk_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    const int n_q_heads  = (int) Q->ne[2];
    const int n_kv_heads = (int) K->ne[2];
    const int n_kv       = (int) K->ne[1];

    int n_splits = 32;
    while (n_splits > 1 && (n_kv + n_splits - 1) / n_splits < 1024) n_splits /= 2;

    cudaStream_t stream = ctx.stream();

    try {
        ggml_cuda_pool_alloc<float2> partial_stats(ctx.pool(), (size_t) n_splits * n_q_heads);
        ggml_cuda_pool_alloc<float>  partial_acc(ctx.pool(),   (size_t) n_splits * n_q_heads * SK_D);

        splitk_partial_launch((const float *) Q->data, K->data, V->data,
                              partial_stats.get(), partial_acc.get(),
                              n_q_heads, n_kv_heads, SK_D, n_kv, n_splits, scale, stream);

        splitk_merge_launch(partial_stats.get(), partial_acc.get(),
                            (float *) dst->data, n_q_heads, SK_D, n_splits, stream);
    } catch (...) {
        ggml_cuda_flash_attn_ext_vec_case<256, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0>(ctx, dst);
    }
}
