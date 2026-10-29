#include "splitk.cuh"

#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
#include <chrono>
#include <cstring>

static const int NQ = 24;   // query heads
static const int NKV = 4;   // kv heads
static const int D   = 256;

struct Blk { uint16_t d; uint8_t qs[16]; };
static_assert(sizeof(Blk) == 18, "q4_0 block must be 18 bytes");

static inline float from_half_bits(uint16_t u) {
    __half h; std::memcpy(&h, &u, 2); return __half2float(h);
}
static inline uint16_t to_half_bits(float f) {
    __half h = __float2half(f); uint16_t u; std::memcpy(&u, &h, 2); return u;
}

static inline float blk_value(const Blk * row, int elem) {
    int blk = elem >> 5, off = elem & 31;
    uint8_t packed = row[blk].qs[off >> 1];
    int nib = (off & 1) ? (packed >> 4) : (packed & 0x0F);
    return (float)(nib - 8) * from_half_bits(row[blk].d);
}

// ---------------------------------------------------------------- reference
static void reference_attention(const std::vector<float> & q,
                                const std::vector<Blk>   & K,
                                const std::vector<Blk>   & V,
                                int n_kv, std::vector<double> & out) {
    const int group = NQ / NKV;
    out.assign((size_t)NQ * D, 0.0);
    std::vector<double> score(n_kv);

    for (int h = 0; h < NQ; ++h) {
        const int kvh = h / group;
        double mx = -1e30;
        for (int p = 0; p < n_kv; ++p) {
            const Blk * krow = &K[((size_t)kvh * n_kv + p) * 8];
            double s = 0.0;
            for (int i = 0; i < D; ++i) s += (double)q[(size_t)h * D + i] * blk_value(krow, i);
            score[p] = s;
            if (s > mx) mx = s;
        }
        double sum = 0.0;
        for (int p = 0; p < n_kv; ++p) { score[p] = std::exp(score[p] - mx); sum += score[p]; }
        for (int i = 0; i < D; ++i) {
            double a = 0.0;
            for (int p = 0; p < n_kv; ++p) {
                const Blk * vrow = &V[((size_t)kvh * n_kv + p) * 8];
                a += score[p] * blk_value(vrow, i);
            }
            out[(size_t)h * D + i] = a / sum;
        }
    }
}

// ---------------------------------------------------------------- helpers
static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char ** argv) {
    std::vector<int> kv_lens = {8192, 32768, 97000};
    std::vector<int> splits  = {4, 8, 16, 32};
    if (argc > 1 && std::string(argv[1]) == "quick") { kv_lens = {8192}; splits = {8, 16}; }
    if (argc > 1 && std::string(argv[1]) == "deep")  { kv_lens = {97000}; splits = {32, 64, 128, 256}; }

    std::mt19937 rng(1234);
    std::uniform_int_distribution<int> nib(0, 15);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    const float qscale = 1.0f / std::sqrt((float)D);

    printf("heads q=%d kv=%d D=%d, FP32 math, q4_0 KV\n", NQ, NKV, D);
    printf("q4_0 block bytes = %zu\n\n", sizeof(Blk));

    for (int n_kv : kv_lens) {
        std::vector<Blk> K((size_t)NKV * n_kv * 8), V((size_t)NKV * n_kv * 8);
        for (auto & b : K) { b.d = to_half_bits(0.02f); for (int i = 0; i < 16; ++i) b.qs[i] = (uint8_t)nib(rng); }
        for (auto & b : V) { b.d = to_half_bits(0.02f); for (int i = 0; i < 16; ++i) b.qs[i] = (uint8_t)nib(rng); }

        std::vector<float> q((size_t)NQ * D);
        for (auto & x : q) x = gauss(rng) * qscale;

        /* ---------------- GPU buffers ---------------- */
        float *d_q = nullptr, *d_acc = nullptr, *d_out = nullptr;
        void  *d_K = nullptr, *d_V = nullptr;
        float2 *d_stats = nullptr;
        const size_t kv_bytes = K.size() * sizeof(Blk);
        cudaMalloc(&d_q, q.size() * sizeof(float));
        cudaMalloc(&d_K, kv_bytes);
        cudaMalloc(&d_V, kv_bytes);
        cudaMalloc(&d_out, (size_t)NQ * D * sizeof(float));
        cudaMemcpy(d_q, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_K, K.data(), kv_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_V, V.data(), kv_bytes, cudaMemcpyHostToDevice);

        const int max_splits = 256;
        cudaMalloc(&d_stats, (size_t)max_splits * NQ * sizeof(float2));
        cudaMalloc(&d_acc,   (size_t)max_splits * NQ * D * sizeof(float));

        std::vector<double> ref;
        double t0 = now_ms();
        reference_attention(q, K, V, n_kv, ref);
        double ref_ms = now_ms() - t0;

        printf("=== n_kv = %d  (reference %.0f ms) ===\n", n_kv, ref_ms);
        printf("%6s %12s %12s %10s %10s %12s %10s\n",
               "splits", "partial ms", "merge ms", "TFLOPS", "max|err|", "GB/s read", "tok/s est");

        for (int ns : splits) {
            // correctness
            splitk_partial_launch(d_q, d_K, d_V, d_stats, d_acc, NQ, NKV, D, n_kv, ns, 0);
            splitk_merge_launch(d_stats, d_acc, d_out, NQ, D, ns, 0);
            cudaError_t err = cudaDeviceSynchronize();
            if (err != cudaSuccess) { printf("splits=%d CUDA error: %s\n", ns, cudaGetErrorString(err)); continue; }

            std::vector<float> got((size_t)NQ * D);
            cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
            double maxerr = 0.0;
            for (size_t i = 0; i < got.size(); ++i) maxerr = std::max(maxerr, std::fabs((double)got[i] - ref[i]));

            // timing
            cudaEvent_t e0, e1, e2;
            cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
            for (int i = 0; i < 10; ++i) {
                splitk_partial_launch(d_q, d_K, d_V, d_stats, d_acc, NQ, NKV, D, n_kv, ns, 0);
                splitk_merge_launch(d_stats, d_acc, d_out, NQ, D, ns, 0);
            }
            cudaDeviceSynchronize();

            std::vector<float> tp, tm;
            for (int it = 0; it < 30; ++it) {
                cudaEventRecord(e0);
                splitk_partial_launch(d_q, d_K, d_V, d_stats, d_acc, NQ, NKV, D, n_kv, ns, 0);
                cudaEventRecord(e1);
                splitk_merge_launch(d_stats, d_acc, d_out, NQ, D, ns, 0);
                cudaEventRecord(e2);
                cudaEventSynchronize(e2);
                float a, b; cudaEventElapsedTime(&a, e0, e1); cudaEventElapsedTime(&b, e1, e2);
                tp.push_back(a); tm.push_back(b);
            }
            std::sort(tp.begin(), tp.end()); std::sort(tm.begin(), tm.end());
            const double pms = tp[tp.size() / 2], mms = tm[tm.size() / 2];
            const double total = pms + mms;

            const double flops = 4.0 * NQ * D * n_kv;
            const double tflops = flops / (total * 1e-3) / 1e12;

            // bytes actually read: every q head reads its KV head's K and V rows
            const double bytes = (double)NQ * n_kv * 8 * sizeof(Blk) * 2.0;
            const double gbs = bytes / (total * 1e-3) / 1e9;

            const double tok_s = 1000.0 / (74.0 + 16.0 * total); // 16 full-attention layers

            printf("%6d %12.3f %12.3f %10.3f %10.2e %12.1f %10.2f\n",
                   ns, pms, mms, tflops, maxerr, gbs, tok_s);
        }

        cudaFree(d_q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_out);
        cudaFree(d_stats); cudaFree(d_acc);
        printf("\n");
    }
    return 0;
}

