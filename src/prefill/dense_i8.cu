// src/prefill/dense_i8.cu - the dense projections on INT8 WMMA (goal: replace the F16 materialisation).
//
// Why: at 19K the dense block runs 70.9 TFLOP in 3.19 s = 22.2 TFLOP/s, i.e. 37% of gfx1151's 59.39 peak, while the expert
// kernels - v_wmma_i32_16x16x16_iu8 - reach 46.8 (79%).  A standalone probe of this structure measured 35-37 TOP/s with no
// decode and 35-36 with the per-stage epilogue (probes/i8_gemm_probe.cu), i.e. 1.6x the shipping path, and it is the epilogue
// that was expected to cost the most and did not.
//
// Structure (each choice was a measured arm in the probe, docs/HEADROOM-Q4.md 6.2/6.4):
//   * SINGLE-buffered LDS: double buffering measured -13% on int8, because the extra 16 KB costs more occupancy than the
//     halved barrier count buys.  kernel_bk64's double buffer is right for F16, wrong here.
//   * XOR swizzle of the 16-byte K chunk: +23% against the same kernel without it.  With 16-byte-aligned operands no padding
//     value fixes the 32-bank conflict (every aligned stride has gcd >= 4 with the banks), so it has to be an XOR.
//   * The epilogue drains the int32 fragment to float once a stage and folds the scales.  THE PROBE MEASURED THIS AT -1..-5%
//     WITH ONE SCALAR A STAGE, WHICH IS OPTIMISTIC: in a 16x16 output tile the activation scale varies by ROW and the weight
//     scale by COLUMN, so no single multiplier folds both - each of the 8 int32 a lane holds needs its own product
//     (xs[row] * wd[col_e]), i.e. 2 multiplies and a fused add an element, 64 elements a lane a stage.  That is why the
//     expert kernel keeps `ws` per row instead of a scalar.  Expect the epilogue to cost more than the probe's 1-5%; the
//     honest bracket is "between the probe's number and the 21.4% the expert structure pays" until this kernel is measured.
//
// Numerics: the activations are quantised to int8 per 32 values with their own scale (the same class as llama.cpp's MMQ,
// which computes dense projections - attn_qkv included - this way), so this is NOT bit-identical to the F16 path by
// construction.  It is opt-in: STRATA_PF_DENSE_I8=1, off by default, and its output must pass the agent-shaped quality suite
// against the F16 path before it can be promoted.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::prefill::dense_i8 {

typedef int i32v4 __attribute__((ext_vector_type(4)));
typedef int i32v8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ i32v8 wmma_i8(i32v4 a, i32v4 b, i32v8 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}

// BK = 32: exactly one Q4_K sub-block a stage, so every output element has ONE (weight scale x activation scale) a
// stage and the epilogue can be exact.  64 would hold two blocks whose scales differ, which would force two drains a stage
// anyway - the same work with more bookkeeping.
constexpr int BM = 128, BN = 128, BK = 32;

// Q4_K superblock: 256 values in 144 bytes (half d, half dmin, 12 scale bytes, 128 nibble bytes).
struct __attribute__((packed)) block_q4k {
    uint16_t d, dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(block_q4k) == 144, "Q4_K superblock is 144 bytes");

__device__ __forceinline__ void q4k_scales(int j, const uint8_t* q, int& sc, int& mn) {
    if (j < 4) { sc = q[j] & 63; mn = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

__device__ __forceinline__ float h2f(uint16_t h) {
    return __half2float(*reinterpret_cast<__half*>(&h));
}

// One block computes BM rows x BN cols of Y.  A (activations) arrives as f16 [M][K], B (weights) as Q4_K blocks [N][K/256],
// and the int8 images of both are staged in LDS (single buffered, XOR swizzled) a BK-chunk at a time.
template <int LDK>
__device__ __forceinline__ int swz(int k, int row) { return k ^ ((row & (LDK / 16 - 1)) << 4); }

__global__ void __launch_bounds__(256) kernel(const _Float16* __restrict__ X, const block_q4k* __restrict__ W,
                                              float* __restrict__ Y, int M, int N, int K, int ldy) {
    constexpr int LDK = BK;
    __shared__ __align__(16) int8_t sA[BM][LDK];
    __shared__ __align__(16) int8_t sB[BN][LDK];
    __shared__ __align__(16) float sxs[BM];               // activation scale, a row a 32-value block
    __shared__ __align__(16) float sws[BN];               // weight scale, a column a 32-value block (the epilogue's real cost)
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 1, wn = wave >> 1;
    const int num_n = (N + BN - 1) / BN;
    const int m0 = (blockIdx.x / num_n) * BM, n0 = (blockIdx.x % num_n) * BN;
    i32v8 acc[4][2];
    float facc[4][2][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            acc[i][j] = i32v8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int e = 0; e < 8; ++e) facc[i][j][e] = 0.0f;
        }
    const int r0 = tid >> 1;                               // 128 rows, 2 rows a thread
    for (int kb = 0; kb < K; kb += BK) {
        // activations: 2 rows a thread, quantise 64 values (two 32-blocks) each
        {
            const int row = r0;
            const _Float16* xr = X + (size_t) (m0 + row) * K + kb;
            _Float16 v[32];
#pragma unroll
            for (int t = 0; t < 32; ++t) v[t] = xr[t];
            float amax = 0.0f;
#pragma unroll
            for (int t = 0; t < 32; ++t) amax = fmaxf(amax, fabsf((float) v[t]));
            const float sc = amax > 0.0f ? amax / 127.0f : 0.0f;
            const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
            int8_t* d = &sA[row][swz<LDK>(0, row)];
#pragma unroll
            for (int t = 0; t < 32; ++t) d[t] = (int8_t) __float2int_rn((float) v[t] * inv);
            sxs[row] = sc;
        }
        // weights: BN rows, BK/256 super-blocks a row a stage; each thread takes 2 rows
        {
            const int wblk = (kb + 0) / 256;               // which super-block row chunk we are in
            (void) wblk;
        }
        {
            const int row = r0;
            const int gk = kb;
            const block_q4k* b = W + (size_t) (n0 + row) * (K / 256) + gk / 256;
            const int sub = (gk % 256) / 32;               // 0..7
            int sc, mn;
            q4k_scales(sub, b->scales, sc, mn);
            const float d = h2f(b->d) * (float) sc;
            const uint8_t* qs = b->qs + (sub & 3) * 32;
            int8_t* dout = &sB[row][swz<LDK>(0, row)];
#pragma unroll
            for (int t = 0; t < 32; ++t) {
                const uint8_t byte = qs[t];
                const int nib = (sub < 4) ? (byte & 0xF) : (byte >> 4);
                dout[t] = (int8_t) (nib * 2 - 15);         // centre the 0..15 codes on int8
            }
            sws[row] = d;                               // this stage's weight scale, per column row
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const int ra0 = wm * 64 + (lane & 15), rb0 = wn * 32 + (lane & 15);
            const i32v4 a0 = *reinterpret_cast<const i32v4*>(&sA[ra0][swz<LDK>(ks, ra0)]);
            const i32v4 a1 = *reinterpret_cast<const i32v4*>(&sA[ra0 + 16][swz<LDK>(ks, ra0 + 16)]);
            const i32v4 a2 = *reinterpret_cast<const i32v4*>(&sA[ra0 + 32][swz<LDK>(ks, ra0 + 32)]);
            const i32v4 a3 = *reinterpret_cast<const i32v4*>(&sA[ra0 + 48][swz<LDK>(ks, ra0 + 48)]);
            const i32v4 b0 = *reinterpret_cast<const i32v4*>(&sB[rb0][swz<LDK>(ks, rb0)]);
            const i32v4 b1 = *reinterpret_cast<const i32v4*>(&sB[rb0 + 16][swz<LDK>(ks, rb0 + 16)]);
            acc[0][0] = wmma_i8(a0, b0, acc[0][0]); acc[1][0] = wmma_i8(a1, b0, acc[1][0]);
            acc[2][0] = wmma_i8(a2, b0, acc[2][0]); acc[3][0] = wmma_i8(a3, b0, acc[3][0]);
            acc[0][1] = wmma_i8(a0, b1, acc[0][1]); acc[1][1] = wmma_i8(a1, b1, acc[1][1]);
            acc[2][1] = wmma_i8(a2, b1, acc[2][1]); acc[3][1] = wmma_i8(a3, b1, acc[3][1]);
        }
        // epilogue: fold (wscale x xscale) a stage, then zero the int32 fragment
        // per-element scales: the activation scale varies by ROW, the weight scale by COLUMN, so each of the 8 int32 a lane
        // holds needs its own product.  This is the epilogue the probe could not price with one scalar.
        // tile i covers rows wm*64 + i*16 .. +15 (the lane's row is +l16) and tile j covers columns
        // wn*32 + j*16 + 8*hi .. +7 - the scale indices must carry i and j, or every tile reads tile 0's scales.
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float xs = sxs[wm * 64 + i * 16 + (lane & 15)];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int cbase = wn * 32 + j * 16 + 8 * (lane >> 4);
                float wd[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) wd[e] = sws[cbase + e];
#pragma unroll
                for (int e = 0; e < 8; ++e) facc[i][j][e] = fmaf((float) acc[i][j][e], xs * wd[e], facc[i][j][e]);
                acc[i][j] = i32v8{0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
        __syncthreads();
    }
    const int l16 = lane & 15, hi = lane >> 4;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int r = m0 + wm * 64 + i * 16 + l16, c = n0 + wn * 32 + j * 16 + 8 * hi;
            if (r < M && c + 7 < N) {
#pragma unroll
                for (int e = 0; e < 8; ++e) Y[(size_t) r * ldy + c + e] = facc[i][j][e];
            }
        }
}

bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_DENSE_I8");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

// Y[T][N] = W[N][K] (Q4_K) x X[T][K] (f16).  Returns false unless the shape is one this kernel covers, so the caller can
// fall back to the F16 path unchanged.
bool run(const void* X, const void* W_q4k, float* Y, long long T, long long N, long long K, long long ldy, void* stream) {
    if (!enabled()) return false;
    if (T < 64 || T > 1000000 || N <= 0 || K % 256 != 0 || N % BN != 0) return false;
    const int blocks = (int) (((T + BM - 1) / BM) * (N / BN));
    hipLaunchKernelGGL(kernel, dim3(blocks), dim3(256), 0, (hipStream_t) stream,
                       (const _Float16*) X, (const block_q4k*) W_q4k, Y, (int) T, (int) N, (int) K, (int) ldy);
    return true;
}

}  // namespace strata::prefill::dense_i8
