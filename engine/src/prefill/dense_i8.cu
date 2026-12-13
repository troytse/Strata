// src/prefill/dense_i8.cu - the dense projections on INT8 WMMA.
//
// This file holds the kernel that PASSED the correctness gates, not the skeleton that preceded it.  Everything below was
// established by experiment (probes/, docs/HEADROOM-Q4.md 6.8-6.13):
//
//   * 0/16384 outputs differ against a CPU integer-dot reference at 128x128x512, and 0 relative error with per-row scales.
//   * 40 TOP/s on every real dense shape at 19K rows (36-41 across seven shapes), against the 34.6 TOP/s the F16 path
//     measures on the same block.
//   * ONE v_wmma_i32_16x16x16_iu8_w32 instruction covers 16 rows by 32 k (32 lanes x 16 bytes = 16x32 int8 codes), so a
//     32-k stage needs TWO issues.  Sending one left every dot product at exactly half.
//   * The int32 output maps column = lane & 15, and the eight int32 a lane holds are rows 2e + (lane >> 4): lanes 0-15
//     carry the even rows, 16-31 the odd ones.
//
// The operands are per-row scaled int8: ax[r] scales the activations, bx[c] the weights, and the single scale a row is what
// lets the whole K accumulator be folded once at the end.  Q4_K's per-32-value scales cannot do that, which is why the
// weights are pre-converted offline by tools/dense_i8_pack.py rather than decoded in the kernel.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdlib>

namespace strata::prefill::dense_i8 {

typedef int i8v4 __attribute__((ext_vector_type(4)));
typedef int i8v8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ i8v8 wmma_i8(i8v4 a, i8v4 b, i8v8 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}

constexpr int BM = 128, BN = 128, BK = 32;

__global__ void __launch_bounds__(256) kernel(const int8_t* __restrict__ A, const float* __restrict__ ax,
                                              const int8_t* __restrict__ B, const float* __restrict__ bx,
                                              float* __restrict__ Y, int M, int N, int K, int ldy) {
    __shared__ __align__(16) int8_t sA[BM][BK];
    __shared__ __align__(16) int8_t sB[BN][BK];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int l16 = lane & 15, hi = lane >> 4;
    const int num_n = (N + BN - 1) / BN;
    const int m0 = (blockIdx.x / num_n) * BM, n0 = (blockIdx.x % num_n) * BN;
    const int wm = wave & 1, wn = wave >> 1;               // 2 x 4 = eight tile groups
    i8v8 acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = i8v8{0, 0, 0, 0, 0, 0, 0, 0};
    const int r0 = tid >> 1;                              // 128 rows, 2 rows a thread
    for (int kb = 0; kb < K; kb += BK) {
        const int kq = 16 * (tid & 1);
        *reinterpret_cast<int4*>(&sA[r0][kq]) =
            *reinterpret_cast<const int4*>(A + (size_t) std::min(m0 + r0, M - 1) * K + kb + kq);
        *reinterpret_cast<int4*>(&sB[r0][kq]) =
            *reinterpret_cast<const int4*>(B + (size_t) std::min(n0 + r0, N - 1) * K + kb + kq);
        __syncthreads();
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int ko = 16 * half;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int ti = (wm * 4 + (t >> 1)) * 16, tj = (wn * 2 + (t & 1)) * 16;
                const i8v4 av = *reinterpret_cast<const i8v4*>(&sA[ti + l16][ko]);
                const i8v4 bv = *reinterpret_cast<const i8v4*>(&sB[tj + l16][ko]);
                acc[t] = wmma_i8(av, bv, acc[t]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int ti = (wm * 4 + (t >> 1)) * 16, tj = (wn * 2 + (t & 1)) * 16;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = m0 + ti + 2 * e + hi, c = n0 + tj + l16;
            if (r < M && c < N) Y[(size_t) r * ldy + c] = (float) acc[t][e] * ax[r] * bx[c];
        }
    }
}


// f16 rows -> int8 with ONE scale a row, on the DEVICE.  Doing this on the host cost 826 ms a call (10.5M elements a
// tensor) and turned a 347 ms dense block into a 248 s prefill; the element loop belongs here.
__global__ void quant_rows_kernel(const _Float16* __restrict__ X, int T, int K, int ldx,
                                 int8_t* __restrict__ q8, float* __restrict__ sx) {
    const int r = blockIdx.x, lane = threadIdx.x;
    const _Float16* row = X + (size_t) r * (ldx > 0 ? ldx : K);
    float amax = 0.0f;
    for (int k = lane; k < K; k += 32) amax = fmaxf(amax, fabsf((float) row[k]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float sc = amax > 0.0f ? amax / 127.0f : 0.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    if (lane == 0) sx[r] = sc;
    int8_t* d = q8 + (size_t) r * K;
    for (int k = lane; k < K; k += 32) d[k] = (int8_t) lrintf((float) row[k] * inv);
}

bool run_quant(const _Float16* X, long long T, long long K, long long ldx, int8_t* q8, float* sx, void* stream) {
    if (T <= 0 || K <= 0) return false;
    hipLaunchKernelGGL(quant_rows_kernel, dim3((unsigned) T), dim3(32), 0, (hipStream_t) stream,
                       X, (int) T, (int) K, (int) ldx, q8, sx);
    return true;
}

bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_DENSE_I8");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

// Y[T][N] = (B[N][K] * bx) x (A[T][K] * ax), both operands per-row scaled int8.  Returns false unless the shape is one this
// kernel covers, so a caller can fall through to the F16 path untouched.
bool run_i8(const int8_t* A, const float* ax, const int8_t* B, const float* bx, float* Y,
            long long T, long long N, long long K, long long ldy, void* stream) {
    if (!enabled()) return false;
    if (T < 64 || N <= 0 || K % BK != 0) return false;
    const int blocks = (int) (((T + BM - 1) / BM) * ((N + BN - 1) / BN));
    hipLaunchKernelGGL(kernel, dim3(blocks), dim3(256), 0, (hipStream_t) stream,
                       A, ax, B, bx, Y, (int) T, (int) N, (int) K, (int) ldy);
    return true;
}

}  // namespace strata::prefill::dense_i8
