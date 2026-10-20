// Standalone: kernel_lo against a plain CPU reference, no engine, no other kernel.  The engine-level comparison showed the
// kernel is ~7% faster but produces zeros; this finds the first element that is wrong, and with a CPU reference there is no
// question of which side is at fault.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
#include <cmath>

typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef float f8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ h16 frag(const _Float16* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p), b = *reinterpret_cast<const uint4*>(p + 8);
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(h16, w);
}

__global__ void __launch_bounds__(256) kernel_lo(const _Float16* __restrict__ X, const _Float16* __restrict__ W,
                                                 float* __restrict__ Y, int M, int N, int K, int ldy, int accumulate,
                                                 int ldx, int ldw) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int BMl = 64, BNl = 128, BKl = 64, LDKl = BKl + 8;
    __shared__ __align__(16) _Float16 sA[2][BMl][LDKl];
    __shared__ __align__(16) _Float16 sB[2][BNl][LDKl];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;                 // 2 row groups x 4 column groups
    const int num_n = (N + BNl - 1) / BNl;
    const int m0 = (blockIdx.x / num_n) * BMl, n0 = (blockIdx.x % num_n) * BNl;
    const int ar = 32 * wm + l16, br = 32 * wn + l16;
    f8 acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    // A uint4 is 16 BYTES = 8 halves, not 16.  Stepping a row by 16 halves and copying 8 left every other group of eight
    // halves unwritten, so the kernel read LDS that no one had stored to - which is where the NaNs and the wrong rows came
    // from.  Eight chunks of eight halves cover a 64-half row; 32 rows a round, so two rounds for A and four for B.
    const int sc = tid & 7, sr0 = tid >> 3;
    int cur = 0;
    for (int kb = 0; kb < K; kb += BKl, cur ^= 1) {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r = sr0 + 32 * rr;                      // 64 A rows in two rounds
            *reinterpret_cast<uint4*>(&sA[cur][r][8 * sc]) =
                *reinterpret_cast<const uint4*>(X + (size_t) std::min(m0 + r, M - 1) * ldx + kb + 8 * sc);
        }
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int r = sr0 + 32 * rr;                      // 128 B rows in four rounds
            *reinterpret_cast<uint4*>(&sB[cur][r][8 * sc]) =
                *reinterpret_cast<const uint4*>(W + (size_t) std::min(n0 + r, N - 1) * ldw + kb + 8 * sc);
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < BKl; ks += 16) {
            const h16 a0 = frag(&sA[cur][ar][ks]), a1 = frag(&sA[cur][ar + 16][ks]);
            const h16 b0 = frag(&sB[cur][br][ks]), b1 = frag(&sB[cur][br + 16][ks]);
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[0][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc[0][1]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc[1][0]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[1][1]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int n = n0 + 32 * wn + 16 * j + l16;
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int mm = m0 + 32 * wm + 16 * i + 2 * e + hi;
                if (mm < M) {
                    float* y = Y + (size_t) mm * ldy + n;
                    *y = accumulate ? *y + acc[i][j][e] : acc[i][j][e];
                }
            }
        }
#endif
}


int main() {
    const int T = 64, N = 128, K = 64;
    std::vector<_Float16> X((size_t) T * K), W((size_t) N * K);
    for (size_t i = 0; i < X.size(); ++i) X[i] = (_Float16) (((int) (i % 7)) - 3) * (_Float16) 0.125f;
    for (size_t i = 0; i < W.size(); ++i) W[i] = (_Float16) (((int) (i % 5)) - 2) * (_Float16) 0.25f;
    _Float16 *dX, *dW; float* dY;
    hipMalloc(&dX, X.size() * 2); hipMalloc(&dW, W.size() * 2); hipMalloc(&dY, (size_t) T * N * 4);
    hipMemcpy(dX, X.data(), X.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(dW, W.data(), W.size() * 2, hipMemcpyHostToDevice);
    hipMemset(dY, 0, (size_t) T * N * 4);
    const int mt = (T + 63) / 64, grid = mt * ((N + 127) / 128);
    kernel_lo<<<grid, 256>>>(dX, dW, dY, T, N, K, N, 0, K, K);
    printf("  kernel: %s\n", hipGetErrorString(hipGetLastError()));
    std::vector<float> got((size_t) T * N);
    hipMemcpy(got.data(), dY, got.size() * 4, hipMemcpyDeviceToHost);
    std::vector<float> ref((size_t) T * N, 0.0f);
    for (int r = 0; r < T; ++r)
        for (int c = 0; c < N; ++c) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) s += (double) (float) X[(size_t) r * K + k] * (double) (float) W[(size_t) c * K + k];
            ref[(size_t) r * N + c] = (float) s;
        }
    int bad = 0, first = -1; double worst = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = std::fabs((double) ref[i] - (double) got[i]);
        if (d > 1e-3) { if (first < 0) first = (int) i; ++bad; if (d > worst) worst = d; }
    }
    printf("  differ %d / %zu   first (r=%d c=%d)  ref=%.4f got=%.4f  worst=%.4g\n", bad, ref.size(),
           first >= 0 ? first / N : -1, first >= 0 ? first % N : -1,
           first >= 0 ? ref[first] : 0.f, first >= 0 ? got[first] : 0.f, worst);
    printf("  ref[0]=%.3f got[0]=%.3f   ref[1]=%.3f got[1]=%.3f\n", ref[0], got[0], ref[1], got[1]);
    return bad != 0;
}
