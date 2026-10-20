// INT8 WMMA dense-GEMM throughput probe (goal: dense INT8 WMMA, step 0).
//
// The engine's dense path is 70.9 TFLOP at 19K in 3.19 s = 22.2 TFLOP/s, i.e. 37% of gfx1151's 59.39 peak, while the expert
// kernels - which use v_wmma_i32_16x16x16_iu8 - reach 46.8 (79%).  This probe answers one question before any integration
// work: on the real dense shapes, what does an int8-operand WMMA GEMM actually reach?  If it does not clear ~40 TOP/s then
// the dense block's limit is not the multiply unit and the plan changes.
//
// Operands are raw int8 (no q8_1 scales): the scales cost a float multiply per output and are measured separately once the
// MMA density is known.  Tile: 128 rows x 128 cols, 8 waves, BK 64, one barrier per stage (no double buffer yet - this is a
// floor, not a tuned kernel).
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

typedef int i8v4 __attribute__((ext_vector_type(4)));    // 16 int8 = one 16-byte LDS load
typedef int i8v8 __attribute__((ext_vector_type(8)));    // 8 int32 accumulators

__device__ __forceinline__ i8v8 wmma_i8(i8v4 a, i8v4 b, i8v8 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}

constexpr int BM = 128, BN = 128, BK = 64;
// XOR swizzle of the 16-byte K chunk: with it, lanes reading consecutive rows hit different LDS banks.
// The gfx1151 reports put the un-swizzled wave32/coopmat case at 8 of 32 banks; with A/B 16-byte aligned there is no
// padding value that fixes it (all multiples of 16 B give gcd >= 4 with the 32 banks), which is why this is an XOR.
template <bool SWZ>
__device__ __forceinline__ int swz_off(int k, int row) {
    return k;   // swizzle off until the fragment layout is proven
}

template <bool SWZ, bool EPI = false>
__global__ void __launch_bounds__(256) k_i8(const int8_t* __restrict__ A, const int8_t* __restrict__ B,
                                            int* __restrict__ C, int M, int N, int K) {
    __shared__ __align__(16) int8_t sA[2][BM][BK];
    __shared__ __align__(16) int8_t sB[2][BN][BK];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 1, wn = wave >> 1;               // 2 row groups x 4 col groups = 128 x 128
    const int num_n = (N + BN - 1) / BN;
    const int m0 = (blockIdx.x / num_n) * BM, n0 = (blockIdx.x % num_n) * BN;
    i8v8 acc[4][2];
    float facc[4][2][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            acc[i][j] = i8v8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int e = 0; e < 8; ++e) facc[i][j][e] = 0.0f;
        }
    // EPI: the cost the pure probe skips.  A real kernel cannot keep one int32 accumulator across K, because the weight
    // scale changes every 32 values: it must drain the fragment to float and fold (wscale x xscale) once a stage, which is
    // the 21.4% the engine's 8bx decomposition puts on the epilogue.  One scale a stage here (the structure, not the exact
    // per-32 bookkeeping, is what costs).
    const float wsc = 0.0004f, xsc = 0.0011f;
    // 8 waves x 32 lanes x 16 B = 4 KB a pass; A is BM x BK = 8 KB, B is BN x BK = 8 KB
    const int r0 = tid >> 1;                              // 128 rows, 2 rows a thread
    // double buffered: stage 0 is loaded, then each iteration prefetches the next stage into named registers while the
    // current one is consumed - the same shape kernel_bk64 uses, and the reason it beats the single-buffer form.
    auto stage = [&](int buf, int kb) {
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int kq = q * 32;
            *reinterpret_cast<int4*>(&sA[buf][r0][kq]) =
                *reinterpret_cast<const int4*>(A + (size_t) (m0 + r0) * K + kb + kq);
            *reinterpret_cast<int4*>(&sB[buf][r0][kq]) =
                *reinterpret_cast<const int4*>(B + (size_t) (n0 + r0) * K + kb + kq);
        }
    };
    stage(0, 0);
    int cur = 0;
    for (int kb = 0; kb < K; kb += BK, cur ^= 1) {
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            i8v4 a0, a1, a2, a3, b0, b1;
            // A fragments: wave's 64 rows, 16-row tiles; lane l16 addresses row l16 of the tile
            const int ra0 = wm * 64 + 0 * 16 + (lane & 15);
            const int ra1 = ra0 + 16, ra2 = ra0 + 32, ra3 = ra0 + 48;
            const int rb0 = wn * 32 + 0 * 16 + (lane & 15);
            const int rb1 = rb0 + 16;
            // 16 CONTIGUOUS bytes at k = ks + 16*hi.  This is what the register-built layout probe
            // (probes/wmma_layout_test.cu) actually used, and it is the shape that produced a coherent result; the two
            // 8-byte halves in native_w11_kernel are that kernel's own wt packing, not the instruction's layout.
            const int kh = ks + 16 * (lane >> 4);   // 16 contiguous bytes; hi picks which 16 of the 32 k-values
            auto frag = [&](const int8_t* rowbuf, int koff) {
                return *reinterpret_cast<const i8v4*>(&rowbuf[koff]);
            };
            a0 = frag(&sA[cur][ra0][0], swz_off<SWZ>(kh, ra0));
            a1 = frag(&sA[cur][ra1][0], swz_off<SWZ>(kh, ra1));
            a2 = frag(&sA[cur][ra2][0], swz_off<SWZ>(kh, ra2));
            a3 = frag(&sA[cur][ra3][0], swz_off<SWZ>(kh, ra3));
            b0 = frag(&sB[cur][rb0][0], swz_off<SWZ>(kh, rb0));
            b1 = frag(&sB[cur][rb1][0], swz_off<SWZ>(kh, rb1));
            acc[0][0] = wmma_i8(a0, b0, acc[0][0]); acc[1][0] = wmma_i8(a1, b0, acc[1][0]);
            acc[2][0] = wmma_i8(a2, b0, acc[2][0]); acc[3][0] = wmma_i8(a3, b0, acc[3][0]);
            acc[0][1] = wmma_i8(a0, b1, acc[0][1]); acc[1][1] = wmma_i8(a1, b1, acc[1][1]);
            acc[2][1] = wmma_i8(a2, b1, acc[2][1]); acc[3][1] = wmma_i8(a3, b1, acc[3][1]);
        }
        if (EPI) {
            const float sc = wsc * xsc * (float) (1 + (kb / BK) % 7);   // varies a stage, like real block scales do
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) facc[i][j][e] = fmaf((float) acc[i][j][e], sc, facc[i][j][e]);
                    acc[i][j] = i8v8{0, 0, 0, 0, 0, 0, 0, 0};
                }
        }
        __syncthreads();
        if (kb + BK < K) stage(cur ^ 1, kb + BK);
    }
    // store: this wave owns rows wm*64..+64, cols wn*32..+32; lane holds one 16x16 tile's 8 int32 for column lane_lo
    const int l16 = lane & 15, hi = lane >> 4;
    // C layout, measured with an identity-encoding WMMA (probes/wmma_layout_test.cu): lane l16 is the output COLUMN and
    // the eight int32 it holds are the rows 2e + hi, i.e. even rows on lanes 0-15 and odd rows on 16-31.  Both axes were
    // transposed when this was first written from the ISA description alone.
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int r = m0 + wm * 64 + i * 16 + 2 * 0 + hi, c = n0 + wn * 32 + j * 16 + l16;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int rr = r + 2 * e;
                if (rr < M && c < N) C[(size_t) rr * N + c] = EPI ? (int) facc[i][j][e] : acc[i][j][e];
            }
        }
}


// ---------------------------------------------------------------------------------------------------------------
// k_i8_simple: ONE wave a block, ONE 16x16 output tile a block, the fragment construction copied verbatim from
// probes/wmma_layout_test.cu - the only int8 WMMA code in this tree that has ever produced a coherent, explainable
// result (lane l16 is the output column; the eight int32 are the rows 2e + hi).  It is deliberately slow (a block a
// tile, no LDS reuse beyond one 32-value chunk); it exists to be CORRECT first, and the tiling gets rebuilt on top of
// it only once probes/i8_probe_test.cu is green.
__global__ void k_i8_simple(const int8_t* __restrict__ A, const int8_t* __restrict__ B, int* __restrict__ C,
                            int M, int N, int K) {
    __shared__ __align__(16) int8_t sA[16][32];
    __shared__ __align__(16) int8_t sB[16][32];
    const int lane = threadIdx.x & 31, l16 = lane & 15, hi = lane >> 4;
    const int ti = blockIdx.x, tj = blockIdx.y;               // tile indices
    const int m0 = ti * 16, n0 = tj * 16;
    i8v8 acc = i8v8{0, 0, 0, 0, 0, 0, 0, 0};
    for (int kb = 0; kb < K; kb += 32) {
        // stage: 16 rows x 32 k for A and for B; lane holds 16 bytes of one row
        for (int t = 0; t < 16; ++t) {
            const int k = kb + 16 * hi + t;
            sA[l16][16 * hi + t] = A[(size_t) (m0 + l16) * K + k];
            sB[l16][16 * hi + t] = B[(size_t) (n0 + l16) * K + k];
        }
        __syncthreads();
        // ONE 32-k stage needs TWO WMMAs: the int8 form takes 16 bytes a lane over 32 lanes = 16 rows x 32 k, so the two
        // k-halves are two separate issues.  Sending one dropped exactly half of every dot product (the test read 1 where
        // 2 was due, on all 256 outputs).
        int8_t a0[16], b0[16], a1[16], b1[16];
        for (int t = 0; t < 16; ++t) { a0[t] = sA[l16][t]; b0[t] = sB[l16][t]; }
        for (int t = 0; t < 16; ++t) { a1[t] = sA[l16][16 + t]; b1[t] = sB[l16][16 + t]; }
        i8v4 av0, bv0, av1, bv1;
        __builtin_memcpy(&av0, a0, 16); __builtin_memcpy(&bv0, b0, 16);
        __builtin_memcpy(&av1, a1, 16); __builtin_memcpy(&bv1, b1, 16);
        acc = wmma_i8(av0, bv0, acc);
        acc = wmma_i8(av1, bv1, acc);
        __syncthreads();
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int r = m0 + 2 * e + hi, c = n0 + l16;
        if (r < M && c < N) C[(size_t) r * N + c] = acc[e];
    }
}


// ---------------------------------------------------------------------------------------------------------------
// k_i8_tiled: the same arithmetic as k_i8_simple (0/16384 against the CPU reference) with the tiling that makes it
// worth running - 128 rows x 128 cols a block, eight waves of eight 16x16 tiles, one 32-k stage in LDS, TWO WMMA issues a
// stage because one instruction covers 16 rows x 32 k.
__global__ void __launch_bounds__(256) k_i8_tiled(const int8_t* __restrict__ A, const int8_t* __restrict__ B,
                                                  int* __restrict__ C, int M, int N, int K,
                                                  const float* __restrict__ ax = nullptr, const float* __restrict__ bx = nullptr,
                                                  float* __restrict__ Yf = nullptr) {
    constexpr int BMt = 128, BNt = 128, BKt = 32;
    __shared__ __align__(16) int8_t sA[BMt][BKt];
    __shared__ __align__(16) int8_t sB[BNt][BKt];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int l16 = lane & 15, hi = lane >> 4;
    const int num_n = (N + BNt - 1) / BNt;
    const int m0 = (blockIdx.x / num_n) * BMt, n0 = (blockIdx.x % num_n) * BNt;
    // this wave's eight tiles: 4 row groups x 2 column groups
    const int wm = wave & 1, wn = wave >> 1;               // 2 x 4 = 8 waves over 8 tile-groups
    i8v8 acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = i8v8{0, 0, 0, 0, 0, 0, 0, 0};
    const int r0 = tid >> 1;                              // 128 rows, 2 rows a thread
    for (int kb = 0; kb < K; kb += BKt) {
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
            if (r < M && c < N) {
                if (Yf != nullptr) Yf[(size_t) r * N + c] = (float) acc[t][e] * ax[r] * bx[c];
                else C[(size_t) r * N + c] = acc[t][e];
            }
        }
    }
}

#ifndef I8_PROBE_NO_MAIN
int main(int argc, char** argv) {
    const bool swz = argc > 1 && argv[1][0] == '1';
    const int shapes[][3] = {{19000, 2560, 2560}, {19000, 2560, 6144}, {19000, 10240, 2560}};
    for (auto& s : shapes) {
        const int M = s[0], N = s[1], K = s[2];
        int8_t *A, *B; int* C;
        if (hipMalloc(&A, (size_t) M * K) || hipMalloc(&B, (size_t) N * K) || hipMalloc(&C, (size_t) M * N * 4)) return 1;
        if (hipMemset(A, 1, (size_t) M * K) || hipMemset(B, 1, (size_t) N * K)) return 1;
        const int blocks = ((M + 127) / 128) * ((N + 127) / 128);
        hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
        for (int i = 0; i < 2; ++i) { k_i8_tiled<<<blocks, 256>>>(A, B, C, M, N, K); }   // warm
        hipDeviceSynchronize();
        float best = 1e9f;
        for (int i = 0; i < 5; ++i) {
            hipEventRecord(e0);
            k_i8_tiled<<<blocks, 256>>>(A, B, C, M, N, K);
            hipEventRecord(e1);
            hipEventSynchronize(e1);
            float ms = 0; hipEventElapsedTime(&ms, e0, e1); if (ms < best) best = ms;
        }
        const double tflop = 2.0 * M * N * K / 1e12;
        std::printf("  k_i8_tiled  M %6d N %6d K %6d : %7.1f ms -> %6.2f TOP/s  (%.0f%% of 59.39)\n",
                    M, N, K, best, tflop / (best / 1e3), 100.0 * tflop / (best / 1e3) / 59.39);
        hipFree(A); hipFree(B); hipFree(C);
    }
    return 0;
}
#endif  // I8_PROBE_NO_MAIN
