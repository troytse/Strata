// bench/micro/wmma_i8_rate.cu - the issue rate of the instruction the prompt experts are built on.
//
// Why this exists: docs/ROCMFP4-STRATA-FINDINGS.md sections 4 and 8a say the fused prompt-expert kernel runs at
// 7.65-8.08 TMAC/s against "15-16.5 TMAC/s" quoted for the dense WMMA GEMM, which is the whole basis for
// believing there is 2x left in it.  But the two halves of that same call use different weight formats -
// gate/up is Q4_K (144-byte blocks, a per-32 scale AND a minimum) and down is Q4_0_ROCMFP4_FAST (17-byte blocks,
// no minimum) - and they run at the SAME rate (8.08 against 8.02 TMAC/s, 9,554 tokens).  So the block format and
// its decode are not the limiter.  What is left is the instruction itself.
//
// This kernel does nothing but issue v_wmma_i32_16x16x16_iu8 on registers, so it measures the ceiling that the
// expert kernel's 8 TMAC/s has to be judged against.  CHAINS is the number of independent accumulators: 1 shows
// the dependency-limited rate, the larger values the issue-limited one.
//
//   hipcc --offload-arch=gfx1151 -O3 -o /tmp/wmma_rate bench/micro/wmma_i8_rate.cu && /tmp/wmma_rate
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>

typedef int nw_ab __attribute__((ext_vector_type(4)));
typedef int nw_i8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ nw_i8 wmma_iu8(nw_ab a, nw_ab b, nw_i8 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}
// (findings 8gq) the 4-bit integer WMMA: the same 16x16x16 integer accumulation, but the A and B fragments are
// HALF the int8 ones (two ints a lane instead of four) because the operands are nibbles.  The engine's Q4_K
// gate/up path holds 4-bit weights and unpacks them to int8 for the iu8 form; this measures whether feeding the
// nibbles straight in is worth anything.  The MACs an instruction moves are the same either way (4096), so the
// question is the issue rate and the register pressure, not the arithmetic.
typedef int nw_ab2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ nw_i8 wmma_iu4(nw_ab2 a, nw_ab2 b, nw_i8 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c, false);
}
__device__ __forceinline__ nw_ab2 seed_ab2(int s) { return nw_ab2{s, s + 1}; }
__device__ __forceinline__ nw_ab nw_v_(uint4 v) { return nw_ab{(int) v.x, (int) v.y, (int) v.z, (int) v.w}; }
__device__ __forceinline__ nw_ab seed_ab(int s) { return nw_ab{s, s + 1, s + 2, s + 3}; }
__device__ __forceinline__ nw_i8 seed_i8(int s) { return nw_i8{s, s + 1, s + 2, s + 3, s + 4, s + 5, s + 6, s + 7}; }

// The dense prompt path (src/prefill/wmma_gemm.cu) uses the FP16 form, not the int8 one, and its epilogue is
// nearly free (the accumulator is already f32).  Whether the experts could escape their own epilogue by moving
// to FP16 therefore turns on whether FP16 WMMA is faster, equal or slower than IU8 on this part.
typedef _Float16 h16 __attribute__((ext_vector_type(16)));   // the fragment shape WmmaTraits<_Float16> uses
typedef float f8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ f8 wmma_f16(h16 a, h16 b, f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

template <int CHAINS>
__global__ void wmma_f16_rate(int iters, float* __restrict__ out) {
    const int seed = (threadIdx.x & 31) + blockIdx.x * 7;
    h16 a, b;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        a[i] = (_Float16) (seed * 0.001f * (i + 1));
        b[i] = (_Float16) (seed * 0.002f * (i + 1));
    }
    f8 acc[CHAINS];
#pragma unroll
    for (int c = 0; c < CHAINS; ++c)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[c][i] = (float) (seed + c + i) * 0.001f;
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int c = 0; c < CHAINS; ++c) acc[c] = wmma_f16(a, b, acc[c]);
    }
    float s = 0;
#pragma unroll
    for (int c = 0; c < CHAINS; ++c) s += acc[c][0] + acc[c][7];
    if (s == 123456.0f) out[threadIdx.x] = s;
}

template <int CHAINS>
static void run_wmma_f16(int blocks, int iters, int reps) {
    float* out = nullptr;
    hipMalloc(&out, 256 * sizeof(float));
    hipEvent_t t0, t1;
    hipEventCreate(&t0);
    hipEventCreate(&t1);
    wmma_f16_rate<CHAINS><<<blocks, 256>>>(iters, out);
    hipDeviceSynchronize();
    hipEventRecord(t0);
    for (int r = 0; r < reps; ++r) wmma_f16_rate<CHAINS><<<blocks, 256>>>(iters, out);
    hipEventRecord(t1);
    hipEventSynchronize(t1);
    float ms = 0;
    hipEventElapsedTime(&ms, t0, t1);
    const double waves = (double) blocks * 256.0 / 32.0;
    const double macs = waves * (double) iters * CHAINS * 4096.0 * reps;
    printf("  wmma_f16 chains=%d blocks=%-5d %5.2f ms  %8.1f GWMAC/s  %6.1f TMAC/s\n", CHAINS, blocks,
           ms / reps, macs / (ms / 1000.0) / 1e9, macs / (ms / 1000.0) / 1e12);
    hipFree(out);
}

template <int CHAINS>
__global__ void wmma_rate(int iters, int* __restrict__ out) {
    const int seed = (threadIdx.x & 31) + blockIdx.x * 7;
    const nw_ab a = seed_ab(seed), b = seed_ab(seed + 11);
    nw_i8 acc[CHAINS];
#pragma unroll
    for (int c = 0; c < CHAINS; ++c) acc[c] = seed_i8(seed + c);
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int c = 0; c < CHAINS; ++c) acc[c] = wmma_iu8(a, b, acc[c]);
    }
    int s = 0;
#pragma unroll
    for (int c = 0; c < CHAINS; ++c) s += acc[c][0] + acc[c][7];
    if (s == 123456789) out[threadIdx.x] = s;   // never taken: it only keeps the loop from being dead code
}

// The other half of the comparison: the epilogue is v_fma/v_mul/v_add_f32, so its ceiling matters too.
template <int CHAINS>
__global__ void fma_rate(int iters, float* __restrict__ out) {
    float a[CHAINS];
#pragma unroll
    for (int i = 0; i < CHAINS; ++i) a[i] = (float) (threadIdx.x + i) * 0.5f;
    const float k = 1.0000001f;
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int i = 0; i < CHAINS; ++i) a[i] = fmaf(a[i], k, 0.5f);
    }
    float s = 0;
#pragma unroll
    for (int i = 0; i < CHAINS; ++i) s += a[i];
    if (s == 123456.0f) out[threadIdx.x] = s;
}

template <int CHAINS>
static void run_wmma(int blocks, int iters, int reps) {
    int* out = nullptr;
    hipMalloc(&out, 256 * sizeof(int));
    hipEvent_t t0, t1;
    hipEventCreate(&t0);
    hipEventCreate(&t1);
    wmma_rate<CHAINS><<<blocks, 256>>>(iters, out);   // warm
    hipDeviceSynchronize();
    hipEventRecord(t0);
    for (int r = 0; r < reps; ++r) wmma_rate<CHAINS><<<blocks, 256>>>(iters, out);
    hipEventRecord(t1);
    hipEventSynchronize(t1);
    float ms = 0;
    hipEventElapsedTime(&ms, t0, t1);
    const double waves = (double) blocks * 256.0 / 32.0;
    const double macs = waves * (double) iters * CHAINS * 4096.0 * reps;   // 16x16x16 per WMMA
    printf("  wmma  chains=%d blocks=%-5d %8.2f ms  %8.1f GWMAC/s  %6.1f TMAC/s\n",
           CHAINS, blocks, ms / reps, macs / (ms / 1000.0) / 1e9, macs / (ms / 1000.0) / 1e12);
    hipFree(out);
}

template <int CHAINS>
__global__ void wmma4_rate(int iters, int* __restrict__ out) {
    const int seed = (threadIdx.x & 31) + blockIdx.x * 7;
    const nw_ab2 a = seed_ab2(seed), b = seed_ab2(seed + 11);
    nw_i8 acc[CHAINS];
#pragma unroll
    for (int c = 0; c < CHAINS; ++c) acc[c] = seed_i8(seed + c);
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int c = 0; c < CHAINS; ++c) acc[c] = wmma_iu4(a, b, acc[c]);
    }
    int s = 0;
#pragma unroll
    for (int c = 0; c < CHAINS; ++c) s += acc[c][0] + acc[c][7];
    if (s == 123456789) out[threadIdx.x] = s;
}

template <int CHAINS>
static void run_wmma4(int blocks, int iters, int reps) {
    int* out = nullptr;
    hipMalloc(&out, 256 * sizeof(int));
    hipEvent_t t0, t1;
    hipEventCreate(&t0);
    hipEventCreate(&t1);
    wmma4_rate<CHAINS><<<blocks, 256>>>(iters, out);
    hipDeviceSynchronize();
    hipEventRecord(t0);
    for (int r = 0; r < reps; ++r) wmma4_rate<CHAINS><<<blocks, 256>>>(iters, out);
    hipEventRecord(t1);
    hipEventSynchronize(t1);
    float ms = 0;
    hipEventElapsedTime(&ms, t0, t1);
    const double waves = (double) blocks * 256.0 / 32.0;
    const double macs = waves * (double) iters * CHAINS * 4096.0 * reps;
    printf("  wmma4 chains=%d blocks=%-5d %8.2f ms  %8.1f GWMAC/s  %6.1f TMAC/s\n",
           CHAINS, blocks, ms / reps, macs / (ms / 1000.0) / 1e9, macs / (ms / 1000.0) / 1e12);
    hipFree(out);
}

template <int CHAINS>
static void run_fma(int blocks, int iters, int reps) {
    float* out = nullptr;
    hipMalloc(&out, 256 * sizeof(float));
    hipEvent_t t0, t1;
    hipEventCreate(&t0);
    hipEventCreate(&t1);
    fma_rate<CHAINS><<<blocks, 256>>>(iters, out);
    hipDeviceSynchronize();
    hipEventRecord(t0);
    for (int r = 0; r < reps; ++r) fma_rate<CHAINS><<<blocks, 256>>>(iters, out);
    hipEventRecord(t1);
    hipEventSynchronize(t1);
    float ms = 0;
    hipEventElapsedTime(&ms, t0, t1);
    const double lanes = (double) blocks * 256.0;
    const double ops = lanes * (double) iters * CHAINS * reps;
    printf("  fma32 chains=%d blocks=%-5d %8.2f ms  %8.1f GFMA/s\n", CHAINS, blocks, ms / reps,
           ops / (ms / 1000.0) / 1e9);
    hipFree(out);
}

// ---- findings 8p: the two expert inner loops, side by side -----------------------------------------
//
// Arm A is what native_w11_kernel does now, per (h, mt) - i.e. per WMMA: fetch the A fragment with one LDS
// uint4 read, issue the int8 WMMA, then the epilogue's eight outputs at five ops each (w0*dx, cvt, fma,
// w1*dx, fma) with the two scales read as a float2 from shared memory.  8bx measured that epilogue at 8.1%
// operand loads + 13.3% arithmetic of the gate/up phase.
// Arm B is 8p: the A fragment is decoded in registers from the raw weight words (16 nibbles -> 16 halves,
// one fma each) and the fp16 WMMA accumulates the scales, so there is no epilogue and no ws load.
// Both arms issue the SAME number of WMMAs at the same shape, so the ratio is the trade and nothing else.
template <int CHAINS>
__global__ void loop_i8_epilogue(int iters, float* __restrict__ out) {
    __shared__ int wt[CHAINS][64];       // the decoded int8 rows (a stand-in for wt[buf][row][WLD])
    __shared__ float ws[CHAINS][8];      // their (w0, w1) pairs (a stand-in for ws[buf][row][4])
    for (int i = threadIdx.x; i < CHAINS * 64; i += blockDim.x) ((int*) wt)[i] = i * 7 + (int) threadIdx.x;
    for (int i = threadIdx.x; i < CHAINS * 8; i += blockDim.x) ((float*) ws)[i] = 0.001f * (i + 1);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const nw_ab b0 = seed_ab(lane), b1 = seed_ab(lane + 5);
    const nw_i8 m = seed_i8(1);
    const float dx = 0.25f, bsum = 3.0f;
    f8 acc[CHAINS];
#pragma unroll
    for (int c = 0; c < CHAINS; ++c)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[c][i] = 0.0f;
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int c = 0; c < CHAINS; ++c) {
            const uint4* ap = reinterpret_cast<const uint4*>(&wt[c][0]);
            const nw_ab A0 = nw_v_(ap[0]), A1 = nw_v_(ap[1]);
            const nw_i8 d = wmma_iu8(A1, b1, wmma_iu8(A0, b0, m));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float2 sw = *reinterpret_cast<const float2*>(&ws[c][(i + lane) & 3]);
                acc[c][i] = fmaf(sw.x * dx, (float) d[i] * 1e-6f, acc[c][i]);
                acc[c][i] = fmaf(sw.y * dx, bsum, acc[c][i]);
            }
        }
    }
    float s = 0;
#pragma unroll
    for (int c = 0; c < CHAINS; ++c) s += acc[c][0] + acc[c][7];
    if (s == 123456.0f) out[threadIdx.x] = s;
}

template <int CHAINS>
__global__ void loop_f16_decode(int iters, float* __restrict__ out) {
    __shared__ unsigned wr[CHAINS][32];  // the raw weight words (the bytes load_unit would have loaded)
    __shared__ float wsd[CHAINS][2];     // their (s0, s1)
    for (int i = threadIdx.x; i < CHAINS * 32; i += blockDim.x) ((unsigned*) wr)[i] = (unsigned) (i * 2654435761u);
    for (int i = threadIdx.x; i < CHAINS * 2; i += blockDim.x) ((float*) wsd)[i] = 0.001f * (i + 1);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    h16 b;
#pragma unroll
    for (int i = 0; i < 16; ++i) b[i] = (_Float16) (0.01f * (lane + i));
    f8 acc[CHAINS];
#pragma unroll
    for (int c = 0; c < CHAINS; ++c)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[c][i] = 0.0f;
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int c = 0; c < CHAINS; ++c) {
            const float s0 = wsd[c][0], s1 = wsd[c][1];
            // TWO fragments and a chained pair, exactly as arm A does two int8 WMMAs - the first version of this
            // arm issued one and the ratio then credited it with work it had not done.
            h16 a0, a1;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const unsigned v0 = wr[c][(lane + i) & 31], v1 = wr[c][(lane + i + 16) & 31];
                a0[i] = (_Float16) fmaf(s0, (float) ((v0 >> (8 * (i & 3))) & 0xF), s1);   // d*sc*q - dmin*m
                a1[i] = (_Float16) fmaf(s1, (float) ((v1 >> (8 * (i & 3))) & 0xF), s0);
            }
            acc[c] = wmma_f16(a1, b, wmma_f16(a0, b, acc[c]));
        }
    }
    float s = 0;
#pragma unroll
    for (int c = 0; c < CHAINS; ++c) s += acc[c][0] + acc[c][7];
    if (s == 123456.0f) out[threadIdx.x] = s;
}

// Arm C is the form the kernel could actually take: the scale is folded at STAGING time (once a weight element,
// and each expert's weights serve ~160 tokens), so shared memory holds the dequantised halves and the inner loop
// is a 64-byte LDS read and two fp16 WMMAs with no decode and no epilogue.  The price against arm A is that the A
// fragment's LDS bytes double - which is why it needs measuring rather than reasoning: 8p as written describes a
// per-lane register decode instead, and that would repeat the decode for every lane and every token.
template <int CHAINS>
__global__ void loop_f16_staged(int iters, float* __restrict__ out) {
    __shared__ _Float16 wt16[CHAINS][64];   // the dequantised halves (a stand-in for a halves wt[][])
    for (int i = threadIdx.x; i < CHAINS * 64; i += blockDim.x) ((_Float16*) wt16)[i] = (_Float16) (0.001f * (i + 1));
    __syncthreads();
    const int lane = threadIdx.x & 31;
    h16 b;
#pragma unroll
    for (int i = 0; i < 16; ++i) b[i] = (_Float16) (0.01f * (lane + i));
    f8 acc[CHAINS];
#pragma unroll
    for (int c = 0; c < CHAINS; ++c)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[c][i] = 0.0f;
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int c = 0; c < CHAINS; ++c) {
            h16 a0, a1;
            __builtin_memcpy(&a0, &wt16[c][(lane + 0) & 31], 32);    // 32 halves: two fragments, 64 B of LDS
            __builtin_memcpy(&a1, &wt16[c][(lane + 16) & 31], 32);
            acc[c] = wmma_f16(a1, b, wmma_f16(a0, b, acc[c]));
        }
    }
    float s = 0;
#pragma unroll
    for (int c = 0; c < CHAINS; ++c) s += acc[c][0] + acc[c][7];
    if (s == 123456.0f) out[threadIdx.x] = s;
}

template <int CHAINS, int WHICH>
static void run_loop(int blocks, int iters, int reps, const char* name) {
    float* out = nullptr;
    hipMalloc(&out, 256 * sizeof(float));
    hipEvent_t t0, t1;
    hipEventCreate(&t0);
    hipEventCreate(&t1);
    if (WHICH == 0) loop_i8_epilogue<CHAINS><<<blocks, 256>>>(iters, out);
    else if (WHICH == 1) loop_f16_decode<CHAINS><<<blocks, 256>>>(iters, out);
    else loop_f16_staged<CHAINS><<<blocks, 256>>>(iters, out);
    hipDeviceSynchronize();
    hipEventRecord(t0);
    for (int r = 0; r < reps; ++r) {
        if (WHICH == 0) loop_i8_epilogue<CHAINS><<<blocks, 256>>>(iters, out);
        else if (WHICH == 1) loop_f16_decode<CHAINS><<<blocks, 256>>>(iters, out);
        else loop_f16_staged<CHAINS><<<blocks, 256>>>(iters, out);
    }
    hipEventRecord(t1);
    hipEventSynchronize(t1);
    float ms = 0;
    hipEventElapsedTime(&ms, t0, t1);
    // A WMMA on this part is per WAVE, not per lane, and `ms` already covers every rep - the first version of
    // this line got the figure 32x high by counting lanes and a second time by reps.
    const double waves = (double) blocks * 256.0 / 32.0;
    const double wmmas = waves * (double) iters * CHAINS * 2.0;          // two a chain, both arms
    printf("  %-22s chains=%d blocks=%-5d %8.2f ms  %8.1f TMAC/s\n", name, CHAINS, blocks, ms / reps,
           wmmas * 16.0 * 16.0 * 16.0 / (ms / 1000.0) / 1e12);
    hipFree(out);
}

int main(int argc, char** argv) {
    int dev = 0;
    hipGetDevice(&dev);
    hipDeviceProp_t p{};
    hipGetDeviceProperties(&p, dev);
    printf("%s (%s), %d CUs, warpSize %d, clock %.0f MHz\n", p.name, p.gcnArchName, p.multiProcessorCount,
           p.warpSize, p.clockRate / 1000.0);
    const int iters = argc > 1 ? atoi(argv[1]) : 4096;
    const int reps = 5;
    printf("iters=%d reps=%d\n", iters, reps);
    printf("--- v_wmma_i32_16x16x16_iu8 ---\n");
    run_wmma<1>(40, iters, reps);
    run_wmma<1>(640, iters, reps);
    run_wmma<2>(640, iters, reps);
    run_wmma<4>(640, iters, reps);
    run_wmma<8>(640, iters, reps);
    run_wmma<4>(2560, iters, reps);
    printf("--- v_wmma_i32_16x16x16_iu4 (findings 8gq: half the fragment registers, same MACs) ---\n");
    run_wmma4<1>(40, iters, reps);
    run_wmma4<1>(640, iters, reps);
    run_wmma4<2>(640, iters, reps);
    run_wmma4<4>(640, iters, reps);
    run_wmma4<8>(640, iters, reps);
    run_wmma4<4>(2560, iters, reps);
    printf("--- v_wmma_f32_16x16x16_f16 (what the dense prompt path uses) ---\n");
    run_wmma_f16<1>(40, iters, reps);
    run_wmma_f16<1>(640, iters, reps);
    run_wmma_f16<4>(640, iters, reps);
    printf("--- v_fma_f32 (the epilogue's ceiling) ---\n");
    run_fma<8>(640, iters, reps);
    run_fma<8>(2560, iters, reps);
    printf("--- findings 8p: the two expert inner loops, same WMMA count each ---\n");
    run_loop<4, 0>(640, iters, reps, "int8 + epilogue");
    run_loop<4, 1>(640, iters, reps, "f16 + register decode");
    run_loop<4, 2>(640, iters, reps, "f16 + staged halves");
    run_loop<8, 0>(640, iters, reps, "int8 + epilogue");
    run_loop<8, 1>(640, iters, reps, "f16 + register decode");
    run_loop<8, 2>(640, iters, reps, "f16 + staged halves");
    return 0;
}
