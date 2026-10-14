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
    printf("--- v_wmma_f32_16x16x16_f16 (what the dense prompt path uses) ---\n");
    run_wmma_f16<1>(40, iters, reps);
    run_wmma_f16<1>(640, iters, reps);
    run_wmma_f16<4>(640, iters, reps);
    printf("--- v_fma_f32 (the epilogue's ceiling) ---\n");
    run_fma<8>(640, iters, reps);
    run_fma<8>(2560, iters, reps);
    return 0;
}
