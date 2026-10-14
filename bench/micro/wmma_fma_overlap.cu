// bench/micro/wmma_fma_overlap.cu - does v_fma_f32 issue while a v_wmma_i32_16x16x16_iu8 is in flight?
//
// Why this decides the expert-kernel strategy: docs/ROCMFP4-STRATA-FINDINGS.md 8c measures one WMMA at ~36
// SIMD cycles and one v_fma_f32 at ~1.1 (26.4 TMAC/s and 6.8 GFMA/s on gfx1151, 20 CUs, 80 SIMDs, 2.9 GHz).
// The Q4_K gate/up body is 48 WMMA against 1362 v_*_f32 + 419 s_delay_alu (section 8a), i.e. the two streams
// cost roughly the same number of cycles.
//
//   - If the FMA stream hides behind the WMMA, the kernel's ceiling stays 26.4 TMAC/s and its 8.08 TMAC/s is
//     all stalls: the fix is occupancy / not draining at every stage barrier, and up to 3x is available.
//   - If it does not overlap, the ceiling for a body with this instruction mix is about half of 26.4, i.e.
//     ~14.8 TMAC/s, the kernel is at 55% of *that*, and the only remaining route is fewer instructions -
//     which section 8a already closed. The expert line would then be essentially finished.
//
// Three kernels, same shapes: WMMA only, FMA only, and the two interleaved in one body. Compare the mixed
// time against max(WMMA, FMA) and against WMMA + FMA.
//
//   hipcc --offload-arch=gfx1151 -O3 -o /tmp/overlap bench/micro/wmma_fma_overlap.cu && /tmp/overlap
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

// One WMMA and FMA_SLOT independent FMAs per iteration, so the ratio is a knob and the two streams are
// independent (no value flows from the WMMA result into the FMA chain).
template <int FMA_SLOT>
__global__ void mixed(int iters, int* __restrict__ out, float* __restrict__ fout) {
    const int seed = (threadIdx.x & 31) + blockIdx.x * 7;
    const nw_ab a = seed_ab(seed), b = seed_ab(seed + 11);
    nw_i8 acc = seed_i8(seed);
    float f[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) f[i] = (float) (seed + i) * 0.5f;
    const float k = 1.0000001f;
    for (int it = 0; it < iters; ++it) {
        acc = wmma_iu8(a, b, acc);
#pragma unroll
        for (int j = 0; j < FMA_SLOT; ++j) f[j & 7] = fmaf(f[j & 7], k, 0.5f);
    }
    int s = acc[0] + acc[7];
    if (s == 123456789) out[threadIdx.x] = s;
    float t = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) t += f[i];
    if (t == 123456.0f) fout[threadIdx.x] = t;
}

// The FMA stream on its own, at the same count per iteration as the mixed case (the reference the mixed time
// has to be compared against).
__global__ void fma_only(int iters, float* __restrict__ fout) {
    const int seed = (threadIdx.x & 31) + blockIdx.x * 7;
    float f[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) f[i] = (float) (seed + i) * 0.5f;
    const float k = 1.0000001f;
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int j = 0; j < 36; ++j) f[j & 7] = fmaf(f[j & 7], k, 0.5f);
    }
    float t = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) t += f[i];
    if (t == 123456.0f) fout[threadIdx.x] = t;
}

static void run_fma_only(int blocks, int iters, int reps) {
    float* fout = nullptr;
    hipMalloc(&fout, 256 * sizeof(float));
    hipEvent_t t0, t1;
    hipEventCreate(&t0);
    hipEventCreate(&t1);
    fma_only<<<blocks, 256>>>(iters, fout);
    hipDeviceSynchronize();
    hipEventRecord(t0);
    for (int r = 0; r < reps; ++r) fma_only<<<blocks, 256>>>(iters, fout);
    hipEventRecord(t1);
    hipEventSynchronize(t1);
    float ms = 0;
    hipEventElapsedTime(&ms, t0, t1);
    const double cyc = (ms / 1000.0) * 2.9e9 * 80.0 / ((double) iters * reps);
    printf("  %-22s %8.2f ms   %6.1f cycles/iter/SIMD   (36 fma)\n", "0 wmma + 36 fma", ms / reps, cyc);
    hipFree(fout);
}

template <int FMA_SLOT>
static void run(int blocks, int iters, int reps, const char* what) {
    int* out = nullptr;
    float* fout = nullptr;
    hipMalloc(&out, 256 * sizeof(int));
    hipMalloc(&fout, 256 * sizeof(float));
    hipEvent_t t0, t1;
    hipEventCreate(&t0);
    hipEventCreate(&t1);
    mixed<FMA_SLOT><<<blocks, 256>>>(iters, out, fout);
    hipDeviceSynchronize();
    hipEventRecord(t0);
    for (int r = 0; r < reps; ++r) mixed<FMA_SLOT><<<blocks, 256>>>(iters, out, fout);
    hipEventRecord(t1);
    hipEventSynchronize(t1);
    float ms = 0;
    hipEventElapsedTime(&ms, t0, t1);
    // cycles per iteration per SIMD: total SIMD-cycles / (SIMDs * iterations)
    const double simd = 80.0;   // 20 CUs * 4 SIMD
    const double ghz = 2.9e9;
    const double cyc = (ms / 1000.0) * ghz * simd / ((double) iters * reps);
    const double macs = (double) blocks * 256.0 / 32.0 * (double) iters * reps * 4096.0;
    printf("  %-22s %8.2f ms   %6.1f cycles/iter/SIMD   %6.1f TMAC/s\n", what, ms / reps, cyc,
           macs / (ms / 1000.0) / 1e12);
    hipFree(out);
    hipFree(fout);
}

int main(int argc, char** argv) {
    hipDeviceProp_t p{};
    hipGetDeviceProperties(&p, 0);
    printf("%s (%s), %d CUs, warpSize %d, clock %.0f MHz\n", p.name, p.gcnArchName, p.multiProcessorCount,
           p.warpSize, p.clockRate / 1000.0);
    const int iters = argc > 1 ? atoi(argv[1]) : 20000;
    const int reps = 5;
    const int blocks = 640;
    printf("iters=%d reps=%d blocks=%d (one chain: the loop carries the WMMA dependency)\n", iters, reps, blocks);
    printf("--- WMMA alone, no FMA ---\n");
    run<0>(blocks, iters, reps, "1 wmma");
    printf("--- FMA alone, 36 an iteration (the reference for the 36-fma mixed case) ---\n");
    run_fma_only(blocks, iters, reps);
    printf("--- mixed: 1 wmma + FMA_SLOT fma per iteration ---\n");
    run<1>(blocks, iters, reps, "1 wmma + 1 fma");
    run<8>(blocks, iters, reps, "1 wmma + 8 fma");
    run<18>(blocks, iters, reps, "1 wmma + 18 fma");
    run<36>(blocks, iters, reps, "1 wmma + 36 fma");
    run<72>(blocks, iters, reps, "1 wmma + 72 fma");
    return 0;
}
