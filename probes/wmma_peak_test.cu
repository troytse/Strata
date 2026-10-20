// What IS the peak of each WMMA flavour on gfx1151?  Both kernels issue nothing but WMMA on register operands (no LDS, no
// global memory), one accumulator chain a lane, so the number is the instruction's own issue rate.  This settles whether
// int8 has any compute advantage over fp16 on this part - the roofline reference says both are 59.39 "same peak class".
#include <hip/hip_runtime.h>
#include <cstdio>

typedef int i8v4 __attribute__((ext_vector_type(4)));
typedef int i8v8 __attribute__((ext_vector_type(8)));
typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef float f8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ i8v8 wmma_i8(i8v4 a, i8v4 b, i8v8 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}
__device__ __forceinline__ f8 wmma_f16(h16 a, h16 b, f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

// N independent chains a lane: enough to cover the MMA latency without spilling.
template <int CH>
__global__ void peak_i8(int* out, int iters) {
    i8v4 a{1, 1, 1, 1}, b{1, 1, 1, 1};
    i8v8 c[CH];
#pragma unroll
    for (int i = 0; i < CH; ++i) c[i] = i8v8{0, 0, 0, 0, 0, 0, 0, 0};
    for (int t = 0; t < iters; ++t) {
#pragma unroll
        for (int i = 0; i < CH; ++i) c[i] = wmma_i8(a, b, c[i]);
    }
    int s = 0;
#pragma unroll
    for (int i = 0; i < CH; ++i) s += c[i][0];
    if (s == 12345) out[threadIdx.x] = s;
}

template <int CH>
__global__ void peak_f16(int* out, int iters) {
    h16 a, b;
#pragma unroll
    for (int i = 0; i < 16; ++i) { a[i] = (_Float16) 1; b[i] = (_Float16) 1; }
    f8 c[CH];
#pragma unroll
    for (int i = 0; i < CH; ++i) c[i] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    for (int t = 0; t < iters; ++t) {
#pragma unroll
        for (int i = 0; i < CH; ++i) c[i] = wmma_f16(a, b, c[i]);
    }
    float s = 0;
#pragma unroll
    for (int i = 0; i < CH; ++i) s += c[i][0];
    if (s == 12345.0f) out[threadIdx.x] = (int) s;
}

template <typename F>
static double run(F launch, int blocks, int iters, double ops) {
    int* d; hipMalloc(&d, 256 * 4);
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    launch(); hipDeviceSynchronize();
    float best = 1e9f;
    for (int r = 0; r < 3; ++r) {
        hipEventRecord(e0); launch(); hipEventRecord(e1); hipEventSynchronize(e1);
        float ms = 0; hipEventElapsedTime(&ms, e0, e1); if (ms < best) best = ms;
    }
    hipFree(d);
    return ops / (best / 1e3) / 1e12;   // TOPS / TFLOP/s
}

int main() {
    const int blocks = 40 * 4, iters = 20000, CH = 8;   // 160 blocks, 8 chains
    // ops = blocks x waves(8) x lanes(32) ... a WMMA is a 16x16x16 matrix product = 8192 MAC = 16384 FLOP, per WAVE.
    const double wmmas = (double) blocks * 8.0 * (double) iters * CH;
    const double flop = wmmas * 2.0 * 16.0 * 16.0 * 16.0;
    std::printf("  wave-level WMMAs issued: %.3g\n", wmmas);
    for (int b : {40, 160, 320}) {
        (void) b;
    }
    double t8 = run([&] { peak_i8<CH><<<blocks, 256>>>(nullptr, iters); }, blocks, iters, flop);
    double tf = run([&] { peak_f16<CH><<<blocks, 256>>>(nullptr, iters); }, blocks, iters, flop);
    std::printf("  INT8 WMMA peak: %6.2f TOP/s   (%.0f%% of 59.39)\n", t8, 100.0 * t8 / 59.39);
    std::printf("  FP16 WMMA peak: %6.2f TFLOP/s (%.0f%% of 59.39)\n", tf, 100.0 * tf / 59.39);
    std::printf("  ratio int8/fp16 = %.2f\n", t8 / tf);
    return 0;
}
