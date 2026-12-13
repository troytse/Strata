// Kernel-level attribution for the expert projections: the same shape and the same ncols, only the weight type
// changes, so the number that comes out is the type's decode cost and nothing else.
//
//   ./mmvq_type_probe <weights.bin> <type> <n_in> <n_out> <ncols> [iters]
//
// The blob is one expert's rows exactly as the gguf stores them, so no quantizer is involved here.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <strata/kernels/native_mmvq.hpp>

int main(int argc, char** argv) {
    if (argc < 6) { std::fprintf(stderr, "usage: %s <w.bin> <type> <n_in> <n_out> <ncols> [iters]\n", argv[0]); return 2; }
    const char* path = argv[1];
    const int type = std::atoi(argv[2]);
    const int n_in = std::atoi(argv[3]), n_out = std::atoi(argv[4]), ncols = std::atoi(argv[5]);
    const int iters = argc > 6 ? std::atoi(argv[6]) : 200;

    const std::size_t wb = strata::kernels::native_mmvq_weight_bytes(type, n_in, n_out);
    std::vector<unsigned char> host(wb);
    if (std::FILE* f = std::fopen(path, "rb")) {
        if (std::fread(host.data(), 1, wb, f) != wb) { std::fprintf(stderr, "short read\n"); return 1; }
        std::fclose(f);
    } else { std::fprintf(stderr, "cannot open %s\n", path); return 1; }

    void* dw = nullptr; float* dx = nullptr; float* dy = nullptr; void* dq = nullptr;
    hipMalloc(&dw, wb);
    hipMalloc(&dx, sizeof(float) * n_in * ncols);
    hipMalloc(&dy, sizeof(float) * n_out);
    hipMalloc(&dq, strata::kernels::native_q8_1_bytes(n_in, ncols));
    hipMemcpy(dw, host.data(), wb, hipMemcpyHostToDevice);
    std::vector<float> x((std::size_t) n_in * ncols);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = (float) ((int) (i % 17) - 8) * 0.0625f;
    hipMemcpy(dx, x.data(), sizeof(float) * x.size(), hipMemcpyHostToDevice);
    hipStream_t st = nullptr;
    hipStreamCreate(&st);   // the kernels refuse a null stream
    strata::kernels::native_quantize_q8_1(dx, dq, n_in, ncols, st);

    for (int i = 0; i < 20; ++i) strata::kernels::native_mmvq(type, dw, dq, dy, n_in, n_out, ncols, st);
    hipDeviceSynchronize();
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    hipEventRecord(e0, nullptr);
    for (int i = 0; i < iters; ++i) strata::kernels::native_mmvq(type, dw, dq, dy, n_in, n_out, ncols, st);
    hipEventRecord(e1, nullptr); hipEventSynchronize(e1);
    float ms = 0; hipEventElapsedTime(&ms, e0, e1);
    const double us = ms * 1000.0 / iters;
    const double gbs = (double) wb / (us * 1e-6) / 1e9;
    std::printf("  type %3d  n_in %5d  n_out %5d  ncols %d  %8.1f us  %6.1f GB/s  (%zu bytes)\n",
                type, n_in, n_out, ncols, us, gbs, wb);
    return 0;
}
