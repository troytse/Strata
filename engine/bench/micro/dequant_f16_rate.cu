// bench/micro/dequant_f16_rate.cu - the rate of the dequantise-to-FP16 step, which is the one number that
// decides whether an FP16 expert kernel can beat the int8 one (docs/ROCMFP4-STRATA-FINDINGS.md 8e, 8m, 8n).
//
// The question: an FP16 expert kernel deletes the per-output epilogue (~256 SIMD cycles per 64-value stage,
// 8a) but has to build its WMMA fragments by decoding the quantised blocks to FP16, with the per-32-group
// scale applied per weight value instead of once per output.  A 16x16x16 WMMA consumes 512 weight values
// (256 A + 256 B), so the route wins iff
//
//     36 (the WMMA, 8c) + 512 / R  <  72      i.e.  R > 14.2 values per SIMD cycle
//
// where R is this dequantise's rate in values per SIMD cycle.  The int8 kernel's own decode side is ~198 fp32
// per stage (8m), which for 16 WMMA is 512*16/198 = 41 values per fp32 op - i.e. it already achieves the
// equivalent of ~41 values/cycle if one counts only the fp32 ops, which is why the count has to be measured
// rather than argued.
//
//   hipcc --offload-arch=gfx1151 -O3 -I include -o /tmp/dqr bench/micro/dequant_f16_rate.cu \
//     -L <build> -lstrata_kernels -lstrata_core -lggml-base -lggml-cpu -lhipblas -lhipblaslt -lrocblas
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

#include "strata/kernels/dequant_bf16.hpp"

static const double SIMD = 80.0;      // 20 CUs * 4 SIMD
static const double GHZ = 2.9e9;

static void run_type(const char* name, int type, int64_t block_elems, int64_t block_bytes, int64_t cols,
                     int64_t rows) {
    const int64_t blocks_per_row = cols / block_elems;
    const size_t nblocks = (size_t) rows * blocks_per_row;
    const size_t nvals = (size_t) rows * cols;
    std::vector<uint8_t> h(nblocks * block_bytes, 0x37);   // any pattern: the decode path is what is timed
    uint8_t* dblk = nullptr;
    uint16_t* dout = nullptr;
    hipMalloc(&dblk, nblocks * block_bytes);
    hipMalloc(&dout, nvals * 2);
    hipMemcpy(dblk, h.data(), nblocks * block_bytes, hipMemcpyHostToDevice);
    if (!strata::kernels::dequant_bf16_supported(type)) {
        printf("  %-18s unsupported\n", name);
        hipFree(dblk); hipFree(dout);
        return;
    }
    strata::kernels::dequant_f16(type, dblk, 0, rows, cols, dout, nullptr);   // void: throws/aborts on a bad shape
    hipDeviceSynchronize();
    const int reps = 20;
    hipEvent_t t0, t1;
    hipEventCreate(&t0);
    hipEventCreate(&t1);
    strata::kernels::dequant_f16(type, dblk, 0, rows, cols, dout, nullptr);
    hipDeviceSynchronize();
    hipEventRecord(t0);
    for (int r = 0; r < reps; ++r) strata::kernels::dequant_f16(type, dblk, 0, rows, cols, dout, nullptr);
    hipEventRecord(t1);
    hipEventSynchronize(t1);
    float ms = 0;
    hipEventElapsedTime(&ms, t0, t1);
    const double sec = ms / 1000.0;
    const double vals_per_s = (double) nvals * reps / sec;
    const double r = vals_per_s / (SIMD * GHZ);            // values per SIMD cycle
    printf("  %-18s %8.2f ms  %8.1f Mval/s  R = %6.2f values/cycle  -> 512/R = %6.1f cycles/WMMA  "
           "(total %5.1f vs 72)\n",
           name, ms / reps, vals_per_s / 1e6, r, 512.0 / r, 36.0 + 512.0 / r);
    hipFree(dblk);
    hipFree(dout);
}

int main() {
    hipDeviceProp_t p{};
    hipGetDeviceProperties(&p, 0);
    printf("%s (%s), %d CUs, clock %.0f MHz\n", p.name, p.gcnArchName, p.multiProcessorCount, p.clockRate / 1000.0);
    printf("the int8 kernel's body is 36 (WMMA) + ~36 (epilogue) = ~72 cycles per WMMA (8c, 8m)\n");
    // The block layouts the expert weights actually use: Q4_K gate/up (144 B / 256 values) and
    // Q4_0_ROCMFP4_FAST down (17 B / 32 values), at the pack's real shapes.
    run_type("Q4_K  (12)", 12, 256, 144, 2560, 8192);
    run_type("Q6_K  (14)", 14, 256, 210, 2560, 8192);
    run_type("ROCMFP4 (101)", 101, 32, 17, 2560, 8192);
    run_type("Q8_0  (8)", 8, 32, 34, 2560, 8192);
    return 0;
}
