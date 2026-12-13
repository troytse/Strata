// bench/micro/dense_gemm_rate.cu - what Strata's own dense prompt GEMMs actually reach on gfx1151.
//
// Why: docs/ROCMFP4-STRATA-FINDINGS.md 8f prices the dense phases from the phase timer and finds 15.1 TMAC/s
// (gdn) and 10.9 (gdn out proj) against a measured 25.5 TMAC/s FP16 WMMA ceiling.  But those numbers also
// contain the dequantisation of quantised weights, activation copies and whatever the S23/WMMA dispatch does
// around the kernel - so they cannot say whether the *kernel* is the problem.  This harness calls the two
// kernels directly, at the shapes the phases use, on plain FP16 (nothing to dequantise), and answers the
// question the phase timer cannot.
//
// src/prefill/wmma_gemm.cu line 305 claims "gfx1151: 30-33 TFLOPS on the 16K-row shapes" = 15-16.5 TMAC/s.
// That claim is the yardstick section 4 of the findings used to call the expert kernel "half rate"; this
// measures it for the first time.
//
//   hipcc --offload-arch=gfx1151 -O3 -I include -o /tmp/dense bench/micro/dense_gemm_rate.cu \
//         -L <build> -lstrata_prefill -lstrata_mmq -lstrata_kernels -lstrata_kernels_cpu -lstrata_core \
//         -lggml-base -lggml-cpu -lggml && /tmp/dense
//
// It links the built library rather than including wmma_gemm.cu: the source defines strata_pf_hcdown_bf16
// twice (once in its gfx11 branch and once in the fallback), which a direct include trips over.
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include "../../src/prefill/wmma_gemm.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

static double run_shape(const char* tag, const char* which, int64_t T, int64_t N, int64_t K, int reps) {
    const size_t nx = (size_t) T * K, nw = (size_t) N * K, ny = (size_t) T * N;
    std::vector<uint16_t> hx(nx, 0x3C00), hw(nw, 0x3800);   // 1.0 and 0.5 in f16 bits
    uint16_t *dx = nullptr, *dw = nullptr;
    float* dy = nullptr;
    hipMalloc(&dx, nx * 2);
    hipMalloc(&dw, nw * 2);
    hipMalloc(&dy, ny * 4);
    hipMemcpy(dx, hx.data(), nx * 2, hipMemcpyHostToDevice);
    hipMemcpy(dw, hw.data(), nw * 2, hipMemcpyHostToDevice);
    hipMemset(dy, 0, ny * 4);

    const bool s23 = which[0] == 's';
    auto call = [&]() {
        return s23 ? strata_pf_gemm_f16(dx, dw, dy, T, N, K, N, 0.0f, nullptr)
                   : strata_wmma_gemm_f16(dx, dw, dy, T, N, K, N, 0.0f, nullptr);
    };
    if (!call()) {
        printf("  %-6s %-6s %5lld x %6lld x %5lld   NOT SUPPORTED\n", tag, which, (long long) T, (long long) N,
               (long long) K);
        hipFree(dx); hipFree(dw); hipFree(dy);
        return -1.0;
    }
    hipDeviceSynchronize();
    hipEvent_t t0, t1;
    hipEventCreate(&t0);
    hipEventCreate(&t1);
    call();
    hipDeviceSynchronize();
    hipEventRecord(t0);
    for (int r = 0; r < reps; ++r) call();
    hipEventRecord(t1);
    hipEventSynchronize(t1);
    float ms = 0;
    hipEventElapsedTime(&ms, t0, t1);
    const double macs = (double) T * (double) N * (double) K * reps;
    const double tmac = macs / (ms / 1000.0) / 1e12;
    printf("  %-6s %-6s %5lld x %6lld x %5lld  %8.2f ms  %6.1f TMAC/s  (%5.1f%% of 25.5)\n", tag, which,
           (long long) T, (long long) N, (long long) K, ms / reps, tmac, 100.0 * tmac / 25.5);
    hipFree(dx); hipFree(dw); hipFree(dy);
    return tmac;
}

// The engine does NOT call strata_pf_gemm_f16 (which sets ldw = K).  Gemm::native's S23 branch calls
// strata_pf_gemm_f16_ld with the PADDED stride ldw = K + 64, and the source credits that with
// "gemm_probe8: K 6144 19 -> 29 TFLOPS from W alone, 35 with X padded too".  So the unpadded numbers above are
// a floor on the wrong layout; this is the arm that can be compared with the phase timer.
// ldx: X's row stride.  The engine's native_proj passes ldx = 0, so Gemm::native calls this with
// `ldx > 0 ? ldx : K` - i.e. the engine pads **W** (ldw = K + 64) but leaves **X** at K.  The source comment
// says padding X too is worth more ("35 with X padded too"), so measuring both padded overstates the kernel's
// rate in the engine's configuration.  ldx = K here is the engine's arm.
static double run_padded(const char* tag, int64_t T, int64_t N, int64_t K, int reps, int64_t ldx) {
    const int64_t ldk = K + 64;
    const size_t nx = (size_t) T * ldx, nw = (size_t) N * ldk, ny = (size_t) T * N;
    std::vector<uint16_t> hx(nx, 0x3C00), hw(nw, 0x3800);
    uint16_t *dx = nullptr, *dw = nullptr;
    float* dy = nullptr;
    hipMalloc(&dx, nx * 2);
    hipMalloc(&dw, nw * 2);
    hipMalloc(&dy, ny * 4);
    hipMemcpy(dx, hx.data(), nx * 2, hipMemcpyHostToDevice);
    hipMemcpy(dw, hw.data(), nw * 2, hipMemcpyHostToDevice);
    hipMemset(dy, 0, ny * 4);
    if (!strata_pf_gemm_f16_ld(dx, ldx, dw, ldk, dy, T, N, K, N, 0.0f, nullptr)) {
        printf("  %-6s ld%lld   %5lld x %6lld x %5lld   NOT SUPPORTED\n", tag, (long long) (ldx == ldk ? 2 : 1), (long long) T, (long long) N,
               (long long) K);
        hipFree(dx); hipFree(dw); hipFree(dy);
        return -1.0;
    }
    hipDeviceSynchronize();
    hipEvent_t t0, t1;
    hipEventCreate(&t0);
    hipEventCreate(&t1);
    strata_pf_gemm_f16_ld(dx, ldx, dw, ldk, dy, T, N, K, N, 0.0f, nullptr);
    hipDeviceSynchronize();
    hipEventRecord(t0);
    for (int r = 0; r < reps; ++r) strata_pf_gemm_f16_ld(dx, ldx, dw, ldk, dy, T, N, K, N, 0.0f, nullptr);
    hipEventRecord(t1);
    hipEventSynchronize(t1);
    float ms = 0;
    hipEventElapsedTime(&ms, t0, t1);
    const double macs = (double) T * (double) N * (double) K * reps;
    const double tmac = macs / (ms / 1000.0) / 1e12;
    printf("  %-6s ld%lld   %5lld x %6lld x %5lld  %8.2f ms  %6.1f TMAC/s  (%5.1f%% of 25.5)\n", tag, (long long) (ldx == ldk ? 2 : 1),
           (long long) T, (long long) N, (long long) K, ms / reps, tmac, 100.0 * tmac / 25.5);
    hipFree(dx); hipFree(dw); hipFree(dy);
    return tmac;
}

// The yardstick this harness never had: the same shape through hipBLAS, which on this platform routes to
// rocBLAS's Tensile kernels - the per-arch assembly GEMMs (2153 .hsaco files ship for gfx1151 alone).  If the
// engine's S23 kernel is genuinely at the hardware ceiling then Tensile cannot beat it; if Tensile is faster,
// then "a measured 25.5 TMAC/s FP16 WMMA ceiling" was measured with a yardstick made of the thing it measures.
// Row-major C = A x B maps to column-major as gemm(m=N, n=T, k=K, B(ld=N), A(ld=K), C(ld=N)).
static double run_tensile(const char* tag, int64_t T, int64_t N, int64_t K, int reps) {
    const size_t nx = (size_t) T * K, nw = (size_t) N * K, ny = (size_t) T * N;
    std::vector<uint16_t> hx(nx, 0x3C00), hw(nw, 0x3800);   // 1.0 and 0.5 in f16 bits
    uint16_t *dx = nullptr, *dw = nullptr, *dy = nullptr;
    hipMalloc(&dx, nx * 2);
    hipMalloc(&dw, nw * 2);
    hipMalloc(&dy, ny * 2);
    hipMemcpy(dx, hx.data(), nx * 2, hipMemcpyHostToDevice);
    hipMemcpy(dw, hw.data(), nw * 2, hipMemcpyHostToDevice);
    hipMemset(dy, 0, ny * 2);

    hipblasHandle_t h = nullptr;
    if (hipblasCreate(&h) != HIPBLAS_STATUS_SUCCESS) {
        printf("  %-6s tensile  hipblasCreate FAILED\n", tag);
        hipFree(dx); hipFree(dw); hipFree(dy);
        return -1.0;
    }
    const float alpha = 1.0f, beta = 0.0f;
    auto call = [&]() {
        return hipblasGemmEx(h, HIPBLAS_OP_N, HIPBLAS_OP_N, (int) N, (int) T, (int) K,
                             &alpha, dw, HIPBLAS_R_16F, (int) N, dx, HIPBLAS_R_16F, (int) K,
                             &beta, dy, HIPBLAS_R_16F, (int) N, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
    };
    if (call() != HIPBLAS_STATUS_SUCCESS) {
        printf("  %-6s tensile %5lld x %6lld x %5lld   FAILED\n", tag, (long long) T, (long long) N, (long long) K);
        hipblasDestroy(h); hipFree(dx); hipFree(dw); hipFree(dy);
        return -1.0;
    }
    hipDeviceSynchronize();
    hipEvent_t t0, t1;
    hipEventCreate(&t0);
    hipEventCreate(&t1);
    call();
    hipDeviceSynchronize();
    hipEventRecord(t0);
    for (int r = 0; r < reps; ++r) call();
    hipEventRecord(t1);
    hipEventSynchronize(t1);
    float ms = 0;
    hipEventElapsedTime(&ms, t0, t1);
    const double tmac = (double) T * (double) N * (double) K * reps / (ms / 1000.0) / 1e12;
    printf("  %-6s tensile %5lld x %6lld x %5lld  %8.2f ms  %6.1f TMAC/s  (%5.1f%% of 25.5)\n", tag,
           (long long) T, (long long) N, (long long) K, ms / reps, tmac, 100.0 * tmac / 25.5);
    hipblasDestroy(h); hipFree(dx); hipFree(dw); hipFree(dy);
    return tmac;
}

int main(int argc, char** argv) {
    hipDeviceProp_t p{};
    hipGetDeviceProperties(&p, 0);
    printf("%s (%s), %d CUs, clock %.0f MHz\n", p.name, p.gcnArchName, p.multiProcessorCount, p.clockRate / 1000.0);    const int reps = argc > 1 ? atoi(argv[1]) : 3;
    // The three shapes the GDN phase actually issues, at the prompt size the phase table was taken at, plus a
    // 16K-row one to check the "16K-row shapes" clause of the claim in the source comment.
    const int64_t T = 9554;
    printf("--- S23 path (STRATA_PF_GEMM, what the production config selects) ---\n");
    run_shape("gdn", "s23", T, 10240, 2560, reps);       // attn_qkv
    run_shape("gdn", "s23", T, 6144, 2560, reps);        // attn_gate
    run_shape("out", "s23", T, 2560, 6144, reps);        // ssm_out
    run_shape("16k", "s23", 16384, 10240, 2560, reps);
    printf("--- S23, W padded (ldw = K + 64): X padded too versus X at K (the engine's ldx) ---\n");
    run_padded("gdn", T, 10240, 2560, reps, 2560 + 64);
    run_padded("gdn", T, 10240, 2560, reps, 2560);
    run_padded("gdn", T, 6144, 2560, reps, 2560 + 64);
    run_padded("gdn", T, 6144, 2560, reps, 2560);
    run_padded("out", T, 2560, 6144, reps, 6144 + 64);
    run_padded("out", T, 2560, 6144, reps, 6144);
    run_padded("16k", 16384, 10240, 2560, reps, 2560 + 64);
    run_padded("16k", 16384, 10240, 2560, reps, 2560);
    printf("--- #313 path (STRATA_WMMA_GEMM, the fall-through) ---\n");
    run_shape("gdn", "wmma", T, 10240, 2560, reps);
    run_shape("out", "wmma", T, 2560, 6144, reps);
    printf("--- hipBLAS (rocBLAS/Tensile): the independent yardstick ---\n");
    run_tensile("gdn", T, 10240, 2560, reps);
    run_tensile("gdn", T, 6144, 2560, reps);
    run_tensile("out", T, 2560, 6144, reps);
    run_tensile("16k", 16384, 10240, 2560, reps);
    return 0;
}
