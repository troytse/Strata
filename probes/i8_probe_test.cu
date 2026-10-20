// Layer 1 of the dense-INT8 verification (docs/HEADROOM-Q4.md 6.6): is the PROBE itself element-exact?
// Pure int8 operands, no Q4_K decode, no scales, so the only things under test are the LDS staging, the XOR swizzle, the
// WMMA fragment layout and the store mapping.  Reference = the plain integer dot product on the host.
#define I8_PROBE_NO_MAIN
#include "i8_gemm_probe.cu"
#include <cstdio>
#include <cstdlib>
#include <vector>

int main() {
    const int M = 128, N = 128, K = 512;
    std::vector<int8_t> A((size_t) M * K), B((size_t) N * K);
    for (size_t i = 0; i < A.size(); ++i) A[i] = (int8_t) ((i % 3) - 1);   // small, overflow-free, non-degenerate
    for (size_t i = 0; i < B.size(); ++i) B[i] = (int8_t) ((i % 5) - 2);
    std::vector<int> R((size_t) M * N, 0), Y((size_t) M * N, 0);
    for (int r = 0; r < M; ++r)
        for (int c = 0; c < N; ++c) {
            int s = 0;
            for (int k = 0; k < K; ++k) s += (int) A[(size_t) r * K + k] * (int) B[(size_t) c * K + k];
            R[(size_t) r * N + c] = s;
        }
    int8_t *dA, *dB; int* dY;
    if (hipMalloc(&dA, A.size()) || hipMalloc(&dB, B.size()) || hipMalloc(&dY, Y.size() * 4)) return 1;
    hipMemcpy(dA, A.data(), A.size(), hipMemcpyHostToDevice);
    hipMemcpy(dB, B.data(), B.size(), hipMemcpyHostToDevice);
    hipMemset(dY, 0, Y.size() * 4);
    const int nblk = ((M + 127) / 128) * ((N + 127) / 128);
    k_i8_tiled<<<nblk, 256>>>(dA, dB, dY, M, N, K);               // 128x128 tiles, eight waves, two issues a stage
    hipDeviceSynchronize();
    if (hipGetLastError() != hipSuccess) { std::printf("  kernel error\n"); return 1; }
    hipMemcpy(Y.data(), dY, Y.size() * 4, hipMemcpyDeviceToHost);
    int bad = 0, first = -1;
    for (size_t i = 0; i < Y.size(); ++i)
        if (Y[i] != R[i]) { ++bad; if (first < 0) first = (int) i; }
    std::printf("  k_i8_tiled (128x128 blocks, eight waves): %d of %zu outputs differ", bad, Y.size());
    if (first >= 0) std::printf("   first at r=%d c=%d: kernel %d vs reference %d",
                                first / N, first % N, Y[first], R[first]);
    std::printf("\n  %s\n", bad == 0 ? "PASS" : "FAIL");
    return bad != 0;
}
