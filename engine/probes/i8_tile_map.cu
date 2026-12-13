// What row does each of a lane's eight int32 belong to?  A = identity, B[c][k] = 7*k + c (max 7*15 + 15 = 120, inside int8),
// so C[r][c] = B[r][c] = 7*r + c and every output decodes its own (row, column) - no inference, no range wrap.  Uses
// k_i8_simple, the one kernel in this tree that produces right-magnitude results.
#define I8_PROBE_NO_MAIN
#include "i8_gemm_probe.cu"
#include <cstdio>
#include <cstring>

int main() {
    const int M = 16, N = 16, K = 32;
    int8_t A[16 * 32], B[16 * 32];
    // every k is non-zero: A[r][k] = (k%16 == r), B[c][k] = 7*(k%16) + c  =>  C[r][c] = 2*(7r + c).
    // The previous run left k >= 16 at zero, which is why the hi=1 half (k 16..31) came back zero - a test-data gap,
    // not a kernel one.
    std::memset(A, 0, sizeof A);
    for (int r = 0; r < 16; ++r)
        for (int k = 0; k < K; ++k) A[r * K + k] = (int8_t) ((k % 16 == r) ? 1 : 0);
    for (int c = 0; c < 16; ++c)
        for (int k = 0; k < K; ++k) B[c * K + k] = (int8_t) (7 * (k % 16) + c);
    int8_t *dA, *dB; int* dC;
    hipMalloc(&dA, sizeof A); hipMalloc(&dB, sizeof B); hipMalloc(&dC, 16 * 16 * 4);
    hipMemcpy(dA, A, sizeof A, hipMemcpyHostToDevice);
    hipMemcpy(dB, B, sizeof B, hipMemcpyHostToDevice);
    hipMemset(dC, 0, 16 * 16 * 4);
    k_i8_simple<<<dim3(1, 1), 32>>>(dA, dB, dC, M, N, K);
    hipDeviceSynchronize();
    int C[16 * 16]; hipMemcpy(C, dC, sizeof C, hipMemcpyDeviceToHost);
    int bad = 0, firstr = -1, firstc = -1;
    for (int r = 0; r < 16; ++r)
        for (int c = 0; c < 16; ++c) {
            const int want = 2 * (7 * r + c);
            if (C[r * 16 + c] != want) { ++bad; if (firstr < 0) { firstr = r; firstc = c; } }
        }
    std::printf("  C[r][c] should be 2*(7r+c): %d of 256 differ", bad);
    if (firstr >= 0) std::printf("  first at (%d,%d): got %d want %d", firstr, firstc, C[firstr * 16 + firstc], 2 * (7 * firstr + firstc));
    std::printf("\n  %s\n", bad == 0 ? "PASS - the mapping is right" : "FAIL");
    return 0;
}
