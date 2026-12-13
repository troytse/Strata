// M3 layer 1: per-row scaled int8.  Activations and weights are quantised to int8 with ONE scale a row, so the whole K
// accumulator can be scaled once at the end (element-wise ax[r] * bx[c]).  This is the layer that proves the scale path
// works before the Q4_K block scales - which vary every 32 values and therefore cannot be folded this way - are added.
#include "../src/prefill/dense_i8.cu"   // the file under test (step 1 of the integration spec)
#include <cstdio>
#include <vector>
#include <cmath>

int main() {
    const int M = 128, N = 128, K = 512;
    std::vector<float> A((size_t) M * K), B((size_t) N * K);
    for (int r = 0; r < M; ++r) for (int k = 0; k < K; ++k) A[(size_t) r * K + k] = std::sin(0.01f * (r * 7 + k * 3));
    for (int c = 0; c < N; ++c) for (int k = 0; k < K; ++k) B[(size_t) c * K + k] = std::cos(0.013f * (c * 5 + k * 11));
    std::vector<int8_t> A8((size_t) M * K), B8((size_t) N * K);
    std::vector<float> ax(M), bx(N);
    for (int r = 0; r < M; ++r) {
        float amax = 0; for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(A[(size_t) r * K + k]));
        ax[r] = amax > 0 ? amax / 127.0f : 0;
        for (int k = 0; k < K; ++k) A8[(size_t) r * K + k] = (int8_t) std::lround(A[(size_t) r * K + k] / (ax[r] ? ax[r] : 1));
    }
    for (int c = 0; c < N; ++c) {
        float amax = 0; for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(B[(size_t) c * K + k]));
        bx[c] = amax > 0 ? amax / 127.0f : 0;
        for (int k = 0; k < K; ++k) B8[(size_t) c * K + k] = (int8_t) std::lround(B[(size_t) c * K + k] / (bx[c] ? bx[c] : 1));
    }
    // reference: the dequantised product, i.e. what the kernel should reproduce
    std::vector<float> R((size_t) M * N, 0.0f), Y((size_t) M * N, 0.0f);
    for (int r = 0; r < M; ++r)
        for (int c = 0; c < N; ++c) {
            long s = 0;
            for (int k = 0; k < K; ++k) s += (long) A8[(size_t) r * K + k] * (long) B8[(size_t) c * K + k];
            R[(size_t) r * N + c] = (float) s * ax[r] * bx[c];
        }
    int8_t *dA, *dB; int* dC; float *dax, *dbx, *dY;
    hipMalloc(&dA, A8.size()); hipMalloc(&dB, B8.size()); hipMalloc(&dC, Y.size() * 4);
    hipMalloc(&dax, M * 4); hipMalloc(&dbx, N * 4); hipMalloc(&dY, Y.size() * 4);
    hipMemcpy(dA, A8.data(), A8.size(), hipMemcpyHostToDevice);
    hipMemcpy(dB, B8.data(), B8.size(), hipMemcpyHostToDevice);
    hipMemcpy(dax, ax.data(), M * 4, hipMemcpyHostToDevice);
    hipMemcpy(dbx, bx.data(), N * 4, hipMemcpyHostToDevice);
    setenv("STRATA_PF_DENSE_I8", "1", 1);
    if (!strata::prefill::dense_i8::run_i8(dA, dax, dB, dbx, dY, M, N, K, N, nullptr)) { std::printf("  run_i8 declined\n"); return 1; }
    hipDeviceSynchronize();
    hipMemcpy(Y.data(), dY, Y.size() * 4, hipMemcpyDeviceToHost);
    double worst = 0, scale = 0;
    for (size_t i = 0; i < Y.size(); ++i) { worst = std::max(worst, (double) std::fabs(Y[i] - R[i])); scale = std::max(scale, (double) std::fabs(R[i])); }
    std::printf("  dense_i8.cu::run_i8 (per-row scaled int8): max|kernel - reference| = %.6g   (scale %.6g, relative %.3g)\n", worst, scale, worst / scale);
    std::printf("  %s\n", worst / scale < 1e-6 ? "PASS" : "FAIL");
    return 0;
}
