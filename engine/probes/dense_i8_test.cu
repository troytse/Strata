// Correctness gate for src/prefill/dense_i8.cu: build a small Q4_K weight matrix and f16 activations on the host, compute
// the reference on the CPU by replicating the kernel's own arithmetic (per 32-value block: int8 dot product, then the
// product of the two scales), and compare.  Nothing here is a performance test - a kernel that is fast and wrong is worse
// than the F16 path it replaces.
#include "../src/prefill/dense_i8.cu"
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>

static float half_to_float(uint16_t h) { __half v = *reinterpret_cast<__half*>(&h); return __half2float(v); }
static uint16_t float_to_half(float f) { __half v = __float2half(f); return *reinterpret_cast<uint16_t*>(&v); }

static int g_argc = 0; static char** g_argv = nullptr;
static bool get_argc_gt(int n) { return g_argc > n; }

int main(int argc, char** argv) {
    g_argc = argc; g_argv = argv;
    // argv[1] = K: shrink to one super-block (256) or one stage (32) to isolate whether the fault is the per-stage
    // path or the multi-stage accumulation.  A 128x128x32 run has exactly one stage and one tile.
    const int M = 128, N = 128, K = (get_argc_gt(1) ? atoi(g_argv[1]) : 512);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f), wd(-1.0f, 1.0f);
    std::vector<_Float16> X((size_t) M * K);
    for (auto& v : X) v = (_Float16) xd(rng);
    std::vector<strata::prefill::dense_i8::block_q4k> W((size_t) N * (K / 256));
    for (auto& b : W) {
        b.d = float_to_half(0.001f + 0.0005f * wd(rng));
        b.dmin = float_to_half(0.0001f);
        for (int i = 0; i < 12; ++i) b.scales[i] = (uint8_t) (rng() & 0xFF);
        for (int i = 0; i < 128; ++i) b.qs[i] = (uint8_t) (rng() & 0xFF);
    }
    std::vector<float> Y((size_t) M * N, 0.0f), R((size_t) M * N, 0.0f);

    // reference: replicate the kernel exactly
    for (int r = 0; r < M; ++r)
        for (int c = 0; c < N; ++c) {
            float acc = 0.0f;
            for (int k0 = 0; k0 < K; k0 += 32) {
                const auto& b = W[(size_t) c * (K / 256) + k0 / 256];
                const int sub = (k0 % 256) / 32;
                int sc, mn;
                if (sub < 4) { sc = b.scales[sub] & 63; mn = b.scales[sub + 4] & 63; }
                else { sc = (b.scales[sub + 4] & 0xF) | ((b.scales[sub - 4] >> 6) << 4);
                       mn = (b.scales[sub + 4] >> 4) | ((b.scales[sub] >> 6) << 4); }
                (void) mn;
                const float dw = half_to_float(b.d) * (float) sc;
                float amax = 0.0f;
                for (int t = 0; t < 32; ++t) amax = std::max(amax, std::fabs((float) X[(size_t) r * K + k0 + t]));
                const float dx = amax > 0.0f ? amax / 127.0f : 0.0f;
                const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
                int sum = 0;
                const uint8_t* qs = b.qs + (sub & 3) * 32;
                for (int t = 0; t < 32; ++t) {
                    const int wc = ((sub < 4) ? (qs[t] & 0xF) : (qs[t] >> 4)) * 2 - 15;
                    const int xc = (int) std::lround((float) X[(size_t) r * K + k0 + t] * inv);
                    sum += wc * xc;
                }
                acc += (float) sum * (dw * dx);
            }
            R[(size_t) r * N + c] = acc;
        }

    _Float16* dX; strata::prefill::dense_i8::block_q4k* dW; float* dY;
    if (hipMalloc(&dX, X.size() * 2) || hipMalloc(&dW, W.size() * sizeof(W[0])) || hipMalloc(&dY, Y.size() * 4)) return 1;
    hipMemcpy(dX, X.data(), X.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(dW, W.data(), W.size() * sizeof(W[0]), hipMemcpyHostToDevice);
    setenv("STRATA_PF_DENSE_I8", "1", 1);
    if (!strata::prefill::dense_i8::run(dX, dW, dY, M, N, K, N, nullptr)) { std::printf("  run() declined\n"); return 1; }
    hipDeviceSynchronize();
    hipMemcpy(Y.data(), dY, Y.size() * 4, hipMemcpyDeviceToHost);
    double worst = 0, scale = 0;
    for (size_t i = 0; i < Y.size(); ++i) { worst = std::max(worst, (double) std::fabs(Y[i] - R[i])); scale = std::max(scale, (double) std::fabs(R[i])); }
    std::printf("  M%d N%d K%d: max|kernel - reference| = %.6g   (scale %.6g, relative %.3g)\n", M, N, K, worst, scale, worst / scale);
    std::printf("  first outputs  kernel: %.4g %.4g %.4g   reference: %.4g %.4g %.4g\n", Y[0], Y[1], Y[2], R[0], R[1], R[2]);
    int nonfinite = 0;
    for (float v : Y) if (!std::isfinite(v)) ++nonfinite;
    std::printf("  non-finite outputs: %d of %zu\n", nonfinite, Y.size());
    std::printf("  %s\n", worst / scale < 1e-5 ? "PASS" : "FAIL");
    return 0;
}
