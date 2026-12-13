// DFlash attention core: non-causal (all 8 block positions see each other), GQA with 32 query heads over 8 kv heads.
// Rope and the q/k per-head norms are separate, already-present pieces; this checks the score-softmax-value path.
// One block a query head; 8 positions x 128 dims in shared memory.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
#include <cmath>

__global__ void dflash_attn_kernel(const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
                                   float* __restrict__ O, int T, int n_head, int n_kv, int hd) {
    const int h = blockIdx.x, tid = threadIdx.x;
    const int g = n_head / n_kv, kv = h / g;                  // GQA: g query heads share a kv head
    extern __shared__ float sm[];
    float* sc = sm;                                          // [T] scores for this position
    for (int qp = 0; qp < T; ++qp) {
        float acc = 0.0f;
        if (tid == 0) {
            float mx = -1e30f;
            for (int kp = 0; kp < T; ++kp) {
                float s = 0.0f;
                for (int d = 0; d < hd; ++d) s += Q[((size_t) qp * n_head + h) * hd + d] * K[((size_t) kp * n_kv + kv) * hd + d];
                s *= rsqrtf((float) hd);
                sc[kp] = s;
                if (s > mx) mx = s;
            }
            float sum = 0.0f;
            for (int kp = 0; kp < T; ++kp) { sc[kp] = expf(sc[kp] - mx); sum += sc[kp]; }
            for (int kp = 0; kp < T; ++kp) sc[kp] /= sum;
        }
        __syncthreads();
        for (int d = tid; d < hd; d += blockDim.x) {
            for (int kp = 0; kp < T; ++kp) acc += sc[kp] * V[((size_t) kp * n_kv + kv) * hd + d];
            O[((size_t) qp * n_head + h) * hd + d] = acc;
        }
        __syncthreads();
    }
}

int main() {
    const int T = 8, n_head = 32, n_kv = 8, hd = 128;
    std::vector<float> Q((size_t) T * n_head * hd), K((size_t) T * n_kv * hd), V((size_t) T * n_kv * hd);
    for (size_t i = 0; i < Q.size(); ++i) Q[i] = (float) ((int) (i % 17) - 8) * 0.0625f;
    for (size_t i = 0; i < K.size(); ++i) K[i] = (float) ((int) (i % 13) - 6) * 0.05f;
    for (size_t i = 0; i < V.size(); ++i) V[i] = (float) ((int) (i % 11) - 5) * 0.125f;
    float *dQ, *dK, *dV, *dO;
    hipMalloc(&dQ, Q.size() * 4); hipMalloc(&dK, K.size() * 4); hipMalloc(&dV, V.size() * 4); hipMalloc(&dO, Q.size() * 4);
    hipMemcpy(dQ, Q.data(), Q.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(dK, K.data(), K.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(dV, V.data(), V.size() * 4, hipMemcpyHostToDevice);
    hipMemset(dO, 0, Q.size() * 4);
    dflash_attn_kernel<<<n_head, 128, T * 4>>>(dQ, dK, dV, dO, T, n_head, n_kv, hd);
    printf("  kernel: %s\n", hipGetErrorString(hipGetLastError()));
    std::vector<float> got(Q.size());
    hipMemcpy(got.data(), dO, got.size() * 4, hipMemcpyDeviceToHost);
    int bad = 0, first = -1; double worst = 0;
    const int gq = n_head / n_kv;
    for (int h = 0; h < n_head; ++h) {
        const int kv = h / gq;
        for (int qp = 0; qp < T; ++qp) {
            std::vector<double> sc(T); double mx = -1e30;
            for (int kp = 0; kp < T; ++kp) {
                double s = 0; for (int d = 0; d < hd; ++d) s += (double) Q[((size_t) qp * n_head + h) * hd + d] * (double) K[((size_t) kp * n_kv + kv) * hd + d];
                s /= std::sqrt((double) hd); sc[kp] = s; if (s > mx) mx = s;
            }
            double sum = 0; for (int kp = 0; kp < T; ++kp) { sc[kp] = std::exp(sc[kp] - mx); sum += sc[kp]; }
            for (int d = 0; d < hd; ++d) {
                double s = 0; for (int kp = 0; kp < T; ++kp) s += sc[kp] / sum * (double) V[((size_t) kp * n_kv + kv) * hd + d];
                const size_t i = ((size_t) qp * n_head + h) * hd + d;
                const double dd = std::fabs(s - (double) got[i]);
                if (dd > 1e-4 * (std::fabs(s) > 1.0 ? std::fabs(s) : 1.0)) { if (first < 0) first = (int) i; ++bad; if (dd > worst) worst = dd; }
            }
        }
    }
    printf("  differ %d / %zu   first at %d   worst %.4g\n", bad, got.size(), first, worst);
    return bad != 0;
}
