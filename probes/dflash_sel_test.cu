// DFlash selector, piece 1: gate = selector_hidden^T * embd, i.e. [rank] = [n_embd, rank]^T * [n_embd].
// Checked against a CPU reference with random data - no model needed, which is why this is the first piece to land
// (docs/DFLASH-PLAN.md §11-12).  The kernel is the one that will be lifted into the engine afterwards.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
#include <cmath>

// one block, one warp a rank column: out[r] = sum_k W[k][r] * v[k]; W is BF16 row-major [n_embd][rank]
__global__ void dflash_gate_kernel(const unsigned short* __restrict__ W, const float* __restrict__ v, float* __restrict__ out,
                                   int n_embd, int rank) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rank) return;
    float acc = 0.0f;
    for (int k = 0; k < n_embd; ++k) {
        const unsigned int u = ((unsigned int) W[(size_t) k * rank + r]) << 16;   // BF16 -> F32 is the high half
        float w;
        __builtin_memcpy(&w, &u, 4);
        acc += w * v[k];
    }
    out[r] = acc;
}

static float bf16_to_f32(unsigned short b) { const unsigned int u = ((unsigned int) b) << 16; float f; __builtin_memcpy(&f, &u, 4); return f; }
static unsigned short f32_to_bf16(float f) { unsigned int u; __builtin_memcpy(&u, &f, 4); return (unsigned short) (u >> 16); }

int main() {
    const int n_embd = 2560, rank = 256;
    std::vector<unsigned short> W((size_t) n_embd * rank);
    std::vector<float> v(n_embd);
    for (size_t i = 0; i < W.size(); ++i) W[i] = f32_to_bf16((float) ((int) (i % 17) - 8) * 0.0625f);
    for (int k = 0; k < n_embd; ++k) v[k] = (float) ((k % 13) - 6) * 0.125f;
    unsigned short *dW; float *dv, *dout;
    hipMalloc(&dW, W.size() * 2); hipMalloc(&dv, n_embd * 4); hipMalloc(&dout, rank * 4);
    hipMemcpy(dW, W.data(), W.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(dv, v.data(), n_embd * 4, hipMemcpyHostToDevice);
    hipMemset(dout, 0, rank * 4);
    dflash_gate_kernel<<<(rank + 63) / 64, 64>>>(dW, dv, dout, n_embd, rank);
    printf("  kernel: %s\n", hipGetErrorString(hipGetLastError()));
    std::vector<float> got(rank);
    hipMemcpy(got.data(), dout, rank * 4, hipMemcpyDeviceToHost);
    int bad = 0, first = -1; double worst = 0, scale = 0;
    for (int r = 0; r < rank; ++r) {
        double s = 0.0;
        for (int k = 0; k < n_embd; ++k) s += (double) bf16_to_f32(W[(size_t) k * rank + r]) * (double) v[k];
        const double d = std::fabs(s - (double) got[r]);
        scale = std::max(scale, std::fabs(s));
        if (d > 1e-3 * (std::fabs(s) > 1.0 ? std::fabs(s) : 1.0)) { if (first < 0) first = r; ++bad; if (d > worst) worst = d; }
    }
    printf("  differ %d / %d   first at %d   worst %.4g   scale %.1f\n", bad, rank, first, worst, scale);
    printf("  got[0..3] %.3f %.3f %.3f %.3f\n", got[0], got[1], got[2], got[3]);
    return bad != 0;
}
