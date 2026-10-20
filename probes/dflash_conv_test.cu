// DFlash dynamic depthwise conv, verified against a CPU reference (docs/DFLASH-PLAN.md §13-14).
//   coeff  [640, T]  = conv_proj(hidden), laid out [n_groups=160, tap=2, side=2, T]
//   base   [2560,2,2] laid out [side][channel][tap]  (the reference views it per side by nb[2])
//   out[c][p] = sum_t (coeff[g*4 + t*2 + side][p] + base[side][c][t]) * hidden[c][p-t], zero when p < t
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
#include <cmath>

__host__ __device__ static float bf2f(unsigned short b) { const unsigned int u = ((unsigned int) b) << 16; float f; __builtin_memcpy(&f, &u, 4); return f; }
__host__ __device__ static unsigned short f2bf(float f) { unsigned int u; __builtin_memcpy(&u, &f, 4); return (unsigned short) (u >> 16); }

// one thread a channel; walks the T positions
__global__ void dflash_conv_kernel(const unsigned short* __restrict__ hid, const float* __restrict__ coeff,
                                   const unsigned short* __restrict__ base, float* __restrict__ out,
                                   int n_embd, int T, int taps, int group, int side) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_embd) return;
    const int g = c / group;
    for (int p = 0; p < T; ++p) {
        float acc = 0.0f;
        for (int t = 0; t < taps; ++t) {
            const int src = p - t;
            const float w = coeff[(size_t) (g * taps * 2 + t * 2 + side) * T + p] +
                            bf2f(base[(size_t) side * n_embd * taps + (size_t) c * taps + t]);
            const float v = src >= 0 ? bf2f(hid[(size_t) c * T + src]) : 0.0f;
            acc += w * v;
        }
        out[(size_t) c * T + p] = acc;
    }
}

int main() {
    const int n_embd = 2560, T = 8, taps = 2, group = 16, side = 1, n_groups = n_embd / group;
    std::vector<unsigned short> hid((size_t) n_embd * T), base((size_t) 2 * n_embd * taps);
    std::vector<float> coeff((size_t) n_groups * taps * 2 * T);
    for (size_t i = 0; i < hid.size(); ++i) hid[i] = f2bf((float) ((int) (i % 11) - 5) * 0.0625f);
    for (size_t i = 0; i < base.size(); ++i) base[i] = f2bf((float) ((int) (i % 7) - 3) * 0.03125f);
    for (size_t i = 0; i < coeff.size(); ++i) coeff[i] = (float) ((int) (i % 13) - 6) * 0.015625f;

    unsigned short *dh, *db; float *dc, *dout;
    hipMalloc(&dh, hid.size() * 2); hipMalloc(&db, base.size() * 2); hipMalloc(&dc, coeff.size() * 4);
    hipMalloc(&dout, (size_t) n_embd * T * 4);
    hipMemcpy(dh, hid.data(), hid.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(db, base.data(), base.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(dc, coeff.data(), coeff.size() * 4, hipMemcpyHostToDevice);
    hipMemset(dout, 0, (size_t) n_embd * T * 4);
    dflash_conv_kernel<<<(n_embd + 127) / 128, 128>>>(dh, dc, db, dout, n_embd, T, taps, group, side);
    printf("  kernel: %s\n", hipGetErrorString(hipGetLastError()));
    std::vector<float> got((size_t) n_embd * T);
    hipMemcpy(got.data(), dout, got.size() * 4, hipMemcpyDeviceToHost);

    int bad = 0, first = -1; double worst = 0;
    for (int c = 0; c < n_embd; ++c) {
        const int g = c / group;
        for (int p = 0; p < T; ++p) {
            double s = 0.0;
            for (int t = 0; t < taps; ++t) {
                const int src = p - t;
                const double w = (double) coeff[(size_t) (g * taps * 2 + t * 2 + side) * T + p] +
                                 (double) bf2f(base[(size_t) side * n_embd * taps + (size_t) c * taps + t]);
                const double v = src >= 0 ? (double) bf2f(hid[(size_t) c * T + src]) : 0.0;
                s += w * v;
            }
            const size_t i = (size_t) c * T + p;
            const double d = std::fabs(s - (double) got[i]);
            if (d > 1e-3 * (std::fabs(s) > 1.0 ? std::fabs(s) : 1.0)) { if (first < 0) first = (int) i; ++bad; if (d > worst) worst = d; }
        }
    }
    printf("  differ %d / %zu   first at %d   worst %.4g\n", bad, got.size(), first, worst);
    return bad != 0;
}
