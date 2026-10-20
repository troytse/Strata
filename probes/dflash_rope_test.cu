// Which rope convention does DFlash2 use?  llama.cpp's rope for the Qwen family is NeoX style (rotate_half: pairs (d, d + nrot/2))
// and n_rot defaults to the head dimension unless the metadata overrides it.  DFlash2's metadata has no rope dimension key, so the
// candidate is the head length 128; this test compares the kernel against a CPU reference for both and reports which one agrees.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
#include <cmath>

__global__ void k_rope(float* t, int nh, int hd, int T, float base, int nrot) {
    const int p = blockIdx.x, h = blockIdx.y, half = nrot / 2;
    if (h >= nh) return;
    for (int d = threadIdx.x; d < half; d += blockDim.x) {
        const float th = powf(base, -2.0f * d / nrot), a = p * th, c = cosf(a), s = sinf(a);
        float* e = t + ((size_t) p * nh + h) * hd;
        const float x0 = e[d], x1 = e[d + half];
        e[d] = x0 * c - x1 * s; e[d + half] = x0 * s + x1 * c;
    }
}

static double check(int nrot) {
    const int hd = 128, nh = 32, T = 8;
    std::vector<float> h((size_t) T * nh * hd);
    for (size_t i = 0; i < h.size(); ++i) h[i] = (float) ((int) (i % 17) - 8) * 0.0625f;
    std::vector<float> ref = h;
    const int half = nrot / 2;
    for (int p = 0; p < T; ++p) for (int hh = 0; hh < nh; ++hh)
        for (int d = 0; d < half; ++d) {
            const double th = std::pow(10000.0, -2.0 * d / nrot), a = p * th, c = std::cos(a), s = std::sin(a);
            float* e = &ref[((size_t) p * nh + hh) * hd];
            const double x0 = e[d], x1 = e[d + half];
            e[d] = (float) (x0 * c - x1 * s); e[d + half] = (float) (x0 * s + x1 * c);
        }
    float* d; hipMalloc(&d, h.size() * 4); hipMemcpy(d, h.data(), h.size() * 4, hipMemcpyHostToDevice);
    k_rope<<<dim3(T, nh), 128>>>(d, nh, hd, T, 10000.0f, nrot);
    std::vector<float> got(h.size()); hipMemcpy(got.data(), d, h.size() * 4, hipMemcpyDeviceToHost);
    hipFree(d);
    int bad = 0; double worst = 0;
    for (size_t i = 0; i < ref.size(); ++i) { const double dd = std::fabs((double) ref[i] - (double) got[i]);
        if (dd > 1e-5) { ++bad; if (dd > worst) worst = dd; } }
    printf("  nrot=%-3d : differ %d / %zu  worst %.4g\n", nrot, bad, ref.size(), worst);
    return (double) bad;
}

int main() {
    printf("  kernel: %s\n", hipGetErrorString(hipGetLastError()));
    check(64);    // my earlier assumption
    check(128);   // the head length, which is what n_rot() defaults to
    return 0;
}
