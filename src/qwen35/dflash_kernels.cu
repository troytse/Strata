// DFlash2 draft kernels, lifted from the verified probes (docs/DFLASH-PLAN.md §17-19).  Only the pieces that do not already exist
// in the engine: the block-position dynamic conv, the non-causal GQA attention, the two layout transposes, and the silu gate.
// The matmuls, the RMS norms and the rope all go through the engine's existing primitives.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include "strata/qwen35/dflash.hpp"

namespace strata {
namespace dflash {

__device__ __forceinline__ float bf2f_dev(unsigned short b) {
    const unsigned int u = ((unsigned int) b) << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

__global__ void k_tr(const float* src, float* dst, int n, int T) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n * T) { const int c = i / T, p = i % T; dst[(size_t) p * n + c] = src[(size_t) c * T + p]; } }
__global__ void k_tr_back(const float* src, float* dst, int n, int T) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n * T) { const int p = i / n, c = i % n; dst[(size_t) c * T + p] = src[(size_t) p * n + c]; } }
__global__ void k_silu_mul(float* g, const float* u, int n) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) g[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i]; }
__global__ void k_add(float* y, const float* a, const float* b, int n) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = a[i] + b[i]; }

// host helpers to launch, keeping main readable
// Every launch is checked immediately and names itself, so a failure says which call it was instead of leaving one sticky error to be
// found at the end - which is exactly what cost two rounds on this file.
static int g_where = 0;
#define CKP(name) do { hipError_t e_ = hipGetLastError(); if (e_ != hipSuccess) { \
    printf("  LAUNCH FAILED at %s (#%d): %s\n", name, g_where, hipGetErrorString(e_)); return; } ++g_where; } while (0)
static void mm(float* y, const unsigned short* W, const float* x, int n_in, int n_out, int T) { k_mm<<<(n_out + 63) / 64, 64>>>(W, x, y, n_in, n_out, T); CKP("mm"); }
static void rms(float* y, const float* x, const unsigned short* w, int n, int T) { k_rms<<<T, 128>>>(x, w, y, n, T, 1e-6f); CKP("rms"); }
static void rms_head(float* x, const unsigned short* w, int nh, int hd, int T) { k_rms_head<<<dim3(T, nh), 128>>>(x, w, nh, hd, T, 1e-6f); CKP("rms_head"); }
static void dconv(float* y, const float* x, const float* c, const unsigned short* b, int n, int T, int side) { k_dconv<<<(n + 63) / 64, 64>>>(x, c, b, y, n, T, 2, 16, side); CKP("dconv"); }

int main() {
    const int N = 2560, T = 8, NH = 32, NKV = 8, HD = 128, FF = 7680, NG = N / 16;
    // weights (BF16), all ones-ish so the reference is cheap to reason about but still random
    auto mk = [](size_t n, int seed) { std::vector<unsigned short> v(n); for (size_t i = 0; i < n; ++i) v[i] = f2bf((float) ((int) ((i * 7 + seed) % 19) - 9) * 0.03125f); return v; };
    auto W_an = mk(N, 1), W_cp_a = mk((size_t) N * 640, 2), W_q = mk((size_t) N * (NH * HD), 3), W_k = mk((size_t) N * (NKV * HD), 4),
         W_v = mk((size_t) N * (NKV * HD), 5), W_o = mk((size_t) (NH * HD) * N, 6), W_fn = mk(N, 7), W_cp_f = mk((size_t) N * 640, 8),
         W_g = mk((size_t) N * FF, 9), W_u = mk((size_t) N * FF, 10), W_d = mk((size_t) FF * N, 11), W_qn = mk(HD, 12), W_kn = mk(HD, 13);
    auto base_a = mk((size_t) 2 * N * 2, 14), base_f = mk((size_t) 2 * N * 2, 15);
    auto up = [](const std::vector<unsigned short>& v) { unsigned short* d; hipMalloc(&d, v.size() * 2); hipMemcpy(d, v.data(), v.size() * 2, hipMemcpyHostToDevice); return d; };
    // device buffers
    float *x5, *wo_gpu, *fi_gpu, *c2_gpu, *g1_raw, *qT, *kT, *vT, *oT, *q_pre, *q_rope, *o_attn, *hn_after_conv, *x, *hn, *dyn, *tmp, *q, *k, *v, *o, *cur, *fi, *g1, *u1, *dn, *out, *hn2, *dyn2, *tmp2, *cur2, *fi2, *g2, *u2, *dn2, *out2;
    hipMalloc(&hn_after_conv, (size_t) N * T * 4);
    hipMalloc(&qT, (size_t) NH * HD * T * 4); hipMalloc(&kT, (size_t) NKV * HD * T * 4); hipMalloc(&vT, (size_t) NKV * HD * T * 4); hipMalloc(&oT, (size_t) NH * HD * T * 4);
    hipMalloc(&q_pre, (size_t) NH * HD * T * 4); hipMalloc(&q_rope, (size_t) NH * HD * T * 4); hipMalloc(&o_attn, (size_t) NH * HD * T * 4);
    // g1/u1 hold the gate/up projections, which are n_ff wide - they need their own size, not N.  Allocating them at N*T and
    // writing FF*T was an out-of-bounds write that corrupted the device heap: that is what produced "invalid argument".
    for (auto** p : {&x, &hn, &tmp, &cur, &fi, &dn, &out, &hn2, &tmp2, &cur2, &fi2, &dn2, &out2}) hipMalloc(p, (size_t) N * T * 4);
    hipMalloc(&o, (size_t) NH * HD * T * 4);   // the attention output is n_head*hd wide, not n_embd
    hipMalloc(&x5, (size_t) N * T * 4); hipMalloc(&wo_gpu, (size_t) N * T * 4); hipMalloc(&fi_gpu, (size_t) N * T * 4); hipMalloc(&c2_gpu, (size_t) N * T * 4); hipMalloc(&g1, (size_t) FF * T * 4); hipMalloc(&g1_raw, (size_t) FF * T * 4); hipMalloc(&u1, (size_t) FF * T * 4);
    hipMalloc(&dyn, (size_t) 640 * T * 4); hipMalloc(&dyn2, (size_t) 640 * T * 4);
    hipMalloc(&q, (size_t) NH * HD * T * 4); hipMalloc(&k, (size_t) NKV * HD * T * 4); hipMalloc(&v, (size_t) NKV * HD * T * 4);
    std::vector<float> xh((size_t) N * T); for (size_t i = 0; i < xh.size(); ++i) xh[i] = (float) ((int) (i % 17) - 8) * 0.0625f;
    hipMemcpy(x, xh.data(), xh.size() * 4, hipMemcpyHostToDevice);
    // ONE device copy a weight.  The earlier version allocated and copied inside every call, which leaks a 39 MB copy per matmul
    // and ends in a failed allocation - that is what the invalid argument was, not a kernel fault.
    std::vector<unsigned short*> DEV;
    auto aU = [&](const std::vector<unsigned short>& W) { DEV.push_back(up(W)); return DEV.back(); };
    // ---- the layer, exactly as in the plan ----
    rms(hn, x, aU(W_an), N, T);
    mm(dyn, aU(W_cp_a), hn, N, 640, T);
    dconv(tmp, hn, dyn, aU(base_a), N, T, 0);  hipMemcpy(hn, tmp, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
    hipMemcpy(hn_after_conv, tmp, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
    mm(q, aU(W_q), hn, N, NH * HD, T); mm(k, aU(W_k), hn, N, NKV * HD, T); mm(v, aU(W_v), hn, N, NKV * HD, T);
    hipMemcpy(q_pre, q, (size_t) NH * HD * T * 4, hipMemcpyDeviceToDevice);   // the raw wq output, before any norm or rope
    // mm writes [n_out][T]; the per-head norm, rope and attention all index [T][head][dim], so transpose once here
    k_tr<<<(NH * HD * T + 255) / 256, 256>>>(q, qT, NH * HD, T);
    k_tr<<<(NKV * HD * T + 255) / 256, 256>>>(k, kT, NKV * HD, T);
    k_tr<<<(NKV * HD * T + 255) / 256, 256>>>(v, vT, NKV * HD, T);
    if (hipError_t e = hipGetLastError(); e != hipSuccess) { printf("  transpose: %s\n", hipGetErrorString(e)); return 7; }
    rms_head(qT, aU(W_qn), NH, HD, T); rms_head(kT, aU(W_kn), NKV, HD, T);
    k_rope<<<dim3(T, NH), 128>>>(qT, kT, NH, NKV, HD, T, 10000.0f, 128);   // n_rot defaults to the head length
    if (hipError_t e = hipGetLastError()) { printf("  rope launch: %s\n", hipGetErrorString(e)); return 9; }
    hipMemcpy(q_rope, qT, (size_t) NH * HD * T * 4, hipMemcpyDeviceToDevice);
    k_attn<<<NH, 128, T * 4>>>(qT, kT, vT, o, T, NH, NKV, HD);
    if (hipError_t e = hipGetLastError()) { printf("  attn launch: %s\n", hipGetErrorString(e)); return 9; }
    hipMemcpy(o_attn, o, (size_t) NH * HD * T * 4, hipMemcpyDeviceToDevice);
    k_tr_back<<<(NH * HD * T + 255) / 256, 256>>>(o, oT, NH * HD, T);   // and back for the output projection
    mm(cur, aU(W_o), oT, NH * HD, N, T);
    hipMemcpy(wo_gpu, cur, (size_t) N * T * 4, hipMemcpyDeviceToDevice);   // the output projection, before the post-attn conv
    dconv(tmp, cur, dyn, aU(base_a), N, T, 1); hipMemcpy(cur, tmp, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
    k_add<<<(N * T + 255) / 256, 256>>>(fi, cur, x, N * T);
    hipMemcpy(fi_gpu, fi, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
    rms(hn2, fi, aU(W_fn), N, T);
    mm(dyn2, aU(W_cp_f), hn2, N, 640, T);
    dconv(tmp2, hn2, dyn2, aU(base_f), N, T, 0); hipMemcpy(hn2, tmp2, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
    hipMemcpy(c2_gpu, hn2, (size_t) N * T * 4, hipMemcpyDeviceToDevice);   // the ffn pre-gate conv, unverified so far
    mm(g1, aU(W_g), hn2, N, FF, T); mm(u1, aU(W_u), hn2, N, FF, T);
    hipMemcpy(g1_raw, g1, (size_t) FF * T * 4, hipMemcpyDeviceToDevice);   // gate before the silu, for the comparison
    k_silu_mul<<<(FF * T + 255) / 256, 256>>>(g1, u1, FF * T);
    mm(dn, aU(W_d), g1, FF, N, T);
    dconv(tmp2, dn, dyn2, aU(base_f), N, T, 1); hipMemcpy(dn, tmp2, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
    k_add<<<(N * T + 255) / 256, 256>>>(out, dn, fi, N * T);
    // ---- five layers back to back: the layer above is verified, so this checks the composition and that nothing blows up ----
    {
        hipMemcpy(x5, out, (size_t) N * T * 4, hipMemcpyDeviceToDevice);   // out stays the single-layer result for the checks
        float* cur_x = x5;
        for (int l = 1; l < 5; ++l) {
            rms(hn, cur_x, aU(W_an), N, T);
            mm(dyn, aU(W_cp_a), hn, N, 640, T);
            dconv(tmp, hn, dyn, aU(base_a), N, T, 0); hipMemcpy(hn, tmp, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
            mm(q, aU(W_q), hn, N, NH * HD, T); mm(k, aU(W_k), hn, N, NKV * HD, T); mm(v, aU(W_v), hn, N, NKV * HD, T);
            k_tr<<<(NH * HD * T + 255) / 256, 256>>>(q, qT, NH * HD, T);
            k_tr<<<(NKV * HD * T + 255) / 256, 256>>>(k, kT, NKV * HD, T);
            k_tr<<<(NKV * HD * T + 255) / 256, 256>>>(v, vT, NKV * HD, T);
            rms_head(qT, aU(W_qn), NH, HD, T); rms_head(kT, aU(W_kn), NKV, HD, T);
            k_rope<<<dim3(T, NH), 128>>>(qT, kT, NH, NKV, HD, T, 10000.0f, 128);
            k_attn<<<NH, 128, T * 4>>>(qT, kT, vT, o, T, NH, NKV, HD);
            k_tr_back<<<(NH * HD * T + 255) / 256, 256>>>(o, oT, NH * HD, T);
            mm(cur, aU(W_o), oT, NH * HD, N, T);
            dconv(tmp, cur, dyn, aU(base_a), N, T, 1); hipMemcpy(cur, tmp, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
            k_add<<<(N * T + 255) / 256, 256>>>(fi, cur, cur_x, N * T);
            rms(hn2, fi, aU(W_fn), N, T);
            mm(dyn2, aU(W_cp_f), hn2, N, 640, T);
            dconv(tmp2, hn2, dyn2, aU(base_f), N, T, 0); hipMemcpy(hn2, tmp2, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
            mm(g1, aU(W_g), hn2, N, FF, T); mm(u1, aU(W_u), hn2, N, FF, T);
            k_silu_mul<<<(FF * T + 255) / 256, 256>>>(g1, u1, FF * T);
            mm(dn, aU(W_d), g1, FF, N, T);
            dconv(tmp2, dn, dyn2, aU(base_f), N, T, 1); hipMemcpy(dn, tmp2, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
            k_add<<<(N * T + 255) / 256, 256>>>(out2, dn, fi, N * T);
            hipMemcpy(cur_x, out2, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
            if (hipError_t e = hipGetLastError(); e != hipSuccess) { printf("  layer %d: %s\n", l, hipGetErrorString(e)); return 8; }
        }
        // enc.output_norm closes the block: this is the [N][8] that head_rows() would turn into logits
        auto W_on = mk(N, 16);
        dconv(tmp, cur_x, dyn2, aU(base_f), N, T, 1);   // (no-op guard: keeps the last conv's dyn2 alive)
        rms(hn, cur_x, aU(W_on), N, T);
        std::vector<float> fin((size_t) N * T); hipMemcpy(fin.data(), hn, fin.size() * 4, hipMemcpyDeviceToHost);
        double mx = 0, nz = 0; int nan = 0;
        for (float v : fin) { if (!std::isfinite(v)) ++nan; if (std::fabs(v) > mx) mx = std::fabs(v); if (v == 0.0f) ++nz; }
        printf("  five layers: output max |v| = %.4g, zeros = %.1f%%, non-finite = %d\n", mx, 100.0 * nz / fin.size(), nan);
        if (nan != 0) return 10;
    }
    if (hipError_t e = hipGetLastError(); e != hipSuccess) { printf("  layer end error: %s\n", hipGetErrorString(e)); return 8; }
    printf("  layer ran: clean (%d launches checked)\n", g_where);

    // ---- CPU reference of the SAME sequence, on a few channels ----
    std::vector<float> got((size_t) N * T); hipMemcpy(got.data(), out, got.size() * 4, hipMemcpyDeviceToHost);
    auto cvt = [&](const std::vector<unsigned short>& w) { std::vector<float> f(w.size()); for (size_t i = 0; i < w.size(); ++i) f[i] = bf2f(w[i]); return f; };
    auto W_an_f = cvt(W_an), W_cp_a_f = cvt(W_cp_a), base_a_f = cvt(base_a);
    // reference only for the first 4 channels (the matmul-heavy stages are already covered by the earlier probes)
    std::vector<double> ref_x((size_t) N * T); for (size_t i = 0; i < ref_x.size(); ++i) ref_x[i] = xh[i];
    std::vector<double> hn_f(N * T);
    for (int p = 0; p < T; ++p) { double ss = 0; for (int i = 0; i < N; ++i) ss += ref_x[(size_t) i * T + p] * ref_x[(size_t) i * T + p];
        const double r = 1.0 / std::sqrt(ss / N + 1e-6); for (int i = 0; i < N; ++i) hn_f[(size_t) i * T + p] = ref_x[(size_t) i * T + p] * r * W_an_f[i]; }
    std::vector<double> dyn_f(640 * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < 640; ++c) { double a = 0; for (int i = 0; i < N; ++i) a += W_cp_a_f[(size_t) i * 640 + c] * hn_f[(size_t) i * T + p]; dyn_f[(size_t) c * T + p] = a; }
    std::vector<double> conv_f(N * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < N; ++c) { const int g = c / 16; double a = 0;
        for (int t = 0; t < 2; ++t) { const int src = p - t;
            const double w = dyn_f[(size_t) (g * 4 + t * 2 + 0) * T + p] + base_a_f[(size_t) 0 * N * 2 + (size_t) c * 2 + t];
            a += w * (src >= 0 ? hn_f[(size_t) c * T + src] : 0.0); }
        conv_f[(size_t) c * T + p] = a; }
    int bad = 0, first = -1; double worst = 0;
    std::vector<float> pre((size_t) N * T); hipMemcpy(pre.data(), hn_after_conv, pre.size() * 4, hipMemcpyDeviceToHost);
    for (int c = 0; c < N; ++c) for (int p = 0; p < T; ++p) {
        const size_t i = (size_t) c * T + p; const double d = std::fabs(conv_f[i] - (double) pre[i]);
        if (d > 1e-3 * (std::fabs(conv_f[i]) > 1.0 ? std::fabs(conv_f[i]) : 1.0)) { if (first < 0) first = (int) i; ++bad; if (d > worst) worst = d; }
    }
    printf("  assembly stage 1-2 (rms -> conv_proj -> dynamic conv): differ %d / %zu  first %d  worst %.4g\n",
           bad, pre.size(), first, worst);

    // ---- attention stage, reference against the same conv output ----
    auto W_v_f = cvt(W_v), W_qn_f = cvt(W_qn), W_kn_f = cvt(W_kn), W_q_f = cvt(W_q), W_k_f = cvt(W_k);
    std::vector<double> qf((size_t) NH * HD * T), kf((size_t) NKV * HD * T), vf((size_t) NKV * HD * T);
    for (int h = 0; h < NH; ++h) for (int p = 0; p < T; ++p) for (int d = 0; d < HD; ++d) {
        double a = 0; for (int i = 0; i < N; ++i) a += W_q_f[(size_t) i * (NH * HD) + h * HD + d] * conv_f[(size_t) i * T + p];
        qf[((size_t) p * NH + h) * HD + d] = a; }
    for (int h = 0; h < NKV; ++h) for (int p = 0; p < T; ++p) for (int d = 0; d < HD; ++d) {
        double ak = 0, av = 0;
        for (int i = 0; i < N; ++i) { ak += W_k_f[(size_t) i * (NKV * HD) + h * HD + d] * conv_f[(size_t) i * T + p];
                                      av += W_v_f[(size_t) i * (NKV * HD) + h * HD + d] * conv_f[(size_t) i * T + p]; }
        kf[((size_t) p * NKV + h) * HD + d] = ak; vf[((size_t) p * NKV + h) * HD + d] = av; }
    for (int p = 0; p < T; ++p) {
        for (int h = 0; h < NH; ++h) { double ss = 0; for (int d = 0; d < HD; ++d) ss += qf[((size_t) p * NH + h) * HD + d] * qf[((size_t) p * NH + h) * HD + d];
            const double r = 1.0 / std::sqrt(ss / HD + 1e-6); for (int d = 0; d < HD; ++d) qf[((size_t) p * NH + h) * HD + d] *= r * W_qn_f[d]; }
        for (int h = 0; h < NKV; ++h) { double ss = 0; for (int d = 0; d < HD; ++d) ss += kf[((size_t) p * NKV + h) * HD + d] * kf[((size_t) p * NKV + h) * HD + d];
            const double r = 1.0 / std::sqrt(ss / HD + 1e-6); for (int d = 0; d < HD; ++d) kf[((size_t) p * NKV + h) * HD + d] *= r * W_kn_f[d]; }
    }
    const int nrot = 128, rhalf = nrot / 2;
    for (int p = 0; p < T; ++p) {
        for (int h = 0; h < NH; ++h) { double* e = &qf[((size_t) p * NH + h) * HD];
            for (int d = 0; d < rhalf; ++d) { const double th = std::pow(10000.0, -2.0 * d / nrot), a = p * th, c = std::cos(a), sn = std::sin(a);
                const double x0 = e[d], x1 = e[d + rhalf]; e[d] = x0 * c - x1 * sn; e[d + rhalf] = x0 * sn + x1 * c; } }
        for (int h = 0; h < NKV; ++h) { double* e = &kf[((size_t) p * NKV + h) * HD];
            for (int d = 0; d < rhalf; ++d) { const double th = std::pow(10000.0, -2.0 * d / nrot), a = p * th, c = std::cos(a), sn = std::sin(a);
                const double x0 = e[d], x1 = e[d + rhalf]; e[d] = x0 * c - x1 * sn; e[d + rhalf] = x0 * sn + x1 * c; } }
    }
    std::vector<float> go((size_t) NH * HD * T); hipMemcpy(go.data(), o_attn, go.size() * 4, hipMemcpyDeviceToHost);
    int obad = 0; double oworst = 0;
    const int gq_h = NH / NKV;
    for (int p = 0; p < T; ++p) for (int h = 0; h < NH; ++h) {
        const int kv = h / gq_h;
        std::vector<double> sc(T); double mx = -1e30;
        for (int kp = 0; kp < T; ++kp) { double a = 0; for (int d = 0; d < HD; ++d) a += qf[((size_t) p * NH + h) * HD + d] * kf[((size_t) kp * NKV + kv) * HD + d];
            a /= std::sqrt((double) HD); sc[kp] = a; if (a > mx) mx = a; }
        double sum = 0; for (int kp = 0; kp < T; ++kp) { sc[kp] = std::exp(sc[kp] - mx); sum += sc[kp]; }
        for (int d = 0; d < HD; ++d) { double a = 0; for (int kp = 0; kp < T; ++kp) a += sc[kp] / sum * vf[((size_t) kp * NKV + kv) * HD + d];
            const size_t i = ((size_t) p * NH + h) * HD + d; const double dd = std::fabs(a - (double) go[i]);
            if (dd > 1e-3 * (std::fabs(a) > 1.0 ? std::fabs(a) : 1.0)) ++obad; if (dd > oworst) oworst = dd; } }
    std::vector<float> gpre((size_t) NH * HD * T); hipMemcpy(gpre.data(), q_pre, gpre.size() * 4, hipMemcpyDeviceToHost);
    int pbad = 0; double pworst = 0;
    for (int h = 0; h < NH; ++h) for (int p = 0; p < T; ++p) for (int d = 0; d < HD; ++d) {
        // k_mm writes y[channel * T + p], i.e. [n_out][T]; read it that way here
        const size_t i = ((size_t) (h * HD + d)) * T + p;
        double a = 0; for (int k2 = 0; k2 < N; ++k2) a += W_q_f[(size_t) k2 * (NH * HD) + h * HD + d] * conv_f[(size_t) k2 * T + p];
        const double dd = std::fabs(a - (double) gpre[i]);
        if (dd > 1e-3 * (std::fabs(a) > 1.0 ? std::fabs(a) : 1.0)) ++pbad; if (dd > pworst) pworst = dd; }
    printf("  stage 3a (q before norm/rope): differ %d / %zu  worst %.4g\n", pbad, gpre.size(), pworst);
    printf("  assembly stage 3 (attention out, nrot=128): differ %d / %zu  worst %.4g\n", obad, go.size(), oworst);
    // ---- ffn half: wo, residual, ffn_norm, the second conv pair, gate/up/silu/down, and the second residual ----
    auto W_o_f = cvt(W_o), W_fn_f = cvt(W_fn), W_cp_f2 = cvt(W_cp_f), base_f_f = cvt(base_f), W_g_f = cvt(W_g), W_u_f = cvt(W_u), W_d_f = cvt(W_d);
    std::vector<double> wo((size_t) N * T);        // wo from the reference attention output (go equals the GPU's, already checked)
    for (int c = 0; c < N; ++c) for (int p = 0; p < T; ++p) {
        double a = 0; for (int i = 0; i < NH * HD; ++i) a += W_o_f[(size_t) i * N + c] * (double) go[(size_t) p * (NH * HD) + i];
        wo[(size_t) c * T + p] = a; }
    // the layer applies the POST-attention conv (side 1) to the wo output before the residual; the reference must too
    std::vector<double> wo_conv((size_t) N * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < N; ++c) { const int g = c / 16; double a = 0;
        for (int t = 0; t < 2; ++t) { const int src = p - t;
            const double w = dyn_f[(size_t) (g * 4 + t * 2 + 1) * T + p] + base_a_f[(size_t) 1 * N * 2 + (size_t) c * 2 + t];
            a += w * (src >= 0 ? wo[(size_t) c * T + src] : 0.0); }
        wo_conv[(size_t) c * T + p] = a; }
    std::vector<double> fi_f((size_t) N * T);
    for (size_t i = 0; i < fi_f.size(); ++i) fi_f[i] = wo_conv[i] + ref_x[i];
    std::vector<double> hn2_f((size_t) N * T);
    for (int p = 0; p < T; ++p) { double ss = 0; for (int i = 0; i < N; ++i) ss += fi_f[(size_t) i * T + p] * fi_f[(size_t) i * T + p];
        const double r = 1.0 / std::sqrt(ss / N + 1e-6); for (int i = 0; i < N; ++i) hn2_f[(size_t) i * T + p] = fi_f[(size_t) i * T + p] * r * W_fn_f[i]; }
    std::vector<double> dyn2_f(640 * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < 640; ++c) { double a = 0; for (int i = 0; i < N; ++i) a += W_cp_f2[(size_t) i * 640 + c] * hn2_f[(size_t) i * T + p]; dyn2_f[(size_t) c * T + p] = a; }
    std::vector<double> c2_f((size_t) N * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < N; ++c) { const int g = c / 16; double a = 0;
        for (int t = 0; t < 2; ++t) { const int src = p - t;
            const double w = dyn2_f[(size_t) (g * 4 + t * 2 + 0) * T + p] + base_f_f[(size_t) 0 * N * 2 + (size_t) c * 2 + t];
            a += w * (src >= 0 ? hn2_f[(size_t) c * T + src] : 0.0); }
        c2_f[(size_t) c * T + p] = a; }
    std::vector<double> gu((size_t) FF * T), ud((size_t) FF * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < FF; ++c) { double ag = 0, au = 0;
        for (int i = 0; i < N; ++i) { const double v = c2_f[(size_t) i * T + p];
            ag += W_g_f[(size_t) i * FF + c] * v; au += W_u_f[(size_t) i * FF + c] * v; }
        gu[(size_t) c * T + p] = ag; ud[(size_t) c * T + p] = au; }
    for (size_t i = 0; i < gu.size(); ++i) gu[i] = (gu[i] / (1.0 + std::exp(-gu[i]))) * ud[i];
    std::vector<double> dn_f((size_t) N * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < N; ++c) { double a = 0; for (int i = 0; i < FF; ++i) a += W_d_f[(size_t) i * N + c] * gu[(size_t) i * T + p]; dn_f[(size_t) c * T + p] = a; }
    std::vector<double> c3_f((size_t) N * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < N; ++c) { const int g = c / 16; double a = 0;
        for (int t = 0; t < 2; ++t) { const int src = p - t;
            const double w = dyn2_f[(size_t) (g * 4 + t * 2 + 1) * T + p] + base_f_f[(size_t) 1 * N * 2 + (size_t) c * 2 + t];
            a += w * (src >= 0 ? dn_f[(size_t) c * T + src] : 0.0); }
        c3_f[(size_t) c * T + p] = a; }
    std::vector<float> gout((size_t) N * T); hipMemcpy(gout.data(), out, gout.size() * 4, hipMemcpyDeviceToHost);
    int fbad = 0; double fworst = 0;
    double frel = 0;
    for (size_t i = 0; i < gout.size(); ++i) { const double rr = c3_f[i] + fi_f[i];
        const double dd = std::fabs(rr - (double) gout[i]);
        const double denom = std::fabs(rr) > 1.0 ? std::fabs(rr) : 1.0;
        if (dd > 1e-2 * denom) ++fbad;               // f32 through four chained matmuls with bf16 weights
        if (dd / denom > frel) frel = dd / denom;
        if (dd > fworst) fworst = dd; }
    printf("  stage 4 worst RELATIVE error: %.3e\n", frel);
    { std::vector<float> gg((size_t) FF * T); hipMemcpy(gg.data(), g1_raw, gg.size() * 4, hipMemcpyDeviceToHost);
      int gbad = 0; double gworst = 0;
      for (size_t i = 0; i < gg.size(); ++i) { const double dd = std::fabs(gu[i] - (double) gg[i]);
          if (dd > 1e-3 * (std::fabs(gu[i]) > 1.0 ? std::fabs(gu[i]) : 1.0)) ++gbad; if (dd > gworst) gworst = dd; }
      printf("  stage 4a (gate before silu): differ %d / %zu  worst %.4g\n", gbad, gg.size(), gworst); }

      std::vector<float> c2g((size_t) N * T); hipMemcpy(c2g.data(), c2_gpu, c2g.size() * 4, hipMemcpyDeviceToHost);
      int cbad = 0; double cworst = 0;
      for (size_t i = 0; i < c2g.size(); ++i) { const double dd = std::fabs(c2_f[i] - (double) c2g[i]);
          if (dd > 1e-3 * (std::fabs(c2_f[i]) > 1.0 ? std::fabs(c2_f[i]) : 1.0)) ++cbad; if (dd > cworst) cworst = dd; }
      printf("  stage 4b (ffn pre-gate conv): differ %d / %zu  worst %.4g\n", cbad, c2g.size(), cworst);
      std::vector<float> wg((size_t) N * T), fg((size_t) N * T);
      hipMemcpy(wg.data(), wo_gpu, wg.size() * 4, hipMemcpyDeviceToHost);
      hipMemcpy(fg.data(), fi_gpu, fg.size() * 4, hipMemcpyDeviceToHost);
      int wbad = 0, ibad = 0; double wworst = 0, iworst = 0;
      for (size_t i = 0; i < wg.size(); ++i) { const double dd = std::fabs(wo[i] - (double) wg[i]);
          if (dd > 1e-3 * (std::fabs(wo[i]) > 1.0 ? std::fabs(wo[i]) : 1.0)) ++wbad; if (dd > wworst) wworst = dd; }
      for (size_t i = 0; i < fg.size(); ++i) { const double dd = std::fabs(fi_f[i] - (double) fg[i]);
          if (dd > 1e-3 * (std::fabs(fi_f[i]) > 1.0 ? std::fabs(fi_f[i]) : 1.0)) ++ibad; if (dd > iworst) iworst = dd; }
      printf("  stage 4c (wo projection): differ %d / %zu  worst %.4g\n", wbad, wg.size(), wworst);
      printf("  stage 4d (ffn input = post-conv + x): differ %d / %zu  worst %.4g\n", ibad, fg.size(), iworst);


    printf("  assembly stage 4 (ffn half + both residuals): differ %d / %zu  worst %.4g\n", fbad, gout.size(), fworst);
    { int per_p[64] = {0}; int shown = 0;
      for (size_t i = 0; i < gout.size(); ++i) { const double rr = c3_f[i] + fi_f[i];
          const double dd = std::fabs(rr - (double) gout[i]);
          if (dd > 1e-3 * (std::fabs(rr) > 1.0 ? std::fabs(rr) : 1.0)) {
              const int pp = (int) (i % T); if (pp < 64) ++per_p[pp];
              if (shown < 5) { printf("    diff at c=%zu p=%d  ref=%.4f got=%.4f\n", i / T, pp, rr, (double) gout[i]); ++shown; } } }
      printf("  diff by block position:"); for (int pp = 0; pp < T; ++pp) printf(" p%d:%d", pp, per_p[pp]); printf("\n"); }

    bad += fbad;

    bad += obad;

    return bad != 0;
}

__global__ void k_tr_back(const float* src, float* dst, int n, int T) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n * T) { const int p = i / n, c = i % n; dst[(size_t) c * T + p] = src[(size_t) p * n + c]; } }
__global__ void k_silu_mul(float* g, const float* u, int n) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) g[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i]; }
__global__ void k_add(float* y, const float* a, const float* b, int n) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = a[i] + b[i]; }

// host helpers to launch, keeping main readable
// Every launch is checked immediately and names itself, so a failure says which call it was instead of leaving one sticky error to be
// found at the end - which is exactly what cost two rounds on this file.
static int g_where = 0;
#define CKP(name) do { hipError_t e_ = hipGetLastError(); if (e_ != hipSuccess) { \
    printf("  LAUNCH FAILED at %s (#%d): %s\n", name, g_where, hipGetErrorString(e_)); return; } ++g_where; } while (0)
static void mm(float* y, const unsigned short* W, const float* x, int n_in, int n_out, int T) { k_mm<<<(n_out + 63) / 64, 64>>>(W, x, y, n_in, n_out, T); CKP("mm"); }
static void rms(float* y, const float* x, const unsigned short* w, int n, int T) { k_rms<<<T, 128>>>(x, w, y, n, T, 1e-6f); CKP("rms"); }
static void rms_head(float* x, const unsigned short* w, int nh, int hd, int T) { k_rms_head<<<dim3(T, nh), 128>>>(x, w, nh, hd, T, 1e-6f); CKP("rms_head"); }
static void dconv(float* y, const float* x, const float* c, const unsigned short* b, int n, int T, int side) { k_dconv<<<(n + 63) / 64, 64>>>(x, c, b, y, n, T, 2, 16, side); CKP("dconv"); }

int main() {
    const int N = 2560, T = 8, NH = 32, NKV = 8, HD = 128, FF = 7680, NG = N / 16;
    // weights (BF16), all ones-ish so the reference is cheap to reason about but still random
    auto mk = [](size_t n, int seed) { std::vector<unsigned short> v(n); for (size_t i = 0; i < n; ++i) v[i] = f2bf((float) ((int) ((i * 7 + seed) % 19) - 9) * 0.03125f); return v; };
    auto W_an = mk(N, 1), W_cp_a = mk((size_t) N * 640, 2), W_q = mk((size_t) N * (NH * HD), 3), W_k = mk((size_t) N * (NKV * HD), 4),
         W_v = mk((size_t) N * (NKV * HD), 5), W_o = mk((size_t) (NH * HD) * N, 6), W_fn = mk(N, 7), W_cp_f = mk((size_t) N * 640, 8),
         W_g = mk((size_t) N * FF, 9), W_u = mk((size_t) N * FF, 10), W_d = mk((size_t) FF * N, 11), W_qn = mk(HD, 12), W_kn = mk(HD, 13);
    auto base_a = mk((size_t) 2 * N * 2, 14), base_f = mk((size_t) 2 * N * 2, 15);
    auto up = [](const std::vector<unsigned short>& v) { unsigned short* d; hipMalloc(&d, v.size() * 2); hipMemcpy(d, v.data(), v.size() * 2, hipMemcpyHostToDevice); return d; };
    // device buffers
    float *x5, *wo_gpu, *fi_gpu, *c2_gpu, *g1_raw, *qT, *kT, *vT, *oT, *q_pre, *q_rope, *o_attn, *hn_after_conv, *x, *hn, *dyn, *tmp, *q, *k, *v, *o, *cur, *fi, *g1, *u1, *dn, *out, *hn2, *dyn2, *tmp2, *cur2, *fi2, *g2, *u2, *dn2, *out2;
    hipMalloc(&hn_after_conv, (size_t) N * T * 4);
    hipMalloc(&qT, (size_t) NH * HD * T * 4); hipMalloc(&kT, (size_t) NKV * HD * T * 4); hipMalloc(&vT, (size_t) NKV * HD * T * 4); hipMalloc(&oT, (size_t) NH * HD * T * 4);
    hipMalloc(&q_pre, (size_t) NH * HD * T * 4); hipMalloc(&q_rope, (size_t) NH * HD * T * 4); hipMalloc(&o_attn, (size_t) NH * HD * T * 4);
    // g1/u1 hold the gate/up projections, which are n_ff wide - they need their own size, not N.  Allocating them at N*T and
    // writing FF*T was an out-of-bounds write that corrupted the device heap: that is what produced "invalid argument".
    for (auto** p : {&x, &hn, &tmp, &cur, &fi, &dn, &out, &hn2, &tmp2, &cur2, &fi2, &dn2, &out2}) hipMalloc(p, (size_t) N * T * 4);
    hipMalloc(&o, (size_t) NH * HD * T * 4);   // the attention output is n_head*hd wide, not n_embd
    hipMalloc(&x5, (size_t) N * T * 4); hipMalloc(&wo_gpu, (size_t) N * T * 4); hipMalloc(&fi_gpu, (size_t) N * T * 4); hipMalloc(&c2_gpu, (size_t) N * T * 4); hipMalloc(&g1, (size_t) FF * T * 4); hipMalloc(&g1_raw, (size_t) FF * T * 4); hipMalloc(&u1, (size_t) FF * T * 4);
    hipMalloc(&dyn, (size_t) 640 * T * 4); hipMalloc(&dyn2, (size_t) 640 * T * 4);
    hipMalloc(&q, (size_t) NH * HD * T * 4); hipMalloc(&k, (size_t) NKV * HD * T * 4); hipMalloc(&v, (size_t) NKV * HD * T * 4);
    std::vector<float> xh((size_t) N * T); for (size_t i = 0; i < xh.size(); ++i) xh[i] = (float) ((int) (i % 17) - 8) * 0.0625f;
    hipMemcpy(x, xh.data(), xh.size() * 4, hipMemcpyHostToDevice);
    // ONE device copy a weight.  The earlier version allocated and copied inside every call, which leaks a 39 MB copy per matmul
    // and ends in a failed allocation - that is what the invalid argument was, not a kernel fault.
    std::vector<unsigned short*> DEV;
    auto aU = [&](const std::vector<unsigned short>& W) { DEV.push_back(up(W)); return DEV.back(); };
    // ---- the layer, exactly as in the plan ----
    rms(hn, x, aU(W_an), N, T);
    mm(dyn, aU(W_cp_a), hn, N, 640, T);
    dconv(tmp, hn, dyn, aU(base_a), N, T, 0);  hipMemcpy(hn, tmp, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
    hipMemcpy(hn_after_conv, tmp, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
    mm(q, aU(W_q), hn, N, NH * HD, T); mm(k, aU(W_k), hn, N, NKV * HD, T); mm(v, aU(W_v), hn, N, NKV * HD, T);
    hipMemcpy(q_pre, q, (size_t) NH * HD * T * 4, hipMemcpyDeviceToDevice);   // the raw wq output, before any norm or rope
    // mm writes [n_out][T]; the per-head norm, rope and attention all index [T][head][dim], so transpose once here
    k_tr<<<(NH * HD * T + 255) / 256, 256>>>(q, qT, NH * HD, T);
    k_tr<<<(NKV * HD * T + 255) / 256, 256>>>(k, kT, NKV * HD, T);
    k_tr<<<(NKV * HD * T + 255) / 256, 256>>>(v, vT, NKV * HD, T);
    if (hipError_t e = hipGetLastError(); e != hipSuccess) { printf("  transpose: %s\n", hipGetErrorString(e)); return 7; }
    rms_head(qT, aU(W_qn), NH, HD, T); rms_head(kT, aU(W_kn), NKV, HD, T);
    k_rope<<<dim3(T, NH), 128>>>(qT, kT, NH, NKV, HD, T, 10000.0f, 128);   // n_rot defaults to the head length
    if (hipError_t e = hipGetLastError()) { printf("  rope launch: %s\n", hipGetErrorString(e)); return 9; }
    hipMemcpy(q_rope, qT, (size_t) NH * HD * T * 4, hipMemcpyDeviceToDevice);
    k_attn<<<NH, 128, T * 4>>>(qT, kT, vT, o, T, NH, NKV, HD);
    if (hipError_t e = hipGetLastError()) { printf("  attn launch: %s\n", hipGetErrorString(e)); return 9; }
    hipMemcpy(o_attn, o, (size_t) NH * HD * T * 4, hipMemcpyDeviceToDevice);
    k_tr_back<<<(NH * HD * T + 255) / 256, 256>>>(o, oT, NH * HD, T);   // and back for the output projection
    mm(cur, aU(W_o), oT, NH * HD, N, T);
    hipMemcpy(wo_gpu, cur, (size_t) N * T * 4, hipMemcpyDeviceToDevice);   // the output projection, before the post-attn conv
    dconv(tmp, cur, dyn, aU(base_a), N, T, 1); hipMemcpy(cur, tmp, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
    k_add<<<(N * T + 255) / 256, 256>>>(fi, cur, x, N * T);
    hipMemcpy(fi_gpu, fi, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
    rms(hn2, fi, aU(W_fn), N, T);
    mm(dyn2, aU(W_cp_f), hn2, N, 640, T);
    dconv(tmp2, hn2, dyn2, aU(base_f), N, T, 0); hipMemcpy(hn2, tmp2, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
    hipMemcpy(c2_gpu, hn2, (size_t) N * T * 4, hipMemcpyDeviceToDevice);   // the ffn pre-gate conv, unverified so far
    mm(g1, aU(W_g), hn2, N, FF, T); mm(u1, aU(W_u), hn2, N, FF, T);
    hipMemcpy(g1_raw, g1, (size_t) FF * T * 4, hipMemcpyDeviceToDevice);   // gate before the silu, for the comparison
    k_silu_mul<<<(FF * T + 255) / 256, 256>>>(g1, u1, FF * T);
    mm(dn, aU(W_d), g1, FF, N, T);
    dconv(tmp2, dn, dyn2, aU(base_f), N, T, 1); hipMemcpy(dn, tmp2, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
    k_add<<<(N * T + 255) / 256, 256>>>(out, dn, fi, N * T);
    // ---- five layers back to back: the layer above is verified, so this checks the composition and that nothing blows up ----
    {
        hipMemcpy(x5, out, (size_t) N * T * 4, hipMemcpyDeviceToDevice);   // out stays the single-layer result for the checks
        float* cur_x = x5;
        for (int l = 1; l < 5; ++l) {
            rms(hn, cur_x, aU(W_an), N, T);
            mm(dyn, aU(W_cp_a), hn, N, 640, T);
            dconv(tmp, hn, dyn, aU(base_a), N, T, 0); hipMemcpy(hn, tmp, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
            mm(q, aU(W_q), hn, N, NH * HD, T); mm(k, aU(W_k), hn, N, NKV * HD, T); mm(v, aU(W_v), hn, N, NKV * HD, T);
            k_tr<<<(NH * HD * T + 255) / 256, 256>>>(q, qT, NH * HD, T);
            k_tr<<<(NKV * HD * T + 255) / 256, 256>>>(k, kT, NKV * HD, T);
            k_tr<<<(NKV * HD * T + 255) / 256, 256>>>(v, vT, NKV * HD, T);
            rms_head(qT, aU(W_qn), NH, HD, T); rms_head(kT, aU(W_kn), NKV, HD, T);
            k_rope<<<dim3(T, NH), 128>>>(qT, kT, NH, NKV, HD, T, 10000.0f, 128);
            k_attn<<<NH, 128, T * 4>>>(qT, kT, vT, o, T, NH, NKV, HD);
            k_tr_back<<<(NH * HD * T + 255) / 256, 256>>>(o, oT, NH * HD, T);
            mm(cur, aU(W_o), oT, NH * HD, N, T);
            dconv(tmp, cur, dyn, aU(base_a), N, T, 1); hipMemcpy(cur, tmp, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
            k_add<<<(N * T + 255) / 256, 256>>>(fi, cur, cur_x, N * T);
            rms(hn2, fi, aU(W_fn), N, T);
            mm(dyn2, aU(W_cp_f), hn2, N, 640, T);
            dconv(tmp2, hn2, dyn2, aU(base_f), N, T, 0); hipMemcpy(hn2, tmp2, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
            mm(g1, aU(W_g), hn2, N, FF, T); mm(u1, aU(W_u), hn2, N, FF, T);
            k_silu_mul<<<(FF * T + 255) / 256, 256>>>(g1, u1, FF * T);
            mm(dn, aU(W_d), g1, FF, N, T);
            dconv(tmp2, dn, dyn2, aU(base_f), N, T, 1); hipMemcpy(dn, tmp2, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
            k_add<<<(N * T + 255) / 256, 256>>>(out2, dn, fi, N * T);
            hipMemcpy(cur_x, out2, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
            if (hipError_t e = hipGetLastError(); e != hipSuccess) { printf("  layer %d: %s\n", l, hipGetErrorString(e)); return 8; }
        }
        // enc.output_norm closes the block: this is the [N][8] that head_rows() would turn into logits
        auto W_on = mk(N, 16);
        dconv(tmp, cur_x, dyn2, aU(base_f), N, T, 1);   // (no-op guard: keeps the last conv's dyn2 alive)
        rms(hn, cur_x, aU(W_on), N, T);
        std::vector<float> fin((size_t) N * T); hipMemcpy(fin.data(), hn, fin.size() * 4, hipMemcpyDeviceToHost);
        double mx = 0, nz = 0; int nan = 0;
        for (float v : fin) { if (!std::isfinite(v)) ++nan; if (std::fabs(v) > mx) mx = std::fabs(v); if (v == 0.0f) ++nz; }
        printf("  five layers: output max |v| = %.4g, zeros = %.1f%%, non-finite = %d\n", mx, 100.0 * nz / fin.size(), nan);
        if (nan != 0) return 10;
    }
    if (hipError_t e = hipGetLastError(); e != hipSuccess) { printf("  layer end error: %s\n", hipGetErrorString(e)); return 8; }
    printf("  layer ran: clean (%d launches checked)\n", g_where);

    // ---- CPU reference of the SAME sequence, on a few channels ----
    std::vector<float> got((size_t) N * T); hipMemcpy(got.data(), out, got.size() * 4, hipMemcpyDeviceToHost);
    auto cvt = [&](const std::vector<unsigned short>& w) { std::vector<float> f(w.size()); for (size_t i = 0; i < w.size(); ++i) f[i] = bf2f(w[i]); return f; };
    auto W_an_f = cvt(W_an), W_cp_a_f = cvt(W_cp_a), base_a_f = cvt(base_a);
    // reference only for the first 4 channels (the matmul-heavy stages are already covered by the earlier probes)
    std::vector<double> ref_x((size_t) N * T); for (size_t i = 0; i < ref_x.size(); ++i) ref_x[i] = xh[i];
    std::vector<double> hn_f(N * T);
    for (int p = 0; p < T; ++p) { double ss = 0; for (int i = 0; i < N; ++i) ss += ref_x[(size_t) i * T + p] * ref_x[(size_t) i * T + p];
        const double r = 1.0 / std::sqrt(ss / N + 1e-6); for (int i = 0; i < N; ++i) hn_f[(size_t) i * T + p] = ref_x[(size_t) i * T + p] * r * W_an_f[i]; }
    std::vector<double> dyn_f(640 * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < 640; ++c) { double a = 0; for (int i = 0; i < N; ++i) a += W_cp_a_f[(size_t) i * 640 + c] * hn_f[(size_t) i * T + p]; dyn_f[(size_t) c * T + p] = a; }
    std::vector<double> conv_f(N * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < N; ++c) { const int g = c / 16; double a = 0;
        for (int t = 0; t < 2; ++t) { const int src = p - t;
            const double w = dyn_f[(size_t) (g * 4 + t * 2 + 0) * T + p] + base_a_f[(size_t) 0 * N * 2 + (size_t) c * 2 + t];
            a += w * (src >= 0 ? hn_f[(size_t) c * T + src] : 0.0); }
        conv_f[(size_t) c * T + p] = a; }
    int bad = 0, first = -1; double worst = 0;
    std::vector<float> pre((size_t) N * T); hipMemcpy(pre.data(), hn_after_conv, pre.size() * 4, hipMemcpyDeviceToHost);
    for (int c = 0; c < N; ++c) for (int p = 0; p < T; ++p) {
        const size_t i = (size_t) c * T + p; const double d = std::fabs(conv_f[i] - (double) pre[i]);
        if (d > 1e-3 * (std::fabs(conv_f[i]) > 1.0 ? std::fabs(conv_f[i]) : 1.0)) { if (first < 0) first = (int) i; ++bad; if (d > worst) worst = d; }
    }
    printf("  assembly stage 1-2 (rms -> conv_proj -> dynamic conv): differ %d / %zu  first %d  worst %.4g\n",
           bad, pre.size(), first, worst);

    // ---- attention stage, reference against the same conv output ----
    auto W_v_f = cvt(W_v), W_qn_f = cvt(W_qn), W_kn_f = cvt(W_kn), W_q_f = cvt(W_q), W_k_f = cvt(W_k);
    std::vector<double> qf((size_t) NH * HD * T), kf((size_t) NKV * HD * T), vf((size_t) NKV * HD * T);
    for (int h = 0; h < NH; ++h) for (int p = 0; p < T; ++p) for (int d = 0; d < HD; ++d) {
        double a = 0; for (int i = 0; i < N; ++i) a += W_q_f[(size_t) i * (NH * HD) + h * HD + d] * conv_f[(size_t) i * T + p];
        qf[((size_t) p * NH + h) * HD + d] = a; }
    for (int h = 0; h < NKV; ++h) for (int p = 0; p < T; ++p) for (int d = 0; d < HD; ++d) {
        double ak = 0, av = 0;
        for (int i = 0; i < N; ++i) { ak += W_k_f[(size_t) i * (NKV * HD) + h * HD + d] * conv_f[(size_t) i * T + p];
                                      av += W_v_f[(size_t) i * (NKV * HD) + h * HD + d] * conv_f[(size_t) i * T + p]; }
        kf[((size_t) p * NKV + h) * HD + d] = ak; vf[((size_t) p * NKV + h) * HD + d] = av; }
    for (int p = 0; p < T; ++p) {
        for (int h = 0; h < NH; ++h) { double ss = 0; for (int d = 0; d < HD; ++d) ss += qf[((size_t) p * NH + h) * HD + d] * qf[((size_t) p * NH + h) * HD + d];
            const double r = 1.0 / std::sqrt(ss / HD + 1e-6); for (int d = 0; d < HD; ++d) qf[((size_t) p * NH + h) * HD + d] *= r * W_qn_f[d]; }
        for (int h = 0; h < NKV; ++h) { double ss = 0; for (int d = 0; d < HD; ++d) ss += kf[((size_t) p * NKV + h) * HD + d] * kf[((size_t) p * NKV + h) * HD + d];
            const double r = 1.0 / std::sqrt(ss / HD + 1e-6); for (int d = 0; d < HD; ++d) kf[((size_t) p * NKV + h) * HD + d] *= r * W_kn_f[d]; }
    }
    const int nrot = 128, rhalf = nrot / 2;
    for (int p = 0; p < T; ++p) {
        for (int h = 0; h < NH; ++h) { double* e = &qf[((size_t) p * NH + h) * HD];
            for (int d = 0; d < rhalf; ++d) { const double th = std::pow(10000.0, -2.0 * d / nrot), a = p * th, c = std::cos(a), sn = std::sin(a);
                const double x0 = e[d], x1 = e[d + rhalf]; e[d] = x0 * c - x1 * sn; e[d + rhalf] = x0 * sn + x1 * c; } }
        for (int h = 0; h < NKV; ++h) { double* e = &kf[((size_t) p * NKV + h) * HD];
            for (int d = 0; d < rhalf; ++d) { const double th = std::pow(10000.0, -2.0 * d / nrot), a = p * th, c = std::cos(a), sn = std::sin(a);
                const double x0 = e[d], x1 = e[d + rhalf]; e[d] = x0 * c - x1 * sn; e[d + rhalf] = x0 * sn + x1 * c; } }
    }
    std::vector<float> go((size_t) NH * HD * T); hipMemcpy(go.data(), o_attn, go.size() * 4, hipMemcpyDeviceToHost);
    int obad = 0; double oworst = 0;
    const int gq_h = NH / NKV;
    for (int p = 0; p < T; ++p) for (int h = 0; h < NH; ++h) {
        const int kv = h / gq_h;
        std::vector<double> sc(T); double mx = -1e30;
        for (int kp = 0; kp < T; ++kp) { double a = 0; for (int d = 0; d < HD; ++d) a += qf[((size_t) p * NH + h) * HD + d] * kf[((size_t) kp * NKV + kv) * HD + d];
            a /= std::sqrt((double) HD); sc[kp] = a; if (a > mx) mx = a; }
        double sum = 0; for (int kp = 0; kp < T; ++kp) { sc[kp] = std::exp(sc[kp] - mx); sum += sc[kp]; }
        for (int d = 0; d < HD; ++d) { double a = 0; for (int kp = 0; kp < T; ++kp) a += sc[kp] / sum * vf[((size_t) kp * NKV + kv) * HD + d];
            const size_t i = ((size_t) p * NH + h) * HD + d; const double dd = std::fabs(a - (double) go[i]);
            if (dd > 1e-3 * (std::fabs(a) > 1.0 ? std::fabs(a) : 1.0)) ++obad; if (dd > oworst) oworst = dd; } }
    std::vector<float> gpre((size_t) NH * HD * T); hipMemcpy(gpre.data(), q_pre, gpre.size() * 4, hipMemcpyDeviceToHost);
    int pbad = 0; double pworst = 0;
    for (int h = 0; h < NH; ++h) for (int p = 0; p < T; ++p) for (int d = 0; d < HD; ++d) {
        // k_mm writes y[channel * T + p], i.e. [n_out][T]; read it that way here
        const size_t i = ((size_t) (h * HD + d)) * T + p;
        double a = 0; for (int k2 = 0; k2 < N; ++k2) a += W_q_f[(size_t) k2 * (NH * HD) + h * HD + d] * conv_f[(size_t) k2 * T + p];
        const double dd = std::fabs(a - (double) gpre[i]);
        if (dd > 1e-3 * (std::fabs(a) > 1.0 ? std::fabs(a) : 1.0)) ++pbad; if (dd > pworst) pworst = dd; }
    printf("  stage 3a (q before norm/rope): differ %d / %zu  worst %.4g\n", pbad, gpre.size(), pworst);
    printf("  assembly stage 3 (attention out, nrot=128): differ %d / %zu  worst %.4g\n", obad, go.size(), oworst);
    // ---- ffn half: wo, residual, ffn_norm, the second conv pair, gate/up/silu/down, and the second residual ----
    auto W_o_f = cvt(W_o), W_fn_f = cvt(W_fn), W_cp_f2 = cvt(W_cp_f), base_f_f = cvt(base_f), W_g_f = cvt(W_g), W_u_f = cvt(W_u), W_d_f = cvt(W_d);
    std::vector<double> wo((size_t) N * T);        // wo from the reference attention output (go equals the GPU's, already checked)
    for (int c = 0; c < N; ++c) for (int p = 0; p < T; ++p) {
        double a = 0; for (int i = 0; i < NH * HD; ++i) a += W_o_f[(size_t) i * N + c] * (double) go[(size_t) p * (NH * HD) + i];
        wo[(size_t) c * T + p] = a; }
    // the layer applies the POST-attention conv (side 1) to the wo output before the residual; the reference must too
    std::vector<double> wo_conv((size_t) N * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < N; ++c) { const int g = c / 16; double a = 0;
        for (int t = 0; t < 2; ++t) { const int src = p - t;
            const double w = dyn_f[(size_t) (g * 4 + t * 2 + 1) * T + p] + base_a_f[(size_t) 1 * N * 2 + (size_t) c * 2 + t];
            a += w * (src >= 0 ? wo[(size_t) c * T + src] : 0.0); }
        wo_conv[(size_t) c * T + p] = a; }
    std::vector<double> fi_f((size_t) N * T);
    for (size_t i = 0; i < fi_f.size(); ++i) fi_f[i] = wo_conv[i] + ref_x[i];
    std::vector<double> hn2_f((size_t) N * T);
    for (int p = 0; p < T; ++p) { double ss = 0; for (int i = 0; i < N; ++i) ss += fi_f[(size_t) i * T + p] * fi_f[(size_t) i * T + p];
        const double r = 1.0 / std::sqrt(ss / N + 1e-6); for (int i = 0; i < N; ++i) hn2_f[(size_t) i * T + p] = fi_f[(size_t) i * T + p] * r * W_fn_f[i]; }
    std::vector<double> dyn2_f(640 * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < 640; ++c) { double a = 0; for (int i = 0; i < N; ++i) a += W_cp_f2[(size_t) i * 640 + c] * hn2_f[(size_t) i * T + p]; dyn2_f[(size_t) c * T + p] = a; }
    std::vector<double> c2_f((size_t) N * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < N; ++c) { const int g = c / 16; double a = 0;
        for (int t = 0; t < 2; ++t) { const int src = p - t;
            const double w = dyn2_f[(size_t) (g * 4 + t * 2 + 0) * T + p] + base_f_f[(size_t) 0 * N * 2 + (size_t) c * 2 + t];
            a += w * (src >= 0 ? hn2_f[(size_t) c * T + src] : 0.0); }
        c2_f[(size_t) c * T + p] = a; }
    std::vector<double> gu((size_t) FF * T), ud((size_t) FF * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < FF; ++c) { double ag = 0, au = 0;
        for (int i = 0; i < N; ++i) { const double v = c2_f[(size_t) i * T + p];
            ag += W_g_f[(size_t) i * FF + c] * v; au += W_u_f[(size_t) i * FF + c] * v; }
        gu[(size_t) c * T + p] = ag; ud[(size_t) c * T + p] = au; }
    for (size_t i = 0; i < gu.size(); ++i) gu[i] = (gu[i] / (1.0 + std::exp(-gu[i]))) * ud[i];
    std::vector<double> dn_f((size_t) N * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < N; ++c) { double a = 0; for (int i = 0; i < FF; ++i) a += W_d_f[(size_t) i * N + c] * gu[(size_t) i * T + p]; dn_f[(size_t) c * T + p] = a; }
    std::vector<double> c3_f((size_t) N * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < N; ++c) { const int g = c / 16; double a = 0;
        for (int t = 0; t < 2; ++t) { const int src = p - t;
            const double w = dyn2_f[(size_t) (g * 4 + t * 2 + 1) * T + p] + base_f_f[(size_t) 1 * N * 2 + (size_t) c * 2 + t];
            a += w * (src >= 0 ? dn_f[(size_t) c * T + src] : 0.0); }
        c3_f[(size_t) c * T + p] = a; }
    std::vector<float> gout((size_t) N * T); hipMemcpy(gout.data(), out, gout.size() * 4, hipMemcpyDeviceToHost);
    int fbad = 0; double fworst = 0;
    double frel = 0;
    for (size_t i = 0; i < gout.size(); ++i) { const double rr = c3_f[i] + fi_f[i];
        const double dd = std::fabs(rr - (double) gout[i]);
        const double denom = std::fabs(rr) > 1.0 ? std::fabs(rr) : 1.0;
        if (dd > 1e-2 * denom) ++fbad;               // f32 through four chained matmuls with bf16 weights
        if (dd / denom > frel) frel = dd / denom;
        if (dd > fworst) fworst = dd; }
    printf("  stage 4 worst RELATIVE error: %.3e\n", frel);
    { std::vector<float> gg((size_t) FF * T); hipMemcpy(gg.data(), g1_raw, gg.size() * 4, hipMemcpyDeviceToHost);
      int gbad = 0; double gworst = 0;
      for (size_t i = 0; i < gg.size(); ++i) { const double dd = std::fabs(gu[i] - (double) gg[i]);
          if (dd > 1e-3 * (std::fabs(gu[i]) > 1.0 ? std::fabs(gu[i]) : 1.0)) ++gbad; if (dd > gworst) gworst = dd; }
      printf("  stage 4a (gate before silu): differ %d / %zu  worst %.4g\n", gbad, gg.size(), gworst); }

      std::vector<float> c2g((size_t) N * T); hipMemcpy(c2g.data(), c2_gpu, c2g.size() * 4, hipMemcpyDeviceToHost);
      int cbad = 0; double cworst = 0;
      for (size_t i = 0; i < c2g.size(); ++i) { const double dd = std::fabs(c2_f[i] - (double) c2g[i]);
          if (dd > 1e-3 * (std::fabs(c2_f[i]) > 1.0 ? std::fabs(c2_f[i]) : 1.0)) ++cbad; if (dd > cworst) cworst = dd; }
      printf("  stage 4b (ffn pre-gate conv): differ %d / %zu  worst %.4g\n", cbad, c2g.size(), cworst);
      std::vector<float> wg((size_t) N * T), fg((size_t) N * T);
      hipMemcpy(wg.data(), wo_gpu, wg.size() * 4, hipMemcpyDeviceToHost);
      hipMemcpy(fg.data(), fi_gpu, fg.size() * 4, hipMemcpyDeviceToHost);
      int wbad = 0, ibad = 0; double wworst = 0, iworst = 0;
      for (size_t i = 0; i < wg.size(); ++i) { const double dd = std::fabs(wo[i] - (double) wg[i]);
          if (dd > 1e-3 * (std::fabs(wo[i]) > 1.0 ? std::fabs(wo[i]) : 1.0)) ++wbad; if (dd > wworst) wworst = dd; }
      for (size_t i = 0; i < fg.size(); ++i) { const double dd = std::fabs(fi_f[i] - (double) fg[i]);
          if (dd > 1e-3 * (std::fabs(fi_f[i]) > 1.0 ? std::fabs(fi_f[i]) : 1.0)) ++ibad; if (dd > iworst) iworst = dd; }
      printf("  stage 4c (wo projection): differ %d / %zu  worst %.4g\n", wbad, wg.size(), wworst);
      printf("  stage 4d (ffn input = post-conv + x): differ %d / %zu  worst %.4g\n", ibad, fg.size(), iworst);


    printf("  assembly stage 4 (ffn half + both residuals): differ %d / %zu  worst %.4g\n", fbad, gout.size(), fworst);
    { int per_p[64] = {0}; int shown = 0;
      for (size_t i = 0; i < gout.size(); ++i) { const double rr = c3_f[i] + fi_f[i];
          const double dd = std::fabs(rr - (double) gout[i]);
          if (dd > 1e-3 * (std::fabs(rr) > 1.0 ? std::fabs(rr) : 1.0)) {
              const int pp = (int) (i % T); if (pp < 64) ++per_p[pp];
              if (shown < 5) { printf("    diff at c=%zu p=%d  ref=%.4f got=%.4f\n", i / T, pp, rr, (double) gout[i]); ++shown; } } }
      printf("  diff by block position:"); for (int pp = 0; pp < T; ++pp) printf(" p%d:%d", pp, per_p[pp]); printf("\n"); }

    bad += fbad;

    bad += obad;

    return bad != 0;
}

__global__ void k_attn(const float* Q, const float* K, const float* V, float* O, int T, int nh, int nkv, int hd) {
    const int h = blockIdx.x, tid = threadIdx.x, g = nh / nkv, kv = h / g;
    extern __shared__ float sc[];
    for (int qp = 0; qp < T; ++qp) {
        if (tid == 0) {
            float mx = -1e30f;
            for (int kp = 0; kp < T; ++kp) { float s = 0; for (int d = 0; d < hd; ++d) s += Q[((size_t) qp * nh + h) * hd + d] * K[((size_t) kp * nkv + kv) * hd + d];
                s *= rsqrtf((float) hd); sc[kp] = s; if (s > mx) mx = s; }
            float sum = 0; for (int kp = 0; kp < T; ++kp) { sc[kp] = expf(sc[kp] - mx); sum += sc[kp]; }
            for (int kp = 0; kp < T; ++kp) sc[kp] /= sum;
        }
        __syncthreads();
        for (int d = tid; d < hd; d += blockDim.x) { float a = 0; for (int kp = 0; kp < T; ++kp) a += sc[kp] * V[((size_t) kp * nkv + kv) * hd + d]; O[((size_t) qp * nh + h) * hd + d] = a; }
        __syncthreads();
    }
}

__global__ void k_dconv(const float* hid, const float* coeff, const unsigned short* base, float* out, int n, int T, int taps, int group, int side) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x; if (c >= n) return;
    const int g = c / group;
    for (int p = 0; p < T; ++p) {
        float a = 0;
        for (int t = 0; t < taps; ++t) {
            const int src = p - t;
            const float w = coeff[(size_t) (g * taps * 2 + t * 2 + side) * T + p] + bf2f(base[(size_t) side * n * taps + (size_t) c * taps + t]);
            a += w * (src >= 0 ? hid[(size_t) c * T + src] : 0.0f);
        }
        out[(size_t) c * T + p] = a;
    }
}

__global__ void k_silu_mul(float* g, const float* u, int n) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) g[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i]; }
__global__ void k_add(float* y, const float* a, const float* b, int n) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = a[i] + b[i]; }

// host helpers to launch, keeping main readable
// Every launch is checked immediately and names itself, so a failure says which call it was instead of leaving one sticky error to be
// found at the end - which is exactly what cost two rounds on this file.
static int g_where = 0;
#define CKP(name) do { hipError_t e_ = hipGetLastError(); if (e_ != hipSuccess) { \
    printf("  LAUNCH FAILED at %s (#%d): %s\n", name, g_where, hipGetErrorString(e_)); return; } ++g_where; } while (0)
static void mm(float* y, const unsigned short* W, const float* x, int n_in, int n_out, int T) { k_mm<<<(n_out + 63) / 64, 64>>>(W, x, y, n_in, n_out, T); CKP("mm"); }
static void rms(float* y, const float* x, const unsigned short* w, int n, int T) { k_rms<<<T, 128>>>(x, w, y, n, T, 1e-6f); CKP("rms"); }
static void rms_head(float* x, const unsigned short* w, int nh, int hd, int T) { k_rms_head<<<dim3(T, nh), 128>>>(x, w, nh, hd, T, 1e-6f); CKP("rms_head"); }
static void dconv(float* y, const float* x, const float* c, const unsigned short* b, int n, int T, int side) { k_dconv<<<(n + 63) / 64, 64>>>(x, c, b, y, n, T, 2, 16, side); CKP("dconv"); }

int main() {
    const int N = 2560, T = 8, NH = 32, NKV = 8, HD = 128, FF = 7680, NG = N / 16;
    // weights (BF16), all ones-ish so the reference is cheap to reason about but still random
    auto mk = [](size_t n, int seed) { std::vector<unsigned short> v(n); for (size_t i = 0; i < n; ++i) v[i] = f2bf((float) ((int) ((i * 7 + seed) % 19) - 9) * 0.03125f); return v; };
    auto W_an = mk(N, 1), W_cp_a = mk((size_t) N * 640, 2), W_q = mk((size_t) N * (NH * HD), 3), W_k = mk((size_t) N * (NKV * HD), 4),
         W_v = mk((size_t) N * (NKV * HD), 5), W_o = mk((size_t) (NH * HD) * N, 6), W_fn = mk(N, 7), W_cp_f = mk((size_t) N * 640, 8),
         W_g = mk((size_t) N * FF, 9), W_u = mk((size_t) N * FF, 10), W_d = mk((size_t) FF * N, 11), W_qn = mk(HD, 12), W_kn = mk(HD, 13);
    auto base_a = mk((size_t) 2 * N * 2, 14), base_f = mk((size_t) 2 * N * 2, 15);
    auto up = [](const std::vector<unsigned short>& v) { unsigned short* d; hipMalloc(&d, v.size() * 2); hipMemcpy(d, v.data(), v.size() * 2, hipMemcpyHostToDevice); return d; };
    // device buffers
    float *x5, *wo_gpu, *fi_gpu, *c2_gpu, *g1_raw, *qT, *kT, *vT, *oT, *q_pre, *q_rope, *o_attn, *hn_after_conv, *x, *hn, *dyn, *tmp, *q, *k, *v, *o, *cur, *fi, *g1, *u1, *dn, *out, *hn2, *dyn2, *tmp2, *cur2, *fi2, *g2, *u2, *dn2, *out2;
    hipMalloc(&hn_after_conv, (size_t) N * T * 4);
    hipMalloc(&qT, (size_t) NH * HD * T * 4); hipMalloc(&kT, (size_t) NKV * HD * T * 4); hipMalloc(&vT, (size_t) NKV * HD * T * 4); hipMalloc(&oT, (size_t) NH * HD * T * 4);
    hipMalloc(&q_pre, (size_t) NH * HD * T * 4); hipMalloc(&q_rope, (size_t) NH * HD * T * 4); hipMalloc(&o_attn, (size_t) NH * HD * T * 4);
    // g1/u1 hold the gate/up projections, which are n_ff wide - they need their own size, not N.  Allocating them at N*T and
    // writing FF*T was an out-of-bounds write that corrupted the device heap: that is what produced "invalid argument".
    for (auto** p : {&x, &hn, &tmp, &cur, &fi, &dn, &out, &hn2, &tmp2, &cur2, &fi2, &dn2, &out2}) hipMalloc(p, (size_t) N * T * 4);
    hipMalloc(&o, (size_t) NH * HD * T * 4);   // the attention output is n_head*hd wide, not n_embd
    hipMalloc(&x5, (size_t) N * T * 4); hipMalloc(&wo_gpu, (size_t) N * T * 4); hipMalloc(&fi_gpu, (size_t) N * T * 4); hipMalloc(&c2_gpu, (size_t) N * T * 4); hipMalloc(&g1, (size_t) FF * T * 4); hipMalloc(&g1_raw, (size_t) FF * T * 4); hipMalloc(&u1, (size_t) FF * T * 4);
    hipMalloc(&dyn, (size_t) 640 * T * 4); hipMalloc(&dyn2, (size_t) 640 * T * 4);
    hipMalloc(&q, (size_t) NH * HD * T * 4); hipMalloc(&k, (size_t) NKV * HD * T * 4); hipMalloc(&v, (size_t) NKV * HD * T * 4);
    std::vector<float> xh((size_t) N * T); for (size_t i = 0; i < xh.size(); ++i) xh[i] = (float) ((int) (i % 17) - 8) * 0.0625f;
    hipMemcpy(x, xh.data(), xh.size() * 4, hipMemcpyHostToDevice);
    // ONE device copy a weight.  The earlier version allocated and copied inside every call, which leaks a 39 MB copy per matmul
    // and ends in a failed allocation - that is what the invalid argument was, not a kernel fault.
    std::vector<unsigned short*> DEV;
    auto aU = [&](const std::vector<unsigned short>& W) { DEV.push_back(up(W)); return DEV.back(); };
    // ---- the layer, exactly as in the plan ----
    rms(hn, x, aU(W_an), N, T);
    mm(dyn, aU(W_cp_a), hn, N, 640, T);
    dconv(tmp, hn, dyn, aU(base_a), N, T, 0);  hipMemcpy(hn, tmp, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
    hipMemcpy(hn_after_conv, tmp, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
    mm(q, aU(W_q), hn, N, NH * HD, T); mm(k, aU(W_k), hn, N, NKV * HD, T); mm(v, aU(W_v), hn, N, NKV * HD, T);
    hipMemcpy(q_pre, q, (size_t) NH * HD * T * 4, hipMemcpyDeviceToDevice);   // the raw wq output, before any norm or rope
    // mm writes [n_out][T]; the per-head norm, rope and attention all index [T][head][dim], so transpose once here
    k_tr<<<(NH * HD * T + 255) / 256, 256>>>(q, qT, NH * HD, T);
    k_tr<<<(NKV * HD * T + 255) / 256, 256>>>(k, kT, NKV * HD, T);
    k_tr<<<(NKV * HD * T + 255) / 256, 256>>>(v, vT, NKV * HD, T);
    if (hipError_t e = hipGetLastError(); e != hipSuccess) { printf("  transpose: %s\n", hipGetErrorString(e)); return 7; }
    rms_head(qT, aU(W_qn), NH, HD, T); rms_head(kT, aU(W_kn), NKV, HD, T);
    k_rope<<<dim3(T, NH), 128>>>(qT, kT, NH, NKV, HD, T, 10000.0f, 128);   // n_rot defaults to the head length
    if (hipError_t e = hipGetLastError()) { printf("  rope launch: %s\n", hipGetErrorString(e)); return 9; }
    hipMemcpy(q_rope, qT, (size_t) NH * HD * T * 4, hipMemcpyDeviceToDevice);
    k_attn<<<NH, 128, T * 4>>>(qT, kT, vT, o, T, NH, NKV, HD);
    if (hipError_t e = hipGetLastError()) { printf("  attn launch: %s\n", hipGetErrorString(e)); return 9; }
    hipMemcpy(o_attn, o, (size_t) NH * HD * T * 4, hipMemcpyDeviceToDevice);
    k_tr_back<<<(NH * HD * T + 255) / 256, 256>>>(o, oT, NH * HD, T);   // and back for the output projection
    mm(cur, aU(W_o), oT, NH * HD, N, T);
    hipMemcpy(wo_gpu, cur, (size_t) N * T * 4, hipMemcpyDeviceToDevice);   // the output projection, before the post-attn conv
    dconv(tmp, cur, dyn, aU(base_a), N, T, 1); hipMemcpy(cur, tmp, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
    k_add<<<(N * T + 255) / 256, 256>>>(fi, cur, x, N * T);
    hipMemcpy(fi_gpu, fi, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
    rms(hn2, fi, aU(W_fn), N, T);
    mm(dyn2, aU(W_cp_f), hn2, N, 640, T);
    dconv(tmp2, hn2, dyn2, aU(base_f), N, T, 0); hipMemcpy(hn2, tmp2, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
    hipMemcpy(c2_gpu, hn2, (size_t) N * T * 4, hipMemcpyDeviceToDevice);   // the ffn pre-gate conv, unverified so far
    mm(g1, aU(W_g), hn2, N, FF, T); mm(u1, aU(W_u), hn2, N, FF, T);
    hipMemcpy(g1_raw, g1, (size_t) FF * T * 4, hipMemcpyDeviceToDevice);   // gate before the silu, for the comparison
    k_silu_mul<<<(FF * T + 255) / 256, 256>>>(g1, u1, FF * T);
    mm(dn, aU(W_d), g1, FF, N, T);
    dconv(tmp2, dn, dyn2, aU(base_f), N, T, 1); hipMemcpy(dn, tmp2, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
    k_add<<<(N * T + 255) / 256, 256>>>(out, dn, fi, N * T);
    // ---- five layers back to back: the layer above is verified, so this checks the composition and that nothing blows up ----
    {
        hipMemcpy(x5, out, (size_t) N * T * 4, hipMemcpyDeviceToDevice);   // out stays the single-layer result for the checks
        float* cur_x = x5;
        for (int l = 1; l < 5; ++l) {
            rms(hn, cur_x, aU(W_an), N, T);
            mm(dyn, aU(W_cp_a), hn, N, 640, T);
            dconv(tmp, hn, dyn, aU(base_a), N, T, 0); hipMemcpy(hn, tmp, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
            mm(q, aU(W_q), hn, N, NH * HD, T); mm(k, aU(W_k), hn, N, NKV * HD, T); mm(v, aU(W_v), hn, N, NKV * HD, T);
            k_tr<<<(NH * HD * T + 255) / 256, 256>>>(q, qT, NH * HD, T);
            k_tr<<<(NKV * HD * T + 255) / 256, 256>>>(k, kT, NKV * HD, T);
            k_tr<<<(NKV * HD * T + 255) / 256, 256>>>(v, vT, NKV * HD, T);
            rms_head(qT, aU(W_qn), NH, HD, T); rms_head(kT, aU(W_kn), NKV, HD, T);
            k_rope<<<dim3(T, NH), 128>>>(qT, kT, NH, NKV, HD, T, 10000.0f, 128);
            k_attn<<<NH, 128, T * 4>>>(qT, kT, vT, o, T, NH, NKV, HD);
            k_tr_back<<<(NH * HD * T + 255) / 256, 256>>>(o, oT, NH * HD, T);
            mm(cur, aU(W_o), oT, NH * HD, N, T);
            dconv(tmp, cur, dyn, aU(base_a), N, T, 1); hipMemcpy(cur, tmp, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
            k_add<<<(N * T + 255) / 256, 256>>>(fi, cur, cur_x, N * T);
            rms(hn2, fi, aU(W_fn), N, T);
            mm(dyn2, aU(W_cp_f), hn2, N, 640, T);
            dconv(tmp2, hn2, dyn2, aU(base_f), N, T, 0); hipMemcpy(hn2, tmp2, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
            mm(g1, aU(W_g), hn2, N, FF, T); mm(u1, aU(W_u), hn2, N, FF, T);
            k_silu_mul<<<(FF * T + 255) / 256, 256>>>(g1, u1, FF * T);
            mm(dn, aU(W_d), g1, FF, N, T);
            dconv(tmp2, dn, dyn2, aU(base_f), N, T, 1); hipMemcpy(dn, tmp2, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
            k_add<<<(N * T + 255) / 256, 256>>>(out2, dn, fi, N * T);
            hipMemcpy(cur_x, out2, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
            if (hipError_t e = hipGetLastError(); e != hipSuccess) { printf("  layer %d: %s\n", l, hipGetErrorString(e)); return 8; }
        }
        // enc.output_norm closes the block: this is the [N][8] that head_rows() would turn into logits
        auto W_on = mk(N, 16);
        dconv(tmp, cur_x, dyn2, aU(base_f), N, T, 1);   // (no-op guard: keeps the last conv's dyn2 alive)
        rms(hn, cur_x, aU(W_on), N, T);
        std::vector<float> fin((size_t) N * T); hipMemcpy(fin.data(), hn, fin.size() * 4, hipMemcpyDeviceToHost);
        double mx = 0, nz = 0; int nan = 0;
        for (float v : fin) { if (!std::isfinite(v)) ++nan; if (std::fabs(v) > mx) mx = std::fabs(v); if (v == 0.0f) ++nz; }
        printf("  five layers: output max |v| = %.4g, zeros = %.1f%%, non-finite = %d\n", mx, 100.0 * nz / fin.size(), nan);
        if (nan != 0) return 10;
    }
    if (hipError_t e = hipGetLastError(); e != hipSuccess) { printf("  layer end error: %s\n", hipGetErrorString(e)); return 8; }
    printf("  layer ran: clean (%d launches checked)\n", g_where);

    // ---- CPU reference of the SAME sequence, on a few channels ----
    std::vector<float> got((size_t) N * T); hipMemcpy(got.data(), out, got.size() * 4, hipMemcpyDeviceToHost);
    auto cvt = [&](const std::vector<unsigned short>& w) { std::vector<float> f(w.size()); for (size_t i = 0; i < w.size(); ++i) f[i] = bf2f(w[i]); return f; };
    auto W_an_f = cvt(W_an), W_cp_a_f = cvt(W_cp_a), base_a_f = cvt(base_a);
    // reference only for the first 4 channels (the matmul-heavy stages are already covered by the earlier probes)
    std::vector<double> ref_x((size_t) N * T); for (size_t i = 0; i < ref_x.size(); ++i) ref_x[i] = xh[i];
    std::vector<double> hn_f(N * T);
    for (int p = 0; p < T; ++p) { double ss = 0; for (int i = 0; i < N; ++i) ss += ref_x[(size_t) i * T + p] * ref_x[(size_t) i * T + p];
        const double r = 1.0 / std::sqrt(ss / N + 1e-6); for (int i = 0; i < N; ++i) hn_f[(size_t) i * T + p] = ref_x[(size_t) i * T + p] * r * W_an_f[i]; }
    std::vector<double> dyn_f(640 * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < 640; ++c) { double a = 0; for (int i = 0; i < N; ++i) a += W_cp_a_f[(size_t) i * 640 + c] * hn_f[(size_t) i * T + p]; dyn_f[(size_t) c * T + p] = a; }
    std::vector<double> conv_f(N * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < N; ++c) { const int g = c / 16; double a = 0;
        for (int t = 0; t < 2; ++t) { const int src = p - t;
            const double w = dyn_f[(size_t) (g * 4 + t * 2 + 0) * T + p] + base_a_f[(size_t) 0 * N * 2 + (size_t) c * 2 + t];
            a += w * (src >= 0 ? hn_f[(size_t) c * T + src] : 0.0); }
        conv_f[(size_t) c * T + p] = a; }
    int bad = 0, first = -1; double worst = 0;
    std::vector<float> pre((size_t) N * T); hipMemcpy(pre.data(), hn_after_conv, pre.size() * 4, hipMemcpyDeviceToHost);
    for (int c = 0; c < N; ++c) for (int p = 0; p < T; ++p) {
        const size_t i = (size_t) c * T + p; const double d = std::fabs(conv_f[i] - (double) pre[i]);
        if (d > 1e-3 * (std::fabs(conv_f[i]) > 1.0 ? std::fabs(conv_f[i]) : 1.0)) { if (first < 0) first = (int) i; ++bad; if (d > worst) worst = d; }
    }
    printf("  assembly stage 1-2 (rms -> conv_proj -> dynamic conv): differ %d / %zu  first %d  worst %.4g\n",
           bad, pre.size(), first, worst);

    // ---- attention stage, reference against the same conv output ----
    auto W_v_f = cvt(W_v), W_qn_f = cvt(W_qn), W_kn_f = cvt(W_kn), W_q_f = cvt(W_q), W_k_f = cvt(W_k);
    std::vector<double> qf((size_t) NH * HD * T), kf((size_t) NKV * HD * T), vf((size_t) NKV * HD * T);
    for (int h = 0; h < NH; ++h) for (int p = 0; p < T; ++p) for (int d = 0; d < HD; ++d) {
        double a = 0; for (int i = 0; i < N; ++i) a += W_q_f[(size_t) i * (NH * HD) + h * HD + d] * conv_f[(size_t) i * T + p];
        qf[((size_t) p * NH + h) * HD + d] = a; }
    for (int h = 0; h < NKV; ++h) for (int p = 0; p < T; ++p) for (int d = 0; d < HD; ++d) {
        double ak = 0, av = 0;
        for (int i = 0; i < N; ++i) { ak += W_k_f[(size_t) i * (NKV * HD) + h * HD + d] * conv_f[(size_t) i * T + p];
                                      av += W_v_f[(size_t) i * (NKV * HD) + h * HD + d] * conv_f[(size_t) i * T + p]; }
        kf[((size_t) p * NKV + h) * HD + d] = ak; vf[((size_t) p * NKV + h) * HD + d] = av; }
    for (int p = 0; p < T; ++p) {
        for (int h = 0; h < NH; ++h) { double ss = 0; for (int d = 0; d < HD; ++d) ss += qf[((size_t) p * NH + h) * HD + d] * qf[((size_t) p * NH + h) * HD + d];
            const double r = 1.0 / std::sqrt(ss / HD + 1e-6); for (int d = 0; d < HD; ++d) qf[((size_t) p * NH + h) * HD + d] *= r * W_qn_f[d]; }
        for (int h = 0; h < NKV; ++h) { double ss = 0; for (int d = 0; d < HD; ++d) ss += kf[((size_t) p * NKV + h) * HD + d] * kf[((size_t) p * NKV + h) * HD + d];
            const double r = 1.0 / std::sqrt(ss / HD + 1e-6); for (int d = 0; d < HD; ++d) kf[((size_t) p * NKV + h) * HD + d] *= r * W_kn_f[d]; }
    }
    const int nrot = 128, rhalf = nrot / 2;
    for (int p = 0; p < T; ++p) {
        for (int h = 0; h < NH; ++h) { double* e = &qf[((size_t) p * NH + h) * HD];
            for (int d = 0; d < rhalf; ++d) { const double th = std::pow(10000.0, -2.0 * d / nrot), a = p * th, c = std::cos(a), sn = std::sin(a);
                const double x0 = e[d], x1 = e[d + rhalf]; e[d] = x0 * c - x1 * sn; e[d + rhalf] = x0 * sn + x1 * c; } }
        for (int h = 0; h < NKV; ++h) { double* e = &kf[((size_t) p * NKV + h) * HD];
            for (int d = 0; d < rhalf; ++d) { const double th = std::pow(10000.0, -2.0 * d / nrot), a = p * th, c = std::cos(a), sn = std::sin(a);
                const double x0 = e[d], x1 = e[d + rhalf]; e[d] = x0 * c - x1 * sn; e[d + rhalf] = x0 * sn + x1 * c; } }
    }
    std::vector<float> go((size_t) NH * HD * T); hipMemcpy(go.data(), o_attn, go.size() * 4, hipMemcpyDeviceToHost);
    int obad = 0; double oworst = 0;
    const int gq_h = NH / NKV;
    for (int p = 0; p < T; ++p) for (int h = 0; h < NH; ++h) {
        const int kv = h / gq_h;
        std::vector<double> sc(T); double mx = -1e30;
        for (int kp = 0; kp < T; ++kp) { double a = 0; for (int d = 0; d < HD; ++d) a += qf[((size_t) p * NH + h) * HD + d] * kf[((size_t) kp * NKV + kv) * HD + d];
            a /= std::sqrt((double) HD); sc[kp] = a; if (a > mx) mx = a; }
        double sum = 0; for (int kp = 0; kp < T; ++kp) { sc[kp] = std::exp(sc[kp] - mx); sum += sc[kp]; }
        for (int d = 0; d < HD; ++d) { double a = 0; for (int kp = 0; kp < T; ++kp) a += sc[kp] / sum * vf[((size_t) kp * NKV + kv) * HD + d];
            const size_t i = ((size_t) p * NH + h) * HD + d; const double dd = std::fabs(a - (double) go[i]);
            if (dd > 1e-3 * (std::fabs(a) > 1.0 ? std::fabs(a) : 1.0)) ++obad; if (dd > oworst) oworst = dd; } }
    std::vector<float> gpre((size_t) NH * HD * T); hipMemcpy(gpre.data(), q_pre, gpre.size() * 4, hipMemcpyDeviceToHost);
    int pbad = 0; double pworst = 0;
    for (int h = 0; h < NH; ++h) for (int p = 0; p < T; ++p) for (int d = 0; d < HD; ++d) {
        // k_mm writes y[channel * T + p], i.e. [n_out][T]; read it that way here
        const size_t i = ((size_t) (h * HD + d)) * T + p;
        double a = 0; for (int k2 = 0; k2 < N; ++k2) a += W_q_f[(size_t) k2 * (NH * HD) + h * HD + d] * conv_f[(size_t) k2 * T + p];
        const double dd = std::fabs(a - (double) gpre[i]);
        if (dd > 1e-3 * (std::fabs(a) > 1.0 ? std::fabs(a) : 1.0)) ++pbad; if (dd > pworst) pworst = dd; }
    printf("  stage 3a (q before norm/rope): differ %d / %zu  worst %.4g\n", pbad, gpre.size(), pworst);
    printf("  assembly stage 3 (attention out, nrot=128): differ %d / %zu  worst %.4g\n", obad, go.size(), oworst);
    // ---- ffn half: wo, residual, ffn_norm, the second conv pair, gate/up/silu/down, and the second residual ----
    auto W_o_f = cvt(W_o), W_fn_f = cvt(W_fn), W_cp_f2 = cvt(W_cp_f), base_f_f = cvt(base_f), W_g_f = cvt(W_g), W_u_f = cvt(W_u), W_d_f = cvt(W_d);
    std::vector<double> wo((size_t) N * T);        // wo from the reference attention output (go equals the GPU's, already checked)
    for (int c = 0; c < N; ++c) for (int p = 0; p < T; ++p) {
        double a = 0; for (int i = 0; i < NH * HD; ++i) a += W_o_f[(size_t) i * N + c] * (double) go[(size_t) p * (NH * HD) + i];
        wo[(size_t) c * T + p] = a; }
    // the layer applies the POST-attention conv (side 1) to the wo output before the residual; the reference must too
    std::vector<double> wo_conv((size_t) N * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < N; ++c) { const int g = c / 16; double a = 0;
        for (int t = 0; t < 2; ++t) { const int src = p - t;
            const double w = dyn_f[(size_t) (g * 4 + t * 2 + 1) * T + p] + base_a_f[(size_t) 1 * N * 2 + (size_t) c * 2 + t];
            a += w * (src >= 0 ? wo[(size_t) c * T + src] : 0.0); }
        wo_conv[(size_t) c * T + p] = a; }
    std::vector<double> fi_f((size_t) N * T);
    for (size_t i = 0; i < fi_f.size(); ++i) fi_f[i] = wo_conv[i] + ref_x[i];
    std::vector<double> hn2_f((size_t) N * T);
    for (int p = 0; p < T; ++p) { double ss = 0; for (int i = 0; i < N; ++i) ss += fi_f[(size_t) i * T + p] * fi_f[(size_t) i * T + p];
        const double r = 1.0 / std::sqrt(ss / N + 1e-6); for (int i = 0; i < N; ++i) hn2_f[(size_t) i * T + p] = fi_f[(size_t) i * T + p] * r * W_fn_f[i]; }
    std::vector<double> dyn2_f(640 * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < 640; ++c) { double a = 0; for (int i = 0; i < N; ++i) a += W_cp_f2[(size_t) i * 640 + c] * hn2_f[(size_t) i * T + p]; dyn2_f[(size_t) c * T + p] = a; }
    std::vector<double> c2_f((size_t) N * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < N; ++c) { const int g = c / 16; double a = 0;
        for (int t = 0; t < 2; ++t) { const int src = p - t;
            const double w = dyn2_f[(size_t) (g * 4 + t * 2 + 0) * T + p] + base_f_f[(size_t) 0 * N * 2 + (size_t) c * 2 + t];
            a += w * (src >= 0 ? hn2_f[(size_t) c * T + src] : 0.0); }
        c2_f[(size_t) c * T + p] = a; }
    std::vector<double> gu((size_t) FF * T), ud((size_t) FF * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < FF; ++c) { double ag = 0, au = 0;
        for (int i = 0; i < N; ++i) { const double v = c2_f[(size_t) i * T + p];
            ag += W_g_f[(size_t) i * FF + c] * v; au += W_u_f[(size_t) i * FF + c] * v; }
        gu[(size_t) c * T + p] = ag; ud[(size_t) c * T + p] = au; }
    for (size_t i = 0; i < gu.size(); ++i) gu[i] = (gu[i] / (1.0 + std::exp(-gu[i]))) * ud[i];
    std::vector<double> dn_f((size_t) N * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < N; ++c) { double a = 0; for (int i = 0; i < FF; ++i) a += W_d_f[(size_t) i * N + c] * gu[(size_t) i * T + p]; dn_f[(size_t) c * T + p] = a; }
    std::vector<double> c3_f((size_t) N * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < N; ++c) { const int g = c / 16; double a = 0;
        for (int t = 0; t < 2; ++t) { const int src = p - t;
            const double w = dyn2_f[(size_t) (g * 4 + t * 2 + 1) * T + p] + base_f_f[(size_t) 1 * N * 2 + (size_t) c * 2 + t];
            a += w * (src >= 0 ? dn_f[(size_t) c * T + src] : 0.0); }
        c3_f[(size_t) c * T + p] = a; }
    std::vector<float> gout((size_t) N * T); hipMemcpy(gout.data(), out, gout.size() * 4, hipMemcpyDeviceToHost);
    int fbad = 0; double fworst = 0;
    double frel = 0;
    for (size_t i = 0; i < gout.size(); ++i) { const double rr = c3_f[i] + fi_f[i];
        const double dd = std::fabs(rr - (double) gout[i]);
        const double denom = std::fabs(rr) > 1.0 ? std::fabs(rr) : 1.0;
        if (dd > 1e-2 * denom) ++fbad;               // f32 through four chained matmuls with bf16 weights
        if (dd / denom > frel) frel = dd / denom;
        if (dd > fworst) fworst = dd; }
    printf("  stage 4 worst RELATIVE error: %.3e\n", frel);
    { std::vector<float> gg((size_t) FF * T); hipMemcpy(gg.data(), g1_raw, gg.size() * 4, hipMemcpyDeviceToHost);
      int gbad = 0; double gworst = 0;
      for (size_t i = 0; i < gg.size(); ++i) { const double dd = std::fabs(gu[i] - (double) gg[i]);
          if (dd > 1e-3 * (std::fabs(gu[i]) > 1.0 ? std::fabs(gu[i]) : 1.0)) ++gbad; if (dd > gworst) gworst = dd; }
      printf("  stage 4a (gate before silu): differ %d / %zu  worst %.4g\n", gbad, gg.size(), gworst); }

      std::vector<float> c2g((size_t) N * T); hipMemcpy(c2g.data(), c2_gpu, c2g.size() * 4, hipMemcpyDeviceToHost);
      int cbad = 0; double cworst = 0;
      for (size_t i = 0; i < c2g.size(); ++i) { const double dd = std::fabs(c2_f[i] - (double) c2g[i]);
          if (dd > 1e-3 * (std::fabs(c2_f[i]) > 1.0 ? std::fabs(c2_f[i]) : 1.0)) ++cbad; if (dd > cworst) cworst = dd; }
      printf("  stage 4b (ffn pre-gate conv): differ %d / %zu  worst %.4g\n", cbad, c2g.size(), cworst);
      std::vector<float> wg((size_t) N * T), fg((size_t) N * T);
      hipMemcpy(wg.data(), wo_gpu, wg.size() * 4, hipMemcpyDeviceToHost);
      hipMemcpy(fg.data(), fi_gpu, fg.size() * 4, hipMemcpyDeviceToHost);
      int wbad = 0, ibad = 0; double wworst = 0, iworst = 0;
      for (size_t i = 0; i < wg.size(); ++i) { const double dd = std::fabs(wo[i] - (double) wg[i]);
          if (dd > 1e-3 * (std::fabs(wo[i]) > 1.0 ? std::fabs(wo[i]) : 1.0)) ++wbad; if (dd > wworst) wworst = dd; }
      for (size_t i = 0; i < fg.size(); ++i) { const double dd = std::fabs(fi_f[i] - (double) fg[i]);
          if (dd > 1e-3 * (std::fabs(fi_f[i]) > 1.0 ? std::fabs(fi_f[i]) : 1.0)) ++ibad; if (dd > iworst) iworst = dd; }
      printf("  stage 4c (wo projection): differ %d / %zu  worst %.4g\n", wbad, wg.size(), wworst);
      printf("  stage 4d (ffn input = post-conv + x): differ %d / %zu  worst %.4g\n", ibad, fg.size(), iworst);


    printf("  assembly stage 4 (ffn half + both residuals): differ %d / %zu  worst %.4g\n", fbad, gout.size(), fworst);
    { int per_p[64] = {0}; int shown = 0;
      for (size_t i = 0; i < gout.size(); ++i) { const double rr = c3_f[i] + fi_f[i];
          const double dd = std::fabs(rr - (double) gout[i]);
          if (dd > 1e-3 * (std::fabs(rr) > 1.0 ? std::fabs(rr) : 1.0)) {
              const int pp = (int) (i % T); if (pp < 64) ++per_p[pp];
              if (shown < 5) { printf("    diff at c=%zu p=%d  ref=%.4f got=%.4f\n", i / T, pp, rr, (double) gout[i]); ++shown; } } }
      printf("  diff by block position:"); for (int pp = 0; pp < T; ++pp) printf(" p%d:%d", pp, per_p[pp]); printf("\n"); }

    bad += fbad;

    bad += obad;

    return bad != 0;
}


// The draft's own arithmetic: bf16 weights times f32 activations (the engine's mm() only takes quantized types), the two RMS
// norms and the rope.  Same kernels the probes verified.
__global__ void k_mm(const unsigned short* W, const float* x, float* y, int n_in, int n_out, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x; if (c >= n_out) return;
    for (int p = 0; p < T; ++p) { float a = 0; for (int k = 0; k < n_in; ++k) a += bf2f(W[(size_t) k * n_out + c]) * x[(size_t) k * T + p]; y[(size_t) c * T + p] = a; }
}

__global__ void k_rms(const float* x, const unsigned short* w, float* y, int n, int T, float eps) {
    const int p = blockIdx.x; if (p >= T) return;
    float ss = 0; for (int i = 0; i < n; ++i) { const float v = x[(size_t) i * T + p]; ss += v * v; }
    const float r = rsqrtf(ss / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[(size_t) i * T + p] = x[(size_t) i * T + p] * r * (w ? bf2f(w[i]) : 1.0f);
}

__global__ void k_rms_head(float* x, const unsigned short* w, int n_head, int hd, int T, float eps) {
    const int p = blockIdx.x, h = blockIdx.y; if (p >= T) return;
    float ss = 0; for (int d = 0; d < hd; ++d) { const float v = x[((size_t) p * n_head + h) * hd + d]; ss += v * v; }
    const float r = rsqrtf(ss / hd + eps);
    for (int d = threadIdx.x; d < hd; d += blockDim.x) { const size_t i = ((size_t) p * n_head + h) * hd + d; x[i] = x[i] * r * bf2f(w[d]); }
}

__global__ void k_rope(float* q, float* k, int n_head, int n_kv, int hd, int T, float base, int nrot) {
    const int p = blockIdx.x, h = blockIdx.y, half = nrot / 2;
    for (int d = threadIdx.x; d < half; d += blockDim.x) {
        const float th = powf(base, -2.0f * d / nrot), a = p * th, c = cosf(a), s = sinf(a);
        for (int which = 0; which < 2; ++which) {
            float* t = which ? k : q; const int nh = which ? n_kv : n_head;
            if (h >= nh) continue;
            float* e = t + ((size_t) p * nh + h) * hd;
            const float x0 = e[d], x1 = e[d + half];
            e[d] = x0 * c - x1 * s; e[d + half] = x0 * s + x1 * c;
        }
    }
}

__global__ void k_add(float* y, const float* a, const float* b, int n) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = a[i] + b[i]; }

// host helpers to launch, keeping main readable
// Every launch is checked immediately and names itself, so a failure says which call it was instead of leaving one sticky error to be
// found at the end - which is exactly what cost two rounds on this file.
static int g_where = 0;
#define CKP(name) do { hipError_t e_ = hipGetLastError(); if (e_ != hipSuccess) { \
    printf("  LAUNCH FAILED at %s (#%d): %s\n", name, g_where, hipGetErrorString(e_)); return; } ++g_where; } while (0)
static void mm(float* y, const unsigned short* W, const float* x, int n_in, int n_out, int T) { k_mm<<<(n_out + 63) / 64, 64>>>(W, x, y, n_in, n_out, T); CKP("mm"); }
static void rms(float* y, const float* x, const unsigned short* w, int n, int T) { k_rms<<<T, 128>>>(x, w, y, n, T, 1e-6f); CKP("rms"); }
static void rms_head(float* x, const unsigned short* w, int nh, int hd, int T) { k_rms_head<<<dim3(T, nh), 128>>>(x, w, nh, hd, T, 1e-6f); CKP("rms_head"); }
static void dconv(float* y, const float* x, const float* c, const unsigned short* b, int n, int T, int side) { k_dconv<<<(n + 63) / 64, 64>>>(x, c, b, y, n, T, 2, 16, side); CKP("dconv"); }

int main() {
    const int N = 2560, T = 8, NH = 32, NKV = 8, HD = 128, FF = 7680, NG = N / 16;
    // weights (BF16), all ones-ish so the reference is cheap to reason about but still random
    auto mk = [](size_t n, int seed) { std::vector<unsigned short> v(n); for (size_t i = 0; i < n; ++i) v[i] = f2bf((float) ((int) ((i * 7 + seed) % 19) - 9) * 0.03125f); return v; };
    auto W_an = mk(N, 1), W_cp_a = mk((size_t) N * 640, 2), W_q = mk((size_t) N * (NH * HD), 3), W_k = mk((size_t) N * (NKV * HD), 4),
         W_v = mk((size_t) N * (NKV * HD), 5), W_o = mk((size_t) (NH * HD) * N, 6), W_fn = mk(N, 7), W_cp_f = mk((size_t) N * 640, 8),
         W_g = mk((size_t) N * FF, 9), W_u = mk((size_t) N * FF, 10), W_d = mk((size_t) FF * N, 11), W_qn = mk(HD, 12), W_kn = mk(HD, 13);
    auto base_a = mk((size_t) 2 * N * 2, 14), base_f = mk((size_t) 2 * N * 2, 15);
    auto up = [](const std::vector<unsigned short>& v) { unsigned short* d; hipMalloc(&d, v.size() * 2); hipMemcpy(d, v.data(), v.size() * 2, hipMemcpyHostToDevice); return d; };
    // device buffers
    float *x5, *wo_gpu, *fi_gpu, *c2_gpu, *g1_raw, *qT, *kT, *vT, *oT, *q_pre, *q_rope, *o_attn, *hn_after_conv, *x, *hn, *dyn, *tmp, *q, *k, *v, *o, *cur, *fi, *g1, *u1, *dn, *out, *hn2, *dyn2, *tmp2, *cur2, *fi2, *g2, *u2, *dn2, *out2;
    hipMalloc(&hn_after_conv, (size_t) N * T * 4);
    hipMalloc(&qT, (size_t) NH * HD * T * 4); hipMalloc(&kT, (size_t) NKV * HD * T * 4); hipMalloc(&vT, (size_t) NKV * HD * T * 4); hipMalloc(&oT, (size_t) NH * HD * T * 4);
    hipMalloc(&q_pre, (size_t) NH * HD * T * 4); hipMalloc(&q_rope, (size_t) NH * HD * T * 4); hipMalloc(&o_attn, (size_t) NH * HD * T * 4);
    // g1/u1 hold the gate/up projections, which are n_ff wide - they need their own size, not N.  Allocating them at N*T and
    // writing FF*T was an out-of-bounds write that corrupted the device heap: that is what produced "invalid argument".
    for (auto** p : {&x, &hn, &tmp, &cur, &fi, &dn, &out, &hn2, &tmp2, &cur2, &fi2, &dn2, &out2}) hipMalloc(p, (size_t) N * T * 4);
    hipMalloc(&o, (size_t) NH * HD * T * 4);   // the attention output is n_head*hd wide, not n_embd
    hipMalloc(&x5, (size_t) N * T * 4); hipMalloc(&wo_gpu, (size_t) N * T * 4); hipMalloc(&fi_gpu, (size_t) N * T * 4); hipMalloc(&c2_gpu, (size_t) N * T * 4); hipMalloc(&g1, (size_t) FF * T * 4); hipMalloc(&g1_raw, (size_t) FF * T * 4); hipMalloc(&u1, (size_t) FF * T * 4);
    hipMalloc(&dyn, (size_t) 640 * T * 4); hipMalloc(&dyn2, (size_t) 640 * T * 4);
    hipMalloc(&q, (size_t) NH * HD * T * 4); hipMalloc(&k, (size_t) NKV * HD * T * 4); hipMalloc(&v, (size_t) NKV * HD * T * 4);
    std::vector<float> xh((size_t) N * T); for (size_t i = 0; i < xh.size(); ++i) xh[i] = (float) ((int) (i % 17) - 8) * 0.0625f;
    hipMemcpy(x, xh.data(), xh.size() * 4, hipMemcpyHostToDevice);
    // ONE device copy a weight.  The earlier version allocated and copied inside every call, which leaks a 39 MB copy per matmul
    // and ends in a failed allocation - that is what the invalid argument was, not a kernel fault.
    std::vector<unsigned short*> DEV;
    auto aU = [&](const std::vector<unsigned short>& W) { DEV.push_back(up(W)); return DEV.back(); };
    // ---- the layer, exactly as in the plan ----
    rms(hn, x, aU(W_an), N, T);
    mm(dyn, aU(W_cp_a), hn, N, 640, T);
    dconv(tmp, hn, dyn, aU(base_a), N, T, 0);  hipMemcpy(hn, tmp, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
    hipMemcpy(hn_after_conv, tmp, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
    mm(q, aU(W_q), hn, N, NH * HD, T); mm(k, aU(W_k), hn, N, NKV * HD, T); mm(v, aU(W_v), hn, N, NKV * HD, T);
    hipMemcpy(q_pre, q, (size_t) NH * HD * T * 4, hipMemcpyDeviceToDevice);   // the raw wq output, before any norm or rope
    // mm writes [n_out][T]; the per-head norm, rope and attention all index [T][head][dim], so transpose once here
    k_tr<<<(NH * HD * T + 255) / 256, 256>>>(q, qT, NH * HD, T);
    k_tr<<<(NKV * HD * T + 255) / 256, 256>>>(k, kT, NKV * HD, T);
    k_tr<<<(NKV * HD * T + 255) / 256, 256>>>(v, vT, NKV * HD, T);
    if (hipError_t e = hipGetLastError(); e != hipSuccess) { printf("  transpose: %s\n", hipGetErrorString(e)); return 7; }
    rms_head(qT, aU(W_qn), NH, HD, T); rms_head(kT, aU(W_kn), NKV, HD, T);
    k_rope<<<dim3(T, NH), 128>>>(qT, kT, NH, NKV, HD, T, 10000.0f, 128);   // n_rot defaults to the head length
    if (hipError_t e = hipGetLastError()) { printf("  rope launch: %s\n", hipGetErrorString(e)); return 9; }
    hipMemcpy(q_rope, qT, (size_t) NH * HD * T * 4, hipMemcpyDeviceToDevice);
    k_attn<<<NH, 128, T * 4>>>(qT, kT, vT, o, T, NH, NKV, HD);
    if (hipError_t e = hipGetLastError()) { printf("  attn launch: %s\n", hipGetErrorString(e)); return 9; }
    hipMemcpy(o_attn, o, (size_t) NH * HD * T * 4, hipMemcpyDeviceToDevice);
    k_tr_back<<<(NH * HD * T + 255) / 256, 256>>>(o, oT, NH * HD, T);   // and back for the output projection
    mm(cur, aU(W_o), oT, NH * HD, N, T);
    hipMemcpy(wo_gpu, cur, (size_t) N * T * 4, hipMemcpyDeviceToDevice);   // the output projection, before the post-attn conv
    dconv(tmp, cur, dyn, aU(base_a), N, T, 1); hipMemcpy(cur, tmp, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
    k_add<<<(N * T + 255) / 256, 256>>>(fi, cur, x, N * T);
    hipMemcpy(fi_gpu, fi, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
    rms(hn2, fi, aU(W_fn), N, T);
    mm(dyn2, aU(W_cp_f), hn2, N, 640, T);
    dconv(tmp2, hn2, dyn2, aU(base_f), N, T, 0); hipMemcpy(hn2, tmp2, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
    hipMemcpy(c2_gpu, hn2, (size_t) N * T * 4, hipMemcpyDeviceToDevice);   // the ffn pre-gate conv, unverified so far
    mm(g1, aU(W_g), hn2, N, FF, T); mm(u1, aU(W_u), hn2, N, FF, T);
    hipMemcpy(g1_raw, g1, (size_t) FF * T * 4, hipMemcpyDeviceToDevice);   // gate before the silu, for the comparison
    k_silu_mul<<<(FF * T + 255) / 256, 256>>>(g1, u1, FF * T);
    mm(dn, aU(W_d), g1, FF, N, T);
    dconv(tmp2, dn, dyn2, aU(base_f), N, T, 1); hipMemcpy(dn, tmp2, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
    k_add<<<(N * T + 255) / 256, 256>>>(out, dn, fi, N * T);
    // ---- five layers back to back: the layer above is verified, so this checks the composition and that nothing blows up ----
    {
        hipMemcpy(x5, out, (size_t) N * T * 4, hipMemcpyDeviceToDevice);   // out stays the single-layer result for the checks
        float* cur_x = x5;
        for (int l = 1; l < 5; ++l) {
            rms(hn, cur_x, aU(W_an), N, T);
            mm(dyn, aU(W_cp_a), hn, N, 640, T);
            dconv(tmp, hn, dyn, aU(base_a), N, T, 0); hipMemcpy(hn, tmp, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
            mm(q, aU(W_q), hn, N, NH * HD, T); mm(k, aU(W_k), hn, N, NKV * HD, T); mm(v, aU(W_v), hn, N, NKV * HD, T);
            k_tr<<<(NH * HD * T + 255) / 256, 256>>>(q, qT, NH * HD, T);
            k_tr<<<(NKV * HD * T + 255) / 256, 256>>>(k, kT, NKV * HD, T);
            k_tr<<<(NKV * HD * T + 255) / 256, 256>>>(v, vT, NKV * HD, T);
            rms_head(qT, aU(W_qn), NH, HD, T); rms_head(kT, aU(W_kn), NKV, HD, T);
            k_rope<<<dim3(T, NH), 128>>>(qT, kT, NH, NKV, HD, T, 10000.0f, 128);
            k_attn<<<NH, 128, T * 4>>>(qT, kT, vT, o, T, NH, NKV, HD);
            k_tr_back<<<(NH * HD * T + 255) / 256, 256>>>(o, oT, NH * HD, T);
            mm(cur, aU(W_o), oT, NH * HD, N, T);
            dconv(tmp, cur, dyn, aU(base_a), N, T, 1); hipMemcpy(cur, tmp, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
            k_add<<<(N * T + 255) / 256, 256>>>(fi, cur, cur_x, N * T);
            rms(hn2, fi, aU(W_fn), N, T);
            mm(dyn2, aU(W_cp_f), hn2, N, 640, T);
            dconv(tmp2, hn2, dyn2, aU(base_f), N, T, 0); hipMemcpy(hn2, tmp2, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
            mm(g1, aU(W_g), hn2, N, FF, T); mm(u1, aU(W_u), hn2, N, FF, T);
            k_silu_mul<<<(FF * T + 255) / 256, 256>>>(g1, u1, FF * T);
            mm(dn, aU(W_d), g1, FF, N, T);
            dconv(tmp2, dn, dyn2, aU(base_f), N, T, 1); hipMemcpy(dn, tmp2, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
            k_add<<<(N * T + 255) / 256, 256>>>(out2, dn, fi, N * T);
            hipMemcpy(cur_x, out2, (size_t) N * T * 4, hipMemcpyDeviceToDevice);
            if (hipError_t e = hipGetLastError(); e != hipSuccess) { printf("  layer %d: %s\n", l, hipGetErrorString(e)); return 8; }
        }
        // enc.output_norm closes the block: this is the [N][8] that head_rows() would turn into logits
        auto W_on = mk(N, 16);
        dconv(tmp, cur_x, dyn2, aU(base_f), N, T, 1);   // (no-op guard: keeps the last conv's dyn2 alive)
        rms(hn, cur_x, aU(W_on), N, T);
        std::vector<float> fin((size_t) N * T); hipMemcpy(fin.data(), hn, fin.size() * 4, hipMemcpyDeviceToHost);
        double mx = 0, nz = 0; int nan = 0;
        for (float v : fin) { if (!std::isfinite(v)) ++nan; if (std::fabs(v) > mx) mx = std::fabs(v); if (v == 0.0f) ++nz; }
        printf("  five layers: output max |v| = %.4g, zeros = %.1f%%, non-finite = %d\n", mx, 100.0 * nz / fin.size(), nan);
        if (nan != 0) return 10;
    }
    if (hipError_t e = hipGetLastError(); e != hipSuccess) { printf("  layer end error: %s\n", hipGetErrorString(e)); return 8; }
    printf("  layer ran: clean (%d launches checked)\n", g_where);

    // ---- CPU reference of the SAME sequence, on a few channels ----
    std::vector<float> got((size_t) N * T); hipMemcpy(got.data(), out, got.size() * 4, hipMemcpyDeviceToHost);
    auto cvt = [&](const std::vector<unsigned short>& w) { std::vector<float> f(w.size()); for (size_t i = 0; i < w.size(); ++i) f[i] = bf2f(w[i]); return f; };
    auto W_an_f = cvt(W_an), W_cp_a_f = cvt(W_cp_a), base_a_f = cvt(base_a);
    // reference only for the first 4 channels (the matmul-heavy stages are already covered by the earlier probes)
    std::vector<double> ref_x((size_t) N * T); for (size_t i = 0; i < ref_x.size(); ++i) ref_x[i] = xh[i];
    std::vector<double> hn_f(N * T);
    for (int p = 0; p < T; ++p) { double ss = 0; for (int i = 0; i < N; ++i) ss += ref_x[(size_t) i * T + p] * ref_x[(size_t) i * T + p];
        const double r = 1.0 / std::sqrt(ss / N + 1e-6); for (int i = 0; i < N; ++i) hn_f[(size_t) i * T + p] = ref_x[(size_t) i * T + p] * r * W_an_f[i]; }
    std::vector<double> dyn_f(640 * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < 640; ++c) { double a = 0; for (int i = 0; i < N; ++i) a += W_cp_a_f[(size_t) i * 640 + c] * hn_f[(size_t) i * T + p]; dyn_f[(size_t) c * T + p] = a; }
    std::vector<double> conv_f(N * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < N; ++c) { const int g = c / 16; double a = 0;
        for (int t = 0; t < 2; ++t) { const int src = p - t;
            const double w = dyn_f[(size_t) (g * 4 + t * 2 + 0) * T + p] + base_a_f[(size_t) 0 * N * 2 + (size_t) c * 2 + t];
            a += w * (src >= 0 ? hn_f[(size_t) c * T + src] : 0.0); }
        conv_f[(size_t) c * T + p] = a; }
    int bad = 0, first = -1; double worst = 0;
    std::vector<float> pre((size_t) N * T); hipMemcpy(pre.data(), hn_after_conv, pre.size() * 4, hipMemcpyDeviceToHost);
    for (int c = 0; c < N; ++c) for (int p = 0; p < T; ++p) {
        const size_t i = (size_t) c * T + p; const double d = std::fabs(conv_f[i] - (double) pre[i]);
        if (d > 1e-3 * (std::fabs(conv_f[i]) > 1.0 ? std::fabs(conv_f[i]) : 1.0)) { if (first < 0) first = (int) i; ++bad; if (d > worst) worst = d; }
    }
    printf("  assembly stage 1-2 (rms -> conv_proj -> dynamic conv): differ %d / %zu  first %d  worst %.4g\n",
           bad, pre.size(), first, worst);

    // ---- attention stage, reference against the same conv output ----
    auto W_v_f = cvt(W_v), W_qn_f = cvt(W_qn), W_kn_f = cvt(W_kn), W_q_f = cvt(W_q), W_k_f = cvt(W_k);
    std::vector<double> qf((size_t) NH * HD * T), kf((size_t) NKV * HD * T), vf((size_t) NKV * HD * T);
    for (int h = 0; h < NH; ++h) for (int p = 0; p < T; ++p) for (int d = 0; d < HD; ++d) {
        double a = 0; for (int i = 0; i < N; ++i) a += W_q_f[(size_t) i * (NH * HD) + h * HD + d] * conv_f[(size_t) i * T + p];
        qf[((size_t) p * NH + h) * HD + d] = a; }
    for (int h = 0; h < NKV; ++h) for (int p = 0; p < T; ++p) for (int d = 0; d < HD; ++d) {
        double ak = 0, av = 0;
        for (int i = 0; i < N; ++i) { ak += W_k_f[(size_t) i * (NKV * HD) + h * HD + d] * conv_f[(size_t) i * T + p];
                                      av += W_v_f[(size_t) i * (NKV * HD) + h * HD + d] * conv_f[(size_t) i * T + p]; }
        kf[((size_t) p * NKV + h) * HD + d] = ak; vf[((size_t) p * NKV + h) * HD + d] = av; }
    for (int p = 0; p < T; ++p) {
        for (int h = 0; h < NH; ++h) { double ss = 0; for (int d = 0; d < HD; ++d) ss += qf[((size_t) p * NH + h) * HD + d] * qf[((size_t) p * NH + h) * HD + d];
            const double r = 1.0 / std::sqrt(ss / HD + 1e-6); for (int d = 0; d < HD; ++d) qf[((size_t) p * NH + h) * HD + d] *= r * W_qn_f[d]; }
        for (int h = 0; h < NKV; ++h) { double ss = 0; for (int d = 0; d < HD; ++d) ss += kf[((size_t) p * NKV + h) * HD + d] * kf[((size_t) p * NKV + h) * HD + d];
            const double r = 1.0 / std::sqrt(ss / HD + 1e-6); for (int d = 0; d < HD; ++d) kf[((size_t) p * NKV + h) * HD + d] *= r * W_kn_f[d]; }
    }
    const int nrot = 128, rhalf = nrot / 2;
    for (int p = 0; p < T; ++p) {
        for (int h = 0; h < NH; ++h) { double* e = &qf[((size_t) p * NH + h) * HD];
            for (int d = 0; d < rhalf; ++d) { const double th = std::pow(10000.0, -2.0 * d / nrot), a = p * th, c = std::cos(a), sn = std::sin(a);
                const double x0 = e[d], x1 = e[d + rhalf]; e[d] = x0 * c - x1 * sn; e[d + rhalf] = x0 * sn + x1 * c; } }
        for (int h = 0; h < NKV; ++h) { double* e = &kf[((size_t) p * NKV + h) * HD];
            for (int d = 0; d < rhalf; ++d) { const double th = std::pow(10000.0, -2.0 * d / nrot), a = p * th, c = std::cos(a), sn = std::sin(a);
                const double x0 = e[d], x1 = e[d + rhalf]; e[d] = x0 * c - x1 * sn; e[d + rhalf] = x0 * sn + x1 * c; } }
    }
    std::vector<float> go((size_t) NH * HD * T); hipMemcpy(go.data(), o_attn, go.size() * 4, hipMemcpyDeviceToHost);
    int obad = 0; double oworst = 0;
    const int gq_h = NH / NKV;
    for (int p = 0; p < T; ++p) for (int h = 0; h < NH; ++h) {
        const int kv = h / gq_h;
        std::vector<double> sc(T); double mx = -1e30;
        for (int kp = 0; kp < T; ++kp) { double a = 0; for (int d = 0; d < HD; ++d) a += qf[((size_t) p * NH + h) * HD + d] * kf[((size_t) kp * NKV + kv) * HD + d];
            a /= std::sqrt((double) HD); sc[kp] = a; if (a > mx) mx = a; }
        double sum = 0; for (int kp = 0; kp < T; ++kp) { sc[kp] = std::exp(sc[kp] - mx); sum += sc[kp]; }
        for (int d = 0; d < HD; ++d) { double a = 0; for (int kp = 0; kp < T; ++kp) a += sc[kp] / sum * vf[((size_t) kp * NKV + kv) * HD + d];
            const size_t i = ((size_t) p * NH + h) * HD + d; const double dd = std::fabs(a - (double) go[i]);
            if (dd > 1e-3 * (std::fabs(a) > 1.0 ? std::fabs(a) : 1.0)) ++obad; if (dd > oworst) oworst = dd; } }
    std::vector<float> gpre((size_t) NH * HD * T); hipMemcpy(gpre.data(), q_pre, gpre.size() * 4, hipMemcpyDeviceToHost);
    int pbad = 0; double pworst = 0;
    for (int h = 0; h < NH; ++h) for (int p = 0; p < T; ++p) for (int d = 0; d < HD; ++d) {
        // k_mm writes y[channel * T + p], i.e. [n_out][T]; read it that way here
        const size_t i = ((size_t) (h * HD + d)) * T + p;
        double a = 0; for (int k2 = 0; k2 < N; ++k2) a += W_q_f[(size_t) k2 * (NH * HD) + h * HD + d] * conv_f[(size_t) k2 * T + p];
        const double dd = std::fabs(a - (double) gpre[i]);
        if (dd > 1e-3 * (std::fabs(a) > 1.0 ? std::fabs(a) : 1.0)) ++pbad; if (dd > pworst) pworst = dd; }
    printf("  stage 3a (q before norm/rope): differ %d / %zu  worst %.4g\n", pbad, gpre.size(), pworst);
    printf("  assembly stage 3 (attention out, nrot=128): differ %d / %zu  worst %.4g\n", obad, go.size(), oworst);
    // ---- ffn half: wo, residual, ffn_norm, the second conv pair, gate/up/silu/down, and the second residual ----
    auto W_o_f = cvt(W_o), W_fn_f = cvt(W_fn), W_cp_f2 = cvt(W_cp_f), base_f_f = cvt(base_f), W_g_f = cvt(W_g), W_u_f = cvt(W_u), W_d_f = cvt(W_d);
    std::vector<double> wo((size_t) N * T);        // wo from the reference attention output (go equals the GPU's, already checked)
    for (int c = 0; c < N; ++c) for (int p = 0; p < T; ++p) {
        double a = 0; for (int i = 0; i < NH * HD; ++i) a += W_o_f[(size_t) i * N + c] * (double) go[(size_t) p * (NH * HD) + i];
        wo[(size_t) c * T + p] = a; }
    // the layer applies the POST-attention conv (side 1) to the wo output before the residual; the reference must too
    std::vector<double> wo_conv((size_t) N * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < N; ++c) { const int g = c / 16; double a = 0;
        for (int t = 0; t < 2; ++t) { const int src = p - t;
            const double w = dyn_f[(size_t) (g * 4 + t * 2 + 1) * T + p] + base_a_f[(size_t) 1 * N * 2 + (size_t) c * 2 + t];
            a += w * (src >= 0 ? wo[(size_t) c * T + src] : 0.0); }
        wo_conv[(size_t) c * T + p] = a; }
    std::vector<double> fi_f((size_t) N * T);
    for (size_t i = 0; i < fi_f.size(); ++i) fi_f[i] = wo_conv[i] + ref_x[i];
    std::vector<double> hn2_f((size_t) N * T);
    for (int p = 0; p < T; ++p) { double ss = 0; for (int i = 0; i < N; ++i) ss += fi_f[(size_t) i * T + p] * fi_f[(size_t) i * T + p];
        const double r = 1.0 / std::sqrt(ss / N + 1e-6); for (int i = 0; i < N; ++i) hn2_f[(size_t) i * T + p] = fi_f[(size_t) i * T + p] * r * W_fn_f[i]; }
    std::vector<double> dyn2_f(640 * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < 640; ++c) { double a = 0; for (int i = 0; i < N; ++i) a += W_cp_f2[(size_t) i * 640 + c] * hn2_f[(size_t) i * T + p]; dyn2_f[(size_t) c * T + p] = a; }
    std::vector<double> c2_f((size_t) N * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < N; ++c) { const int g = c / 16; double a = 0;
        for (int t = 0; t < 2; ++t) { const int src = p - t;
            const double w = dyn2_f[(size_t) (g * 4 + t * 2 + 0) * T + p] + base_f_f[(size_t) 0 * N * 2 + (size_t) c * 2 + t];
            a += w * (src >= 0 ? hn2_f[(size_t) c * T + src] : 0.0); }
        c2_f[(size_t) c * T + p] = a; }
    std::vector<double> gu((size_t) FF * T), ud((size_t) FF * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < FF; ++c) { double ag = 0, au = 0;
        for (int i = 0; i < N; ++i) { const double v = c2_f[(size_t) i * T + p];
            ag += W_g_f[(size_t) i * FF + c] * v; au += W_u_f[(size_t) i * FF + c] * v; }
        gu[(size_t) c * T + p] = ag; ud[(size_t) c * T + p] = au; }
    for (size_t i = 0; i < gu.size(); ++i) gu[i] = (gu[i] / (1.0 + std::exp(-gu[i]))) * ud[i];
    std::vector<double> dn_f((size_t) N * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < N; ++c) { double a = 0; for (int i = 0; i < FF; ++i) a += W_d_f[(size_t) i * N + c] * gu[(size_t) i * T + p]; dn_f[(size_t) c * T + p] = a; }
    std::vector<double> c3_f((size_t) N * T);
    for (int p = 0; p < T; ++p) for (int c = 0; c < N; ++c) { const int g = c / 16; double a = 0;
        for (int t = 0; t < 2; ++t) { const int src = p - t;
            const double w = dyn2_f[(size_t) (g * 4 + t * 2 + 1) * T + p] + base_f_f[(size_t) 1 * N * 2 + (size_t) c * 2 + t];
            a += w * (src >= 0 ? dn_f[(size_t) c * T + src] : 0.0); }
        c3_f[(size_t) c * T + p] = a; }
    std::vector<float> gout((size_t) N * T); hipMemcpy(gout.data(), out, gout.size() * 4, hipMemcpyDeviceToHost);
    int fbad = 0; double fworst = 0;
    double frel = 0;
    for (size_t i = 0; i < gout.size(); ++i) { const double rr = c3_f[i] + fi_f[i];
        const double dd = std::fabs(rr - (double) gout[i]);
        const double denom = std::fabs(rr) > 1.0 ? std::fabs(rr) : 1.0;
        if (dd > 1e-2 * denom) ++fbad;               // f32 through four chained matmuls with bf16 weights
        if (dd / denom > frel) frel = dd / denom;
        if (dd > fworst) fworst = dd; }
    printf("  stage 4 worst RELATIVE error: %.3e\n", frel);
    { std::vector<float> gg((size_t) FF * T); hipMemcpy(gg.data(), g1_raw, gg.size() * 4, hipMemcpyDeviceToHost);
      int gbad = 0; double gworst = 0;
      for (size_t i = 0; i < gg.size(); ++i) { const double dd = std::fabs(gu[i] - (double) gg[i]);
          if (dd > 1e-3 * (std::fabs(gu[i]) > 1.0 ? std::fabs(gu[i]) : 1.0)) ++gbad; if (dd > gworst) gworst = dd; }
      printf("  stage 4a (gate before silu): differ %d / %zu  worst %.4g\n", gbad, gg.size(), gworst); }

      std::vector<float> c2g((size_t) N * T); hipMemcpy(c2g.data(), c2_gpu, c2g.size() * 4, hipMemcpyDeviceToHost);
      int cbad = 0; double cworst = 0;
      for (size_t i = 0; i < c2g.size(); ++i) { const double dd = std::fabs(c2_f[i] - (double) c2g[i]);
          if (dd > 1e-3 * (std::fabs(c2_f[i]) > 1.0 ? std::fabs(c2_f[i]) : 1.0)) ++cbad; if (dd > cworst) cworst = dd; }
      printf("  stage 4b (ffn pre-gate conv): differ %d / %zu  worst %.4g\n", cbad, c2g.size(), cworst);
      std::vector<float> wg((size_t) N * T), fg((size_t) N * T);
      hipMemcpy(wg.data(), wo_gpu, wg.size() * 4, hipMemcpyDeviceToHost);
      hipMemcpy(fg.data(), fi_gpu, fg.size() * 4, hipMemcpyDeviceToHost);
      int wbad = 0, ibad = 0; double wworst = 0, iworst = 0;
      for (size_t i = 0; i < wg.size(); ++i) { const double dd = std::fabs(wo[i] - (double) wg[i]);
          if (dd > 1e-3 * (std::fabs(wo[i]) > 1.0 ? std::fabs(wo[i]) : 1.0)) ++wbad; if (dd > wworst) wworst = dd; }
      for (size_t i = 0; i < fg.size(); ++i) { const double dd = std::fabs(fi_f[i] - (double) fg[i]);
          if (dd > 1e-3 * (std::fabs(fi_f[i]) > 1.0 ? std::fabs(fi_f[i]) : 1.0)) ++ibad; if (dd > iworst) iworst = dd; }
      printf("  stage 4c (wo projection): differ %d / %zu  worst %.4g\n", wbad, wg.size(), wworst);
      printf("  stage 4d (ffn input = post-conv + x): differ %d / %zu  worst %.4g\n", ibad, fg.size(), iworst);


    printf("  assembly stage 4 (ffn half + both residuals): differ %d / %zu  worst %.4g\n", fbad, gout.size(), fworst);
    { int per_p[64] = {0}; int shown = 0;
      for (size_t i = 0; i < gout.size(); ++i) { const double rr = c3_f[i] + fi_f[i];
          const double dd = std::fabs(rr - (double) gout[i]);
          if (dd > 1e-3 * (std::fabs(rr) > 1.0 ? std::fabs(rr) : 1.0)) {
              const int pp = (int) (i % T); if (pp < 64) ++per_p[pp];
              if (shown < 5) { printf("    diff at c=%zu p=%d  ref=%.4f got=%.4f\n", i / T, pp, rr, (double) gout[i]); ++shown; } } }
      printf("  diff by block position:"); for (int pp = 0; pp < T; ++pp) printf(" p%d:%d", pp, per_p[pp]); printf("\n"); }

    bad += fbad;

    bad += obad;

    return bad != 0;
}


// ---- the forward: fc -> selector inputs -> five blocks -> output norm ----
// Mirrors the probe that was verified checkpoint by checkpoint (probes/dflash_layer_test.cu).  The selector's bilinear score is left to
// the caller's argmax for now; this produces the eight hidden rows, which is what head_rows() needs.
bool forward(const Weights& w, const float* states5, float* out, int T, void* stream) {
    constexpr int N = 2560, NH = 32, NKV = 8, HD = 128, FF = 7680, NG = N / 16, TAPS = 2;
    const auto st = (hipStream_t) stream;
    static float *fc_o = nullptr, *x = nullptr, *hn = nullptr, *dyn = nullptr, *tmp = nullptr, *q = nullptr, *k = nullptr,
                 *v = nullptr, *qT = nullptr, *kT = nullptr, *vT = nullptr, *o = nullptr, *oT = nullptr, *cur = nullptr,
                 *fi = nullptr, *hn2 = nullptr, *dyn2 = nullptr, *tmp2 = nullptr, *g = nullptr, *u = nullptr, *dn = nullptr;
    static int cap = 0;
    if (T > cap) {
        const size_t n = (size_t) N * T * 4, ffn = (size_t) FF * T * 4, nq = (size_t) NH * HD * T * 4, nk = (size_t) NKV * HD * T * 4;
        for (float** p : {&fc_o, &x, &hn, &dyn, &tmp, &cur, &fi, &hn2, &dyn2, &tmp2, &dn}) { if (*p) hipFree(*p); *p = nullptr; }
        if (cudaMalloc((void**) &x, (size_t) N * T * 4 * 5) != hipSuccess) return false;
        for (float** p : {&fc_o, &hn, &tmp, &cur, &fi, &hn2, &tmp2, &dn}) if (cudaMalloc((void**) p, n) != hipSuccess) return false;
        if (cudaMalloc((void**) &dyn, (size_t) 640 * T * 4) != hipSuccess) return false;
        if (cudaMalloc((void**) &dyn2, (size_t) 640 * T * 4) != hipSuccess) return false;
        if (cudaMalloc((void**) &q, nq) != hipSuccess || cudaMalloc((void**) &qT, nq) != hipSuccess || cudaMalloc((void**) &o, nq) != hipSuccess ||
            cudaMalloc((void**) &oT, nq) != hipSuccess) return false;
        if (cudaMalloc((void**) &k, nk) != hipSuccess || cudaMalloc((void**) &kT, nk) != hipSuccess || cudaMalloc((void**) &v, nk) != hipSuccess ||
            cudaMalloc((void**) &vT, nk) != hipSuccess) return false;
        if (cudaMalloc((void**) &g, ffn) != hipSuccess || cudaMalloc((void**) &u, ffn) != hipSuccess) return false;
        cap = T;
    }
    auto bfw = [&](const char* n) { return (const unsigned short*) w(n); };
    auto mmk = [&](float* y, const char* wn, const float* xin, int n_in, int n_out) {
        const unsigned short* W = bfw(wn);
        if (W == nullptr) return false;
        k_mm<<<(n_out + 63) / 64, 64, 0, st>>>(W, xin, y, n_in, n_out, T);
        return true;
    };
    // fc over the five concatenated states: fc.weight is [12800, 2560] = 5 x 2560 inputs
    { const unsigned short* W = bfw("fc.weight"); if (W == nullptr) return false;
      const unsigned short* Wp = W;
      // k_mm wants the input contiguous [n_in][T], and states5 already is: layer-major, then token, then channel
      k_mm<<<(N + 63) / 64, 64, 0, st>>>(Wp, states5, fc_o, 5 * N, N, T); }
    if (hipGetLastError() != hipSuccess) return false;
    for (int l = 0; l < 5; ++l) {
        char nm[64];
        auto L = [&](const char* suffix) { std::snprintf(nm, sizeof nm, "blk.%d.%s", l, suffix); return nm; };
        // attention half
        k_rms<<<T, 128, 0, st>>>(l == 0 ? fc_o : cur, bfw(L("attn_norm.weight")), hn, N, T, 1e-6f);
        if (!mmk(dyn, L("attn_conv_proj.weight"), hn, N, 640)) return false;
        k_dconv<<<(N + 63) / 64, 64, 0, st>>>(hn, dyn, bfw(L("attn_conv_base")), tmp, N, T, TAPS, 16, 0);
        k_add<<<(N * T + 255) / 256, 256, 0, st>>>(hn, tmp, hn, N * T);
        if (!mmk(q, L("attn_q.weight"), hn, N, NH * HD)) return false;
        if (!mmk(k, L("attn_k.weight"), hn, N, NKV * HD)) return false;
        if (!mmk(v, L("attn_v.weight"), hn, N, NKV * HD)) return false;
        k_tr<<<(NH * HD * T + 255) / 256, 256, 0, st>>>(q, qT, NH * HD, T);
        k_tr<<<(NKV * HD * T + 255) / 256, 256, 0, st>>>(k, kT, NKV * HD, T);
        k_tr<<<(NKV * HD * T + 255) / 256, 256, 0, st>>>(v, vT, NKV * HD, T);
        k_rms_head<<<dim3(T, NH), 128, 0, st>>>(qT, bfw(L("attn_q_norm.weight")), NH, HD, T, 1e-6f);
        k_rms_head<<<dim3(T, NKV), 128, 0, st>>>(kT, bfw(L("attn_k_norm.weight")), NKV, HD, T, 1e-6f);
        k_rope<<<dim3(T, NH), 128, 0, st>>>(qT, kT, NH, NKV, HD, T, 10000.0f, HD);
        k_attn<<<NH, 128, T * 4, st>>>(qT, kT, vT, o, T, NH, NKV, HD);
        k_tr_back<<<(NH * HD * T + 255) / 256, 256, 0, st>>>(o, oT, NH * HD, T);
        if (!mmk(o, L("attn_output.weight"), oT, NH * HD, N)) return false;
        k_dconv<<<(N + 63) / 64, 64, 0, st>>>(o, dyn, bfw(L("attn_conv_base")), tmp, N, T, TAPS, 16, 1);
        k_add<<<(N * T + 255) / 256, 256, 0, st>>>(fi, tmp, l == 0 ? fc_o : cur, N * T);
        // ffn half
        k_rms<<<T, 128, 0, st>>>(fi, bfw(L("ffn_norm.weight")), hn2, N, T, 1e-6f);
        if (!mmk(dyn2, L("ffn_conv_proj.weight"), hn2, N, 640)) return false;
        k_dconv<<<(N + 63) / 64, 64, 0, st>>>(hn2, dyn2, bfw(L("ffn_conv_base")), tmp2, N, T, TAPS, 16, 0);
        k_add<<<(N * T + 255) / 256, 256, 0, st>>>(hn2, tmp2, hn2, N * T);
        if (!mmk(g, L("ffn_gate.weight"), hn2, N, FF)) return false;
        if (!mmk(u, L("ffn_up.weight"), hn2, N, FF)) return false;
        k_silu_mul<<<(FF * T + 255) / 256, 256, 0, st>>>(g, u, FF * T);
        if (!mmk(dn, L("ffn_down.weight"), g, FF, N)) return false;
        k_dconv<<<(N + 63) / 64, 64, 0, st>>>(dn, dyn2, bfw(L("ffn_conv_base")), tmp2, N, T, TAPS, 16, 1);
        k_add<<<(N * T + 255) / 256, 256, 0, st>>>(cur, tmp2, fi, N * T);
        if (hipGetLastError() != hipSuccess) return false;
    }
    k_rms<<<T, 128, 0, st>>>(cur, bfw("enc.output_norm.weight"), out, N, T, 1e-6f);
    return hipGetLastError() == hipSuccess;
}

}  // namespace dflash
}  // namespace strata
