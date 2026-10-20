// DFlash2 draft: the ten kernels the probes verified element-exact, and the forward that chains them.
// Self contained on purpose - the draft's weights are BF16 and the engine's mm() only takes quantized types, so the matmul here is the
// draft's own.  See docs/DFLASH-PLAN.md sections 14 to 19 for the layer spec and 17 for the assembly.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include "strata/qwen35/dflash.hpp"

namespace strata {
namespace dflash {

__host__ __device__ static float bf2f(unsigned short b) {
    const unsigned int u = ((unsigned int) b) << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}
__host__ __device__ static unsigned short f2bf(float f) {
    unsigned int u;
    __builtin_memcpy(&u, &f, 4);
    return (unsigned short) (u >> 16);
}

__global__ void k_mm(const unsigned short* W, const float* x, float* y, int n_in, int n_out, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x; if (c >= n_out) return;
    for (int p = 0; p < T; ++p) { float a = 0; for (int k = 0; k < n_in; ++k) a += bf2f(W[(size_t) k * n_out + c]) * x[(size_t) k * T + p]; y[(size_t) c * T + p] = a; }
}

// The same product as k_mm, but a warp an output channel with K split across its lanes and a shuffle reduction.  The reference
// version above gives one thread a whole channel and runs K serially, which made a draft forward cost 335 ms against a 34 ms verify pass;
// this one exists because that number decides whether the draft is usable at all.
__global__ void k_mm_fast(const unsigned short* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                          int n_in, int n_out, int T) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int c = warp;
    if (c >= n_out) return;
    for (int p = 0; p < T; ++p) {
        float acc = 0.0f;
        for (int k = lane; k < n_in; k += 32) acc += bf2f(W[(size_t) k * n_out + c]) * x[(size_t) k * T + p];
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) y[(size_t) c * T + p] = acc;
    }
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

// One block a query head, 128 threads a head_dim: four warps take two of the eight positions each and their lanes split head_dim,
// so a position's score is a warp reduction rather than the serial loop the first version ran inside an if tid == zero branch.
__global__ void k_attn(const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V, float* __restrict__ O,
                       int T, int nh, int nkv, int hd) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = nh / nkv, kv = h / g;
    __shared__ float s_p[64];                       // the softmax over the positions, shared by the whole block
    for (int qp = 0; qp < T; ++qp) {
        // each warp scores the positions it owns: kp = warp, warp + 4, ...
        for (int kp = warp; kp < T; kp += 4) {
            float acc = 0.0f;
            for (int d = lane; d < hd; d += 32)
                acc += Q[((size_t) qp * nh + h) * hd + d] * K[((size_t) kp * nkv + kv) * hd + d];
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
            if (lane == 0) s_p[kp] = acc * rsqrtf((float) hd);
        }
        __syncthreads();
        if (tid == 0) {                             // softmax over at most 64 positions, one thread is plenty
            float mx = s_p[0];
            for (int kp = 1; kp < T; ++kp) mx = fmaxf(mx, s_p[kp]);
            float sum = 0.0f;
            for (int kp = 0; kp < T; ++kp) { s_p[kp] = expf(s_p[kp] - mx); sum += s_p[kp]; }
            const float inv = 1.0f / sum;
            for (int kp = 0; kp < T; ++kp) s_p[kp] *= inv;
        }
        __syncthreads();
        for (int d = tid; d < hd; d += blockDim.x) {   // and the value contraction is one pass over the positions
            float acc = 0.0f;
            for (int kp = 0; kp < T; ++kp) acc += s_p[kp] * V[((size_t) kp * nkv + kv) * hd + d];
            O[((size_t) qp * nh + h) * hd + d] = acc;
        }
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

__global__ void k_tr(const float* src, float* dst, int n, int T) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n * T) { const int c = i / T, p = i % T; dst[(size_t) p * n + c] = src[(size_t) c * T + p]; } }

__global__ void k_tr_back(const float* src, float* dst, int n, int T) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n * T) { const int p = i / n, c = i % n; dst[(size_t) c * T + p] = src[(size_t) p * n + c]; } }

__global__ void k_silu_mul(float* g, const float* u, int n) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) g[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i]; }

__global__ void k_add(float* y, const float* a, const float* b, int n) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = a[i] + b[i]; }

// fc over the five captured states, reading the layout the capture writes: [slot][token][channel].  The generic matmul wants
// [channel][token], so using it here read the states transposed - which showed up as a draft accepted one time in seven.
__global__ void k_fc5(const unsigned short* __restrict__ W, const float* __restrict__ st5, float* __restrict__ y,
                      int N, int T) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int c = warp;
    if (c >= N) return;
    for (int p = 0; p < T; ++p) {
        float acc = 0.0f;
        for (int k = lane; k < 5 * N; k += 32) {
            const int slot = k / N;
            const int n = k - slot * N;
            acc += bf2f(W[(size_t) k * N + c]) * st5[((size_t) slot * T + p) * N + n];
        }
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) y[(size_t) c * T + p] = acc;
    }
}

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
        k_mm_fast<<<((n_out + 7) / 8 + 31) / 32 * 32 / 8, 256, 0, st>>>(W, xin, y, n_in, n_out, T);
        return true;
    };
    // fc over the five concatenated states: fc.weight is [12800, 2560] = 5 x 2560 inputs
    { const unsigned short* W = bfw("fc.weight"); if (W == nullptr) return false;
      const unsigned short* Wp = W;
      // k_mm wants the input contiguous [n_in][T], and states5 already is: layer-major, then token, then channel
      (void) Wp;
      k_fc5<<<((N + 7) / 8 + 31) / 32 * 32 / 8, 256, 0, st>>>(W, states5, fc_o, N, T); }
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
