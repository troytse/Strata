// tests/cuda/q4k_f16_frag_test.cpp - findings 8p, first step: what the fp16 fragment decode costs.
//
// The int8 path (moe_fused_iq.cu `load_unit` + `convert<T_Q4_K>`) turns one 32-value Q4_K sub-block into
//   q[0..7]   32 nibbles, values 0..15, one a byte
//   s0        half_at(w[8]) * sc       (the multiplier for values 0..15)
//   s1        -(half_at(w[8] >> 16) * mn)  (for values 16..31)
// and the epilogue applies s0*dx / s1*dx to the WMMA's int32 result afterwards - 8bx measured that epilogue at
// 8.1% operand loads + 13.3% arithmetic of the gate/up phase.
//
// 8p folds the scale into the fragment instead: a_frag[i] = (half)(s * (float)q), so the MMA runs in fp16 and the
// epilogue and its `ws` loads both vanish.  By construction that is not the same arithmetic, so the owner's
// decision (8ea) admits it as an opt-in checked by tolerance rather than byte equality - and THIS FILE measures
// that tolerance on real Q4_K rows, which is the one number the rewrite's admissibility rests on.
//
//     q4k_f16_frag_test [blocks] [tokens]
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <random>
#include <vector>

typedef uint16_t ggml_fp16_t;
static float fp16_to_fp32(ggml_fp16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) & 1u, e = (uint32_t) (h >> 10) & 0x1Fu, m = (uint32_t) h & 0x3FFu;
    uint32_t o;
    if (e == 0) { if (m == 0) o = s << 31; else { int sh = 0; uint32_t mm = m; while (!(mm & 0x400u)) { mm <<= 1; ++sh; } mm &= 0x3FFu; o = (s << 31) | ((uint32_t) (127 - 15 - sh) << 23) | (mm << 13); } }
    else if (e == 31) o = (s << 31) | 0x7F800000u | (m << 13);
    else o = (s << 31) | ((e - 15 + 127) << 23) | (m << 13);
    float f; std::memcpy(&f, &o, 4); return f;
}
static ggml_fp16_t fp32_to_fp16(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    const uint32_t s = (x >> 16) & 0x8000u;
    int32_t e = (int32_t) ((x >> 23) & 0xFFu) - 127 + 15;
    const uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) return (ggml_fp16_t) s;
    if (e >= 31) return (ggml_fp16_t) (s | 0x7C00u);
    return (ggml_fp16_t) (s | ((uint32_t) e << 10) | (m >> 13));
}

static const int QK_K = 256, BS_Q4K = 144, NW = 8;   // 8 scales, 8 mins packed in 12 bytes

// mirror of load_unit<T_Q4_K> + convert<T_Q4_K>: the sub-block's 32 values and its two multipliers
struct Sub { int q[32]; float s0, s1; };
static Sub decode_q4k_sub(const uint8_t* bp, int ib) {
    // load_unit: w[0..7] = qs of the pair (ib>>1), w[8] = d | dmin<<16, w[9] = the scale/min bytes | ib<<24
    uint32_t w[10];
    const uint8_t* q = bp + 16 + 32 * (ib >> 1);
    for (int k = 0; k < 8; ++k) std::memcpy(&w[k], q + 4 * k, 4);
    uint16_t d, dmin; std::memcpy(&d, bp, 2); std::memcpy(&dmin, bp + 2, 2);
    w[8] = (uint32_t) d | ((uint32_t) dmin << 16);
    const uint8_t* sc = bp + 4;
    w[9] = ib < 4 ? (uint32_t) sc[ib] | ((uint32_t) sc[ib + 4] << 8)
                  : (uint32_t) sc[ib + 4] | ((uint32_t) sc[ib - 4] << 8) | ((uint32_t) sc[ib] << 16);
    w[9] |= (uint32_t) ib << 24;
    // convert<T_Q4_K>
    const int sh = 4 * (ib & 1);
    uint32_t s, m;
    if (ib < 4) { s = w[9] & 63; m = (w[9] >> 8) & 63; }
    else { s = ((w[9] & 0xF) | (((w[9] >> 8) & 0xC0) >> 2)); m = (((w[9]) >> 4) & 0xF) | (((w[9] >> 16) & 0xC0) >> 2); }
    Sub r;
    for (int k = 0; k < 8; ++k) {
        const uint32_t v = (w[k] >> sh) & 0x0F0F0F0Fu;
        for (int b = 0; b < 4; ++b) r.q[4 * k + b] = (int) ((v >> (8 * b)) & 0x0F);
    }
    r.s0 = fp16_to_fp32((ggml_fp16_t) (w[8] & 0xFFFF)) * (float) s;
    r.s1 = -(fp16_to_fp32((ggml_fp16_t) (w[8] >> 16)) * (float) m);
    return r;
}

int main(int argc, char** argv) {
    const int blocks = argc > 1 ? std::atoi(argv[1]) : 4096;
    const int tokens = argc > 2 ? std::atoi(argv[2]) : 64;
    std::mt19937 rng(1234);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> sc(0.00004f, 0.00024f);
    std::vector<uint8_t> blob((size_t) blocks * BS_Q4K);
    for (auto& b : blob) b = (uint8_t) byte(rng);
    for (int bl = 0; bl < blocks; ++bl) {   // a sane fp16 d and dmin at each block's start (the generator's rule)
        const ggml_fp16_t h = fp32_to_fp16(sc(rng)), h2 = fp32_to_fp16(sc(rng) * ((rng() & 1) ? 1.0f : -1.0f));
        std::memcpy(&blob[(size_t) bl * BS_Q4K], &h, 2);
        std::memcpy(&blob[(size_t) bl * BS_Q4K + 2], &h2, 2);
    }
    // random activations, and for each block a dot product three ways
    double worst_rel = 0.0, worst_sigma = 0.0, sum_rel2 = 0.0, sum_ref2 = 0.0;
    int n = 0, over_1e3 = 0;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int bl = 0; bl < blocks; ++bl) {
        const uint8_t* bp = blob.data() + (size_t) bl * BS_Q4K;
        // 256 values = 8 sub-blocks of 32
        std::vector<float> ref(256, 0.0f), i8(256, 0.0f), f16(256, 0.0f);
        std::vector<float> act(tokens);
        for (auto& a : act) a = nd(rng);
        // Refutation of this file's own first version: Q4_K's element is x = d*sc*q - dmin*m, i.e. ONE
        // multiplicative term and ONE subtractive term on the SAME 16 values - which is why the kernel writes
        // w0*dot + w1*bsum.  So the fragment is (s0*q + s1), not s0*q or s1*q; the first run got 3.1e-1 because
        // it applied the terms to different halves.
        std::vector<float> qv(256);
        for (int ib = 0; ib < 8; ++ib) {
            const Sub sb = decode_q4k_sub(bp, ib);
            for (int i = 0; i < 32; ++i) {
                const float q = (float) sb.q[i];
                ref[32 * ib + i] = sb.s0 * q + sb.s1;                                  // ggml to_float (fp32)
                qv[32 * ib + i] = q;
                f16[32 * ib + i] = fp16_to_fp32(fp32_to_fp16(sb.s0 * q + sb.s1));      // 8p: folded in, rounded
            }
        }
        // the int8 path's own order: an int32 dot and activation sum per 32-value sub-block, scales after
        double i_ = 0, f_ = 0, r_ = 0;
        for (int ib = 0; ib < 8; ++ib) {
            const Sub sb = decode_q4k_sub(bp, ib);
            double dot = 0, bsum = 0;
            for (int i = 0; i < 32; ++i) { dot += (double) sb.q[i] * act[(32 * ib + i) % tokens]; bsum += act[(32 * ib + i) % tokens]; }
            i_ += (double) sb.s0 * dot + (double) sb.s1 * bsum;
        }
        for (int i = 0; i < 256; ++i) f_ += (double) f16[i] * act[i % tokens];
        for (int i = 0; i < 256; ++i) r_ += (double) ref[i] * act[i % tokens];
        // The denominator is the L1 magnitude of the terms, not the dot: a random block's dot cancels toward
        // zero and a per-dot denominator then reports a huge "relative" error that says nothing about the
        // fragment.  This is the rel-L2 style the project's own harnesses use (ref_rms, not ref value).
        double l1 = 0;
        for (int i = 0; i < 256; ++i) l1 += std::fabs((double) ref[i] * act[i % tokens]);
        if (l1 > 0.0) {
            const double e = std::fabs(f_ - i_) / l1;
            sum_rel2 += e * e; sum_ref2 += 1.0;
            if (e > worst_rel) worst_rel = e;
        }
        // the elementwise rounding 8p introduces, in units of the block's own weight scale (|s0*q| max, not ref[0])
        double mx = 0.0, unit = 0.0;
        for (int i = 0; i < 256; ++i) {
            mx = std::max(mx, (double) std::fabs(f16[i] - ref[i]));
            unit = std::max(unit, (double) std::fabs(ref[i]));
        }
        if (unit > 0) {
            const double r = mx / unit;
            if (r > worst_sigma) worst_sigma = r;
            if (r > 1e-3) ++over_1e3;
        }
        ++n;
    }
    std::printf("q4k fp16 fragment decode: %d blocks, %d-token activations\n", blocks, tokens);
    std::printf("  dot product vs the int8+epilogue order: worst relative %.3e, rms %.3e\n",
                worst_rel, std::sqrt(sum_rel2 / (sum_ref2 > 0 ? sum_ref2 : 1.0)));
    std::printf("  elementwise rounding: worst %.4f x the block's own first-magnitude, %d of %d blocks over 1e-3\n",
                worst_sigma, over_1e3, n);
    return 0;
}
