// src/prefill/moe_fused_iq.cu - see include/strata/prefill/moe_fused_iq.hpp (#136: the native packs' prompt experts on
// the fused int8 kernels of moe_fused.cu).
//
// The arithmetic.  An activation block of 32 values is x = d_x * a, a = round(x / d_x) in -127..127, stored in natural
// order (per 64 values: 64 codes, then {d_0, d_1} and 8 unused bytes - 80 bytes, the Q2_0 path's size).  A weight
// block of 32 (or 16) values is w = d_w * q with q an int8: the i-quants' codebook entries with their signs applied
// (IQ2_XXS / IQ2_XS / IQ2_S: 0..43, IQ3_XXS: 0..62, IQ3_S: 0..15, IQ4_XS / IQ4_NL: -127..113), Q2_0's code - 1.  So
//     sum w x = d_w * d_x * sum q a,     |sum q a| <= 32 * 127 * 127 < 2^22,
// and the int32 dot becomes a float exactly with one float add: the mma starts from C = 0x4B400000 (the bits of
// 1.5 * 2^23), so as_float(D) - 1.5 * 2^23 is the dot.  Per output and 32 values: that add, d_w * d_x, one fma (the
// formats with a scale per 16 values: two dots, each times its d_w, then d_x).  d_w is llama.cpp's own: IQ2_XXS
// d (2s + 1) / 8, IQ2_XS / IQ2_S d (2s + 1) / 8 per 16, IQ3_XXS d (2s + 1) / 4, IQ3_S d (2s + 1), IQ4_XS d (s - 32),
// IQ4_NL and Q2_0 d (dequantize_row_* in ggml-quants.c, mmq-load-tiles.cuh).
//
// The load stage.  Per 64 values of K (a stage), a thread decodes one 32-value sub-block of one of the work item's
// weight rows: its block bytes are read from the blob with 16-bit loads (the GGUF blocks are 2-byte aligned: 66 / 74 /
// 82 / 98 / 110 / 136 / 18 bytes) one stage ahead into registers (and two 256-value blocks ahead into L2), then turned
// into 32 int8 and the sub-block's scales in shared memory, double-buffered.  The codebooks live in shared memory (up
// to 8 KB, IQ2_S).  The activations arrive by cp.async, four stages deep, as in moe_fused.cu; the fragments come by
// ldmatrix.  The products are mma.sync m16n8k32 (m16n8k16 for the formats with a scale per 16 values); the epilogues
// (SwiGLU, H to int8 per 32 features; down into the per-slot rows) are moe_fused.cu's.
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include <cuda_runtime.h>              // rocmfp4.hpp's device helpers need the runtime's __forceinline__/__uint_as_float
#include "strata/kernels/rocmfp4.hpp"

#ifndef STRATA_ABL_CONV
#define STRATA_ABL_CONV 0
#endif
#ifndef STRATA_ABL_EXP
#define STRATA_ABL_EXP 0
#endif
#ifndef STRATA_ABL_GU1
#define STRATA_ABL_GU1 0
#endif
#ifndef STRATA_ABL_HS
#define STRATA_ABL_HS 0
#endif   // the ROCmFPX family's codebook and UE4M3 scale (the down experts)

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "ggml.h"

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace strata::prefill::fused {
namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "prefill fused experts (native): %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

constexpr int AB = 80;                  // activation bytes per 64 values: 64 codes, {d0, d1}, 8 unused
constexpr int MAGIC = 0x4B400000;       // the bits of 1.5 * 2^23
constexpr float MAGICF = 12582912.0f;
// 16 warps, each 64 weight rows x 16 routed rows; WW of them along the weight rows and 16 / WW along the routed rows: a
// work item is (WR = 64 WW weight rows) x (TR = 256 / WW routed rows of one expert) - 256 x 64 or 128 x 128, chosen
// per launch by the rows per expert (pick_ww)
constexpr int THREADS = 512;
constexpr int WLD = 80;                 // bytes per decoded weight row of a stage: 64 int8 + 16 (no bank conflicts)
__host__ __device__ constexpr int tile_rows(int ww) { return 256 / ww; }
__host__ __device__ constexpr int weight_rows(int ww) { return 64 * ww; }
#ifndef STRATA_EPILOGUE_ABLATION
#define STRATA_EPILOGUE_ABLATION 0
#endif
// (findings 8hf) Timing-only ablations of the two costs 8bx did not price.  The pure-MMA harness reaches its full
// 26.8 TMAC/s at FORTY blocks, so neither the grid nor waves_per_eu(1) is what holds this kernel at ~8 - the gap
// is the work around each WMMA, and 8bx already took the epilogue's 21.4%.  That leaves the per-K-stage
// __syncthreads() and the pass that decodes the pack's blocks into `wt`, and with no counters on this chip
// (8gx: PC sampling and SPM both unsupported) removal is the only way to price them.  Results are WRONG in both
// arms; they exist to be timed.  Compile-time (-D) rather than a runtime knob because std::getenv is not
// device-callable and these sit inside the kernel; `#if`, never `#ifdef` (8aw).
#ifndef STRATA_NAT_ABLATION_BARRIER
#define STRATA_NAT_ABLATION_BARRIER 0
#endif
#ifndef STRATA_NAT_ABLATION_DECODE
#define STRATA_NAT_ABLATION_DECODE 0
#endif
// (findings 8hg) and the last one: the A fragment's LDS read.  8hf's two ablations and 8bx's epilogue together
// price only ~26% of the gate/up phase, against 2,452 ms measured and ~480 ms of pure MMA at the measured 26.8
// TMAC/s - so the operands are where the rest is, and the A side comes from shared memory once per (stage, h, mt).
#ifndef STRATA_NAT_ABLATION_LDS_A
#define STRATA_NAT_ABLATION_LDS_A 0
#endif
// (findings 8hh) the B side: the activation fragment, read from global once per K-stage.
#ifndef STRATA_NAT_ABLATION_FETCH_B
#define STRATA_NAT_ABLATION_FETCH_B 0
#endif
#ifndef STRATA_EPILOGUE_REASSOC
#define STRATA_EPILOGUE_REASSOC 0
#endif
#ifndef STRATA_EPILOGUE_ABLATION_LOADS
#define STRATA_EPILOGUE_ABLATION_LOADS 0
#endif
constexpr int ASTAGES = 4;              // cp.async depth of the activations (64 values of K a stage)
constexpr int GU_ROWS_K = 2560, D_ROWS_K = 640;   // K of gate/up (n_embd) and of down (n_ff)

// the formats (ggml type ids)
constexpr int T_IQ2_XXS = GGML_TYPE_IQ2_XXS, T_IQ2_XS = GGML_TYPE_IQ2_XS, T_IQ2_S = GGML_TYPE_IQ2_S,
              T_IQ3_XXS = GGML_TYPE_IQ3_XXS, T_IQ3_S = GGML_TYPE_IQ3_S, T_IQ4_XS = GGML_TYPE_IQ4_XS,
              T_IQ4_NL = GGML_TYPE_IQ4_NL, T_Q2_0 = GGML_TYPE_Q2_0,
              // Aurora (opt-in, HIP gfx11 only): Unsloth UD-Q4_K_XL's experts - gate/up Q4_K (one layer Q5_K), down Q5_1
              // (five layers Q8_0).  Their weights are w = d_w q + m_w (a minimum), so a sub-block's dot is
              //   sum w x = d_x (d_w sum q a + m_w sum a):
              // the activation blocks carry sum a per 32 values in their eight spare bytes (quant_act_nat_kernel and
              // the H epilogue write it for every path; no other format reads it)
              T_Q4_K = GGML_TYPE_Q4_K, T_Q5_K = GGML_TYPE_Q5_K, T_Q5_1 = GGML_TYPE_Q5_1, T_Q8_0 = GGML_TYPE_Q8_0,
              // The ROCmFPX family's 4-bit down projections (STRATA_PF_FUSED_FPX=1; op from rocmfp4.hpp).  A
              // 32-value block with a UE4M3 scale, so it sits in the down slot exactly like IQ4_NL: the same
              // (2 s + uj) block addressing, only BS and the decode differ.
              T_Q4_0_ROCMFP4 = GGML_TYPE_Q4_0_ROCMFP4, T_Q4_0_ROCMFP4_FAST = GGML_TYPE_Q4_0_ROCMFP4_FAST,
              // The ROCmFPX 3-bit down projection (Q3_0_ROCMFPX, ggml 104).  ggml/rocmfpx/rocmfpx.h:
              //   block_rocmfp3 { uint8_t qs[12]; uint8_t e[2]; } = 14 bytes, 32 values.
              // qs is four groups of three bytes, each unpacking eight 3-bit codes LSB-first
              // (rocmfpx_fp3_unpack8: c0 = b0 & 7, c1 = b0 >> 3 & 7, c2 = (b0 >> 6 & 3) | (b1 & 1) << 2, c3 =
              // b1 >> 1 & 7, c4 = b1 >> 4 & 7, c5 = (b1 >> 7 & 1) | (b2 & 3) << 1, c6 = b2 >> 2 & 7, c7 = b2 >> 5
              // & 7).  A code's magnitude is mag[code & 3] = {0, 1, 2, 4} and bit 2 is the sign
              // (rocmfpx_decode_fp3_code), so the decoded values are int8 already; e[] holds two UE4M3 scales,
              // one per 16 values.  It is a 32-value block, so it addresses like IQ4_NL (d_pair).
              T_Q3_0_ROCMFPX = GGML_TYPE_Q3_0_ROCMFPX,
              // Q2_0_ROCMFPX (ggml 111): block_rocmfp2 { uint8_t qs[8]; uint8_t e[2]; } = 10 bytes, 32 values,
              // 2-bit codes LSB-first over {-4, -1, 1, 4}, two UE4M3 scales (one per 16 values).
              T_Q2_0_ROCMFPX = GGML_TYPE_Q2_0_ROCMFPX;
static_assert(sizeof(block_iq2_xxs) == 66 && sizeof(block_iq2_xs) == 74 && sizeof(block_iq2_s) == 82 &&
              sizeof(block_iq3_xxs) == 98 && sizeof(block_iq3_s) == 110 && sizeof(block_iq4_xs) == 136 &&
              sizeof(block_iq4_nl) == 18 && sizeof(block_q2_0) == 18 && sizeof(block_q4_K) == 144 &&
              sizeof(block_q5_K) == 176 && sizeof(block_q5_1) == 24 && sizeof(block_q8_0) == 34,
              "the block layouts this file decodes");

// block bytes, scale per 16 values, codebook bytes in shared memory
__host__ __device__ constexpr int block_bytes(int t) {
    return t == T_IQ2_XXS ? 66 : t == T_IQ2_XS ? 74 : t == T_IQ2_S ? 82 : t == T_IQ3_XXS ? 98 : t == T_IQ3_S ? 110
         : t == T_IQ4_XS ? 136 : t == T_Q4_K ? 144 : t == T_Q5_K ? 176 : t == T_Q5_1 ? 24 : t == T_Q8_0 ? 34
         : t == T_Q4_0_ROCMFP4_FAST ? 17 : t == T_Q3_0_ROCMFPX ? 14 : t == T_Q2_0_ROCMFPX ? 10 : 18;
}
// the formats with a minimum (w = d q + m), and the raw words a sub-block's load stage holds
__host__ __device__ constexpr bool has_min(int t) { return t == T_Q4_K || t == T_Q5_K || t == T_Q5_1; }
__host__ __device__ constexpr int raw_words(int t) {
    return t == T_Q4_K ? 10 : t == T_Q5_K ? 18 : t == T_Q5_1 ? 6 : t == T_Q8_0 ? 9
         : t == T_Q3_0_ROCMFPX ? 4 : t == T_Q2_0_ROCMFPX ? 3 : 5;
}
// the formats whose down rows carry a sub-block per thread pair (2 s + uj), like IQ4_NL's 32-value blocks
__host__ __device__ constexpr bool d_pair(int t) {
    return t == T_IQ4_NL || t == T_Q5_1 || t == T_Q8_0 || t == T_Q4_0_ROCMFP4 || t == T_Q4_0_ROCMFP4_FAST ||
           t == T_Q3_0_ROCMFPX || t == T_Q2_0_ROCMFPX;
}
// the formats with a scale per 16 values (the two halves of a 32-value sub-block each get their own):
// IQ2_XS / IQ2_S encode that as a 4-bit field, Q3_0_ROCMFPX as two UE4M3 bytes.
__host__ __device__ constexpr bool per16(int t) { return t == T_IQ2_XS || t == T_IQ2_S ||
                                                    t == T_Q3_0_ROCMFPX || t == T_Q2_0_ROCMFPX; }
__host__ __device__ constexpr int grid_bytes(int t) {
    return t == T_IQ2_XXS ? 256 * 8 : t == T_IQ2_XS ? 512 * 8 : t == T_IQ2_S ? 1024 * 8 : t == T_IQ3_XXS ? 256 * 4
         : t == T_IQ3_S ? 512 * 4 : 0;
}
__host__ __device__ constexpr size_t smem_bytes(int t, int ww) {
    return (size_t) 2 * weight_rows(ww) * (WLD + 16) + (size_t) ASTAGES * tile_rows(ww) * AB +
           (size_t) tile_rows(ww) * 4 + grid_bytes(t);
}

// moe_fused.cu's grouping tables (the same layout: fused::group writes them)
struct Tables {
    int32_t *cnt, *off, *fill, *ts;
    int2* tiles;
};
size_t tiles_at(int n_expert) { return ((size_t) (4 * n_expert + 2) * 4 + 15) / 16 * 16; }
Tables tables(void* scratch, int n_expert) {
    int32_t* p = (int32_t*) scratch;
    return {p, p + n_expert, p + 2 * n_expert + 1, p + 3 * n_expert + 1,
            (int2*) ((uint8_t*) scratch + tiles_at(n_expert))};
}

// ---- activations in natural order: one warp per 64 values
// ---- findings 8p, the B side: the same activations as dequantised fp16 ---------------------------------
//
// 8eb established that folding the scales into the fragment is numerically acceptable (2.8e-4 worst) and 8ec
// that the loop it enables is 1.34-1.50x with the WMMA counts matched.  This is the piece the experts would
// read: `quant_act_nat_kernel`'s codes are `__float2int_rn(v * 127/a)`, so the value they stand for is
// `code * (a/127)` - and a buffer of exactly those, as halves, makes the B fragment self-describing.
//
// It is the int8 path's arithmetic, not a new one: with `w = s0*q + s1` on the weight side, an fp16 MMA over
// `w * (code * a/127)` sums to `s0*(a/127)*sum(q*code) + s1*(a/127)*sum(code)` - the int8 path's
// `w0*dot + w1*bsum` with w0 and w1 folded into the two operands.  Same structure, no epilogue.
//
// The stride is 128 bytes for 64 values (64 halves), against AB = 80 for the codes: 1.6x the activation
// memory, 21M values at this prompt's length.
constexpr int AB16 = 128;                 // dequantised fp16 activation bytes per 64 values

__global__ void quant_act_nat_f16_kernel(const float* __restrict__ x, int64_t nblk, _Float16* __restrict__ xa) {
    const int64_t w = (int64_t) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (w >= nblk) return;
    const float v0 = x[w * 64 + lane], v1 = x[w * 64 + 32 + lane];
    float a0 = fabsf(v0), a1 = fabsf(v1);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
        a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
    }
    // the same codes quant_act_nat_kernel makes, then the value each stands for
    const int c0 = a0 > 0.0f ? __float2int_rn(v0 * (127.0f / a0)) : 0;
    const int c1 = a1 > 0.0f ? __float2int_rn(v1 * (127.0f / a1)) : 0;
    const float d0 = a0 / 127.0f, d1 = a1 / 127.0f;
    _Float16* out = xa + w * (AB16 / 2);
    out[lane] = (_Float16) ((float) c0 * d0);
    out[32 + lane] = (_Float16) ((float) c1 * d1);
}

__global__ void quant_act_nat_kernel(const float* __restrict__ x, int64_t nblk, uint8_t* __restrict__ xa) {
    const int64_t w = (int64_t) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (w >= nblk) return;
    const float v0 = x[w * 64 + lane], v1 = x[w * 64 + 32 + lane];
    float a0 = fabsf(v0), a1 = fabsf(v1);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
        a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
    }
    uint8_t* out = xa + w * AB;
    const int c0 = a0 > 0.0f ? __float2int_rn(v0 * (127.0f / a0)) : 0, c1 = a1 > 0.0f ? __float2int_rn(v1 * (127.0f / a1)) : 0;
    out[lane] = (uint8_t) (int8_t) c0;
    out[32 + lane] = (uint8_t) (int8_t) c1;
    int s0 = c0, s1 = c1;   // the codes' sums per 32 values (the formats with a minimum read them)
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, o);
        s1 += __shfl_xor_sync(0xffffffffu, s1, o);
    }
    if (lane == 0) *(float4*) (out + 64) = make_float4(a0 / 127.0f, a1 / 127.0f, (float) s0, (float) s1);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                 "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
// d = MAGIC + A (16 x 32 s8, row) * B (32 x 8 s8, col): the int32 dot with the magic bias already added (the C
// operand), so as_float(d) - 1.5 * 2^23 is the dot as a float
__device__ __forceinline__ void mma32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(MAGIC));
}
// the same at m16n8k16 (A 16 x 16, B 16 x 8)
__device__ __forceinline__ void mma16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(MAGIC));
}
__device__ __forceinline__ float dotf(int d) { return __int_as_float(d) - MAGICF; }
// four 8 x 16-byte matrices, row addresses from lanes 0-7, 8-15, 16-23, 24-31: lane (g, t) gets bytes 4t..4t+3 of row g
// of each - an mma fragment
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p))
                 : "memory");
}

#endif
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800) || defined(__HIPCC__)
#if defined(__HIPCC__)
__device__ __forceinline__ float dotf(int d) { return __int_as_float(d) - MAGICF; }
#endif
// ---- the load stage: a 32-value sub-block's bytes into registers, then int8 and scales
__device__ __forceinline__ uint32_t ld16(const uint8_t* p) { return *(const uint16_t*) p; }
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return ld16(p) | (ld16(p + 2) << 16); }
__device__ __forceinline__ float half_at(uint32_t w) { return __half2float(__ushort_as_half((unsigned short) w)); }
// llama.cpp's sign unpacking: 7 bits of signs, the 8th their parity (bit 7 of v may be anything)
__device__ __forceinline__ uint32_t unpack_ksigns(uint32_t v) {
    v &= 0xFF;
    const uint32_t p = __popc(v) & 1;
    return (v ^ p << 7) * 0x01010101u;
}
// 8 bytes of a codebook entry with the sign byte `s` (broadcast) applied: bits 0-3 to .x, 4-7 to .y
__device__ __forceinline__ void signed8(uint32_t gx, uint32_t gy, uint32_t s, uint32_t& qx, uint32_t& qy) {
    const uint32_t m0 = __vcmpne4(s & 0x08040201u, 0), m1 = __vcmpne4(s & 0x80402010u, 0);
    qx = __vsub4(gx ^ m0, m0);
    qy = __vsub4(gy ^ m1, m1);
}
#if defined(__HIPCC__)
// gfx11 (Aurora): the signs from a shared-memory table instead of the compare / subtract emulation.  An entry (one per
// sign byte b; for the 7-bit sign formats per 7 bits, the parity bit folded in) is {m0, c0, m1, c1}: m = 0xFF in the
// bytes whose sign bit is set (bits 0-3 for .x, 4-7 for .y), c = m & 0x01010101.  q = (g ^ m) + c is -g where the sign
// is set - the two's complement, byte-wise - and g elsewhere; no byte carries into the next, because no codebook entry
// has a zero byte (256 - g with g in 1..127; the grids' bytes are 1..62), so it is the bytes signed8 gives.
__device__ __forceinline__ void signed8t(uint32_t gx, uint32_t gy, const uint4 sg, uint32_t& qx, uint32_t& qy) {
    qx = (gx ^ sg.x) + sg.y;
    qy = (gy ^ sg.z) + sg.w;
}
__host__ __device__ constexpr int sign_entries(int t) { return t == T_IQ2_S || t == T_IQ3_S ? 256 : 128; }
__device__ __forceinline__ uint4 sign_entry(int i, bool parity) {
    uint32_t b = (uint32_t) i;
    if (parity) b ^= (__popc(b) & 1) << 7;
    const uint32_t m0 = __vcmpne4(((b & 15) * 0x01010101u) & 0x08040201u, 0),
                   m1 = __vcmpne4(((b >> 4) * 0x01010101u) & 0x08040201u, 0);
    return make_uint4(m0, m0 & 0x01010101u, m1, m1 & 0x01010101u);
}
#endif
// 8 nibbles of q4 through a 16-entry int8 table (4 words): the low nibbles' values in .x, the high ones' in .y
// W (X5): direct-selector form on gfx: p = low 3 bits of each nibble picks within the table half, bit 3 picks the half;
// exhaustively bit-exact over all 2^32 inputs (X5). Disable with -DSTRATA_W_NO_T16.
#if defined(__HIPCC__) && !defined(STRATA_W_NO_T16)
__device__ __forceinline__ uint32_t table16_one(uint32_t x, const uint32_t (&t)[4]) {
    const uint32_t p = x & 0x07070707u;
    const uint32_t a = __builtin_amdgcn_perm(t[1], t[0], p), b = __builtin_amdgcn_perm(t[3], t[2], p);
    return __builtin_amdgcn_perm(b, a, ((x >> 1) & 0x04040404u) | 0x03020100u);
}
__device__ __forceinline__ void table16(uint32_t q4, const uint32_t (&t)[4], uint32_t& lo, uint32_t& hi) {
    lo = table16_one(q4, t);
    hi = table16_one(q4 >> 4, t);
}
#else
__device__ __forceinline__ void table16(uint32_t q4, const uint32_t (&t)[4], uint32_t& lo, uint32_t& hi) {
    uint32_t tmp[2];
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t sh = 16 * i;
        const uint32_t l = __byte_perm(t[0], t[1], q4 >> sh), h = __byte_perm(t[2], t[3], q4 >> sh);
        tmp[i] = __byte_perm(l, h, sel >> sh);
    }
    lo = __byte_perm(tmp[0], tmp[1], 0x6420);
    hi = __byte_perm(tmp[0], tmp[1], 0x7531);
}
#endif

// Raw bytes of sub-block `ib` of the block at `bp` (IQ: the 256-value super-block, ib 0..7; Q2_0: the 64-value block,
// ib 0..1; IQ4_NL: the 32-value block).
// 32 bits at a 2-byte aligned address (one load when it is 4-byte aligned)
__device__ __forceinline__ uint32_t ld32a(const uint8_t* p) {
    return ((uintptr_t) p & 3) == 0 ? *(const uint32_t*) p : ld32(p);
}
template <int T, int NW> __device__ __forceinline__ void load_unit(const uint8_t* bp, int ib, uint32_t (&w)[NW]) {
    static_assert(NW >= raw_words(T), "raw words");
    if constexpr (T == T_IQ2_XXS) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld16(bp);
    } else if constexpr (T == T_IQ2_XS) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld16(bp) | ((uint32_t) bp[66 + ib] << 16);
    } else if constexpr (T == T_IQ2_S) {
        w[0] = ld32(bp + 2 + 4 * ib); w[1] = ld32(bp + 34 + 4 * ib);
        w[2] = ld16(bp) | ((uint32_t) bp[66 + ib] << 16) | ((uint32_t) bp[74 + ib] << 24);
    } else if constexpr (T == T_IQ3_XXS) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld32(bp + 66 + 4 * ib); w[3] = ld16(bp);
    } else if constexpr (T == T_IQ3_S) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld32(bp + 74 + 4 * ib);
        w[3] = ld16(bp) | ((uint32_t) bp[66 + ib] << 16) | ((uint32_t) ((bp[106 + ib / 2] >> (4 * (ib & 1))) & 15) << 24);
    } else if constexpr (T == T_IQ4_XS) {
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = ld32(bp + 8 + 16 * ib + 4 * k);
        const uint32_t ls = ((bp[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (((ld16(bp + 2) >> (2 * ib)) & 3) << 4);
        w[4] = ld16(bp) | (ls << 16);
    } else if constexpr (T == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = ld32(bp + 2 + 4 * k);
        w[4] = ld16(bp);
    } else if constexpr (T == T_Q4_0_ROCMFP4 || T == T_Q4_0_ROCMFP4_FAST) {
        // qs[16] then the scale byte(s): one UE4M3 for the whole block (FAST) or one per 16 values.
        // Q4_0_ROCMFP4_FAST's block is 17 bytes, so its sub-blocks land on ODD addresses - the byte-wise load
        // is required here, ld16() dereferences a uint16_t and every other format's BS is even.
#pragma unroll
        for (int k = 0; k < 4; ++k)
            w[k] = (uint32_t) bp[4 * k] | ((uint32_t) bp[4 * k + 1] << 8) |
                   ((uint32_t) bp[4 * k + 2] << 16) | ((uint32_t) bp[4 * k + 3] << 24);
        w[4] = (uint32_t) bp[16] | ((uint32_t) bp[(T == T_Q4_0_ROCMFP4_FAST ? 16 : 17)] << 8);
    } else if constexpr (T == T_Q3_0_ROCMFPX) {
        // qs[12] = four 3-byte groups, then the two UE4M3 scale bytes (a 2-byte load: 14 is not a multiple of 4).
        w[0] = ld32(bp); w[1] = ld32(bp + 4); w[2] = ld32(bp + 8); w[3] = ld16(bp + 12);
    } else if constexpr (T == T_Q2_0_ROCMFPX) {
        w[0] = ld32(bp); w[1] = ld32(bp + 4); w[2] = ld16(bp + 8);   // qs[8] then the two UE4M3 scales
    } else if constexpr (T == T_Q4_K || T == T_Q5_K) {
        // qs: 32 bytes of the sub-block pair (ib / 2), the nibble chosen in convert; w[8] = d | dmin << 16; w[9]: the
        // scale/min bytes (get_scale_min_k4's: ib < 4: sc[ib], sc[ib + 4]; else sc[ib + 4], sc[ib - 4], sc[ib]), ib << 24
        constexpr int QS = T == T_Q4_K ? 16 : 48;
        const uint8_t* q = bp + QS + 32 * (ib >> 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = ld32a(q + 4 * k);
        w[8] = ld32a(bp);
        const uint8_t* sc = bp + 4;
        w[9] = ib < 4 ? (uint32_t) sc[ib] | ((uint32_t) sc[ib + 4] << 8)
                      : (uint32_t) sc[ib + 4] | ((uint32_t) sc[ib - 4] << 8) | ((uint32_t) sc[ib] << 16);
        w[9] |= (uint32_t) ib << 24;
        if constexpr (T == T_Q5_K) {
#pragma unroll
            for (int k = 0; k < 8; ++k) w[10 + k] = ld32a(bp + 16 + 4 * k);   // qh
        }
    } else if constexpr (T == T_Q5_1) {   // d, m, qh, qs[16]
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = ld32a(bp + 8 + 4 * k);
        w[4] = ld32a(bp + 4);
        w[5] = ld32a(bp);
    } else if constexpr (T == T_Q8_0) {   // d, qs[32]
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = ld32(bp + 2 + 4 * k);
        w[8] = ld16(bp);
    } else {   // Q2_0
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld16(bp);
    }
}

// Twelve bits of the 3-bit stream (four codes) -> the four int8 values, precomputed.  The 24-bit group is two of
// these, so a group is two loads instead of ~20 shift/mask/select steps, and a block eight loads against 8 DP4A.
__device__ const uint32_t g_fp3_nib4_tab_pf[4096] = {
0x00000000u, 0x00000001u, 0x00000002u, 0x00000004u, 0x00000000u, 0x000000ffu, 0x000000feu, 0x000000fcu,
0x00000100u, 0x00000101u, 0x00000102u, 0x00000104u, 0x00000100u, 0x000001ffu, 0x000001feu, 0x000001fcu,
0x00000200u, 0x00000201u, 0x00000202u, 0x00000204u, 0x00000200u, 0x000002ffu, 0x000002feu, 0x000002fcu,
0x00000400u, 0x00000401u, 0x00000402u, 0x00000404u, 0x00000400u, 0x000004ffu, 0x000004feu, 0x000004fcu,
0x00000000u, 0x00000001u, 0x00000002u, 0x00000004u, 0x00000000u, 0x000000ffu, 0x000000feu, 0x000000fcu,
0x0000ff00u, 0x0000ff01u, 0x0000ff02u, 0x0000ff04u, 0x0000ff00u, 0x0000ffffu, 0x0000fffeu, 0x0000fffcu,
0x0000fe00u, 0x0000fe01u, 0x0000fe02u, 0x0000fe04u, 0x0000fe00u, 0x0000feffu, 0x0000fefeu, 0x0000fefcu,
0x0000fc00u, 0x0000fc01u, 0x0000fc02u, 0x0000fc04u, 0x0000fc00u, 0x0000fcffu, 0x0000fcfeu, 0x0000fcfcu,
0x00010000u, 0x00010001u, 0x00010002u, 0x00010004u, 0x00010000u, 0x000100ffu, 0x000100feu, 0x000100fcu,
0x00010100u, 0x00010101u, 0x00010102u, 0x00010104u, 0x00010100u, 0x000101ffu, 0x000101feu, 0x000101fcu,
0x00010200u, 0x00010201u, 0x00010202u, 0x00010204u, 0x00010200u, 0x000102ffu, 0x000102feu, 0x000102fcu,
0x00010400u, 0x00010401u, 0x00010402u, 0x00010404u, 0x00010400u, 0x000104ffu, 0x000104feu, 0x000104fcu,
0x00010000u, 0x00010001u, 0x00010002u, 0x00010004u, 0x00010000u, 0x000100ffu, 0x000100feu, 0x000100fcu,
0x0001ff00u, 0x0001ff01u, 0x0001ff02u, 0x0001ff04u, 0x0001ff00u, 0x0001ffffu, 0x0001fffeu, 0x0001fffcu,
0x0001fe00u, 0x0001fe01u, 0x0001fe02u, 0x0001fe04u, 0x0001fe00u, 0x0001feffu, 0x0001fefeu, 0x0001fefcu,
0x0001fc00u, 0x0001fc01u, 0x0001fc02u, 0x0001fc04u, 0x0001fc00u, 0x0001fcffu, 0x0001fcfeu, 0x0001fcfcu,
0x00020000u, 0x00020001u, 0x00020002u, 0x00020004u, 0x00020000u, 0x000200ffu, 0x000200feu, 0x000200fcu,
0x00020100u, 0x00020101u, 0x00020102u, 0x00020104u, 0x00020100u, 0x000201ffu, 0x000201feu, 0x000201fcu,
0x00020200u, 0x00020201u, 0x00020202u, 0x00020204u, 0x00020200u, 0x000202ffu, 0x000202feu, 0x000202fcu,
0x00020400u, 0x00020401u, 0x00020402u, 0x00020404u, 0x00020400u, 0x000204ffu, 0x000204feu, 0x000204fcu,
0x00020000u, 0x00020001u, 0x00020002u, 0x00020004u, 0x00020000u, 0x000200ffu, 0x000200feu, 0x000200fcu,
0x0002ff00u, 0x0002ff01u, 0x0002ff02u, 0x0002ff04u, 0x0002ff00u, 0x0002ffffu, 0x0002fffeu, 0x0002fffcu,
0x0002fe00u, 0x0002fe01u, 0x0002fe02u, 0x0002fe04u, 0x0002fe00u, 0x0002feffu, 0x0002fefeu, 0x0002fefcu,
0x0002fc00u, 0x0002fc01u, 0x0002fc02u, 0x0002fc04u, 0x0002fc00u, 0x0002fcffu, 0x0002fcfeu, 0x0002fcfcu,
0x00040000u, 0x00040001u, 0x00040002u, 0x00040004u, 0x00040000u, 0x000400ffu, 0x000400feu, 0x000400fcu,
0x00040100u, 0x00040101u, 0x00040102u, 0x00040104u, 0x00040100u, 0x000401ffu, 0x000401feu, 0x000401fcu,
0x00040200u, 0x00040201u, 0x00040202u, 0x00040204u, 0x00040200u, 0x000402ffu, 0x000402feu, 0x000402fcu,
0x00040400u, 0x00040401u, 0x00040402u, 0x00040404u, 0x00040400u, 0x000404ffu, 0x000404feu, 0x000404fcu,
0x00040000u, 0x00040001u, 0x00040002u, 0x00040004u, 0x00040000u, 0x000400ffu, 0x000400feu, 0x000400fcu,
0x0004ff00u, 0x0004ff01u, 0x0004ff02u, 0x0004ff04u, 0x0004ff00u, 0x0004ffffu, 0x0004fffeu, 0x0004fffcu,
0x0004fe00u, 0x0004fe01u, 0x0004fe02u, 0x0004fe04u, 0x0004fe00u, 0x0004feffu, 0x0004fefeu, 0x0004fefcu,
0x0004fc00u, 0x0004fc01u, 0x0004fc02u, 0x0004fc04u, 0x0004fc00u, 0x0004fcffu, 0x0004fcfeu, 0x0004fcfcu,
0x00000000u, 0x00000001u, 0x00000002u, 0x00000004u, 0x00000000u, 0x000000ffu, 0x000000feu, 0x000000fcu,
0x00000100u, 0x00000101u, 0x00000102u, 0x00000104u, 0x00000100u, 0x000001ffu, 0x000001feu, 0x000001fcu,
0x00000200u, 0x00000201u, 0x00000202u, 0x00000204u, 0x00000200u, 0x000002ffu, 0x000002feu, 0x000002fcu,
0x00000400u, 0x00000401u, 0x00000402u, 0x00000404u, 0x00000400u, 0x000004ffu, 0x000004feu, 0x000004fcu,
0x00000000u, 0x00000001u, 0x00000002u, 0x00000004u, 0x00000000u, 0x000000ffu, 0x000000feu, 0x000000fcu,
0x0000ff00u, 0x0000ff01u, 0x0000ff02u, 0x0000ff04u, 0x0000ff00u, 0x0000ffffu, 0x0000fffeu, 0x0000fffcu,
0x0000fe00u, 0x0000fe01u, 0x0000fe02u, 0x0000fe04u, 0x0000fe00u, 0x0000feffu, 0x0000fefeu, 0x0000fefcu,
0x0000fc00u, 0x0000fc01u, 0x0000fc02u, 0x0000fc04u, 0x0000fc00u, 0x0000fcffu, 0x0000fcfeu, 0x0000fcfcu,
0x00ff0000u, 0x00ff0001u, 0x00ff0002u, 0x00ff0004u, 0x00ff0000u, 0x00ff00ffu, 0x00ff00feu, 0x00ff00fcu,
0x00ff0100u, 0x00ff0101u, 0x00ff0102u, 0x00ff0104u, 0x00ff0100u, 0x00ff01ffu, 0x00ff01feu, 0x00ff01fcu,
0x00ff0200u, 0x00ff0201u, 0x00ff0202u, 0x00ff0204u, 0x00ff0200u, 0x00ff02ffu, 0x00ff02feu, 0x00ff02fcu,
0x00ff0400u, 0x00ff0401u, 0x00ff0402u, 0x00ff0404u, 0x00ff0400u, 0x00ff04ffu, 0x00ff04feu, 0x00ff04fcu,
0x00ff0000u, 0x00ff0001u, 0x00ff0002u, 0x00ff0004u, 0x00ff0000u, 0x00ff00ffu, 0x00ff00feu, 0x00ff00fcu,
0x00ffff00u, 0x00ffff01u, 0x00ffff02u, 0x00ffff04u, 0x00ffff00u, 0x00ffffffu, 0x00fffffeu, 0x00fffffcu,
0x00fffe00u, 0x00fffe01u, 0x00fffe02u, 0x00fffe04u, 0x00fffe00u, 0x00fffeffu, 0x00fffefeu, 0x00fffefcu,
0x00fffc00u, 0x00fffc01u, 0x00fffc02u, 0x00fffc04u, 0x00fffc00u, 0x00fffcffu, 0x00fffcfeu, 0x00fffcfcu,
0x00fe0000u, 0x00fe0001u, 0x00fe0002u, 0x00fe0004u, 0x00fe0000u, 0x00fe00ffu, 0x00fe00feu, 0x00fe00fcu,
0x00fe0100u, 0x00fe0101u, 0x00fe0102u, 0x00fe0104u, 0x00fe0100u, 0x00fe01ffu, 0x00fe01feu, 0x00fe01fcu,
0x00fe0200u, 0x00fe0201u, 0x00fe0202u, 0x00fe0204u, 0x00fe0200u, 0x00fe02ffu, 0x00fe02feu, 0x00fe02fcu,
0x00fe0400u, 0x00fe0401u, 0x00fe0402u, 0x00fe0404u, 0x00fe0400u, 0x00fe04ffu, 0x00fe04feu, 0x00fe04fcu,
0x00fe0000u, 0x00fe0001u, 0x00fe0002u, 0x00fe0004u, 0x00fe0000u, 0x00fe00ffu, 0x00fe00feu, 0x00fe00fcu,
0x00feff00u, 0x00feff01u, 0x00feff02u, 0x00feff04u, 0x00feff00u, 0x00feffffu, 0x00fefffeu, 0x00fefffcu,
0x00fefe00u, 0x00fefe01u, 0x00fefe02u, 0x00fefe04u, 0x00fefe00u, 0x00fefeffu, 0x00fefefeu, 0x00fefefcu,
0x00fefc00u, 0x00fefc01u, 0x00fefc02u, 0x00fefc04u, 0x00fefc00u, 0x00fefcffu, 0x00fefcfeu, 0x00fefcfcu,
0x00fc0000u, 0x00fc0001u, 0x00fc0002u, 0x00fc0004u, 0x00fc0000u, 0x00fc00ffu, 0x00fc00feu, 0x00fc00fcu,
0x00fc0100u, 0x00fc0101u, 0x00fc0102u, 0x00fc0104u, 0x00fc0100u, 0x00fc01ffu, 0x00fc01feu, 0x00fc01fcu,
0x00fc0200u, 0x00fc0201u, 0x00fc0202u, 0x00fc0204u, 0x00fc0200u, 0x00fc02ffu, 0x00fc02feu, 0x00fc02fcu,
0x00fc0400u, 0x00fc0401u, 0x00fc0402u, 0x00fc0404u, 0x00fc0400u, 0x00fc04ffu, 0x00fc04feu, 0x00fc04fcu,
0x00fc0000u, 0x00fc0001u, 0x00fc0002u, 0x00fc0004u, 0x00fc0000u, 0x00fc00ffu, 0x00fc00feu, 0x00fc00fcu,
0x00fcff00u, 0x00fcff01u, 0x00fcff02u, 0x00fcff04u, 0x00fcff00u, 0x00fcffffu, 0x00fcfffeu, 0x00fcfffcu,
0x00fcfe00u, 0x00fcfe01u, 0x00fcfe02u, 0x00fcfe04u, 0x00fcfe00u, 0x00fcfeffu, 0x00fcfefeu, 0x00fcfefcu,
0x00fcfc00u, 0x00fcfc01u, 0x00fcfc02u, 0x00fcfc04u, 0x00fcfc00u, 0x00fcfcffu, 0x00fcfcfeu, 0x00fcfcfcu,
0x01000000u, 0x01000001u, 0x01000002u, 0x01000004u, 0x01000000u, 0x010000ffu, 0x010000feu, 0x010000fcu,
0x01000100u, 0x01000101u, 0x01000102u, 0x01000104u, 0x01000100u, 0x010001ffu, 0x010001feu, 0x010001fcu,
0x01000200u, 0x01000201u, 0x01000202u, 0x01000204u, 0x01000200u, 0x010002ffu, 0x010002feu, 0x010002fcu,
0x01000400u, 0x01000401u, 0x01000402u, 0x01000404u, 0x01000400u, 0x010004ffu, 0x010004feu, 0x010004fcu,
0x01000000u, 0x01000001u, 0x01000002u, 0x01000004u, 0x01000000u, 0x010000ffu, 0x010000feu, 0x010000fcu,
0x0100ff00u, 0x0100ff01u, 0x0100ff02u, 0x0100ff04u, 0x0100ff00u, 0x0100ffffu, 0x0100fffeu, 0x0100fffcu,
0x0100fe00u, 0x0100fe01u, 0x0100fe02u, 0x0100fe04u, 0x0100fe00u, 0x0100feffu, 0x0100fefeu, 0x0100fefcu,
0x0100fc00u, 0x0100fc01u, 0x0100fc02u, 0x0100fc04u, 0x0100fc00u, 0x0100fcffu, 0x0100fcfeu, 0x0100fcfcu,
0x01010000u, 0x01010001u, 0x01010002u, 0x01010004u, 0x01010000u, 0x010100ffu, 0x010100feu, 0x010100fcu,
0x01010100u, 0x01010101u, 0x01010102u, 0x01010104u, 0x01010100u, 0x010101ffu, 0x010101feu, 0x010101fcu,
0x01010200u, 0x01010201u, 0x01010202u, 0x01010204u, 0x01010200u, 0x010102ffu, 0x010102feu, 0x010102fcu,
0x01010400u, 0x01010401u, 0x01010402u, 0x01010404u, 0x01010400u, 0x010104ffu, 0x010104feu, 0x010104fcu,
0x01010000u, 0x01010001u, 0x01010002u, 0x01010004u, 0x01010000u, 0x010100ffu, 0x010100feu, 0x010100fcu,
0x0101ff00u, 0x0101ff01u, 0x0101ff02u, 0x0101ff04u, 0x0101ff00u, 0x0101ffffu, 0x0101fffeu, 0x0101fffcu,
0x0101fe00u, 0x0101fe01u, 0x0101fe02u, 0x0101fe04u, 0x0101fe00u, 0x0101feffu, 0x0101fefeu, 0x0101fefcu,
0x0101fc00u, 0x0101fc01u, 0x0101fc02u, 0x0101fc04u, 0x0101fc00u, 0x0101fcffu, 0x0101fcfeu, 0x0101fcfcu,
0x01020000u, 0x01020001u, 0x01020002u, 0x01020004u, 0x01020000u, 0x010200ffu, 0x010200feu, 0x010200fcu,
0x01020100u, 0x01020101u, 0x01020102u, 0x01020104u, 0x01020100u, 0x010201ffu, 0x010201feu, 0x010201fcu,
0x01020200u, 0x01020201u, 0x01020202u, 0x01020204u, 0x01020200u, 0x010202ffu, 0x010202feu, 0x010202fcu,
0x01020400u, 0x01020401u, 0x01020402u, 0x01020404u, 0x01020400u, 0x010204ffu, 0x010204feu, 0x010204fcu,
0x01020000u, 0x01020001u, 0x01020002u, 0x01020004u, 0x01020000u, 0x010200ffu, 0x010200feu, 0x010200fcu,
0x0102ff00u, 0x0102ff01u, 0x0102ff02u, 0x0102ff04u, 0x0102ff00u, 0x0102ffffu, 0x0102fffeu, 0x0102fffcu,
0x0102fe00u, 0x0102fe01u, 0x0102fe02u, 0x0102fe04u, 0x0102fe00u, 0x0102feffu, 0x0102fefeu, 0x0102fefcu,
0x0102fc00u, 0x0102fc01u, 0x0102fc02u, 0x0102fc04u, 0x0102fc00u, 0x0102fcffu, 0x0102fcfeu, 0x0102fcfcu,
0x01040000u, 0x01040001u, 0x01040002u, 0x01040004u, 0x01040000u, 0x010400ffu, 0x010400feu, 0x010400fcu,
0x01040100u, 0x01040101u, 0x01040102u, 0x01040104u, 0x01040100u, 0x010401ffu, 0x010401feu, 0x010401fcu,
0x01040200u, 0x01040201u, 0x01040202u, 0x01040204u, 0x01040200u, 0x010402ffu, 0x010402feu, 0x010402fcu,
0x01040400u, 0x01040401u, 0x01040402u, 0x01040404u, 0x01040400u, 0x010404ffu, 0x010404feu, 0x010404fcu,
0x01040000u, 0x01040001u, 0x01040002u, 0x01040004u, 0x01040000u, 0x010400ffu, 0x010400feu, 0x010400fcu,
0x0104ff00u, 0x0104ff01u, 0x0104ff02u, 0x0104ff04u, 0x0104ff00u, 0x0104ffffu, 0x0104fffeu, 0x0104fffcu,
0x0104fe00u, 0x0104fe01u, 0x0104fe02u, 0x0104fe04u, 0x0104fe00u, 0x0104feffu, 0x0104fefeu, 0x0104fefcu,
0x0104fc00u, 0x0104fc01u, 0x0104fc02u, 0x0104fc04u, 0x0104fc00u, 0x0104fcffu, 0x0104fcfeu, 0x0104fcfcu,
0x01000000u, 0x01000001u, 0x01000002u, 0x01000004u, 0x01000000u, 0x010000ffu, 0x010000feu, 0x010000fcu,
0x01000100u, 0x01000101u, 0x01000102u, 0x01000104u, 0x01000100u, 0x010001ffu, 0x010001feu, 0x010001fcu,
0x01000200u, 0x01000201u, 0x01000202u, 0x01000204u, 0x01000200u, 0x010002ffu, 0x010002feu, 0x010002fcu,
0x01000400u, 0x01000401u, 0x01000402u, 0x01000404u, 0x01000400u, 0x010004ffu, 0x010004feu, 0x010004fcu,
0x01000000u, 0x01000001u, 0x01000002u, 0x01000004u, 0x01000000u, 0x010000ffu, 0x010000feu, 0x010000fcu,
0x0100ff00u, 0x0100ff01u, 0x0100ff02u, 0x0100ff04u, 0x0100ff00u, 0x0100ffffu, 0x0100fffeu, 0x0100fffcu,
0x0100fe00u, 0x0100fe01u, 0x0100fe02u, 0x0100fe04u, 0x0100fe00u, 0x0100feffu, 0x0100fefeu, 0x0100fefcu,
0x0100fc00u, 0x0100fc01u, 0x0100fc02u, 0x0100fc04u, 0x0100fc00u, 0x0100fcffu, 0x0100fcfeu, 0x0100fcfcu,
0x01ff0000u, 0x01ff0001u, 0x01ff0002u, 0x01ff0004u, 0x01ff0000u, 0x01ff00ffu, 0x01ff00feu, 0x01ff00fcu,
0x01ff0100u, 0x01ff0101u, 0x01ff0102u, 0x01ff0104u, 0x01ff0100u, 0x01ff01ffu, 0x01ff01feu, 0x01ff01fcu,
0x01ff0200u, 0x01ff0201u, 0x01ff0202u, 0x01ff0204u, 0x01ff0200u, 0x01ff02ffu, 0x01ff02feu, 0x01ff02fcu,
0x01ff0400u, 0x01ff0401u, 0x01ff0402u, 0x01ff0404u, 0x01ff0400u, 0x01ff04ffu, 0x01ff04feu, 0x01ff04fcu,
0x01ff0000u, 0x01ff0001u, 0x01ff0002u, 0x01ff0004u, 0x01ff0000u, 0x01ff00ffu, 0x01ff00feu, 0x01ff00fcu,
0x01ffff00u, 0x01ffff01u, 0x01ffff02u, 0x01ffff04u, 0x01ffff00u, 0x01ffffffu, 0x01fffffeu, 0x01fffffcu,
0x01fffe00u, 0x01fffe01u, 0x01fffe02u, 0x01fffe04u, 0x01fffe00u, 0x01fffeffu, 0x01fffefeu, 0x01fffefcu,
0x01fffc00u, 0x01fffc01u, 0x01fffc02u, 0x01fffc04u, 0x01fffc00u, 0x01fffcffu, 0x01fffcfeu, 0x01fffcfcu,
0x01fe0000u, 0x01fe0001u, 0x01fe0002u, 0x01fe0004u, 0x01fe0000u, 0x01fe00ffu, 0x01fe00feu, 0x01fe00fcu,
0x01fe0100u, 0x01fe0101u, 0x01fe0102u, 0x01fe0104u, 0x01fe0100u, 0x01fe01ffu, 0x01fe01feu, 0x01fe01fcu,
0x01fe0200u, 0x01fe0201u, 0x01fe0202u, 0x01fe0204u, 0x01fe0200u, 0x01fe02ffu, 0x01fe02feu, 0x01fe02fcu,
0x01fe0400u, 0x01fe0401u, 0x01fe0402u, 0x01fe0404u, 0x01fe0400u, 0x01fe04ffu, 0x01fe04feu, 0x01fe04fcu,
0x01fe0000u, 0x01fe0001u, 0x01fe0002u, 0x01fe0004u, 0x01fe0000u, 0x01fe00ffu, 0x01fe00feu, 0x01fe00fcu,
0x01feff00u, 0x01feff01u, 0x01feff02u, 0x01feff04u, 0x01feff00u, 0x01feffffu, 0x01fefffeu, 0x01fefffcu,
0x01fefe00u, 0x01fefe01u, 0x01fefe02u, 0x01fefe04u, 0x01fefe00u, 0x01fefeffu, 0x01fefefeu, 0x01fefefcu,
0x01fefc00u, 0x01fefc01u, 0x01fefc02u, 0x01fefc04u, 0x01fefc00u, 0x01fefcffu, 0x01fefcfeu, 0x01fefcfcu,
0x01fc0000u, 0x01fc0001u, 0x01fc0002u, 0x01fc0004u, 0x01fc0000u, 0x01fc00ffu, 0x01fc00feu, 0x01fc00fcu,
0x01fc0100u, 0x01fc0101u, 0x01fc0102u, 0x01fc0104u, 0x01fc0100u, 0x01fc01ffu, 0x01fc01feu, 0x01fc01fcu,
0x01fc0200u, 0x01fc0201u, 0x01fc0202u, 0x01fc0204u, 0x01fc0200u, 0x01fc02ffu, 0x01fc02feu, 0x01fc02fcu,
0x01fc0400u, 0x01fc0401u, 0x01fc0402u, 0x01fc0404u, 0x01fc0400u, 0x01fc04ffu, 0x01fc04feu, 0x01fc04fcu,
0x01fc0000u, 0x01fc0001u, 0x01fc0002u, 0x01fc0004u, 0x01fc0000u, 0x01fc00ffu, 0x01fc00feu, 0x01fc00fcu,
0x01fcff00u, 0x01fcff01u, 0x01fcff02u, 0x01fcff04u, 0x01fcff00u, 0x01fcffffu, 0x01fcfffeu, 0x01fcfffcu,
0x01fcfe00u, 0x01fcfe01u, 0x01fcfe02u, 0x01fcfe04u, 0x01fcfe00u, 0x01fcfeffu, 0x01fcfefeu, 0x01fcfefcu,
0x01fcfc00u, 0x01fcfc01u, 0x01fcfc02u, 0x01fcfc04u, 0x01fcfc00u, 0x01fcfcffu, 0x01fcfcfeu, 0x01fcfcfcu,
0x02000000u, 0x02000001u, 0x02000002u, 0x02000004u, 0x02000000u, 0x020000ffu, 0x020000feu, 0x020000fcu,
0x02000100u, 0x02000101u, 0x02000102u, 0x02000104u, 0x02000100u, 0x020001ffu, 0x020001feu, 0x020001fcu,
0x02000200u, 0x02000201u, 0x02000202u, 0x02000204u, 0x02000200u, 0x020002ffu, 0x020002feu, 0x020002fcu,
0x02000400u, 0x02000401u, 0x02000402u, 0x02000404u, 0x02000400u, 0x020004ffu, 0x020004feu, 0x020004fcu,
0x02000000u, 0x02000001u, 0x02000002u, 0x02000004u, 0x02000000u, 0x020000ffu, 0x020000feu, 0x020000fcu,
0x0200ff00u, 0x0200ff01u, 0x0200ff02u, 0x0200ff04u, 0x0200ff00u, 0x0200ffffu, 0x0200fffeu, 0x0200fffcu,
0x0200fe00u, 0x0200fe01u, 0x0200fe02u, 0x0200fe04u, 0x0200fe00u, 0x0200feffu, 0x0200fefeu, 0x0200fefcu,
0x0200fc00u, 0x0200fc01u, 0x0200fc02u, 0x0200fc04u, 0x0200fc00u, 0x0200fcffu, 0x0200fcfeu, 0x0200fcfcu,
0x02010000u, 0x02010001u, 0x02010002u, 0x02010004u, 0x02010000u, 0x020100ffu, 0x020100feu, 0x020100fcu,
0x02010100u, 0x02010101u, 0x02010102u, 0x02010104u, 0x02010100u, 0x020101ffu, 0x020101feu, 0x020101fcu,
0x02010200u, 0x02010201u, 0x02010202u, 0x02010204u, 0x02010200u, 0x020102ffu, 0x020102feu, 0x020102fcu,
0x02010400u, 0x02010401u, 0x02010402u, 0x02010404u, 0x02010400u, 0x020104ffu, 0x020104feu, 0x020104fcu,
0x02010000u, 0x02010001u, 0x02010002u, 0x02010004u, 0x02010000u, 0x020100ffu, 0x020100feu, 0x020100fcu,
0x0201ff00u, 0x0201ff01u, 0x0201ff02u, 0x0201ff04u, 0x0201ff00u, 0x0201ffffu, 0x0201fffeu, 0x0201fffcu,
0x0201fe00u, 0x0201fe01u, 0x0201fe02u, 0x0201fe04u, 0x0201fe00u, 0x0201feffu, 0x0201fefeu, 0x0201fefcu,
0x0201fc00u, 0x0201fc01u, 0x0201fc02u, 0x0201fc04u, 0x0201fc00u, 0x0201fcffu, 0x0201fcfeu, 0x0201fcfcu,
0x02020000u, 0x02020001u, 0x02020002u, 0x02020004u, 0x02020000u, 0x020200ffu, 0x020200feu, 0x020200fcu,
0x02020100u, 0x02020101u, 0x02020102u, 0x02020104u, 0x02020100u, 0x020201ffu, 0x020201feu, 0x020201fcu,
0x02020200u, 0x02020201u, 0x02020202u, 0x02020204u, 0x02020200u, 0x020202ffu, 0x020202feu, 0x020202fcu,
0x02020400u, 0x02020401u, 0x02020402u, 0x02020404u, 0x02020400u, 0x020204ffu, 0x020204feu, 0x020204fcu,
0x02020000u, 0x02020001u, 0x02020002u, 0x02020004u, 0x02020000u, 0x020200ffu, 0x020200feu, 0x020200fcu,
0x0202ff00u, 0x0202ff01u, 0x0202ff02u, 0x0202ff04u, 0x0202ff00u, 0x0202ffffu, 0x0202fffeu, 0x0202fffcu,
0x0202fe00u, 0x0202fe01u, 0x0202fe02u, 0x0202fe04u, 0x0202fe00u, 0x0202feffu, 0x0202fefeu, 0x0202fefcu,
0x0202fc00u, 0x0202fc01u, 0x0202fc02u, 0x0202fc04u, 0x0202fc00u, 0x0202fcffu, 0x0202fcfeu, 0x0202fcfcu,
0x02040000u, 0x02040001u, 0x02040002u, 0x02040004u, 0x02040000u, 0x020400ffu, 0x020400feu, 0x020400fcu,
0x02040100u, 0x02040101u, 0x02040102u, 0x02040104u, 0x02040100u, 0x020401ffu, 0x020401feu, 0x020401fcu,
0x02040200u, 0x02040201u, 0x02040202u, 0x02040204u, 0x02040200u, 0x020402ffu, 0x020402feu, 0x020402fcu,
0x02040400u, 0x02040401u, 0x02040402u, 0x02040404u, 0x02040400u, 0x020404ffu, 0x020404feu, 0x020404fcu,
0x02040000u, 0x02040001u, 0x02040002u, 0x02040004u, 0x02040000u, 0x020400ffu, 0x020400feu, 0x020400fcu,
0x0204ff00u, 0x0204ff01u, 0x0204ff02u, 0x0204ff04u, 0x0204ff00u, 0x0204ffffu, 0x0204fffeu, 0x0204fffcu,
0x0204fe00u, 0x0204fe01u, 0x0204fe02u, 0x0204fe04u, 0x0204fe00u, 0x0204feffu, 0x0204fefeu, 0x0204fefcu,
0x0204fc00u, 0x0204fc01u, 0x0204fc02u, 0x0204fc04u, 0x0204fc00u, 0x0204fcffu, 0x0204fcfeu, 0x0204fcfcu,
0x02000000u, 0x02000001u, 0x02000002u, 0x02000004u, 0x02000000u, 0x020000ffu, 0x020000feu, 0x020000fcu,
0x02000100u, 0x02000101u, 0x02000102u, 0x02000104u, 0x02000100u, 0x020001ffu, 0x020001feu, 0x020001fcu,
0x02000200u, 0x02000201u, 0x02000202u, 0x02000204u, 0x02000200u, 0x020002ffu, 0x020002feu, 0x020002fcu,
0x02000400u, 0x02000401u, 0x02000402u, 0x02000404u, 0x02000400u, 0x020004ffu, 0x020004feu, 0x020004fcu,
0x02000000u, 0x02000001u, 0x02000002u, 0x02000004u, 0x02000000u, 0x020000ffu, 0x020000feu, 0x020000fcu,
0x0200ff00u, 0x0200ff01u, 0x0200ff02u, 0x0200ff04u, 0x0200ff00u, 0x0200ffffu, 0x0200fffeu, 0x0200fffcu,
0x0200fe00u, 0x0200fe01u, 0x0200fe02u, 0x0200fe04u, 0x0200fe00u, 0x0200feffu, 0x0200fefeu, 0x0200fefcu,
0x0200fc00u, 0x0200fc01u, 0x0200fc02u, 0x0200fc04u, 0x0200fc00u, 0x0200fcffu, 0x0200fcfeu, 0x0200fcfcu,
0x02ff0000u, 0x02ff0001u, 0x02ff0002u, 0x02ff0004u, 0x02ff0000u, 0x02ff00ffu, 0x02ff00feu, 0x02ff00fcu,
0x02ff0100u, 0x02ff0101u, 0x02ff0102u, 0x02ff0104u, 0x02ff0100u, 0x02ff01ffu, 0x02ff01feu, 0x02ff01fcu,
0x02ff0200u, 0x02ff0201u, 0x02ff0202u, 0x02ff0204u, 0x02ff0200u, 0x02ff02ffu, 0x02ff02feu, 0x02ff02fcu,
0x02ff0400u, 0x02ff0401u, 0x02ff0402u, 0x02ff0404u, 0x02ff0400u, 0x02ff04ffu, 0x02ff04feu, 0x02ff04fcu,
0x02ff0000u, 0x02ff0001u, 0x02ff0002u, 0x02ff0004u, 0x02ff0000u, 0x02ff00ffu, 0x02ff00feu, 0x02ff00fcu,
0x02ffff00u, 0x02ffff01u, 0x02ffff02u, 0x02ffff04u, 0x02ffff00u, 0x02ffffffu, 0x02fffffeu, 0x02fffffcu,
0x02fffe00u, 0x02fffe01u, 0x02fffe02u, 0x02fffe04u, 0x02fffe00u, 0x02fffeffu, 0x02fffefeu, 0x02fffefcu,
0x02fffc00u, 0x02fffc01u, 0x02fffc02u, 0x02fffc04u, 0x02fffc00u, 0x02fffcffu, 0x02fffcfeu, 0x02fffcfcu,
0x02fe0000u, 0x02fe0001u, 0x02fe0002u, 0x02fe0004u, 0x02fe0000u, 0x02fe00ffu, 0x02fe00feu, 0x02fe00fcu,
0x02fe0100u, 0x02fe0101u, 0x02fe0102u, 0x02fe0104u, 0x02fe0100u, 0x02fe01ffu, 0x02fe01feu, 0x02fe01fcu,
0x02fe0200u, 0x02fe0201u, 0x02fe0202u, 0x02fe0204u, 0x02fe0200u, 0x02fe02ffu, 0x02fe02feu, 0x02fe02fcu,
0x02fe0400u, 0x02fe0401u, 0x02fe0402u, 0x02fe0404u, 0x02fe0400u, 0x02fe04ffu, 0x02fe04feu, 0x02fe04fcu,
0x02fe0000u, 0x02fe0001u, 0x02fe0002u, 0x02fe0004u, 0x02fe0000u, 0x02fe00ffu, 0x02fe00feu, 0x02fe00fcu,
0x02feff00u, 0x02feff01u, 0x02feff02u, 0x02feff04u, 0x02feff00u, 0x02feffffu, 0x02fefffeu, 0x02fefffcu,
0x02fefe00u, 0x02fefe01u, 0x02fefe02u, 0x02fefe04u, 0x02fefe00u, 0x02fefeffu, 0x02fefefeu, 0x02fefefcu,
0x02fefc00u, 0x02fefc01u, 0x02fefc02u, 0x02fefc04u, 0x02fefc00u, 0x02fefcffu, 0x02fefcfeu, 0x02fefcfcu,
0x02fc0000u, 0x02fc0001u, 0x02fc0002u, 0x02fc0004u, 0x02fc0000u, 0x02fc00ffu, 0x02fc00feu, 0x02fc00fcu,
0x02fc0100u, 0x02fc0101u, 0x02fc0102u, 0x02fc0104u, 0x02fc0100u, 0x02fc01ffu, 0x02fc01feu, 0x02fc01fcu,
0x02fc0200u, 0x02fc0201u, 0x02fc0202u, 0x02fc0204u, 0x02fc0200u, 0x02fc02ffu, 0x02fc02feu, 0x02fc02fcu,
0x02fc0400u, 0x02fc0401u, 0x02fc0402u, 0x02fc0404u, 0x02fc0400u, 0x02fc04ffu, 0x02fc04feu, 0x02fc04fcu,
0x02fc0000u, 0x02fc0001u, 0x02fc0002u, 0x02fc0004u, 0x02fc0000u, 0x02fc00ffu, 0x02fc00feu, 0x02fc00fcu,
0x02fcff00u, 0x02fcff01u, 0x02fcff02u, 0x02fcff04u, 0x02fcff00u, 0x02fcffffu, 0x02fcfffeu, 0x02fcfffcu,
0x02fcfe00u, 0x02fcfe01u, 0x02fcfe02u, 0x02fcfe04u, 0x02fcfe00u, 0x02fcfeffu, 0x02fcfefeu, 0x02fcfefcu,
0x02fcfc00u, 0x02fcfc01u, 0x02fcfc02u, 0x02fcfc04u, 0x02fcfc00u, 0x02fcfcffu, 0x02fcfcfeu, 0x02fcfcfcu,
0x04000000u, 0x04000001u, 0x04000002u, 0x04000004u, 0x04000000u, 0x040000ffu, 0x040000feu, 0x040000fcu,
0x04000100u, 0x04000101u, 0x04000102u, 0x04000104u, 0x04000100u, 0x040001ffu, 0x040001feu, 0x040001fcu,
0x04000200u, 0x04000201u, 0x04000202u, 0x04000204u, 0x04000200u, 0x040002ffu, 0x040002feu, 0x040002fcu,
0x04000400u, 0x04000401u, 0x04000402u, 0x04000404u, 0x04000400u, 0x040004ffu, 0x040004feu, 0x040004fcu,
0x04000000u, 0x04000001u, 0x04000002u, 0x04000004u, 0x04000000u, 0x040000ffu, 0x040000feu, 0x040000fcu,
0x0400ff00u, 0x0400ff01u, 0x0400ff02u, 0x0400ff04u, 0x0400ff00u, 0x0400ffffu, 0x0400fffeu, 0x0400fffcu,
0x0400fe00u, 0x0400fe01u, 0x0400fe02u, 0x0400fe04u, 0x0400fe00u, 0x0400feffu, 0x0400fefeu, 0x0400fefcu,
0x0400fc00u, 0x0400fc01u, 0x0400fc02u, 0x0400fc04u, 0x0400fc00u, 0x0400fcffu, 0x0400fcfeu, 0x0400fcfcu,
0x04010000u, 0x04010001u, 0x04010002u, 0x04010004u, 0x04010000u, 0x040100ffu, 0x040100feu, 0x040100fcu,
0x04010100u, 0x04010101u, 0x04010102u, 0x04010104u, 0x04010100u, 0x040101ffu, 0x040101feu, 0x040101fcu,
0x04010200u, 0x04010201u, 0x04010202u, 0x04010204u, 0x04010200u, 0x040102ffu, 0x040102feu, 0x040102fcu,
0x04010400u, 0x04010401u, 0x04010402u, 0x04010404u, 0x04010400u, 0x040104ffu, 0x040104feu, 0x040104fcu,
0x04010000u, 0x04010001u, 0x04010002u, 0x04010004u, 0x04010000u, 0x040100ffu, 0x040100feu, 0x040100fcu,
0x0401ff00u, 0x0401ff01u, 0x0401ff02u, 0x0401ff04u, 0x0401ff00u, 0x0401ffffu, 0x0401fffeu, 0x0401fffcu,
0x0401fe00u, 0x0401fe01u, 0x0401fe02u, 0x0401fe04u, 0x0401fe00u, 0x0401feffu, 0x0401fefeu, 0x0401fefcu,
0x0401fc00u, 0x0401fc01u, 0x0401fc02u, 0x0401fc04u, 0x0401fc00u, 0x0401fcffu, 0x0401fcfeu, 0x0401fcfcu,
0x04020000u, 0x04020001u, 0x04020002u, 0x04020004u, 0x04020000u, 0x040200ffu, 0x040200feu, 0x040200fcu,
0x04020100u, 0x04020101u, 0x04020102u, 0x04020104u, 0x04020100u, 0x040201ffu, 0x040201feu, 0x040201fcu,
0x04020200u, 0x04020201u, 0x04020202u, 0x04020204u, 0x04020200u, 0x040202ffu, 0x040202feu, 0x040202fcu,
0x04020400u, 0x04020401u, 0x04020402u, 0x04020404u, 0x04020400u, 0x040204ffu, 0x040204feu, 0x040204fcu,
0x04020000u, 0x04020001u, 0x04020002u, 0x04020004u, 0x04020000u, 0x040200ffu, 0x040200feu, 0x040200fcu,
0x0402ff00u, 0x0402ff01u, 0x0402ff02u, 0x0402ff04u, 0x0402ff00u, 0x0402ffffu, 0x0402fffeu, 0x0402fffcu,
0x0402fe00u, 0x0402fe01u, 0x0402fe02u, 0x0402fe04u, 0x0402fe00u, 0x0402feffu, 0x0402fefeu, 0x0402fefcu,
0x0402fc00u, 0x0402fc01u, 0x0402fc02u, 0x0402fc04u, 0x0402fc00u, 0x0402fcffu, 0x0402fcfeu, 0x0402fcfcu,
0x04040000u, 0x04040001u, 0x04040002u, 0x04040004u, 0x04040000u, 0x040400ffu, 0x040400feu, 0x040400fcu,
0x04040100u, 0x04040101u, 0x04040102u, 0x04040104u, 0x04040100u, 0x040401ffu, 0x040401feu, 0x040401fcu,
0x04040200u, 0x04040201u, 0x04040202u, 0x04040204u, 0x04040200u, 0x040402ffu, 0x040402feu, 0x040402fcu,
0x04040400u, 0x04040401u, 0x04040402u, 0x04040404u, 0x04040400u, 0x040404ffu, 0x040404feu, 0x040404fcu,
0x04040000u, 0x04040001u, 0x04040002u, 0x04040004u, 0x04040000u, 0x040400ffu, 0x040400feu, 0x040400fcu,
0x0404ff00u, 0x0404ff01u, 0x0404ff02u, 0x0404ff04u, 0x0404ff00u, 0x0404ffffu, 0x0404fffeu, 0x0404fffcu,
0x0404fe00u, 0x0404fe01u, 0x0404fe02u, 0x0404fe04u, 0x0404fe00u, 0x0404feffu, 0x0404fefeu, 0x0404fefcu,
0x0404fc00u, 0x0404fc01u, 0x0404fc02u, 0x0404fc04u, 0x0404fc00u, 0x0404fcffu, 0x0404fcfeu, 0x0404fcfcu,
0x04000000u, 0x04000001u, 0x04000002u, 0x04000004u, 0x04000000u, 0x040000ffu, 0x040000feu, 0x040000fcu,
0x04000100u, 0x04000101u, 0x04000102u, 0x04000104u, 0x04000100u, 0x040001ffu, 0x040001feu, 0x040001fcu,
0x04000200u, 0x04000201u, 0x04000202u, 0x04000204u, 0x04000200u, 0x040002ffu, 0x040002feu, 0x040002fcu,
0x04000400u, 0x04000401u, 0x04000402u, 0x04000404u, 0x04000400u, 0x040004ffu, 0x040004feu, 0x040004fcu,
0x04000000u, 0x04000001u, 0x04000002u, 0x04000004u, 0x04000000u, 0x040000ffu, 0x040000feu, 0x040000fcu,
0x0400ff00u, 0x0400ff01u, 0x0400ff02u, 0x0400ff04u, 0x0400ff00u, 0x0400ffffu, 0x0400fffeu, 0x0400fffcu,
0x0400fe00u, 0x0400fe01u, 0x0400fe02u, 0x0400fe04u, 0x0400fe00u, 0x0400feffu, 0x0400fefeu, 0x0400fefcu,
0x0400fc00u, 0x0400fc01u, 0x0400fc02u, 0x0400fc04u, 0x0400fc00u, 0x0400fcffu, 0x0400fcfeu, 0x0400fcfcu,
0x04ff0000u, 0x04ff0001u, 0x04ff0002u, 0x04ff0004u, 0x04ff0000u, 0x04ff00ffu, 0x04ff00feu, 0x04ff00fcu,
0x04ff0100u, 0x04ff0101u, 0x04ff0102u, 0x04ff0104u, 0x04ff0100u, 0x04ff01ffu, 0x04ff01feu, 0x04ff01fcu,
0x04ff0200u, 0x04ff0201u, 0x04ff0202u, 0x04ff0204u, 0x04ff0200u, 0x04ff02ffu, 0x04ff02feu, 0x04ff02fcu,
0x04ff0400u, 0x04ff0401u, 0x04ff0402u, 0x04ff0404u, 0x04ff0400u, 0x04ff04ffu, 0x04ff04feu, 0x04ff04fcu,
0x04ff0000u, 0x04ff0001u, 0x04ff0002u, 0x04ff0004u, 0x04ff0000u, 0x04ff00ffu, 0x04ff00feu, 0x04ff00fcu,
0x04ffff00u, 0x04ffff01u, 0x04ffff02u, 0x04ffff04u, 0x04ffff00u, 0x04ffffffu, 0x04fffffeu, 0x04fffffcu,
0x04fffe00u, 0x04fffe01u, 0x04fffe02u, 0x04fffe04u, 0x04fffe00u, 0x04fffeffu, 0x04fffefeu, 0x04fffefcu,
0x04fffc00u, 0x04fffc01u, 0x04fffc02u, 0x04fffc04u, 0x04fffc00u, 0x04fffcffu, 0x04fffcfeu, 0x04fffcfcu,
0x04fe0000u, 0x04fe0001u, 0x04fe0002u, 0x04fe0004u, 0x04fe0000u, 0x04fe00ffu, 0x04fe00feu, 0x04fe00fcu,
0x04fe0100u, 0x04fe0101u, 0x04fe0102u, 0x04fe0104u, 0x04fe0100u, 0x04fe01ffu, 0x04fe01feu, 0x04fe01fcu,
0x04fe0200u, 0x04fe0201u, 0x04fe0202u, 0x04fe0204u, 0x04fe0200u, 0x04fe02ffu, 0x04fe02feu, 0x04fe02fcu,
0x04fe0400u, 0x04fe0401u, 0x04fe0402u, 0x04fe0404u, 0x04fe0400u, 0x04fe04ffu, 0x04fe04feu, 0x04fe04fcu,
0x04fe0000u, 0x04fe0001u, 0x04fe0002u, 0x04fe0004u, 0x04fe0000u, 0x04fe00ffu, 0x04fe00feu, 0x04fe00fcu,
0x04feff00u, 0x04feff01u, 0x04feff02u, 0x04feff04u, 0x04feff00u, 0x04feffffu, 0x04fefffeu, 0x04fefffcu,
0x04fefe00u, 0x04fefe01u, 0x04fefe02u, 0x04fefe04u, 0x04fefe00u, 0x04fefeffu, 0x04fefefeu, 0x04fefefcu,
0x04fefc00u, 0x04fefc01u, 0x04fefc02u, 0x04fefc04u, 0x04fefc00u, 0x04fefcffu, 0x04fefcfeu, 0x04fefcfcu,
0x04fc0000u, 0x04fc0001u, 0x04fc0002u, 0x04fc0004u, 0x04fc0000u, 0x04fc00ffu, 0x04fc00feu, 0x04fc00fcu,
0x04fc0100u, 0x04fc0101u, 0x04fc0102u, 0x04fc0104u, 0x04fc0100u, 0x04fc01ffu, 0x04fc01feu, 0x04fc01fcu,
0x04fc0200u, 0x04fc0201u, 0x04fc0202u, 0x04fc0204u, 0x04fc0200u, 0x04fc02ffu, 0x04fc02feu, 0x04fc02fcu,
0x04fc0400u, 0x04fc0401u, 0x04fc0402u, 0x04fc0404u, 0x04fc0400u, 0x04fc04ffu, 0x04fc04feu, 0x04fc04fcu,
0x04fc0000u, 0x04fc0001u, 0x04fc0002u, 0x04fc0004u, 0x04fc0000u, 0x04fc00ffu, 0x04fc00feu, 0x04fc00fcu,
0x04fcff00u, 0x04fcff01u, 0x04fcff02u, 0x04fcff04u, 0x04fcff00u, 0x04fcffffu, 0x04fcfffeu, 0x04fcfffcu,
0x04fcfe00u, 0x04fcfe01u, 0x04fcfe02u, 0x04fcfe04u, 0x04fcfe00u, 0x04fcfeffu, 0x04fcfefeu, 0x04fcfefcu,
0x04fcfc00u, 0x04fcfc01u, 0x04fcfc02u, 0x04fcfc04u, 0x04fcfc00u, 0x04fcfcffu, 0x04fcfcfeu, 0x04fcfcfcu,
0x00000000u, 0x00000001u, 0x00000002u, 0x00000004u, 0x00000000u, 0x000000ffu, 0x000000feu, 0x000000fcu,
0x00000100u, 0x00000101u, 0x00000102u, 0x00000104u, 0x00000100u, 0x000001ffu, 0x000001feu, 0x000001fcu,
0x00000200u, 0x00000201u, 0x00000202u, 0x00000204u, 0x00000200u, 0x000002ffu, 0x000002feu, 0x000002fcu,
0x00000400u, 0x00000401u, 0x00000402u, 0x00000404u, 0x00000400u, 0x000004ffu, 0x000004feu, 0x000004fcu,
0x00000000u, 0x00000001u, 0x00000002u, 0x00000004u, 0x00000000u, 0x000000ffu, 0x000000feu, 0x000000fcu,
0x0000ff00u, 0x0000ff01u, 0x0000ff02u, 0x0000ff04u, 0x0000ff00u, 0x0000ffffu, 0x0000fffeu, 0x0000fffcu,
0x0000fe00u, 0x0000fe01u, 0x0000fe02u, 0x0000fe04u, 0x0000fe00u, 0x0000feffu, 0x0000fefeu, 0x0000fefcu,
0x0000fc00u, 0x0000fc01u, 0x0000fc02u, 0x0000fc04u, 0x0000fc00u, 0x0000fcffu, 0x0000fcfeu, 0x0000fcfcu,
0x00010000u, 0x00010001u, 0x00010002u, 0x00010004u, 0x00010000u, 0x000100ffu, 0x000100feu, 0x000100fcu,
0x00010100u, 0x00010101u, 0x00010102u, 0x00010104u, 0x00010100u, 0x000101ffu, 0x000101feu, 0x000101fcu,
0x00010200u, 0x00010201u, 0x00010202u, 0x00010204u, 0x00010200u, 0x000102ffu, 0x000102feu, 0x000102fcu,
0x00010400u, 0x00010401u, 0x00010402u, 0x00010404u, 0x00010400u, 0x000104ffu, 0x000104feu, 0x000104fcu,
0x00010000u, 0x00010001u, 0x00010002u, 0x00010004u, 0x00010000u, 0x000100ffu, 0x000100feu, 0x000100fcu,
0x0001ff00u, 0x0001ff01u, 0x0001ff02u, 0x0001ff04u, 0x0001ff00u, 0x0001ffffu, 0x0001fffeu, 0x0001fffcu,
0x0001fe00u, 0x0001fe01u, 0x0001fe02u, 0x0001fe04u, 0x0001fe00u, 0x0001feffu, 0x0001fefeu, 0x0001fefcu,
0x0001fc00u, 0x0001fc01u, 0x0001fc02u, 0x0001fc04u, 0x0001fc00u, 0x0001fcffu, 0x0001fcfeu, 0x0001fcfcu,
0x00020000u, 0x00020001u, 0x00020002u, 0x00020004u, 0x00020000u, 0x000200ffu, 0x000200feu, 0x000200fcu,
0x00020100u, 0x00020101u, 0x00020102u, 0x00020104u, 0x00020100u, 0x000201ffu, 0x000201feu, 0x000201fcu,
0x00020200u, 0x00020201u, 0x00020202u, 0x00020204u, 0x00020200u, 0x000202ffu, 0x000202feu, 0x000202fcu,
0x00020400u, 0x00020401u, 0x00020402u, 0x00020404u, 0x00020400u, 0x000204ffu, 0x000204feu, 0x000204fcu,
0x00020000u, 0x00020001u, 0x00020002u, 0x00020004u, 0x00020000u, 0x000200ffu, 0x000200feu, 0x000200fcu,
0x0002ff00u, 0x0002ff01u, 0x0002ff02u, 0x0002ff04u, 0x0002ff00u, 0x0002ffffu, 0x0002fffeu, 0x0002fffcu,
0x0002fe00u, 0x0002fe01u, 0x0002fe02u, 0x0002fe04u, 0x0002fe00u, 0x0002feffu, 0x0002fefeu, 0x0002fefcu,
0x0002fc00u, 0x0002fc01u, 0x0002fc02u, 0x0002fc04u, 0x0002fc00u, 0x0002fcffu, 0x0002fcfeu, 0x0002fcfcu,
0x00040000u, 0x00040001u, 0x00040002u, 0x00040004u, 0x00040000u, 0x000400ffu, 0x000400feu, 0x000400fcu,
0x00040100u, 0x00040101u, 0x00040102u, 0x00040104u, 0x00040100u, 0x000401ffu, 0x000401feu, 0x000401fcu,
0x00040200u, 0x00040201u, 0x00040202u, 0x00040204u, 0x00040200u, 0x000402ffu, 0x000402feu, 0x000402fcu,
0x00040400u, 0x00040401u, 0x00040402u, 0x00040404u, 0x00040400u, 0x000404ffu, 0x000404feu, 0x000404fcu,
0x00040000u, 0x00040001u, 0x00040002u, 0x00040004u, 0x00040000u, 0x000400ffu, 0x000400feu, 0x000400fcu,
0x0004ff00u, 0x0004ff01u, 0x0004ff02u, 0x0004ff04u, 0x0004ff00u, 0x0004ffffu, 0x0004fffeu, 0x0004fffcu,
0x0004fe00u, 0x0004fe01u, 0x0004fe02u, 0x0004fe04u, 0x0004fe00u, 0x0004feffu, 0x0004fefeu, 0x0004fefcu,
0x0004fc00u, 0x0004fc01u, 0x0004fc02u, 0x0004fc04u, 0x0004fc00u, 0x0004fcffu, 0x0004fcfeu, 0x0004fcfcu,
0x00000000u, 0x00000001u, 0x00000002u, 0x00000004u, 0x00000000u, 0x000000ffu, 0x000000feu, 0x000000fcu,
0x00000100u, 0x00000101u, 0x00000102u, 0x00000104u, 0x00000100u, 0x000001ffu, 0x000001feu, 0x000001fcu,
0x00000200u, 0x00000201u, 0x00000202u, 0x00000204u, 0x00000200u, 0x000002ffu, 0x000002feu, 0x000002fcu,
0x00000400u, 0x00000401u, 0x00000402u, 0x00000404u, 0x00000400u, 0x000004ffu, 0x000004feu, 0x000004fcu,
0x00000000u, 0x00000001u, 0x00000002u, 0x00000004u, 0x00000000u, 0x000000ffu, 0x000000feu, 0x000000fcu,
0x0000ff00u, 0x0000ff01u, 0x0000ff02u, 0x0000ff04u, 0x0000ff00u, 0x0000ffffu, 0x0000fffeu, 0x0000fffcu,
0x0000fe00u, 0x0000fe01u, 0x0000fe02u, 0x0000fe04u, 0x0000fe00u, 0x0000feffu, 0x0000fefeu, 0x0000fefcu,
0x0000fc00u, 0x0000fc01u, 0x0000fc02u, 0x0000fc04u, 0x0000fc00u, 0x0000fcffu, 0x0000fcfeu, 0x0000fcfcu,
0x00ff0000u, 0x00ff0001u, 0x00ff0002u, 0x00ff0004u, 0x00ff0000u, 0x00ff00ffu, 0x00ff00feu, 0x00ff00fcu,
0x00ff0100u, 0x00ff0101u, 0x00ff0102u, 0x00ff0104u, 0x00ff0100u, 0x00ff01ffu, 0x00ff01feu, 0x00ff01fcu,
0x00ff0200u, 0x00ff0201u, 0x00ff0202u, 0x00ff0204u, 0x00ff0200u, 0x00ff02ffu, 0x00ff02feu, 0x00ff02fcu,
0x00ff0400u, 0x00ff0401u, 0x00ff0402u, 0x00ff0404u, 0x00ff0400u, 0x00ff04ffu, 0x00ff04feu, 0x00ff04fcu,
0x00ff0000u, 0x00ff0001u, 0x00ff0002u, 0x00ff0004u, 0x00ff0000u, 0x00ff00ffu, 0x00ff00feu, 0x00ff00fcu,
0x00ffff00u, 0x00ffff01u, 0x00ffff02u, 0x00ffff04u, 0x00ffff00u, 0x00ffffffu, 0x00fffffeu, 0x00fffffcu,
0x00fffe00u, 0x00fffe01u, 0x00fffe02u, 0x00fffe04u, 0x00fffe00u, 0x00fffeffu, 0x00fffefeu, 0x00fffefcu,
0x00fffc00u, 0x00fffc01u, 0x00fffc02u, 0x00fffc04u, 0x00fffc00u, 0x00fffcffu, 0x00fffcfeu, 0x00fffcfcu,
0x00fe0000u, 0x00fe0001u, 0x00fe0002u, 0x00fe0004u, 0x00fe0000u, 0x00fe00ffu, 0x00fe00feu, 0x00fe00fcu,
0x00fe0100u, 0x00fe0101u, 0x00fe0102u, 0x00fe0104u, 0x00fe0100u, 0x00fe01ffu, 0x00fe01feu, 0x00fe01fcu,
0x00fe0200u, 0x00fe0201u, 0x00fe0202u, 0x00fe0204u, 0x00fe0200u, 0x00fe02ffu, 0x00fe02feu, 0x00fe02fcu,
0x00fe0400u, 0x00fe0401u, 0x00fe0402u, 0x00fe0404u, 0x00fe0400u, 0x00fe04ffu, 0x00fe04feu, 0x00fe04fcu,
0x00fe0000u, 0x00fe0001u, 0x00fe0002u, 0x00fe0004u, 0x00fe0000u, 0x00fe00ffu, 0x00fe00feu, 0x00fe00fcu,
0x00feff00u, 0x00feff01u, 0x00feff02u, 0x00feff04u, 0x00feff00u, 0x00feffffu, 0x00fefffeu, 0x00fefffcu,
0x00fefe00u, 0x00fefe01u, 0x00fefe02u, 0x00fefe04u, 0x00fefe00u, 0x00fefeffu, 0x00fefefeu, 0x00fefefcu,
0x00fefc00u, 0x00fefc01u, 0x00fefc02u, 0x00fefc04u, 0x00fefc00u, 0x00fefcffu, 0x00fefcfeu, 0x00fefcfcu,
0x00fc0000u, 0x00fc0001u, 0x00fc0002u, 0x00fc0004u, 0x00fc0000u, 0x00fc00ffu, 0x00fc00feu, 0x00fc00fcu,
0x00fc0100u, 0x00fc0101u, 0x00fc0102u, 0x00fc0104u, 0x00fc0100u, 0x00fc01ffu, 0x00fc01feu, 0x00fc01fcu,
0x00fc0200u, 0x00fc0201u, 0x00fc0202u, 0x00fc0204u, 0x00fc0200u, 0x00fc02ffu, 0x00fc02feu, 0x00fc02fcu,
0x00fc0400u, 0x00fc0401u, 0x00fc0402u, 0x00fc0404u, 0x00fc0400u, 0x00fc04ffu, 0x00fc04feu, 0x00fc04fcu,
0x00fc0000u, 0x00fc0001u, 0x00fc0002u, 0x00fc0004u, 0x00fc0000u, 0x00fc00ffu, 0x00fc00feu, 0x00fc00fcu,
0x00fcff00u, 0x00fcff01u, 0x00fcff02u, 0x00fcff04u, 0x00fcff00u, 0x00fcffffu, 0x00fcfffeu, 0x00fcfffcu,
0x00fcfe00u, 0x00fcfe01u, 0x00fcfe02u, 0x00fcfe04u, 0x00fcfe00u, 0x00fcfeffu, 0x00fcfefeu, 0x00fcfefcu,
0x00fcfc00u, 0x00fcfc01u, 0x00fcfc02u, 0x00fcfc04u, 0x00fcfc00u, 0x00fcfcffu, 0x00fcfcfeu, 0x00fcfcfcu,
0xff000000u, 0xff000001u, 0xff000002u, 0xff000004u, 0xff000000u, 0xff0000ffu, 0xff0000feu, 0xff0000fcu,
0xff000100u, 0xff000101u, 0xff000102u, 0xff000104u, 0xff000100u, 0xff0001ffu, 0xff0001feu, 0xff0001fcu,
0xff000200u, 0xff000201u, 0xff000202u, 0xff000204u, 0xff000200u, 0xff0002ffu, 0xff0002feu, 0xff0002fcu,
0xff000400u, 0xff000401u, 0xff000402u, 0xff000404u, 0xff000400u, 0xff0004ffu, 0xff0004feu, 0xff0004fcu,
0xff000000u, 0xff000001u, 0xff000002u, 0xff000004u, 0xff000000u, 0xff0000ffu, 0xff0000feu, 0xff0000fcu,
0xff00ff00u, 0xff00ff01u, 0xff00ff02u, 0xff00ff04u, 0xff00ff00u, 0xff00ffffu, 0xff00fffeu, 0xff00fffcu,
0xff00fe00u, 0xff00fe01u, 0xff00fe02u, 0xff00fe04u, 0xff00fe00u, 0xff00feffu, 0xff00fefeu, 0xff00fefcu,
0xff00fc00u, 0xff00fc01u, 0xff00fc02u, 0xff00fc04u, 0xff00fc00u, 0xff00fcffu, 0xff00fcfeu, 0xff00fcfcu,
0xff010000u, 0xff010001u, 0xff010002u, 0xff010004u, 0xff010000u, 0xff0100ffu, 0xff0100feu, 0xff0100fcu,
0xff010100u, 0xff010101u, 0xff010102u, 0xff010104u, 0xff010100u, 0xff0101ffu, 0xff0101feu, 0xff0101fcu,
0xff010200u, 0xff010201u, 0xff010202u, 0xff010204u, 0xff010200u, 0xff0102ffu, 0xff0102feu, 0xff0102fcu,
0xff010400u, 0xff010401u, 0xff010402u, 0xff010404u, 0xff010400u, 0xff0104ffu, 0xff0104feu, 0xff0104fcu,
0xff010000u, 0xff010001u, 0xff010002u, 0xff010004u, 0xff010000u, 0xff0100ffu, 0xff0100feu, 0xff0100fcu,
0xff01ff00u, 0xff01ff01u, 0xff01ff02u, 0xff01ff04u, 0xff01ff00u, 0xff01ffffu, 0xff01fffeu, 0xff01fffcu,
0xff01fe00u, 0xff01fe01u, 0xff01fe02u, 0xff01fe04u, 0xff01fe00u, 0xff01feffu, 0xff01fefeu, 0xff01fefcu,
0xff01fc00u, 0xff01fc01u, 0xff01fc02u, 0xff01fc04u, 0xff01fc00u, 0xff01fcffu, 0xff01fcfeu, 0xff01fcfcu,
0xff020000u, 0xff020001u, 0xff020002u, 0xff020004u, 0xff020000u, 0xff0200ffu, 0xff0200feu, 0xff0200fcu,
0xff020100u, 0xff020101u, 0xff020102u, 0xff020104u, 0xff020100u, 0xff0201ffu, 0xff0201feu, 0xff0201fcu,
0xff020200u, 0xff020201u, 0xff020202u, 0xff020204u, 0xff020200u, 0xff0202ffu, 0xff0202feu, 0xff0202fcu,
0xff020400u, 0xff020401u, 0xff020402u, 0xff020404u, 0xff020400u, 0xff0204ffu, 0xff0204feu, 0xff0204fcu,
0xff020000u, 0xff020001u, 0xff020002u, 0xff020004u, 0xff020000u, 0xff0200ffu, 0xff0200feu, 0xff0200fcu,
0xff02ff00u, 0xff02ff01u, 0xff02ff02u, 0xff02ff04u, 0xff02ff00u, 0xff02ffffu, 0xff02fffeu, 0xff02fffcu,
0xff02fe00u, 0xff02fe01u, 0xff02fe02u, 0xff02fe04u, 0xff02fe00u, 0xff02feffu, 0xff02fefeu, 0xff02fefcu,
0xff02fc00u, 0xff02fc01u, 0xff02fc02u, 0xff02fc04u, 0xff02fc00u, 0xff02fcffu, 0xff02fcfeu, 0xff02fcfcu,
0xff040000u, 0xff040001u, 0xff040002u, 0xff040004u, 0xff040000u, 0xff0400ffu, 0xff0400feu, 0xff0400fcu,
0xff040100u, 0xff040101u, 0xff040102u, 0xff040104u, 0xff040100u, 0xff0401ffu, 0xff0401feu, 0xff0401fcu,
0xff040200u, 0xff040201u, 0xff040202u, 0xff040204u, 0xff040200u, 0xff0402ffu, 0xff0402feu, 0xff0402fcu,
0xff040400u, 0xff040401u, 0xff040402u, 0xff040404u, 0xff040400u, 0xff0404ffu, 0xff0404feu, 0xff0404fcu,
0xff040000u, 0xff040001u, 0xff040002u, 0xff040004u, 0xff040000u, 0xff0400ffu, 0xff0400feu, 0xff0400fcu,
0xff04ff00u, 0xff04ff01u, 0xff04ff02u, 0xff04ff04u, 0xff04ff00u, 0xff04ffffu, 0xff04fffeu, 0xff04fffcu,
0xff04fe00u, 0xff04fe01u, 0xff04fe02u, 0xff04fe04u, 0xff04fe00u, 0xff04feffu, 0xff04fefeu, 0xff04fefcu,
0xff04fc00u, 0xff04fc01u, 0xff04fc02u, 0xff04fc04u, 0xff04fc00u, 0xff04fcffu, 0xff04fcfeu, 0xff04fcfcu,
0xff000000u, 0xff000001u, 0xff000002u, 0xff000004u, 0xff000000u, 0xff0000ffu, 0xff0000feu, 0xff0000fcu,
0xff000100u, 0xff000101u, 0xff000102u, 0xff000104u, 0xff000100u, 0xff0001ffu, 0xff0001feu, 0xff0001fcu,
0xff000200u, 0xff000201u, 0xff000202u, 0xff000204u, 0xff000200u, 0xff0002ffu, 0xff0002feu, 0xff0002fcu,
0xff000400u, 0xff000401u, 0xff000402u, 0xff000404u, 0xff000400u, 0xff0004ffu, 0xff0004feu, 0xff0004fcu,
0xff000000u, 0xff000001u, 0xff000002u, 0xff000004u, 0xff000000u, 0xff0000ffu, 0xff0000feu, 0xff0000fcu,
0xff00ff00u, 0xff00ff01u, 0xff00ff02u, 0xff00ff04u, 0xff00ff00u, 0xff00ffffu, 0xff00fffeu, 0xff00fffcu,
0xff00fe00u, 0xff00fe01u, 0xff00fe02u, 0xff00fe04u, 0xff00fe00u, 0xff00feffu, 0xff00fefeu, 0xff00fefcu,
0xff00fc00u, 0xff00fc01u, 0xff00fc02u, 0xff00fc04u, 0xff00fc00u, 0xff00fcffu, 0xff00fcfeu, 0xff00fcfcu,
0xffff0000u, 0xffff0001u, 0xffff0002u, 0xffff0004u, 0xffff0000u, 0xffff00ffu, 0xffff00feu, 0xffff00fcu,
0xffff0100u, 0xffff0101u, 0xffff0102u, 0xffff0104u, 0xffff0100u, 0xffff01ffu, 0xffff01feu, 0xffff01fcu,
0xffff0200u, 0xffff0201u, 0xffff0202u, 0xffff0204u, 0xffff0200u, 0xffff02ffu, 0xffff02feu, 0xffff02fcu,
0xffff0400u, 0xffff0401u, 0xffff0402u, 0xffff0404u, 0xffff0400u, 0xffff04ffu, 0xffff04feu, 0xffff04fcu,
0xffff0000u, 0xffff0001u, 0xffff0002u, 0xffff0004u, 0xffff0000u, 0xffff00ffu, 0xffff00feu, 0xffff00fcu,
0xffffff00u, 0xffffff01u, 0xffffff02u, 0xffffff04u, 0xffffff00u, 0xffffffffu, 0xfffffffeu, 0xfffffffcu,
0xfffffe00u, 0xfffffe01u, 0xfffffe02u, 0xfffffe04u, 0xfffffe00u, 0xfffffeffu, 0xfffffefeu, 0xfffffefcu,
0xfffffc00u, 0xfffffc01u, 0xfffffc02u, 0xfffffc04u, 0xfffffc00u, 0xfffffcffu, 0xfffffcfeu, 0xfffffcfcu,
0xfffe0000u, 0xfffe0001u, 0xfffe0002u, 0xfffe0004u, 0xfffe0000u, 0xfffe00ffu, 0xfffe00feu, 0xfffe00fcu,
0xfffe0100u, 0xfffe0101u, 0xfffe0102u, 0xfffe0104u, 0xfffe0100u, 0xfffe01ffu, 0xfffe01feu, 0xfffe01fcu,
0xfffe0200u, 0xfffe0201u, 0xfffe0202u, 0xfffe0204u, 0xfffe0200u, 0xfffe02ffu, 0xfffe02feu, 0xfffe02fcu,
0xfffe0400u, 0xfffe0401u, 0xfffe0402u, 0xfffe0404u, 0xfffe0400u, 0xfffe04ffu, 0xfffe04feu, 0xfffe04fcu,
0xfffe0000u, 0xfffe0001u, 0xfffe0002u, 0xfffe0004u, 0xfffe0000u, 0xfffe00ffu, 0xfffe00feu, 0xfffe00fcu,
0xfffeff00u, 0xfffeff01u, 0xfffeff02u, 0xfffeff04u, 0xfffeff00u, 0xfffeffffu, 0xfffefffeu, 0xfffefffcu,
0xfffefe00u, 0xfffefe01u, 0xfffefe02u, 0xfffefe04u, 0xfffefe00u, 0xfffefeffu, 0xfffefefeu, 0xfffefefcu,
0xfffefc00u, 0xfffefc01u, 0xfffefc02u, 0xfffefc04u, 0xfffefc00u, 0xfffefcffu, 0xfffefcfeu, 0xfffefcfcu,
0xfffc0000u, 0xfffc0001u, 0xfffc0002u, 0xfffc0004u, 0xfffc0000u, 0xfffc00ffu, 0xfffc00feu, 0xfffc00fcu,
0xfffc0100u, 0xfffc0101u, 0xfffc0102u, 0xfffc0104u, 0xfffc0100u, 0xfffc01ffu, 0xfffc01feu, 0xfffc01fcu,
0xfffc0200u, 0xfffc0201u, 0xfffc0202u, 0xfffc0204u, 0xfffc0200u, 0xfffc02ffu, 0xfffc02feu, 0xfffc02fcu,
0xfffc0400u, 0xfffc0401u, 0xfffc0402u, 0xfffc0404u, 0xfffc0400u, 0xfffc04ffu, 0xfffc04feu, 0xfffc04fcu,
0xfffc0000u, 0xfffc0001u, 0xfffc0002u, 0xfffc0004u, 0xfffc0000u, 0xfffc00ffu, 0xfffc00feu, 0xfffc00fcu,
0xfffcff00u, 0xfffcff01u, 0xfffcff02u, 0xfffcff04u, 0xfffcff00u, 0xfffcffffu, 0xfffcfffeu, 0xfffcfffcu,
0xfffcfe00u, 0xfffcfe01u, 0xfffcfe02u, 0xfffcfe04u, 0xfffcfe00u, 0xfffcfeffu, 0xfffcfefeu, 0xfffcfefcu,
0xfffcfc00u, 0xfffcfc01u, 0xfffcfc02u, 0xfffcfc04u, 0xfffcfc00u, 0xfffcfcffu, 0xfffcfcfeu, 0xfffcfcfcu,
0xfe000000u, 0xfe000001u, 0xfe000002u, 0xfe000004u, 0xfe000000u, 0xfe0000ffu, 0xfe0000feu, 0xfe0000fcu,
0xfe000100u, 0xfe000101u, 0xfe000102u, 0xfe000104u, 0xfe000100u, 0xfe0001ffu, 0xfe0001feu, 0xfe0001fcu,
0xfe000200u, 0xfe000201u, 0xfe000202u, 0xfe000204u, 0xfe000200u, 0xfe0002ffu, 0xfe0002feu, 0xfe0002fcu,
0xfe000400u, 0xfe000401u, 0xfe000402u, 0xfe000404u, 0xfe000400u, 0xfe0004ffu, 0xfe0004feu, 0xfe0004fcu,
0xfe000000u, 0xfe000001u, 0xfe000002u, 0xfe000004u, 0xfe000000u, 0xfe0000ffu, 0xfe0000feu, 0xfe0000fcu,
0xfe00ff00u, 0xfe00ff01u, 0xfe00ff02u, 0xfe00ff04u, 0xfe00ff00u, 0xfe00ffffu, 0xfe00fffeu, 0xfe00fffcu,
0xfe00fe00u, 0xfe00fe01u, 0xfe00fe02u, 0xfe00fe04u, 0xfe00fe00u, 0xfe00feffu, 0xfe00fefeu, 0xfe00fefcu,
0xfe00fc00u, 0xfe00fc01u, 0xfe00fc02u, 0xfe00fc04u, 0xfe00fc00u, 0xfe00fcffu, 0xfe00fcfeu, 0xfe00fcfcu,
0xfe010000u, 0xfe010001u, 0xfe010002u, 0xfe010004u, 0xfe010000u, 0xfe0100ffu, 0xfe0100feu, 0xfe0100fcu,
0xfe010100u, 0xfe010101u, 0xfe010102u, 0xfe010104u, 0xfe010100u, 0xfe0101ffu, 0xfe0101feu, 0xfe0101fcu,
0xfe010200u, 0xfe010201u, 0xfe010202u, 0xfe010204u, 0xfe010200u, 0xfe0102ffu, 0xfe0102feu, 0xfe0102fcu,
0xfe010400u, 0xfe010401u, 0xfe010402u, 0xfe010404u, 0xfe010400u, 0xfe0104ffu, 0xfe0104feu, 0xfe0104fcu,
0xfe010000u, 0xfe010001u, 0xfe010002u, 0xfe010004u, 0xfe010000u, 0xfe0100ffu, 0xfe0100feu, 0xfe0100fcu,
0xfe01ff00u, 0xfe01ff01u, 0xfe01ff02u, 0xfe01ff04u, 0xfe01ff00u, 0xfe01ffffu, 0xfe01fffeu, 0xfe01fffcu,
0xfe01fe00u, 0xfe01fe01u, 0xfe01fe02u, 0xfe01fe04u, 0xfe01fe00u, 0xfe01feffu, 0xfe01fefeu, 0xfe01fefcu,
0xfe01fc00u, 0xfe01fc01u, 0xfe01fc02u, 0xfe01fc04u, 0xfe01fc00u, 0xfe01fcffu, 0xfe01fcfeu, 0xfe01fcfcu,
0xfe020000u, 0xfe020001u, 0xfe020002u, 0xfe020004u, 0xfe020000u, 0xfe0200ffu, 0xfe0200feu, 0xfe0200fcu,
0xfe020100u, 0xfe020101u, 0xfe020102u, 0xfe020104u, 0xfe020100u, 0xfe0201ffu, 0xfe0201feu, 0xfe0201fcu,
0xfe020200u, 0xfe020201u, 0xfe020202u, 0xfe020204u, 0xfe020200u, 0xfe0202ffu, 0xfe0202feu, 0xfe0202fcu,
0xfe020400u, 0xfe020401u, 0xfe020402u, 0xfe020404u, 0xfe020400u, 0xfe0204ffu, 0xfe0204feu, 0xfe0204fcu,
0xfe020000u, 0xfe020001u, 0xfe020002u, 0xfe020004u, 0xfe020000u, 0xfe0200ffu, 0xfe0200feu, 0xfe0200fcu,
0xfe02ff00u, 0xfe02ff01u, 0xfe02ff02u, 0xfe02ff04u, 0xfe02ff00u, 0xfe02ffffu, 0xfe02fffeu, 0xfe02fffcu,
0xfe02fe00u, 0xfe02fe01u, 0xfe02fe02u, 0xfe02fe04u, 0xfe02fe00u, 0xfe02feffu, 0xfe02fefeu, 0xfe02fefcu,
0xfe02fc00u, 0xfe02fc01u, 0xfe02fc02u, 0xfe02fc04u, 0xfe02fc00u, 0xfe02fcffu, 0xfe02fcfeu, 0xfe02fcfcu,
0xfe040000u, 0xfe040001u, 0xfe040002u, 0xfe040004u, 0xfe040000u, 0xfe0400ffu, 0xfe0400feu, 0xfe0400fcu,
0xfe040100u, 0xfe040101u, 0xfe040102u, 0xfe040104u, 0xfe040100u, 0xfe0401ffu, 0xfe0401feu, 0xfe0401fcu,
0xfe040200u, 0xfe040201u, 0xfe040202u, 0xfe040204u, 0xfe040200u, 0xfe0402ffu, 0xfe0402feu, 0xfe0402fcu,
0xfe040400u, 0xfe040401u, 0xfe040402u, 0xfe040404u, 0xfe040400u, 0xfe0404ffu, 0xfe0404feu, 0xfe0404fcu,
0xfe040000u, 0xfe040001u, 0xfe040002u, 0xfe040004u, 0xfe040000u, 0xfe0400ffu, 0xfe0400feu, 0xfe0400fcu,
0xfe04ff00u, 0xfe04ff01u, 0xfe04ff02u, 0xfe04ff04u, 0xfe04ff00u, 0xfe04ffffu, 0xfe04fffeu, 0xfe04fffcu,
0xfe04fe00u, 0xfe04fe01u, 0xfe04fe02u, 0xfe04fe04u, 0xfe04fe00u, 0xfe04feffu, 0xfe04fefeu, 0xfe04fefcu,
0xfe04fc00u, 0xfe04fc01u, 0xfe04fc02u, 0xfe04fc04u, 0xfe04fc00u, 0xfe04fcffu, 0xfe04fcfeu, 0xfe04fcfcu,
0xfe000000u, 0xfe000001u, 0xfe000002u, 0xfe000004u, 0xfe000000u, 0xfe0000ffu, 0xfe0000feu, 0xfe0000fcu,
0xfe000100u, 0xfe000101u, 0xfe000102u, 0xfe000104u, 0xfe000100u, 0xfe0001ffu, 0xfe0001feu, 0xfe0001fcu,
0xfe000200u, 0xfe000201u, 0xfe000202u, 0xfe000204u, 0xfe000200u, 0xfe0002ffu, 0xfe0002feu, 0xfe0002fcu,
0xfe000400u, 0xfe000401u, 0xfe000402u, 0xfe000404u, 0xfe000400u, 0xfe0004ffu, 0xfe0004feu, 0xfe0004fcu,
0xfe000000u, 0xfe000001u, 0xfe000002u, 0xfe000004u, 0xfe000000u, 0xfe0000ffu, 0xfe0000feu, 0xfe0000fcu,
0xfe00ff00u, 0xfe00ff01u, 0xfe00ff02u, 0xfe00ff04u, 0xfe00ff00u, 0xfe00ffffu, 0xfe00fffeu, 0xfe00fffcu,
0xfe00fe00u, 0xfe00fe01u, 0xfe00fe02u, 0xfe00fe04u, 0xfe00fe00u, 0xfe00feffu, 0xfe00fefeu, 0xfe00fefcu,
0xfe00fc00u, 0xfe00fc01u, 0xfe00fc02u, 0xfe00fc04u, 0xfe00fc00u, 0xfe00fcffu, 0xfe00fcfeu, 0xfe00fcfcu,
0xfeff0000u, 0xfeff0001u, 0xfeff0002u, 0xfeff0004u, 0xfeff0000u, 0xfeff00ffu, 0xfeff00feu, 0xfeff00fcu,
0xfeff0100u, 0xfeff0101u, 0xfeff0102u, 0xfeff0104u, 0xfeff0100u, 0xfeff01ffu, 0xfeff01feu, 0xfeff01fcu,
0xfeff0200u, 0xfeff0201u, 0xfeff0202u, 0xfeff0204u, 0xfeff0200u, 0xfeff02ffu, 0xfeff02feu, 0xfeff02fcu,
0xfeff0400u, 0xfeff0401u, 0xfeff0402u, 0xfeff0404u, 0xfeff0400u, 0xfeff04ffu, 0xfeff04feu, 0xfeff04fcu,
0xfeff0000u, 0xfeff0001u, 0xfeff0002u, 0xfeff0004u, 0xfeff0000u, 0xfeff00ffu, 0xfeff00feu, 0xfeff00fcu,
0xfeffff00u, 0xfeffff01u, 0xfeffff02u, 0xfeffff04u, 0xfeffff00u, 0xfeffffffu, 0xfefffffeu, 0xfefffffcu,
0xfefffe00u, 0xfefffe01u, 0xfefffe02u, 0xfefffe04u, 0xfefffe00u, 0xfefffeffu, 0xfefffefeu, 0xfefffefcu,
0xfefffc00u, 0xfefffc01u, 0xfefffc02u, 0xfefffc04u, 0xfefffc00u, 0xfefffcffu, 0xfefffcfeu, 0xfefffcfcu,
0xfefe0000u, 0xfefe0001u, 0xfefe0002u, 0xfefe0004u, 0xfefe0000u, 0xfefe00ffu, 0xfefe00feu, 0xfefe00fcu,
0xfefe0100u, 0xfefe0101u, 0xfefe0102u, 0xfefe0104u, 0xfefe0100u, 0xfefe01ffu, 0xfefe01feu, 0xfefe01fcu,
0xfefe0200u, 0xfefe0201u, 0xfefe0202u, 0xfefe0204u, 0xfefe0200u, 0xfefe02ffu, 0xfefe02feu, 0xfefe02fcu,
0xfefe0400u, 0xfefe0401u, 0xfefe0402u, 0xfefe0404u, 0xfefe0400u, 0xfefe04ffu, 0xfefe04feu, 0xfefe04fcu,
0xfefe0000u, 0xfefe0001u, 0xfefe0002u, 0xfefe0004u, 0xfefe0000u, 0xfefe00ffu, 0xfefe00feu, 0xfefe00fcu,
0xfefeff00u, 0xfefeff01u, 0xfefeff02u, 0xfefeff04u, 0xfefeff00u, 0xfefeffffu, 0xfefefffeu, 0xfefefffcu,
0xfefefe00u, 0xfefefe01u, 0xfefefe02u, 0xfefefe04u, 0xfefefe00u, 0xfefefeffu, 0xfefefefeu, 0xfefefefcu,
0xfefefc00u, 0xfefefc01u, 0xfefefc02u, 0xfefefc04u, 0xfefefc00u, 0xfefefcffu, 0xfefefcfeu, 0xfefefcfcu,
0xfefc0000u, 0xfefc0001u, 0xfefc0002u, 0xfefc0004u, 0xfefc0000u, 0xfefc00ffu, 0xfefc00feu, 0xfefc00fcu,
0xfefc0100u, 0xfefc0101u, 0xfefc0102u, 0xfefc0104u, 0xfefc0100u, 0xfefc01ffu, 0xfefc01feu, 0xfefc01fcu,
0xfefc0200u, 0xfefc0201u, 0xfefc0202u, 0xfefc0204u, 0xfefc0200u, 0xfefc02ffu, 0xfefc02feu, 0xfefc02fcu,
0xfefc0400u, 0xfefc0401u, 0xfefc0402u, 0xfefc0404u, 0xfefc0400u, 0xfefc04ffu, 0xfefc04feu, 0xfefc04fcu,
0xfefc0000u, 0xfefc0001u, 0xfefc0002u, 0xfefc0004u, 0xfefc0000u, 0xfefc00ffu, 0xfefc00feu, 0xfefc00fcu,
0xfefcff00u, 0xfefcff01u, 0xfefcff02u, 0xfefcff04u, 0xfefcff00u, 0xfefcffffu, 0xfefcfffeu, 0xfefcfffcu,
0xfefcfe00u, 0xfefcfe01u, 0xfefcfe02u, 0xfefcfe04u, 0xfefcfe00u, 0xfefcfeffu, 0xfefcfefeu, 0xfefcfefcu,
0xfefcfc00u, 0xfefcfc01u, 0xfefcfc02u, 0xfefcfc04u, 0xfefcfc00u, 0xfefcfcffu, 0xfefcfcfeu, 0xfefcfcfcu,
0xfc000000u, 0xfc000001u, 0xfc000002u, 0xfc000004u, 0xfc000000u, 0xfc0000ffu, 0xfc0000feu, 0xfc0000fcu,
0xfc000100u, 0xfc000101u, 0xfc000102u, 0xfc000104u, 0xfc000100u, 0xfc0001ffu, 0xfc0001feu, 0xfc0001fcu,
0xfc000200u, 0xfc000201u, 0xfc000202u, 0xfc000204u, 0xfc000200u, 0xfc0002ffu, 0xfc0002feu, 0xfc0002fcu,
0xfc000400u, 0xfc000401u, 0xfc000402u, 0xfc000404u, 0xfc000400u, 0xfc0004ffu, 0xfc0004feu, 0xfc0004fcu,
0xfc000000u, 0xfc000001u, 0xfc000002u, 0xfc000004u, 0xfc000000u, 0xfc0000ffu, 0xfc0000feu, 0xfc0000fcu,
0xfc00ff00u, 0xfc00ff01u, 0xfc00ff02u, 0xfc00ff04u, 0xfc00ff00u, 0xfc00ffffu, 0xfc00fffeu, 0xfc00fffcu,
0xfc00fe00u, 0xfc00fe01u, 0xfc00fe02u, 0xfc00fe04u, 0xfc00fe00u, 0xfc00feffu, 0xfc00fefeu, 0xfc00fefcu,
0xfc00fc00u, 0xfc00fc01u, 0xfc00fc02u, 0xfc00fc04u, 0xfc00fc00u, 0xfc00fcffu, 0xfc00fcfeu, 0xfc00fcfcu,
0xfc010000u, 0xfc010001u, 0xfc010002u, 0xfc010004u, 0xfc010000u, 0xfc0100ffu, 0xfc0100feu, 0xfc0100fcu,
0xfc010100u, 0xfc010101u, 0xfc010102u, 0xfc010104u, 0xfc010100u, 0xfc0101ffu, 0xfc0101feu, 0xfc0101fcu,
0xfc010200u, 0xfc010201u, 0xfc010202u, 0xfc010204u, 0xfc010200u, 0xfc0102ffu, 0xfc0102feu, 0xfc0102fcu,
0xfc010400u, 0xfc010401u, 0xfc010402u, 0xfc010404u, 0xfc010400u, 0xfc0104ffu, 0xfc0104feu, 0xfc0104fcu,
0xfc010000u, 0xfc010001u, 0xfc010002u, 0xfc010004u, 0xfc010000u, 0xfc0100ffu, 0xfc0100feu, 0xfc0100fcu,
0xfc01ff00u, 0xfc01ff01u, 0xfc01ff02u, 0xfc01ff04u, 0xfc01ff00u, 0xfc01ffffu, 0xfc01fffeu, 0xfc01fffcu,
0xfc01fe00u, 0xfc01fe01u, 0xfc01fe02u, 0xfc01fe04u, 0xfc01fe00u, 0xfc01feffu, 0xfc01fefeu, 0xfc01fefcu,
0xfc01fc00u, 0xfc01fc01u, 0xfc01fc02u, 0xfc01fc04u, 0xfc01fc00u, 0xfc01fcffu, 0xfc01fcfeu, 0xfc01fcfcu,
0xfc020000u, 0xfc020001u, 0xfc020002u, 0xfc020004u, 0xfc020000u, 0xfc0200ffu, 0xfc0200feu, 0xfc0200fcu,
0xfc020100u, 0xfc020101u, 0xfc020102u, 0xfc020104u, 0xfc020100u, 0xfc0201ffu, 0xfc0201feu, 0xfc0201fcu,
0xfc020200u, 0xfc020201u, 0xfc020202u, 0xfc020204u, 0xfc020200u, 0xfc0202ffu, 0xfc0202feu, 0xfc0202fcu,
0xfc020400u, 0xfc020401u, 0xfc020402u, 0xfc020404u, 0xfc020400u, 0xfc0204ffu, 0xfc0204feu, 0xfc0204fcu,
0xfc020000u, 0xfc020001u, 0xfc020002u, 0xfc020004u, 0xfc020000u, 0xfc0200ffu, 0xfc0200feu, 0xfc0200fcu,
0xfc02ff00u, 0xfc02ff01u, 0xfc02ff02u, 0xfc02ff04u, 0xfc02ff00u, 0xfc02ffffu, 0xfc02fffeu, 0xfc02fffcu,
0xfc02fe00u, 0xfc02fe01u, 0xfc02fe02u, 0xfc02fe04u, 0xfc02fe00u, 0xfc02feffu, 0xfc02fefeu, 0xfc02fefcu,
0xfc02fc00u, 0xfc02fc01u, 0xfc02fc02u, 0xfc02fc04u, 0xfc02fc00u, 0xfc02fcffu, 0xfc02fcfeu, 0xfc02fcfcu,
0xfc040000u, 0xfc040001u, 0xfc040002u, 0xfc040004u, 0xfc040000u, 0xfc0400ffu, 0xfc0400feu, 0xfc0400fcu,
0xfc040100u, 0xfc040101u, 0xfc040102u, 0xfc040104u, 0xfc040100u, 0xfc0401ffu, 0xfc0401feu, 0xfc0401fcu,
0xfc040200u, 0xfc040201u, 0xfc040202u, 0xfc040204u, 0xfc040200u, 0xfc0402ffu, 0xfc0402feu, 0xfc0402fcu,
0xfc040400u, 0xfc040401u, 0xfc040402u, 0xfc040404u, 0xfc040400u, 0xfc0404ffu, 0xfc0404feu, 0xfc0404fcu,
0xfc040000u, 0xfc040001u, 0xfc040002u, 0xfc040004u, 0xfc040000u, 0xfc0400ffu, 0xfc0400feu, 0xfc0400fcu,
0xfc04ff00u, 0xfc04ff01u, 0xfc04ff02u, 0xfc04ff04u, 0xfc04ff00u, 0xfc04ffffu, 0xfc04fffeu, 0xfc04fffcu,
0xfc04fe00u, 0xfc04fe01u, 0xfc04fe02u, 0xfc04fe04u, 0xfc04fe00u, 0xfc04feffu, 0xfc04fefeu, 0xfc04fefcu,
0xfc04fc00u, 0xfc04fc01u, 0xfc04fc02u, 0xfc04fc04u, 0xfc04fc00u, 0xfc04fcffu, 0xfc04fcfeu, 0xfc04fcfcu,
0xfc000000u, 0xfc000001u, 0xfc000002u, 0xfc000004u, 0xfc000000u, 0xfc0000ffu, 0xfc0000feu, 0xfc0000fcu,
0xfc000100u, 0xfc000101u, 0xfc000102u, 0xfc000104u, 0xfc000100u, 0xfc0001ffu, 0xfc0001feu, 0xfc0001fcu,
0xfc000200u, 0xfc000201u, 0xfc000202u, 0xfc000204u, 0xfc000200u, 0xfc0002ffu, 0xfc0002feu, 0xfc0002fcu,
0xfc000400u, 0xfc000401u, 0xfc000402u, 0xfc000404u, 0xfc000400u, 0xfc0004ffu, 0xfc0004feu, 0xfc0004fcu,
0xfc000000u, 0xfc000001u, 0xfc000002u, 0xfc000004u, 0xfc000000u, 0xfc0000ffu, 0xfc0000feu, 0xfc0000fcu,
0xfc00ff00u, 0xfc00ff01u, 0xfc00ff02u, 0xfc00ff04u, 0xfc00ff00u, 0xfc00ffffu, 0xfc00fffeu, 0xfc00fffcu,
0xfc00fe00u, 0xfc00fe01u, 0xfc00fe02u, 0xfc00fe04u, 0xfc00fe00u, 0xfc00feffu, 0xfc00fefeu, 0xfc00fefcu,
0xfc00fc00u, 0xfc00fc01u, 0xfc00fc02u, 0xfc00fc04u, 0xfc00fc00u, 0xfc00fcffu, 0xfc00fcfeu, 0xfc00fcfcu,
0xfcff0000u, 0xfcff0001u, 0xfcff0002u, 0xfcff0004u, 0xfcff0000u, 0xfcff00ffu, 0xfcff00feu, 0xfcff00fcu,
0xfcff0100u, 0xfcff0101u, 0xfcff0102u, 0xfcff0104u, 0xfcff0100u, 0xfcff01ffu, 0xfcff01feu, 0xfcff01fcu,
0xfcff0200u, 0xfcff0201u, 0xfcff0202u, 0xfcff0204u, 0xfcff0200u, 0xfcff02ffu, 0xfcff02feu, 0xfcff02fcu,
0xfcff0400u, 0xfcff0401u, 0xfcff0402u, 0xfcff0404u, 0xfcff0400u, 0xfcff04ffu, 0xfcff04feu, 0xfcff04fcu,
0xfcff0000u, 0xfcff0001u, 0xfcff0002u, 0xfcff0004u, 0xfcff0000u, 0xfcff00ffu, 0xfcff00feu, 0xfcff00fcu,
0xfcffff00u, 0xfcffff01u, 0xfcffff02u, 0xfcffff04u, 0xfcffff00u, 0xfcffffffu, 0xfcfffffeu, 0xfcfffffcu,
0xfcfffe00u, 0xfcfffe01u, 0xfcfffe02u, 0xfcfffe04u, 0xfcfffe00u, 0xfcfffeffu, 0xfcfffefeu, 0xfcfffefcu,
0xfcfffc00u, 0xfcfffc01u, 0xfcfffc02u, 0xfcfffc04u, 0xfcfffc00u, 0xfcfffcffu, 0xfcfffcfeu, 0xfcfffcfcu,
0xfcfe0000u, 0xfcfe0001u, 0xfcfe0002u, 0xfcfe0004u, 0xfcfe0000u, 0xfcfe00ffu, 0xfcfe00feu, 0xfcfe00fcu,
0xfcfe0100u, 0xfcfe0101u, 0xfcfe0102u, 0xfcfe0104u, 0xfcfe0100u, 0xfcfe01ffu, 0xfcfe01feu, 0xfcfe01fcu,
0xfcfe0200u, 0xfcfe0201u, 0xfcfe0202u, 0xfcfe0204u, 0xfcfe0200u, 0xfcfe02ffu, 0xfcfe02feu, 0xfcfe02fcu,
0xfcfe0400u, 0xfcfe0401u, 0xfcfe0402u, 0xfcfe0404u, 0xfcfe0400u, 0xfcfe04ffu, 0xfcfe04feu, 0xfcfe04fcu,
0xfcfe0000u, 0xfcfe0001u, 0xfcfe0002u, 0xfcfe0004u, 0xfcfe0000u, 0xfcfe00ffu, 0xfcfe00feu, 0xfcfe00fcu,
0xfcfeff00u, 0xfcfeff01u, 0xfcfeff02u, 0xfcfeff04u, 0xfcfeff00u, 0xfcfeffffu, 0xfcfefffeu, 0xfcfefffcu,
0xfcfefe00u, 0xfcfefe01u, 0xfcfefe02u, 0xfcfefe04u, 0xfcfefe00u, 0xfcfefeffu, 0xfcfefefeu, 0xfcfefefcu,
0xfcfefc00u, 0xfcfefc01u, 0xfcfefc02u, 0xfcfefc04u, 0xfcfefc00u, 0xfcfefcffu, 0xfcfefcfeu, 0xfcfefcfcu,
0xfcfc0000u, 0xfcfc0001u, 0xfcfc0002u, 0xfcfc0004u, 0xfcfc0000u, 0xfcfc00ffu, 0xfcfc00feu, 0xfcfc00fcu,
0xfcfc0100u, 0xfcfc0101u, 0xfcfc0102u, 0xfcfc0104u, 0xfcfc0100u, 0xfcfc01ffu, 0xfcfc01feu, 0xfcfc01fcu,
0xfcfc0200u, 0xfcfc0201u, 0xfcfc0202u, 0xfcfc0204u, 0xfcfc0200u, 0xfcfc02ffu, 0xfcfc02feu, 0xfcfc02fcu,
0xfcfc0400u, 0xfcfc0401u, 0xfcfc0402u, 0xfcfc0404u, 0xfcfc0400u, 0xfcfc04ffu, 0xfcfc04feu, 0xfcfc04fcu,
0xfcfc0000u, 0xfcfc0001u, 0xfcfc0002u, 0xfcfc0004u, 0xfcfc0000u, 0xfcfc00ffu, 0xfcfc00feu, 0xfcfc00fcu,
0xfcfcff00u, 0xfcfcff01u, 0xfcfcff02u, 0xfcfcff04u, 0xfcfcff00u, 0xfcfcffffu, 0xfcfcfffeu, 0xfcfcfffcu,
0xfcfcfe00u, 0xfcfcfe01u, 0xfcfcfe02u, 0xfcfcfe04u, 0xfcfcfe00u, 0xfcfcfeffu, 0xfcfcfefeu, 0xfcfcfefcu,
0xfcfcfc00u, 0xfcfcfc01u, 0xfcfcfc02u, 0xfcfcfc04u, 0xfcfcfc00u, 0xfcfcfcffu, 0xfcfcfcfeu, 0xfcfcfcfcu
};

// One code byte of the family's 2-bit form (four codes, {-4,-1,1,4}) -> the four int8 values.
__device__ const uint32_t g_q2fpx_byte4_pf[256] = {
0xfcfcfcfcu, 0xfcfcfcffu, 0xfcfcfc01u, 0xfcfcfc04u, 0xfcfcfffcu, 0xfcfcffffu, 0xfcfcff01u, 0xfcfcff04u,
0xfcfc01fcu, 0xfcfc01ffu, 0xfcfc0101u, 0xfcfc0104u, 0xfcfc04fcu, 0xfcfc04ffu, 0xfcfc0401u, 0xfcfc0404u,
0xfcfffcfcu, 0xfcfffcffu, 0xfcfffc01u, 0xfcfffc04u, 0xfcfffffcu, 0xfcffffffu, 0xfcffff01u, 0xfcffff04u,
0xfcff01fcu, 0xfcff01ffu, 0xfcff0101u, 0xfcff0104u, 0xfcff04fcu, 0xfcff04ffu, 0xfcff0401u, 0xfcff0404u,
0xfc01fcfcu, 0xfc01fcffu, 0xfc01fc01u, 0xfc01fc04u, 0xfc01fffcu, 0xfc01ffffu, 0xfc01ff01u, 0xfc01ff04u,
0xfc0101fcu, 0xfc0101ffu, 0xfc010101u, 0xfc010104u, 0xfc0104fcu, 0xfc0104ffu, 0xfc010401u, 0xfc010404u,
0xfc04fcfcu, 0xfc04fcffu, 0xfc04fc01u, 0xfc04fc04u, 0xfc04fffcu, 0xfc04ffffu, 0xfc04ff01u, 0xfc04ff04u,
0xfc0401fcu, 0xfc0401ffu, 0xfc040101u, 0xfc040104u, 0xfc0404fcu, 0xfc0404ffu, 0xfc040401u, 0xfc040404u,
0xfffcfcfcu, 0xfffcfcffu, 0xfffcfc01u, 0xfffcfc04u, 0xfffcfffcu, 0xfffcffffu, 0xfffcff01u, 0xfffcff04u,
0xfffc01fcu, 0xfffc01ffu, 0xfffc0101u, 0xfffc0104u, 0xfffc04fcu, 0xfffc04ffu, 0xfffc0401u, 0xfffc0404u,
0xfffffcfcu, 0xfffffcffu, 0xfffffc01u, 0xfffffc04u, 0xfffffffcu, 0xffffffffu, 0xffffff01u, 0xffffff04u,
0xffff01fcu, 0xffff01ffu, 0xffff0101u, 0xffff0104u, 0xffff04fcu, 0xffff04ffu, 0xffff0401u, 0xffff0404u,
0xff01fcfcu, 0xff01fcffu, 0xff01fc01u, 0xff01fc04u, 0xff01fffcu, 0xff01ffffu, 0xff01ff01u, 0xff01ff04u,
0xff0101fcu, 0xff0101ffu, 0xff010101u, 0xff010104u, 0xff0104fcu, 0xff0104ffu, 0xff010401u, 0xff010404u,
0xff04fcfcu, 0xff04fcffu, 0xff04fc01u, 0xff04fc04u, 0xff04fffcu, 0xff04ffffu, 0xff04ff01u, 0xff04ff04u,
0xff0401fcu, 0xff0401ffu, 0xff040101u, 0xff040104u, 0xff0404fcu, 0xff0404ffu, 0xff040401u, 0xff040404u,
0x01fcfcfcu, 0x01fcfcffu, 0x01fcfc01u, 0x01fcfc04u, 0x01fcfffcu, 0x01fcffffu, 0x01fcff01u, 0x01fcff04u,
0x01fc01fcu, 0x01fc01ffu, 0x01fc0101u, 0x01fc0104u, 0x01fc04fcu, 0x01fc04ffu, 0x01fc0401u, 0x01fc0404u,
0x01fffcfcu, 0x01fffcffu, 0x01fffc01u, 0x01fffc04u, 0x01fffffcu, 0x01ffffffu, 0x01ffff01u, 0x01ffff04u,
0x01ff01fcu, 0x01ff01ffu, 0x01ff0101u, 0x01ff0104u, 0x01ff04fcu, 0x01ff04ffu, 0x01ff0401u, 0x01ff0404u,
0x0101fcfcu, 0x0101fcffu, 0x0101fc01u, 0x0101fc04u, 0x0101fffcu, 0x0101ffffu, 0x0101ff01u, 0x0101ff04u,
0x010101fcu, 0x010101ffu, 0x01010101u, 0x01010104u, 0x010104fcu, 0x010104ffu, 0x01010401u, 0x01010404u,
0x0104fcfcu, 0x0104fcffu, 0x0104fc01u, 0x0104fc04u, 0x0104fffcu, 0x0104ffffu, 0x0104ff01u, 0x0104ff04u,
0x010401fcu, 0x010401ffu, 0x01040101u, 0x01040104u, 0x010404fcu, 0x010404ffu, 0x01040401u, 0x01040404u,
0x04fcfcfcu, 0x04fcfcffu, 0x04fcfc01u, 0x04fcfc04u, 0x04fcfffcu, 0x04fcffffu, 0x04fcff01u, 0x04fcff04u,
0x04fc01fcu, 0x04fc01ffu, 0x04fc0101u, 0x04fc0104u, 0x04fc04fcu, 0x04fc04ffu, 0x04fc0401u, 0x04fc0404u,
0x04fffcfcu, 0x04fffcffu, 0x04fffc01u, 0x04fffc04u, 0x04fffffcu, 0x04ffffffu, 0x04ffff01u, 0x04ffff04u,
0x04ff01fcu, 0x04ff01ffu, 0x04ff0101u, 0x04ff0104u, 0x04ff04fcu, 0x04ff04ffu, 0x04ff0401u, 0x04ff0404u,
0x0401fcfcu, 0x0401fcffu, 0x0401fc01u, 0x0401fc04u, 0x0401fffcu, 0x0401ffffu, 0x0401ff01u, 0x0401ff04u,
0x040101fcu, 0x040101ffu, 0x04010101u, 0x04010104u, 0x040104fcu, 0x040104ffu, 0x04010401u, 0x04010404u,
0x0404fcfcu, 0x0404fcffu, 0x0404fc01u, 0x0404fc04u, 0x0404fffcu, 0x0404ffffu, 0x0404ff01u, 0x0404ff04u,
0x040401fcu, 0x040401ffu, 0x04040101u, 0x04040104u, 0x040404fcu, 0x040404ffu, 0x04040401u, 0x04040404u
};

// The sub-block as 32 int8 (q[0..7], natural order) and its scales (s0: values 0-15, s1: 16-31).
template <int T, int NW>
__device__ __forceinline__ void convert(const uint32_t (&w)[NW], const uint8_t* grid, const uint32_t (&kv)[4],
                                        uint32_t (&q)[8], float& s0, float& s1, const uint4* sgn = nullptr) {
    if constexpr (T == T_Q4_K || T == T_Q5_K) {
        const int ib = (int) (w[9] >> 24), sh = 4 * (ib & 1);
        uint32_t sc, mn;
        if (ib < 4) { sc = w[9] & 63; mn = (w[9] >> 8) & 63; }
        else {
            sc = ((w[9] & 0xF) | (((w[9] >> 8) & 0xC0) >> 2));   // sc[ib + 4] & 15 | (sc[ib - 4] >> 6) << 4
            mn = (((w[9]) >> 4) & 0xF) | (((w[9] >> 16) & 0xC0) >> 2);   // sc[ib + 4] >> 4 | (sc[ib] >> 6) << 4
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            q[k] = (w[k] >> sh) & 0x0F0F0F0Fu;
            if constexpr (T == T_Q5_K) q[k] |= ((w[10 + k] >> ib) & 0x01010101u) << 4;
        }
        s0 = half_at(w[8]) * (float) sc;
        s1 = -(half_at(w[8] >> 16) * (float) mn);
    } else if constexpr (T == T_Q5_1) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t lo = ((w[4] >> (4 * k)) & 0xF) * 0x00204081u, hi = ((w[4] >> (16 + 4 * k)) & 0xF) * 0x00204081u;
            q[k] = (w[k] & 0x0F0F0F0Fu) | ((lo & 0x01010101u) << 4);
            q[4 + k] = ((w[k] >> 4) & 0x0F0F0F0Fu) | ((hi & 0x01010101u) << 4);
        }
        s0 = half_at(w[5]);
        s1 = half_at(w[5] >> 16);
    } else if constexpr (T == T_Q8_0) {
#pragma unroll
        for (int k = 0; k < 8; ++k) q[k] = w[k];
        s0 = s1 = half_at(w[8]);
    } else if constexpr (T == T_IQ2_XXS) {
        const uint2* g = (const uint2*) grid;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e = g[(w[0] >> (8 * l)) & 255];
#if defined(__HIPCC__)
            signed8t(e.x, e.y, sgn[(w[1] >> (7 * l)) & 127], q[2 * l], q[2 * l + 1]);
#else
            signed8(e.x, e.y, unpack_ksigns(w[1] >> (7 * l)), q[2 * l], q[2 * l + 1]);
#endif
        }
        s0 = s1 = half_at(w[2]) * (float) ((w[1] >> 27) | 1) * 0.125f;
    } else if constexpr (T == T_IQ2_XS) {
        const uint2* g = (const uint2*) grid;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t c = (w[l >> 1] >> (16 * (l & 1))) & 0xFFFF;
            const uint2 e = g[c & 511];
#if defined(__HIPCC__)
            signed8t(e.x, e.y, sgn[(c >> 9) & 127], q[2 * l], q[2 * l + 1]);
#else
            signed8(e.x, e.y, unpack_ksigns(c >> 9), q[2 * l], q[2 * l + 1]);
#endif
        }
        const float d = half_at(w[2]);
        const uint32_t sc = w[2] >> 16;
        s0 = d * (float) (2 * (sc & 15) + 1) * 0.125f;
        s1 = d * (float) (2 * ((sc >> 4) & 15) + 1) * 0.125f;
    } else if constexpr (T == T_IQ2_S) {
        const uint2* g = (const uint2*) grid;
        const uint32_t qh = (w[2] >> 16) & 255;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e = g[((w[0] >> (8 * l)) & 255) | ((qh << (8 - 2 * l)) & 0x300)];
#if defined(__HIPCC__)
            signed8t(e.x, e.y, sgn[(w[1] >> (8 * l)) & 255], q[2 * l], q[2 * l + 1]);
#else
            signed8(e.x, e.y, ((w[1] >> (8 * l)) & 255) * 0x01010101u, q[2 * l], q[2 * l + 1]);
#endif
        }
        const float d = half_at(w[2]);
        const uint32_t sc = w[2] >> 24;
        s0 = d * (float) (2 * (sc & 15) + 1) * 0.125f;
        s1 = d * (float) (2 * (sc >> 4) + 1) * 0.125f;
    } else if constexpr (T == T_IQ3_XXS) {
        const uint32_t* g = (const uint32_t*) grid;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i0 = (w[l >> 1] >> (16 * (l & 1))) & 255, i1 = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255;
#if defined(__HIPCC__)
            signed8t(g[i0], g[i1], sgn[(w[2] >> (7 * l)) & 127], q[2 * l], q[2 * l + 1]);
#else
            signed8(g[i0], g[i1], unpack_ksigns(w[2] >> (7 * l)), q[2 * l], q[2 * l + 1]);
#endif
        }
        s0 = s1 = half_at(w[3]) * (float) (2 * (w[2] >> 28) + 1) * 0.25f;
    } else if constexpr (T == T_IQ3_S) {
        const uint32_t* g = (const uint32_t*) grid;
        const uint32_t qh = (w[3] >> 16) & 255;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i0 = (w[l >> 1] >> (16 * (l & 1))) & 255, i1 = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255;
#if defined(__HIPCC__)
            signed8t(g[i0 | ((qh << (8 - 2 * l)) & 256)], g[i1 | ((qh << (7 - 2 * l)) & 256)],
                     sgn[(w[2] >> (8 * l)) & 255], q[2 * l], q[2 * l + 1]);
#else
            signed8(g[i0 | ((qh << (8 - 2 * l)) & 256)], g[i1 | ((qh << (7 - 2 * l)) & 256)],
                    ((w[2] >> (8 * l)) & 255) * 0x01010101u, q[2 * l], q[2 * l + 1]);
#endif
        }
        s0 = s1 = half_at(w[3]) * (float) (1 + 2 * (w[3] >> 24));
    } else if constexpr (T == T_IQ4_XS || T == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 4; ++k) table16(w[k], kv, q[k], q[4 + k]);
        s0 = s1 = T == T_IQ4_XS ? half_at(w[4]) * (float) ((int) (w[4] >> 16) - 32) : half_at(w[4]);
    } else if constexpr (T == T_Q4_0_ROCMFP4 || T == T_Q4_0_ROCMFP4_FAST) {
        // The split-halves nibble: element j (0..15) is the low nibble of qs[j], element 16 + j the high nibble
        // (rocmfpx_block_code's convention in strata/kernels/rocmfp4.hpp).  The codes are the family's signed
        // 16-value codebook, the scales UE4M3 - one for the block (FAST), or one per 16 values.  rocmfp4_scale
        // already returns the float the dot multiplies by.
        // NOTE: BOTH launch paths must dispatch this type (native_w11_kernel's STRATA_NW_D chain too); missing it
        // there silently reads the 17-byte block as IQ4_NL's 18 and decodes the whole model to zeros.
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            // (findings 8dw) one hardware byte-permute per word yields both nibble groups, which is what
            // table16 does one branch above for IQ4_NL and __byte_perm does one branch below for Q2_0 - the
            // arithmetic codebook was the odd one out in this same function.  Bitwise: 8dt/8du's proof, and the
            // lookup reads only bits 0-3 of each byte, so the masks the two calls needed are redundant.
            const int2 cv = strata::kernels::rocmfp4_table_lookup((int) w[k]);
            q[k] = (uint32_t) cv.x;
            q[4 + k] = (uint32_t) cv.y;
        }
        s0 = strata::kernels::rocmfp4_scale((uint8_t) (w[4] & 0xff));
        s1 = T == T_Q4_0_ROCMFP4_FAST ? s0 : strata::kernels::rocmfp4_scale((uint8_t) ((w[4] >> 8) & 0xff));
    } else if constexpr (T == T_Q2_0_ROCMFPX) {
        // 32 two-bit codes over {-4, -1, 1, 4}, two UE4M3 scales of 16 values each.
        if constexpr (STRATA_ABL_CONV) {
            // ABLATION (build with -DSTRATA_ABL_CONV=1): the same kernel with a trivial decode - timing only, values wrong.
#pragma unroll
            for (int k = 0; k < 8; ++k) q[k] = 0x01010101u;
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) q[k] = g_q2fpx_byte4_pf[(w[k >> 2] >> (8 * (k & 3))) & 0xFF];
        }
        s0 = strata::kernels::rocmfp4_scale((uint8_t) (w[2] & 0xff));
        s1 = strata::kernels::rocmfp4_scale((uint8_t) ((w[2] >> 8) & 0xff));
    } else if constexpr (T == T_Q3_0_ROCMFPX) {
        // 3-bit codes, magnitudes {0, 1, 2, 4} with bit 2 as the sign, two UE4M3 scales of 16 values each.
        // Two 12-bit lookups a group, the same table the decode dot uses (8i102): the per-code form below cost ~160 bit
        // operations a block against the 8 DP4A the block needs.
        uint8_t b[12];
#pragma unroll
        for (int k = 0; k < 12; ++k) b[k] = (uint8_t) ((w[k >> 2] >> (8 * (k & 3))) & 0xFF);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t key = (uint32_t) b[3 * g] | ((uint32_t) b[3 * g + 1] << 8) | ((uint32_t) b[3 * g + 2] << 16);
            q[2 * g] = g_fp3_nib4_tab_pf[key & 0xFFFu];
            q[2 * g + 1] = g_fp3_nib4_tab_pf[(key >> 12) & 0xFFFu];
        }
        s0 = strata::kernels::rocmfp4_scale((uint8_t) (w[3] & 0xff));
        s1 = strata::kernels::rocmfp4_scale((uint8_t) ((w[3] >> 8) & 0xff));
    } else {   // Q2_0: code - 1 via a byte table {-1, 0, 1, 2}
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const uint32_t c = (w[h >> 1] >> (16 * (h & 1))) & 0xFFFF;
            const uint32_t qe = __byte_perm(0x020100FFu, 0x020100FFu, c & 0x7777);
            const uint32_t qo = __byte_perm(0x020100FFu, 0x020100FFu, (c >> 2) & 0x7777);
            q[2 * h] = __byte_perm(qe, qo, 0x5140);
            q[2 * h + 1] = __byte_perm(qe, qo, 0x7362);
        }
        s0 = s1 = half_at(w[2]);
    }
}

template <int T> __device__ __forceinline__ const void* grid_src() {
    if constexpr (T == T_IQ2_XXS) return iq2xxs_grid;
    else if constexpr (T == T_IQ2_XS) return iq2xs_grid;
    else if constexpr (T == T_IQ2_S) return iq2s_grid;
    else if constexpr (T == T_IQ3_XXS) return iq3xxs_grid;
    else if constexpr (T == T_IQ3_S) return iq3s_grid;
    else return nullptr;
}
#endif

// One work item = (TR routed rows of expert e - one or two of group()'s 64-row tiles -, a block of WR weight rows);
// a persistent grid walks the batch's items.  GU: gate/up rows of WR / 2 features (format WT) against the rows'
// tokens' activations, SwiGLU, H to int8 per 32 features into `out`.  !GU: down rows (format WT) against H, FP32 into
// `dm`.  Warp (wf, wt): weight rows 64 wf.. as four m16 tiles (GU: a tile = 8 features, gate rows as mma rows 0-7 and
// up rows as 8-15, so a lane holds gate and up of one feature), routed rows 16 wt.. as two n8.
template <int WT, bool GU, int WW>
__global__ void __launch_bounds__(THREADS, 1)
native_kernel(const Batch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
              const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int TR = tile_rows(WW), WR = weight_rows(WW);
    constexpr int WT_BYTES = WR * WLD, WS_FLOATS = WR * 4, ACT_STAGE = TR * AB;
    constexpr int NS = (GU ? GU_ROWS_K : D_ROWS_K) / 64;   // 64-value stages along K
    constexpr int NFB = (GU ? 1280 : 2560) / WR;          // weight-row blocks per tile
    constexpr int ACT_LD = NS * AB;                       // bytes per activation row: 3200 (a token), 800 (a row's H)
    constexpr int BS = block_bytes(WT);
    constexpr bool K16 = per16(WT);
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* wt = smem;                                               // [2][WR][WLD] decoded int8 weights
    float* ws = (float*) (smem + 2 * WT_BYTES);                       // [2][WR][4] their scales per 16 values
    uint8_t* stages = (uint8_t*) (ws + 2 * WS_FLOATS);                // [ASTAGES][TR][AB] activations
    int* srow = (int*) (stages + ASTAGES * ACT_STAGE);                // [TR] the activation row of each tile row
    uint8_t* sgrid = (uint8_t*) (srow + TR);                          // the codebook

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
    const int wf = warp % WW, nb0 = 16 * (warp / WW);
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        for (int i = tid; i < grid_bytes(WT) / 4; i += THREADS) ((uint32_t*) sgrid)[i] = gs[i];
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_XS || WT == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
    // Local weight rows: m tile i of warp wf is rows 64 wf + 16 i.. (mma rows g and g + 8: rows +g and +8+g).  For
    // gate/up a tile is 8 features, its gate rows then its up rows, so a lane holds gate and up of one feature.  The
    // fragments come by ldmatrix: lane l gives the address of row (l & 7) of matrix l >> 3 - A: {rows 0-7, rows 8-15}
    // x {bytes 0-15, 16-31} of a 32-value chunk; B: {tokens nb0 + 0-7, + 8-15} x {bytes 0-15, 16-31}.
    const int lm = lane >> 3, l8 = lane & 7;
    const int a_off = (64 * wf + 8 * (lm & 1) + l8) * WLD + 16 * (lm >> 1);
    const int b_off = (nb0 + 8 * (lm >> 1) + l8) * AB + 16 * (lm & 1);
    // this thread's decode unit (the first 2 WR threads): local weight row ur, sub-block uj of each stage
    const bool dec = tid < 2 * WR;
    const int ur = dec ? tid >> 1 : 0, uj = tid & 1;
    const int t0 = tb.ts[b.e0], nwork = (tb.ts[b.e1] - t0) * NFB;
    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[t0 + w / NFB];
        const int fb = w % NFB, e = tl.x, row0 = tl.y;
        if ((row0 - tb.off[e]) % TR != 0) continue;              // a 64-row tile inside an earlier item's TR rows
        const int nrows = min(TR, tb.off[e + 1] - row0);
        const uint8_t* blob = b.blob[e - b.e0];
        const int rbase = fb * WR;
        // local row ur: gate/up - feature (WR / 2) fb + 8 (ur >> 4) + (ur & 7), its up row when bit 3 is set
        const uint8_t* wrow = GU ? blob + ((ur & 8) ? geo.up_off : 0) +
                                       (size_t) (fb * (WR / 2) + 8 * (ur >> 4) + (ur & 7)) * geo.gu_row
                                 : blob + geo.down_off + (size_t) (rbase + ur) * geo.d_row;
        auto unit = [&](int s) -> const uint8_t* {                  // the block of stage s's sub-block
            if (GU) return wrow + (s >> 2) * BS;
            return d_pair(WT) ? wrow + (2 * s + uj) * BS : wrow + s * BS;
        };
        auto sub = [&](int s) { return GU ? 2 * (s & 3) + uj : uj; };
        // the weight bytes into L2 ahead of the register loads (one stage ahead only - less than a DRAM round trip):
        // gate/up PF super-blocks ahead (the row's two threads take a block's first and last line), down the whole row
        // slice at once (180 or 360 bytes a row)
        constexpr int PF = 2;
        auto prefetch_sb = [&](int sb) {
            if (dec && sb < GU_ROWS_K / 256) pf_l2(wrow + sb * BS + (uj ? BS - 1 : 0));
        };
        if (GU) {
#pragma unroll
            for (int sb = 0; sb < PF; ++sb) prefetch_sb(sb);
        } else if (dec) {
            for (size_t o = 128 * (size_t) uj; o < geo.d_row + 127; o += 256) pf_l2(wrow + min(o, geo.d_row - 1));
        }
        __syncthreads();                                          // the previous item is done with the buffers
        if (tid < TR) srow[tid] = tid < nrows ? (GU ? src[row0 + tid] : row0 + tid) : -1;
        __syncthreads();                                          // srow
        // the rows past the item's end are not loaded: a warp entirely past it skips the products, and the columns
        // of a partial one are never written (no reduction mixes columns)
        auto load_act = [&](int s) {
            uint8_t* st = stages + (s % ASTAGES) * ACT_STAGE;
            for (int c = tid; c < TR * 5; c += THREADS) {
                const int r = c / 5, q = c % 5;
                if (r < nrows) cp16(st + r * AB + q * 16, act + (size_t) srow[r] * ACT_LD + s * AB + q * 16);
            }
        };
        auto put = [&](const uint32_t (&raw)[5], int buf) {
            if (!dec) return;
            uint32_t q[8];
            float s0, s1;
            convert<WT>(raw, sgrid, kv, q, s0, s1);
            uint4* d = (uint4*) (wt + buf * WT_BYTES + ur * WLD + 32 * uj);
            d[0] = make_uint4(q[0], q[1], q[2], q[3]);
            d[1] = make_uint4(q[4], q[5], q[6], q[7]);
            *(float2*) (ws + buf * WS_FLOATS + ur * 4 + 2 * uj) = make_float2(s0, s1);
        };
#pragma unroll
        for (int s = 0; s < ASTAGES - 1; ++s) {
            if (s < NS) load_act(s);
            cp_commit();
        }
        uint32_t raw[5] = {0, 0, 0, 0, 0};
        if (dec) load_unit<WT>(unit(0), sub(0), raw);
        put(raw, 0);
        if (dec) load_unit<WT>(unit(1), sub(1), raw);
        // a warp whose rows are all past the tile's end only takes part in the loads
        const bool on0 = nb0 < nrows, on1 = nb0 + 8 < nrows;
        float acc[4][2][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int n = 0; n < 2; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;
        for (int s = 0; s < NS; ++s) {
            cp_wait<ASTAGES - 2>();
            __syncthreads();
            if (s + ASTAGES - 1 < NS) load_act(s + ASTAGES - 1);
            cp_commit();
            if (GU && (s & 3) == 0) prefetch_sb((s >> 2) + PF);
            if (on0) {
                const uint8_t* W = wt + (s & 1) * WT_BYTES;
                const float* S = ws + (s & 1) * WS_FLOATS;
                const uint8_t* sa = stages + (s % ASTAGES) * ACT_STAGE;
                // the stage's scales: per weight row 4 (per 16 values), per routed row 2 (per 32)
                float2 dx[2][2];                                  // [n8 tile][column 2 tig + cc]
#pragma unroll
                for (int n = 0; n < 2; ++n)
#pragma unroll
                    for (int cc = 0; cc < 2; ++cc) dx[n][cc] = *(const float2*) (sa + (nb0 + 8 * n + 2 * tig + cc) * AB + 64);
#pragma unroll
                for (int h = 0; h < 2; ++h) {                     // the stage's two 32-value halves
                    uint32_t bq[4];                               // {n0 bytes 0-15, n0 16-31, n1 0-15, n1 16-31}
                    ldsm4(bq, sa + b_off + 32 * h);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t a[4];                            // {rows g, g + 8} x {bytes 0-15, 16-31}
                        ldsm4(a, W + a_off + 16 * i * WLD + 32 * h);
                        const float2 swa = *(const float2*) (S + (64 * wf + 16 * i + g) * 4 + 2 * h);
                        const float2 swb = *(const float2*) (S + (64 * wf + 16 * i + 8 + g) * 4 + 2 * h);
                        const float wa0 = swa.x, wa1 = swa.y, wb0 = swb.x, wb1 = swb.y;
#pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            if (n == 1 && !on1) break;
                            if constexpr (K16) {
                                // a scale per 16 weights: the two halves' dots, each times its scale, then d_x
                                int d0[4], d1[4];
                                mma16(d0, a[0], a[1], bq[2 * n]);
                                mma16(d1, a[2], a[3], bq[2 * n + 1]);
#pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    const float v = fmaf(q < 2 ? wa1 : wb1, dotf(d1[q]), (q < 2 ? wa0 : wb0) * dotf(d0[q]));
                                    acc[i][n][q] = fmaf(h ? dx[n][q & 1].y : dx[n][q & 1].x, v, acc[i][n][q]);
                                }
                            } else {
                                int d[4];
                                mma32(d, a, bq[2 * n], bq[2 * n + 1]);
#pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    const float p = (q < 2 ? wa0 : wb0) * (h ? dx[n][q & 1].y : dx[n][q & 1].x);
                                    acc[i][n][q] = fmaf(p, dotf(d[q]), acc[i][n][q]);
                                }
                            }
                        }
                    }
                }
            }
            // the next stage's weights (into the other buffer, read after the next barrier).  (Decoding them before
            // this stage's products instead was slower on the RTX 5070: a layer of 2048 / 3584 / 8192 tokens, IQ2_S
            // 5.2 / 9.5 / 17.5 ms -> 6.0 / 10.2 / 18.3.)
            if (s + 1 < NS) {
                put(raw, (s + 1) & 1);
                if (dec && s + 2 < NS) load_unit<WT>(unit(s + 2), sub(s + 2), raw);
            }
        }
        if (!on0) continue;
        if (GU) {
            // SwiGLU of feature (WR / 2) fb + 32 wf + 8 i + g (lane g of m tile i: rows 64 wf + 16 i + g and + 8), tile
            // rows nb0 + 8 n + 2 tig + c; H to int8 per row over the warp's 32 features (one 32-value half-block of the
            // down product's K)
            const int blk = WW * fb + wf;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                if (n == 1 && !on1) break;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    float h[4], am = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float gt = acc[i][n][c], up = acc[i][n][2 + c];
                        h[i] = (STRATA_ABL_EXP ? gt : gt / (1.0f + __expf(-gt))) * up;
                        am = fmaxf(am, fabsf(h[i]));
                    }
#pragma unroll
                    for (int o = 4; o < 32; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
                    const int r = nb0 + 8 * n + 2 * tig + c;
                    if (r < nrows) {
                        uint8_t* o = out + (size_t) (row0 + r) * (10 * AB) + (blk >> 1) * AB;
                        const int hh = blk & 1;
#pragma unroll
                        for (int i = 0; i < 4; ++i) o[32 * hh + 8 * i + g] = (uint8_t) (int8_t) __float2int_rn(h[i] * inv);
                        if (g == 0) *(float*) (o + 64 + 4 * hh) = am / 127.0f;
                    }
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int r = nb0 + 8 * n + 2 * tig + (q & 1);
                        if (r < nrows) dm[(size_t) (row0 + r) * 2560 + rbase + 64 * wf + 16 * i + 8 * (q >> 1) + g] = acc[i][n][q];
                    }
                }
        }
    }
#endif
}

#if defined(__HIPCC__)
// ---- Aurora (S23): the native packs' fused experts on gfx11 (RDNA3 / RDNA3.5) matrix cores, v_wmma_i32_16x16x16_iu8
// (wave32).  The CUDA kernel's arithmetic: a 32-value sub-block decoded to int8 (load_unit / convert above) and its
// scales; per 32 values the int32 dot starts from MAGIC (the C operand), so as_float(d) - 1.5 * 2^23 is the dot; the
// formats with a scale per 16 values take each 16-value k-step's dot alone.  Fragments (gfx11): A lane l holds the 16
// k of row l % 16 (lanes 16..31 repeat lanes 0..15), B lane l the 16 k of column l % 16, C/D lane l holds
// D[2i + l / 16][l % 16].  Both operands are in natural order: the decoded weights (LDS, double-buffered) and the
// activations (quant_act_nat_kernel; read by each lane from global/L2, a stage ahead).
// A work item = NW_ROWS weight rows x a 64-row tile; 8 waves: 4 along the weight rows (32 each) x 2 along the tile
// (32 each), each 2 x 2 WMMA tiles.  Gate/up: local row r is feature r / 2, its gate (r even) or up (r odd) row, so a
// lane pair l, l + 16 holds gate and up of one feature.
// gfx12 (RDNA4: gfx1200 / gfx1201, wave32) has the same instruction with another layout (checked on gfx1201, R9700):
// A lane l holds A[l % 16][8 (l / 16) + j], B lane l B[8 (l / 16) + j][l % 16] (j = 0..7: 8 int8, two VGPRs, no
// replication), C/D lane l holds D[8 (l / 16) + i][l % 16].  A WMMA still contracts 16 k; lane half hi supplies k
// 8 hi .. 8 hi + 7 of them, so a 16-value k-step is still one WMMA (the K16 scales stay per WMMA).  NW_DROW is the
// D row of a lane's element i; on gfx12 a lane's 8 rows are consecutive, so a feature's gate (even local row) and up
// (odd) sit in one lane (elements 2j, 2j + 1) and the SwiGLU needs no cross-lane exchange.
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define STRATA_NAT_W11 1
#else
#define STRATA_NAT_W11 0
#endif
#if defined(__gfx1200__) || defined(__gfx1201__)
#define STRATA_NAT_W12 1
#else
#define STRATA_NAT_W12 0
#endif
#define STRATA_NAT_WMMA (STRATA_NAT_W11 || STRATA_NAT_W12)
#if STRATA_NAT_W12
#define NW_DROW(i, hi) (8 * (hi) + (i))
#else
#define NW_DROW(i, hi) (2 * (i) + (hi))
#endif
// The VGPR cap of the occupancy variant (amdgpu_waves_per_eu).  8 was measured against ROCm 7's clang; clang 22 (ROCm 7.10)
// computes wrong results with it (#1180: gfx1100, every run), so there the cap is off.  -DSTRATA_W_LB=N sets it.
#if defined(STRATA_W_LB)
constexpr int NW_LB = STRATA_W_LB;
#elif defined(__clang_major__) && __clang_major__ >= 22
constexpr int NW_LB = 1;
#else
constexpr int NW_LB = 8;
#endif
typedef int nw_i4 __attribute__((ext_vector_type(4)));
typedef int nw_i2 __attribute__((ext_vector_type(2)));
typedef int nw_i8 __attribute__((ext_vector_type(8)));
// NW_ROWS is 128.  Halving it (to halve the weight-buffer LDS) is not available: the ALIAS instantiation's
// static_assert wants kTileRows * 65 * 4 <= 2 * NW_ROWS * WLD, and 2 * 64 * 80 = 10240 < 64 * 260.  So the LDS
// budget can only be moved from inside the tile shape, not from the row count alone.
#ifndef STRATA_NW_ROWS
#define STRATA_NW_ROWS 128
#endif
constexpr int NW_ROWS = STRATA_NW_ROWS;
constexpr int NW_THREADS = 256;

// one A / B fragment: gfx11 16 int8 per lane (uint4), gfx12 8 (uint2)
#if STRATA_NAT_W12
typedef uint2 nw_frag;
typedef nw_i2 nw_ab;
__device__ __forceinline__ nw_ab nw_v(uint2 v) { return nw_ab{(int) v.x, (int) v.y}; }
#else
typedef uint4 nw_frag;
typedef nw_i4 nw_ab;
__device__ __forceinline__ nw_ab nw_v(uint4 v) { return nw_ab{(int) v.x, (int) v.y, (int) v.z, (int) v.w}; }
#endif
// (findings 8p) the fp16 fragment shapes and their MMA: 16 halves a lane for A and B, 8 floats accumulated.
// Named apart from wmma_gemm.cu's h16/f8 so the two headers cannot collide in a translation unit.
typedef _Float16 nw_h16 __attribute__((ext_vector_type(16)));
typedef float nw_f8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ nw_f8 nw_wmma_f16(nw_h16 a, nw_h16 b, nw_f8 c) {
#if STRATA_NAT_W11
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    __builtin_trap();
    return c;
#endif
}

__device__ __forceinline__ nw_i8 nw_wmma(nw_ab a, nw_ab b, nw_i8 c) {
#if STRATA_NAT_W11
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#elif STRATA_NAT_W12
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#else
    __builtin_trap();
    return c;
#endif
}

// W (X1): ALIAS = the H tile lives on the weight buffers (one extra barrier); LB > 0 = amdgpu_waves_per_eu(LB) (VGPR cap).
// Disable both with -DSTRATA_W_NO_OCC (the launch sites then use <WT, GU, false, 0> and grid factor wgp_blocks).
// (findings 8p/8ee) F16: the gate/up inner loop in fp16 with the scale folded into the fragment.  The int8
// codes stay in `wt` (so the shared-memory geometry, the sizing and the occupancy tuning are untouched), the
// lane decodes its own 16 halves from them - one `ws` read a fragment instead of eight - and the fp16 MMA
// accumulates the scales, so the epilogue and its operands are gone.  8ee measured this form equal to staging
// the halves directly (28.76 against 29.41 ms at chains=8) and 1.33-1.54x the int8 loop; 8eb measured the
// decode's rounding at 2.8e-4 worst on real Q4_K rows.  Opt-in, off by default: it is NOT byte-identical by
// construction, so 8bg's protocol is what checks it and criterion (5) still governs the default path.
__device__ int g_dbg104 = 0;   // STRATA_PF_DEBUG_104=1: one block's decode, for the 3-bit down
template <int WT, bool GU, bool ALIAS = false, int LB = 0, bool F16 = false>
__global__ void __launch_bounds__(NW_THREADS) __attribute__((amdgpu_waves_per_eu(LB > 0 ? LB : 1)))
native_w11_kernel(const Batch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
                  const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm) {
#if STRATA_NAT_WMMA
    constexpr int NS = (GU ? GU_ROWS_K : D_ROWS_K) / 64;  // 64-value stages along K
    constexpr int NFB = (GU ? 1280 : 2560) / NW_ROWS;     // work items per tile
    constexpr int ACT_LD = NS * (F16 ? AB16 : AB);   // (8p) the halves surface has its own stride
    constexpr int BS = block_bytes(WT);
    constexpr bool K16 = per16(WT);
    constexpr int GB = grid_bytes(WT) > 0 ? grid_bytes(WT) : 16;
    __shared__ __align__(16) uint8_t wtbuf[2 * NW_ROWS * WLD];
    uint8_t(*wt)[NW_ROWS][WLD] = reinterpret_cast<uint8_t(*)[NW_ROWS][WLD]>(wtbuf);
    __shared__ __align__(16) float ws[2][NW_ROWS][4];           // their scales per 16 values
    __shared__ __align__(16) uint8_t sgrid[GB];
    constexpr int SGN = (WT == T_IQ2_XXS || WT == T_IQ2_XS || WT == T_IQ2_S || WT == T_IQ3_XXS || WT == T_IQ3_S)
                            ? sign_entries(WT) : 1;
    __shared__ __align__(16) uint4 ssign[SGN];                   // the signs of a sign byte, as byte masks
    __shared__ int srow[kTileRows];
    __shared__ float hs_sep[(GU && !ALIAS) ? kTileRows : 1][65];
    static_assert(!ALIAS || (size_t) kTileRows * 65 * 4 <= (size_t) 2 * NW_ROWS * WLD, "H tile must fit the weight buffers");
    float(*hs)[65] = ALIAS ? reinterpret_cast<float(*)[65]>(wtbuf) : hs_sep;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2, l16 = lane & 15, hi = lane >> 4;
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        for (int i = tid; i < grid_bytes(WT) / 4; i += NW_THREADS) ((uint32_t*) sgrid)[i] = gs[i];
    }
    if constexpr (SGN > 1) {
        for (int i = tid; i < SGN; i += NW_THREADS) ssign[i] = sign_entry(i, SGN == 128);
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_XS || WT == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
    const int ur = tid >> 1, uj = tid & 1;                       // this thread's decode unit: row ur, sub-block uj
    const int t0 = tb.ts[b.e0], nwork = (tb.ts[b.e1] - t0) * NFB;
    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[t0 + w / NFB];
        const int fb = w % NFB, e = tl.x, row0 = tl.y, nrows = min(kTileRows, tb.off[e + 1] - row0);
        const uint8_t* blob = b.blob[e - b.e0];
        const int rbase = fb * NW_ROWS;
        const uint8_t* wrow = GU ? blob + ((STRATA_ABL_GU1 ? 0 : ((ur & 1) ? geo.up_off : 0))) + (size_t) (fb * (NW_ROWS / 2) + (ur >> 1)) * geo.gu_row
                                 : blob + geo.down_off + (size_t) (rbase + ur) * geo.d_row;
        auto unit = [&](int s) -> const uint8_t* {
            if (GU) return wrow + (s >> 2) * BS;
            return d_pair(WT) ? wrow + (2 * s + uj) * BS : wrow + s * BS;
        };
        auto sub = [&](int s) { return GU ? 2 * (s & 3) + uj : uj; };
        auto put = [&](const uint32_t (&raw)[raw_words(WT)], int buf) {
            uint32_t q[8];
            float s0, s1;
#if STRATA_NAT_ABLATION_DECODE
            // (findings 8hf) timing-only: the decode into `wt` removed, the LDS stores and everything downstream
            // kept, so the phase's remainder is priced against the same memory traffic.  Results are WRONG.
            (void) raw;
            q[0] = q[1] = q[2] = q[3] = q[4] = q[5] = q[6] = q[7] = 0x01010101u;
            s0 = 1.0f; s1 = 0.0f;
#else
            convert<WT>(raw, sgrid, kv, q, s0, s1, ssign);
#endif
            uint4* d = (uint4*) &wt[buf][ur][32 * uj];
            d[0] = make_uint4(q[0], q[1], q[2], q[3]);
            d[1] = make_uint4(q[4], q[5], q[6], q[7]);
            *(float2*) &ws[buf][ur][2 * uj] = make_float2(s0, s1);
        };
        __syncthreads();                                          // the previous item is done with the buffers
        if (tid < kTileRows) {
            const int r = row0 + min(tid, nrows - 1);             // rows past the tile's end repeat its last one
            srow[tid] = GU ? src[r] : r;
        }
        uint32_t raw[raw_words(WT)] = {};
        load_unit<WT>(unit(0), sub(0), raw);
        put(raw, 0);
        if (NS > 1) load_unit<WT>(unit(1), sub(1), raw);
        __syncthreads();                                          // srow
        const bool on = 32 * wn < nrows;
        const uint8_t* brow[2];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) brow[nt] = act + (size_t) srow[32 * wn + 16 * nt + l16] * ACT_LD;
        float acc[2][2][8];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[mt][nt][i] = 0.0f;
        nw_frag bq[2][4];        // B per 16-value k-step: bq[nt][2 h + kk] = k 32 h + 16 kk .. (gfx12: this lane's 8 of them)
        float2 bx[2], bsum[2];   // the activation scales, and (the formats with a minimum) the codes' sums per 32 values
        // F16 reads the dequantised halves 8ed's quant_act_nat_f16_kernel writes: 64 halves (128 B) a stage,
        // and no scales, because the value already carries its own.
        // double-buffered with the weights: fetch_b16(s + 1) runs while stage s is being consumed, exactly as
        // the int8 bq/nbq pair does.  A single buffer here would overwrite the stage in flight.
        // [stage][nt][h][hv]: the fp16 fragment is "lane t holds its own row's 16 values along K", so the
        // fragment's k-offset is 32*h + 16*hv within the 64-value stage - and NOT the int8 form's 8*hi, which
        // belongs to that shape's own fragment layout.  Getting this wrong runs and produces repetitive garbage,
        // which is exactly what the first version of this lambda did.
        // M4: ONE stage buffer, not two.  [stage][nt][h][hv] cost 16 fragments x 8 VGPR = 128 registers and the
        // instantiation spilled 544 B a thread (256 VGPR); the int8 path needs only 32 for the same two stages
        // because its fragment is half the size.  Paying the load latency per stage is cheaper than a spill.
        nw_h16 b16[2][2][2];
        auto fetch_b16 = [&](int s) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const _Float16* p = reinterpret_cast<const _Float16*>(brow[nt] + (size_t) s * AB16);
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int hv = 0; hv < 2; ++hv)
                        __builtin_memcpy(&b16[nt][h][hv], p + 32 * h + 16 * hv, 32);
            }
        };
        auto fetch_b = [&](int s, nw_frag (&q)[2][4], float2 (&x)[2], float2 (&sm)[2]) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#if STRATA_NAT_ABLATION_FETCH_B
                // (findings 8hh) timing-only: the activation fragment's read replaced by constants.  The four
                // priced components (8bx's epilogue 21.4%, the barrier ~0, the wt decode 4.6%, the A-side LDS read
                // 5.3%) plus ~19.6% of pure MMA still leaves about half of this phase, and the B side - a global
                // read of the activation fragments once per K-stage - is the last candidate of that size.  WRONG.
                (void) s; (void) brow; (void) AB;
                q[nt][0] = q[nt][1] = q[nt][2] = q[nt][3] = make_uint4(0x01010101u, 0x01010101u, 0x01010101u, 0x01010101u);
                x[nt] = make_float2(1.0f, 0.0f);
                sm[nt] = make_float2(0.0f, 0.0f);
#else
#if STRATA_NAT_W12
                const uint2* p = reinterpret_cast<const uint2*>(brow[nt] + s * AB + 8 * hi);   // k 16 j + 8 hi .. + 7
                q[nt][0] = p[0]; q[nt][1] = p[2]; q[nt][2] = p[4]; q[nt][3] = p[6];
#else
                const uint4* p = reinterpret_cast<const uint4*>(brow[nt] + s * AB);
                q[nt][0] = p[0]; q[nt][1] = p[1]; q[nt][2] = p[2]; q[nt][3] = p[3];
#endif
                x[nt] = *reinterpret_cast<const float2*>(brow[nt] + s * AB + 64);
                if constexpr (has_min(WT)) sm[nt] = *reinterpret_cast<const float2*>(brow[nt] + s * AB + 72);
                else sm[nt] = make_float2(0.0f, 0.0f);
#endif
            }
        };
        if (on && !F16) fetch_b(0, bq, bx, bsum);
        for (int s = 0; s < NS; ++s) {
#if !STRATA_NAT_ABLATION_BARRIER
            __syncthreads();                                      // stage s's weights are in buffer s & 1
#endif
            nw_frag nbq[2][4];
            float2 nbx[2], nbsum[2];
            if (on) {
                if constexpr (F16) fetch_b16(s);          // single buffer: the stage is loaded as it is consumed
                else if (s + 1 < NS) fetch_b(s + 1, nbq, nbx, nbsum);
            }
            if (on) {
                const int bf = s & 1;
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int rb = 32 * wm + 16 * mt;
                    // M2 (findings 8by): ws[row][0..3] is ONE float4 covering both h halves, so one load a row
                    // here replaces the two float2 loads the per-h epilogue used to do.  Same values, same order
                    // of use (h = 0 still precedes h = 1 for every output): byte-identical by construction.
                    float w0h[2][8], w1h[2][8];
#if STRATA_EPILOGUE_ABLATION_LOADS
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        w0h[0][i] = w0h[1][i] = 1.0f + 0.125f * (float) i;
                        w1h[0][i] = w1h[1][i] = 0.5f;
                    }
#else
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float4 sw = *reinterpret_cast<const float4*>(&ws[bf][rb + NW_DROW(i, hi)][0]);
                        w0h[0][i] = sw.x; w1h[0][i] = sw.y;
                        w0h[1][i] = sw.z; w1h[1][i] = sw.w;
                    }
#endif
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
#if STRATA_NAT_ABLATION_LDS_A
                        // (findings 8hg) timing-only: the A fragment's LDS read replaced by a constant, so the
                        // WMMA and the whole epilogue below are unchanged.  Results are WRONG.
                        (void) rb; (void) l16; (void) h;
                        const nw_ab A0 = nw_ab{0x01010101, 0x01010101, 0x01010101, 0x01010101};
                        const nw_ab A1 = A0;
#elif STRATA_NAT_W12
                        // k 32 h + 8 hi .. + 7 (A0) and 32 h + 16 + 8 hi .. + 7 (A1) of row rb + l16
                        const uint2* ap = reinterpret_cast<const uint2*>(&wt[bf][rb + l16][32 * h + 8 * hi]);
                        const nw_ab A0 = nw_v(ap[0]), A1 = nw_v(ap[2]);
#else
                        const uint4* ap = reinterpret_cast<const uint4*>(&wt[bf][rb + l16][32 * h]);
                        const nw_ab A0 = nw_v(ap[0]), A1 = nw_v(ap[1]);
#endif
                        // (findings 8p) the fp16 A fragments, decoded in registers from the same int8 codes and
                        // ONE ws read a fragment (the epilogue needed eight).  acc[][] is already float, so the
                        // fp16 MMA accumulates into it directly - no MAGIC, no dotf, no epilogue.
                        nw_h16 A0h, A1h;
                        if constexpr (F16) {
                            const float2 sw = *reinterpret_cast<const float2*>(&ws[bf][rb + l16][2 * h]);
                            const int av[2] = {A0[0], A0[1]};
                            (void) av;
                            const int code0[4] = {A0[0], A0[1], A0[2], A0[3]};
                            const int code1[4] = {A1[0], A1[1], A1[2], A1[3]};
                            // Two codes a __byte_perm instead of eight shift/mask pairs.  This ONLY extracts the code:
                            // 0x64646464 is block byte 0x64, and an f16 whose high byte is 0x64 reads 1024 + its low
                            // byte (1024 needs 11 mantissa bits, so +0..15 is exact), so one __hadd2 subtracts the
                            // 1024 back to the integer.  The affine stays in f32 exactly as the scalar form had it -
                            // every rounding is unchanged, so this is bit-identical, not merely close.
                            const __half2 kNeg1024 = __float2half2_rn(-1024.0f);
#pragma unroll
                            for (int w = 0; w < 4; ++w) {
                                const unsigned c0 = (unsigned) code0[w], c1 = (unsigned) code1[w];
                                const float2 e0 = __half22float2(__hadd2(__builtin_bit_cast(__half2,
                                                      __byte_perm(c0, 0x64646464u, 0x01050004u)), kNeg1024));
                                const float2 e1 = __half22float2(__hadd2(__builtin_bit_cast(__half2,
                                                      __byte_perm(c0, 0x64646464u, 0x03070206u)), kNeg1024));
                                const float2 e2 = __half22float2(__hadd2(__builtin_bit_cast(__half2,
                                                      __byte_perm(c1, 0x64646464u, 0x01050004u)), kNeg1024));
                                const float2 e3 = __half22float2(__hadd2(__builtin_bit_cast(__half2,
                                                      __byte_perm(c1, 0x64646464u, 0x03070206u)), kNeg1024));
                                A0h[4 * w + 0] = (_Float16) fmaf(sw.x, e0.x, sw.y);
                                A0h[4 * w + 1] = (_Float16) fmaf(sw.x, e0.y, sw.y);
                                A0h[4 * w + 2] = (_Float16) fmaf(sw.x, e1.x, sw.y);
                                A0h[4 * w + 3] = (_Float16) fmaf(sw.x, e1.y, sw.y);
                                A1h[4 * w + 0] = (_Float16) fmaf(sw.x, e2.x, sw.y);
                                A1h[4 * w + 1] = (_Float16) fmaf(sw.x, e2.y, sw.y);
                                A1h[4 * w + 2] = (_Float16) fmaf(sw.x, e3.x, sw.y);
                                A1h[4 * w + 3] = (_Float16) fmaf(sw.x, e3.y, sw.y);
                            }
                        }
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            const float dx = h ? bx[nt].y : bx[nt].x;
                            if constexpr (F16) {
                                // the fp16 form of both WMMAs and the whole epilogue: acc[][] is float already, so
                                // the MMA accumulates into it (the int8 path had to add MAGIC and subtract it back)
                                nw_f8 c0;
#pragma unroll
                                for (int i = 0; i < 8; ++i) c0[i] = acc[mt][nt][i];
                                const nw_f8 df = nw_wmma_f16(A1h, b16[nt][h][1], nw_wmma_f16(A0h, b16[nt][h][0], c0));
#pragma unroll
                                for (int i = 0; i < 8; ++i) acc[mt][nt][i] = df[i];
                                continue;
                            }
                            const nw_ab B0 = nw_v(bq[nt][2 * h]), B1 = nw_v(bq[nt][2 * h + 1]);
                            const nw_i8 m = nw_i8{MAGIC, MAGIC, MAGIC, MAGIC, MAGIC, MAGIC, MAGIC, MAGIC};
                            if constexpr (K16) {
                                const nw_i8 d0 = nw_wmma(A0, B0, m), d1 = nw_wmma(A1, B1, m);
#pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    const float v = fmaf(w1h[h][i], dotf(d1[i]), w0h[h][i] * dotf(d0[i]));
                                    acc[mt][nt][i] = fmaf(dx, v, acc[mt][nt][i]);
                                }
                            } else {
                                const nw_i8 d = nw_wmma(A1, B1, nw_wmma(A0, B0, m));
                                // STRATA_EPILOGUE_REASSOC (findings 8br, OPT-IN - it changes the rounding): the
                                // same sum written as three instructions instead of five, by reassociating
                                // rather than by dropping anything.  `dx * bsum` and `dx * dotf(d)` are computed
                                // once and handed to the two FMAs, where the default computes `w0 * dx` and
                                // `w1 * dx` first and then FMA - 5 ops an output against 3, and 8c measured the
                                // epilogue at 40 of a WMMA's 76 cycles.  -ffp-contract=off and no -ffast-math
                                // (8av) means the compiler may not do this itself.  Use `#if`, never `#ifdef`
                                // (8aw): the macro is always defined.
#if STRATA_EPILOGUE_REASSOC
                                const float dxb = dx * (h ? bsum[nt].y : bsum[nt].x);
#pragma unroll
                                for (int i = 0; i < 8; ++i)
                                    acc[mt][nt][i] = fmaf(w0h[h][i], dx * dotf(d[i]), fmaf(w1h[h][i], dxb, acc[mt][nt][i]));
#else
#pragma unroll
                                for (int i = 0; i < 8; ++i) {
#if STRATA_EPILOGUE_ABLATION
                                    // Timing-only ablation (findings 8p): keep both WMMAs, strip the per-output
                                    // scale/min epilogue (2 fma + dotf + 2 mul an output).  Results are WRONG.
                                    acc[mt][nt][i] += (float) d[i] * dx;
#else
                                    acc[mt][nt][i] = fmaf(w0h[h][i] * dx, dotf(d[i]), acc[mt][nt][i]);
                                    if constexpr (has_min(WT)) acc[mt][nt][i] = fmaf(w1h[h][i] * dx, h ? bsum[nt].y : bsum[nt].x, acc[mt][nt][i]);
#endif
                                }
#endif
                            }
                        }
                    }
                }
            }
            if (s + 1 < NS) {
                put(raw, (s + 1) & 1);                            // the other buffer: its readers passed this barrier
                __syncthreads();                                      // the writes of every thread are in LDS before the next stage reads them (#1180)
                if (s + 2 < NS) load_unit<WT>(unit(s + 2), sub(s + 2), raw);
                if (on) {
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        bx[nt] = nbx[nt];
                        bsum[nt] = nbsum[nt];
#pragma unroll
                        for (int j = 0; j < 4; ++j) bq[nt][j] = nbq[nt][j];
                    }
                }
            }
        }
        if constexpr (GU) {
            if constexpr (ALIAS) __syncthreads();                 // every wave is done reading the weight buffers
            if (on) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
#if STRATA_NAT_W12
                        // lane l: local rows rb + 8 hi + i = features 16 wm + 8 mt + 4 hi + j, gate (i = 2j) and up (2j + 1)
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float gt = acc[mt][nt][2 * j], up = acc[mt][nt][2 * j + 1];
                            hs[32 * wn + 16 * nt + l16][16 * wm + 8 * mt + 4 * hi + j] = (STRATA_ABL_HS ? 0.0f : ((STRATA_ABL_EXP ? gt : gt / (1.0f + __expf(-gt))) * up))
                        }
#else
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float up = __shfl_xor_sync(0xffffffffu, acc[mt][nt][i], 16);
                            const float gt = acc[mt][nt][i];
                            if (hi == 0) hs[32 * wn + 16 * nt + l16][16 * wm + 8 * mt + i] = (STRATA_ABL_HS ? 0.0f : ((STRATA_ABL_EXP ? gt : gt / (1.0f + __expf(-gt))) * up));
                        }
#endif
                    }
            }
            __syncthreads();
            // H block fb (features 64 fb ..) to int8 per 32, natural order: a thread per (tile row, half)
            if (tid < 2 * kTileRows) {
                const int r = tid >> 1, hh = tid & 1;
                if (r < nrows) {
                    float am = 0.0f;
#pragma unroll 8
                    for (int j = 0; j < 32; ++j) am = fmaxf(am, fabsf(hs[r][32 * hh + j]));
                    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
                    uint8_t* o = out + (size_t) (row0 + r) * (10 * AB) + (size_t) fb * AB;
                    uint32_t wd[8] = {};
                    int csum = 0;
#pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        const int c = __float2int_rn(hs[r][32 * hh + j] * inv);
                        csum += c;
                        wd[j >> 2] |= (uint32_t) (uint8_t) (int8_t) c << (8 * (j & 3));
                    }
                    uint4* o4 = reinterpret_cast<uint4*>(o + 32 * hh);
                    o4[0] = make_uint4(wd[0], wd[1], wd[2], wd[3]);
                    o4[1] = make_uint4(wd[4], wd[5], wd[6], wd[7]);
                    *reinterpret_cast<float*>(o + 64 + 4 * hh) = am / 127.0f;
                    *reinterpret_cast<float*>(o + 72 + 4 * hh) = (float) csum;   // (the formats with a minimum)
                }
            }
        } else {
            if (on) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int r = 32 * wn + 16 * nt + l16;
                        if (r < nrows) {
#if STRATA_NAT_W12
                            // columns rbase + 32 wm + 16 mt + 8 hi .. + 7: contiguous, 32-byte aligned (dm: 16, checked in experts_native)
                            float4* d = reinterpret_cast<float4*>(dm + (size_t) (row0 + r) * 2560 + rbase + 32 * wm + 16 * mt + 8 * hi);
                            d[0] = make_float4(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
                            d[1] = make_float4(acc[mt][nt][4], acc[mt][nt][5], acc[mt][nt][6], acc[mt][nt][7]);
#else
                            float* d = dm + (size_t) (row0 + r) * 2560 + rbase + 32 * wm + 16 * mt + hi;
#pragma unroll
                            for (int i = 0; i < 8; ++i) d[2 * i] = acc[mt][nt][i];
#endif
                        }
                    }
            }
        }
    }
#else
    __builtin_trap();
#endif
}
#endif  // __HIPCC__

unsigned blocks(int64_t n, int per) { return (unsigned) ((n + per - 1) / per); }

// per device: whether every kernel here runs (sm_80+, device code in this build, fits), and their occupancy
struct DevInfo {
    bool done = false, ok = false;
    bool w12 = false;   // gfx12 (RDNA4): the native kernels only - the Q2_0 pack's (moe_fused.cu) are not ported there
    int sms = 0, occ = 1;
};
std::mutex g_mu;
DevInfo g_dev[32];

#if !defined(__HIPCC__)
template <int T, bool GU, int WW> bool setup_ww(int& occ) {
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, native_kernel<T, GU, WW>) != cudaSuccess || fa.ptxVersion < 80) return false;
    if (cudaFuncSetAttribute(native_kernel<T, GU, WW>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int) smem_bytes(T, WW)) != cudaSuccess)
        return false;
    int o = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_kernel<T, GU, WW>, THREADS, smem_bytes(T, WW)) !=
            cudaSuccess || o < 1)
        return false;
    occ = std::min(occ, o);
    return true;
}
template <int T, bool GU> bool setup_one(int& occ) { return setup_ww<T, GU, 4>(occ) && setup_ww<T, GU, 2>(occ); }
#endif

#if defined(__HIPCC__)
// Resident blocks per multiprocessor for the gfx11 WMMA prompt-expert kernels' persistent grids.  HIP counts a gfx11
// WGP (two CUs, which these kernels use as one in the default WGP mode) as one multiprocessor, and the occupancy query
// answers 1 block for these kernels where 2 run side by side - so the grid was half the GPU's room.  gfx1151 (20
// WGPs), 8192 tokens x top 10, IQ3_S / IQ4_NL, one layer: 1 block per WGP 60.7 ms, 2 44.7, 3 49.9, 4 45.2 (the same
// work items and arithmetic: the results do not change).  STRATA_PF_OCC=N sets the blocks per WGP (an experiment knob).
static int wgp_blocks(int occ) {
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_OCC");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    return env > 0 ? env : 2 * std::max(occ, 1);
}
// The occupancy variants' (W, X1) blocks per WGP: as many as are resident at once, so the persistent grid has no second
// wave.  gfx12 (a WGP: 128 KB of LDS, 1536 VGPRs per SIMD; the compiler's occupancy, -Rpass-analysis=kernel-resource-usage,
// clang 23): gate/up IQ2_S (37,120 B of LDS) and IQ2_XS (203 VGPRs) 3, every other one 4.  R9700, IQ2_S / IQ4_NL, one
// layer, 4 runs each: 4K 8.80-8.93 ms at 4, 8.18-8.33 at 3; 16K -3%; IQ3_S / IQ4_NL 2-3% slower at 3.  gfx11 keeps 4
// (measured on gfx1151).  Not from the occupancy API: it counts 64 KB of LDS per multiprocessor (37,120 B -> 1 block).
// STRATA_PF_OCC_W=N sets it for every occupancy variant (an experiment knob).
static int occ_blocks(bool w12, int type, bool gu) {
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_OCC_W");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    if (env > 0) return env;
    return w12 && gu && (type == T_IQ2_S || type == T_IQ2_XS) ? 3 : 4;
}
#endif
const DevInfo& dev_info() {
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(g_mu);
    DevInfo& d = g_dev[dev & 31];
    if (d.done) return d;
    d.done = true;
#if defined(STRATA_HIP_GFX906)
    // gfx906 reports compute capability 9.0 through HIP, but the mma.sync bodies above are CUDA sm_80+ only and
    // empty in a hipcc build: never available here (the prompt path keeps its own expert GEMMs)
    return d;
#elif defined(__HIPCC__)
    {   // gfx11 / gfx12 with this build's code: the WMMA kernels (one occupancy for all: the same shape and LDS budget)
        cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, dev);
        cudaDeviceProp prop;
        hipFuncAttributes fa{};
        const bool props = cudaGetDeviceProperties(&prop, dev) == cudaSuccess;
        d.w12 = props && strata::kernels::gfx_arch_is_gfx12_wmma(prop.gcnArchName);
        // the arch lists of STRATA_NAT_W11 / STRATA_NAT_W12 (gfx_arch.hpp: never a prefix - another gfx11 / gfx12 part
        // has the trapping body, which hipFuncGetAttributes and the occupancy query still accept).  And the body this
        // build loaded for the device is the real one: the __builtin_trap() stub (a gfx11-generic / gfx12-generic or
        // SPIR-V build on a listed card) declares no LDS, the real kernel at least its weight buffers.
        if (!props || !(strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName) || d.w12) ||
            hipFuncGetAttributes(&fa, reinterpret_cast<const void*>(native_w11_kernel<T_IQ3_XXS, true>)) != hipSuccess ||
            fa.sharedSizeBytes < (size_t) 2 * NW_ROWS * WLD) {
            cudaGetLastError();
            return d;
        }
        int o = 0;
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_w11_kernel<T_IQ2_S, true>, NW_THREADS, 0) != hipSuccess)
            o = 0;
        d.ok = o >= 1;
        d.occ = d.ok ? o : 1;
        // Diagnostics (STRATA_PF_KERNEL_INFO=1): the register / LDS / occupancy numbers of the two kernels this
        // model's expert types actually use, so a kernel change has a measured starting point.  gate/up is the
        // largest single item of the prompt chunk and is latency-bound (waves_per_eu(1)), so its VGPR count and
        // resident-wave number are what a tile/pipeline change moves.
        if (std::getenv("STRATA_PF_KERNEL_INFO") != nullptr) {
            hipFuncAttributes a{};
            if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(native_w11_kernel<T_Q4_K, true>)) == hipSuccess)
                std::fprintf(stderr, "prefill kernel Q4_K gate/up : %d VGPRs, LDS %zu B, spill %zu B, max %d threads\n",
                             a.numRegs, a.sharedSizeBytes, a.localSizeBytes, a.maxThreadsPerBlock);
            if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(native_w11_kernel<T_Q4_K, true, true, NW_LB>)) ==
                hipSuccess)
                std::fprintf(stderr, "prefill kernel Q4_K gate/up ALIAS: %d VGPRs, LDS %zu B, max %d threads\n",
                             a.numRegs, a.sharedSizeBytes, a.maxThreadsPerBlock);
            // (findings 8p) the opt-in fp16 form's numbers, so its cost has a measured starting point too -
            // 8eg found it 31% SLOWER, and this line is how that gets attributed rather than guessed.
            if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(native_w11_kernel<T_Q4_K, true, false, 0, true>)) ==
                hipSuccess)
                std::fprintf(stderr, "prefill kernel Q4_K gate/up F16: %d VGPRs, LDS %zu B, spill %zu B, max %d threads\n",
                             a.numRegs, a.sharedSizeBytes, a.localSizeBytes, a.maxThreadsPerBlock);
            if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(native_w11_kernel<T_Q4_0_ROCMFP4_FAST, false>)) ==
                hipSuccess)
                std::fprintf(stderr, "prefill kernel ROCmFP4 down: %d VGPRs, LDS %zu B, max %d threads\n",
                             a.numRegs, a.sharedSizeBytes, a.maxThreadsPerBlock);
            std::fprintf(stderr, "prefill kernel: %d resident blocks per WGP (d.occ), wgp_blocks(d.occ) %d, NW_ROWS %d, WLD %d\n",
                         d.occ, wgp_blocks(d.occ), NW_ROWS, WLD);
            // The occupancy of THESE two kernels, not the IQ2_S probe d.occ came from: that is the number a
            // tile/LDS change moves.
            int oq = 0, oa = 0, od = 0;
            if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&oq, native_w11_kernel<T_Q4_K, true>, NW_THREADS, 0) != hipSuccess) oq = -1;
            if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&oa, native_w11_kernel<T_Q4_K, true, true, NW_LB>, NW_THREADS, 0) != hipSuccess) oa = -1;
            if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&od, native_w11_kernel<T_Q4_0_ROCMFP4_FAST, false>, NW_THREADS, 0) != hipSuccess) od = -1;
            std::fprintf(stderr, "prefill kernel occupancy: Q4_K gate/up %d, its ALIAS variant %d, ROCmFP4 down %d blocks per WGP\n",
                         oq, oa, od);
        }
        cudaGetLastError();
        return d;
    }
#else
    int major = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, dev);
    if (major < 8) return d;
    int occ = 1 << 20;
    d.ok = setup_one<T_IQ2_XXS, true>(occ) && setup_one<T_IQ2_XS, true>(occ) && setup_one<T_IQ2_S, true>(occ) &&
           setup_one<T_IQ3_XXS, true>(occ) && setup_one<T_IQ3_S, true>(occ) && setup_one<T_IQ4_XS, true>(occ) &&
           setup_one<T_Q2_0, false>(occ) && setup_one<T_IQ4_NL, false>(occ);
    d.occ = d.ok ? occ : 1;
    cudaGetLastError();
#endif
    return d;
}

// opt-in on top of STRATA_PF_FUSED=1: STRATA_PF_FUSED_KQ=1 takes UD-Q4_K_XL's formats (the output differs from the FP16
// expert path's at rounding level; KL-gated, see aurora_s23.md)
bool kq_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_KQ");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

// opt-in on top of STRATA_PF_FUSED=1: STRATA_PF_FUSED_FPX=1 takes the ROCmFPX family's 4-bit down rows (the packs
// whose experts mix a K-quant gate/up with Q4_0_ROCMFP4 / _FAST down).  Same gate as STRATA_PF_FUSED_KQ.
// (findings 8p, 8ea) the gate/up inner loop in fp16, opt-in and off by default.  It is NOT byte-identical by
// construction - the scales are folded into the fragments instead of applied afterwards - so it is checked by
// 8bg's protocol rather than by criterion (5)'s byte-identical rule, which still governs the default path.
bool f16_on() {
    static const bool v = [] { const char* e = std::getenv("STRATA_PF_FUSED_F16"); return e != nullptr && e[0] == '1'; }();
    return v;
}
// the fp16 activation surface 8ed's kernel writes: allocated here rather than in the caller so that the whole
// opt-in stays inside this module, and grown on demand (one prompt's blocks, reused).
static void* g_xa16 = nullptr;
static size_t g_xa16_bytes = 0;

bool fpx_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_FPX");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}
// opt-in for the 3-bit ROCmFPX down rows, separate from fpx_on() because its decode is not finished (8i71).
bool fpx3_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_FPX3");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}
bool gu_covered(int t) {
    if (t == T_Q2_0_ROCMFPX) return fpx3_on();   // 8i89: the family's 2-bit gate/up
    return t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ4_XS
#if defined(__HIPCC__)
           || ((t == T_Q4_K || t == T_Q5_K) && kq_on())   // the gfx11 kernels only
#endif
        ;
}
bool d_covered(int t) {
    return t == T_Q2_0 || t == T_IQ4_NL
#if defined(__HIPCC__)
           || ((t == T_Q5_1 || t == T_Q8_0) && kq_on())
           // The ROCmFPX family's 4-bit down rows, opt-in (STRATA_PF_FUSED_FPX=1): the decode is verified against
           // ggml's own to_float and the MMQ path by hip_prefill_mmq_parity, but it is a new kernel path, so the
           // default stays on MMQ until it has a measured win.
           || ((t == T_Q4_0_ROCMFP4 || t == T_Q4_0_ROCMFP4_FAST) && fpx_on())
           // The family's 3-bit down rows (Q3_0_ROCMFPX).  KNOWN BROKEN (8i71): the decode produces zero (engine) and
           // nan (the microbench) contributions, so it is behind its own flag - STRATA_PF_FUSED_FPX3=1 - and must not
           // be enabled by the 4-bit FPX switch that the production pack needs.
           || (t == T_Q3_0_ROCMFPX && fpx3_on())
#endif
        ;
}

template <int T, bool GU>
void launch(int ww, unsigned grid, const Batch& b, const NativeGeom& g, const Tables& tb, const void* act,
            const int32_t* src, void* out, float* dm, cudaStream_t s) {
    const uint8_t* a = (const uint8_t*) act;
    uint8_t* o = (uint8_t*) out;
    if (ww == 4) native_kernel<T, GU, 4><<<grid, THREADS, smem_bytes(T, 4), s>>>(b, g, tb, a, src, o, dm);
    else native_kernel<T, GU, 2><<<grid, THREADS, smem_bytes(T, 2), s>>>(b, g, tb, a, src, o, dm);
}

// The work item's shape for a layer of `n` routed rows over `n_expert` experts: 128 routed rows when an expert has
// about one such tile (56 to 112 rows on average), else 64.  Measured on the RTX 5070 (tests/cuda/prefill_fused_iq_test,
// a layer of 2048 / 3584 / 8192 tokens, ms, 64 -> 128): IQ2_S 5.2 -> 6.7, 9.5 -> 9.3, 17.5 -> 19.5; IQ2_XXS 4.2 ->
// 5.8, 7.4 -> 7.6, 13.6 -> 16.5; IQ3_S 5.6 -> 6.6, 10.2 -> 8.8, 18.4 -> 19.0; IQ3_XXS 5.1 -> 6.3, 9.1 -> 8.3, 16.5 ->
// 17.5 (256 rows was slower still).  STRATA_PF_FUSED_TILE=64|128 forces one.
int pick_ww(int64_t n, int n_expert) {
    static const int forced = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_TILE");
        const int t = v ? std::atoi(v) : 0;
        return t == 64 ? 4 : t == 128 ? 2 : 0;
    }();
    if (forced) return forced;
    const double avg = (double) n / std::max(n_expert, 1);
    return avg > 56.0 && avg <= 112.0 ? 2 : 4;
}

}  // namespace

bool native_supported(int gu_type, int d_type) {
    static const bool off = [] {   // STRATA_PF_FUSED_NATIVE=0: the native packs keep MMQ under STRATA_PF_FUSED=1 (A/B)
        const char* v = std::getenv("STRATA_PF_FUSED_NATIVE");
        return v != nullptr && v[0] == '0';
    }();
    // gfx12: fused::available() (the Q2_0 pack's expert_w11_kernel, not ported) stays false, so requested() does too; the
    // same opt-in (STRATA_PF_FUSED=1) is read here.  Every other device: requested() as before.
    // unset: on by default on gfx12 for IQ3_S and IQ3_XXS gate/up only (R9700: prompt +13..+20%, first-token KL against the FP16 prompt
    // path equal to MMQ's within noise, 96 prompts each); STRATA_PF_FUSED=0 turns it off, =1 keeps the opt-in for every covered format
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_FUSED");
        return v == nullptr || v[0] == '\0' ? -1 : (v[0] == '1' ? 1 : 0);
    }();
    if (off || env == 0 || !gu_covered(gu_type) || !d_covered(d_type)) return false;
#if !defined(__HIPCC__)
    if (env < 0) return false;   // the default is gfx12 (HIP) only
#endif
    if (env < 0 && gu_type != T_IQ3_S && gu_type != T_IQ3_XXS) return false;   // default: only these two
    const DevInfo& d = dev_info();
    if (env < 0) return d.ok && d.w12;
    // STRATA_PF_FUSED_REPORT=1: what the gate decided and why (a one-shot line, for choosing the pack's
    // expert types and for telling "the fused path ran" apart from "the same numbers came out of MMQ").
    if (std::getenv("STRATA_PF_FUSED_REPORT") != nullptr) {
        static bool once = false;
        if (!once) {
            once = true;
            std::fprintf(stderr, "prefill fused gate: gu %d, down %d, covered %d, setup %d, requested %d, w12 %d\n",
                         gu_type, d_type, (int) (gu_covered(gu_type) && d_covered(d_type)), (int) d.ok,
                         (int) requested(), (int) d.w12);
        }
    }
    const bool ok = d.ok && (requested() || d.w12);
#if defined(__HIPCC__)
    // self-verification for the opt-in (a path this new must prove it ran, not just that the output matched)
    if (ok && (d_type == T_Q4_0_ROCMFP4 || d_type == T_Q4_0_ROCMFP4_FAST) && fpx_on()) {
        static bool once = false;
        if (!once) {
            once = true;
            std::fprintf(stderr, "prefill fused iq: the ROCmFPX down rows on the fused path (STRATA_PF_FUSED_FPX=1), gate/up %d, down %d, %d bits\n",
                         gu_type, d_type, d_type == T_Q4_0_ROCMFP4_FAST ? 17 : 18);
        }
    }
#endif
    return ok;
}

void quantize_act_native(const float* x, int64_t rows, int64_t cols, void* xa, void* stream) {
    if (rows <= 0) return;
    const int64_t nblk = rows * (cols / 64);
    quant_act_nat_kernel<<<blocks(nblk, 8), 256, 0, (cudaStream_t) stream>>>(x, nblk, (uint8_t*) xa);
    ck(cudaGetLastError(), "quantize_act_native");
    if (f16_on()) {
        const size_t need = (size_t) nblk * AB16;
        if (need > g_xa16_bytes) {
            if (g_xa16 != nullptr) { cudaFree(g_xa16); g_xa16 = nullptr; g_xa16_bytes = 0; }
            if (cudaMalloc(&g_xa16, need) != cudaSuccess) { g_xa16 = nullptr; g_xa16_bytes = 0; cudaGetLastError(); return; }
            g_xa16_bytes = need;
        }
        quant_act_nat_f16_kernel<<<blocks(nblk, 8), 256, 0, (cudaStream_t) stream>>>(x, nblk, (_Float16*) g_xa16);
        ck(cudaGetLastError(), "quantize_act_nat_f16");
    }
}

void experts_native(const Batch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch, const void* xa,
                    const int32_t* src, void* ha, float* dm, void* stream) {
    if (b.e1 <= b.e0 || n <= 0) return;
    const DevInfo& d = dev_info();
    if (!d.ok || !gu_covered(g.gu_type) || !d_covered(g.d_type)) {
        std::fprintf(stderr, "prefill fused experts (native): types %d / %d are not covered here\n", g.gu_type, g.d_type);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const Tables tb = tables(const_cast<void*>(scratch), n_expert);
#if defined(__HIPCC__)
    {
        const int64_t tiles = (n + kTileRows - 1) / kTileRows + (b.e1 - b.e0);
        // W (X1): LDS alias of the H tile + waves_per_eu(8) (192 VGPRs) + 4 blocks per WGP, only for the types whose
        // kernels do not spill under the cap (measured: gate/up IQ2_*, IQ3_*, IQ4_XS 0-5 regs; down IQ4_NL 11, Q8_0 / Q2_0 0;
        // Q4_K / Q5_K gate/up and Q5_1 down spill 100+ and keep the old launch).
#ifdef STRATA_W_NO_OCC
        const bool occ_gu = false, occ_d = false;
#else
        // T_Q4_K / T_Q5_K deliberately do NOT take the (W, X1) + ALIAS variant, measured both ways: ALIAS takes
        // this kernel's LDS from 41472 B to 24832 so a second block fits the WGP's 64 KB, but the extra barrier
        // costs more than the occupancy returns (gate/up 2572 ms against 2481 ms at 8192 tokens).  And pairing it
        // with -DSTRATA_W_LB=8 is far worse still (2749-2802 ms): that cap, not ALIAS, is what spills.
        const bool occ_gu = g.gu_type == T_Q2_0_ROCMFPX || g.gu_type == T_IQ2_XXS || g.gu_type == T_IQ2_XS || g.gu_type == T_IQ2_S ||
                            g.gu_type == T_IQ3_XXS || g.gu_type == T_IQ3_S || g.gu_type == T_IQ4_XS;
        // 8i87: this list is what decides whether the down is launched at all - a type missing from it makes
        // the whole expert contribution zero, which is what 104 was doing.
        const bool occ_d = g.d_type == T_Q2_0 || g.d_type == T_Q8_0 || g.d_type == T_IQ4_NL ||
                            g.d_type == T_Q3_0_ROCMFPX || g.d_type == T_Q4_0_ROCMFP4 ||
                            g.d_type == T_Q4_0_ROCMFP4_FAST;
#endif
        if (d.w12 && (reinterpret_cast<uintptr_t>(dm) & 15) != 0) {   // gfx12's down store: two float4 per lane
            std::fprintf(stderr, "prefill fused experts (native): the down rows (%p) must be 16-byte aligned\n", (void*) dm);
            std::exit(1);
        }
        const unsigned g_gu = (unsigned) std::min<int64_t>(tiles * (1280 / NW_ROWS),
                                                           (int64_t) d.sms * (occ_gu ? occ_blocks(d.w12, g.gu_type, true) : wgp_blocks(d.occ)));
        const unsigned g_d = (unsigned) std::min<int64_t>(tiles * (2560 / NW_ROWS),
                                                          (int64_t) d.sms * (occ_d ? occ_blocks(d.w12, g.d_type, false) : wgp_blocks(d.occ)));
        const uint8_t* xa8 = (const uint8_t*) xa;
        uint8_t* ha8 = (uint8_t*) ha;
#define STRATA_NW_GU(T) do { if (occ_gu) native_w11_kernel<T, true, true, NW_LB><<<g_gu, NW_THREADS, 0, s>>>(b, g, tb, xa8, src, ha8, nullptr); else native_w11_kernel<T, true><<<g_gu, NW_THREADS, 0, s>>>(b, g, tb, xa8, src, ha8, nullptr); } while (0)
        // Diagnostics (STRATA_PF_SPLIT_TIMING=1): this call is one experts_native() that issues the gate/up kernel
        // and then the down one, so the phase timer cannot separate them.  These events do, accumulated - the last
        // line of a chunk carries the whole chunk's split.  The events serialize the two halves, so the numbers are
        // a breakdown, not a fast-run measurement (STRATA_PF_STEP_SYNC has the same caveat).
        static const bool split_timing = std::getenv("STRATA_PF_SPLIT_TIMING") != nullptr;
        static double gu_ms = 0.0, d_ms = 0.0;
        cudaEvent_t te0 = nullptr, te1 = nullptr, te2 = nullptr;
        if (split_timing) {
            cudaEventCreate(&te0); cudaEventCreate(&te1); cudaEventCreate(&te2);
            cudaEventRecord(te0, s);
        }
        switch (g.gu_type) {
            case T_Q2_0_ROCMFPX: STRATA_NW_GU(T_Q2_0_ROCMFPX); break;
            case T_IQ2_XXS: STRATA_NW_GU(T_IQ2_XXS); break;
            case T_IQ2_XS: STRATA_NW_GU(T_IQ2_XS); break;
            case T_IQ2_S: STRATA_NW_GU(T_IQ2_S); break;
            case T_IQ3_XXS: STRATA_NW_GU(T_IQ3_XXS); break;
            case T_IQ3_S: STRATA_NW_GU(T_IQ3_S); break;
            case T_Q4_K:
                if (f16_on() && g_xa16 != nullptr) {
                    // gate/up only, and only this type: the down path and every other type keep the int8 kernel
                    native_w11_kernel<T_Q4_K, true, false, 0, true><<<g_gu, NW_THREADS, 0, s>>>(
                        b, g, tb, (const uint8_t*) g_xa16, src, ha8, nullptr);
                } else {
                    STRATA_NW_GU(T_Q4_K);
                }
                break;
            case T_Q5_K: STRATA_NW_GU(T_Q5_K); break;
            default: STRATA_NW_GU(T_IQ4_XS); break;
        }
#undef STRATA_NW_GU
        if (split_timing) cudaEventRecord(te1, s);
#define STRATA_NW_D(T) do { if (occ_d) native_w11_kernel<T, false, true, NW_LB><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm); else native_w11_kernel<T, false><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm); } while (0)
        if (g.d_type == T_Q2_0) STRATA_NW_D(T_Q2_0);
        else if (g.d_type == T_Q4_0_ROCMFP4_FAST) STRATA_NW_D(T_Q4_0_ROCMFP4_FAST);
        else if (g.d_type == T_Q4_0_ROCMFP4) STRATA_NW_D(T_Q4_0_ROCMFP4);
        else if (g.d_type == T_Q5_1) STRATA_NW_D(T_Q5_1);
        else if (g.d_type == T_Q8_0) STRATA_NW_D(T_Q8_0);
        else if (g.d_type == T_Q3_0_ROCMFPX) STRATA_NW_D(T_Q3_0_ROCMFPX);   // 8i86: the WMMA down dispatch is a
        else STRATA_NW_D(T_IQ4_NL);                                        // SECOND list; 104 was missing from it
#undef STRATA_NW_D
        if (split_timing) {
            cudaEventRecord(te2, s);
            cudaEventSynchronize(te2);
            float a = 0.0f, bb = 0.0f;
            cudaEventElapsedTime(&a, te0, te1);
            cudaEventElapsedTime(&bb, te1, te2);
            gu_ms += a; d_ms += bb;
            std::fprintf(stderr, "prefill fused split: gate/up %.1f ms, down %.1f ms (cumulative)\n", gu_ms, d_ms);
            cudaEventDestroy(te0); cudaEventDestroy(te1); cudaEventDestroy(te2);
        }
        ck(cudaGetLastError(), "experts_native");
        return;
    }
#endif
    static const int dbg104 = [] {
        const char* v = std::getenv("STRATA_PF_DEBUG_104");
        return v != nullptr && v[0] == '1' ? 1 : 0;
    }();
    static const bool dbg104_sent = [] {
        cudaMemcpyToSymbol(g_dbg104, &dbg104, sizeof(int));
        return true;
    }();
    (void) dbg104_sent;
    const int ww = pick_ww(n, n_expert);
    // the most 64-row tiles the batch can have (every row in it, plus a partial tile per expert) - the items of the
    // ones inside a larger item end at once
    const int64_t tiles = (n + kTileRows - 1) / kTileRows + (b.e1 - b.e0);
    const unsigned g_gu = (unsigned) std::min<int64_t>(tiles * (1280 / weight_rows(ww)), (int64_t) d.sms * d.occ);
    const unsigned g_d = (unsigned) std::min<int64_t>(tiles * (2560 / weight_rows(ww)), (int64_t) d.sms * d.occ);
    std::fprintf(stderr, "fused dispatch: gu %d (covered %d)  d %d (covered %d)  supported %d  fp3 %d\n",
                 g.gu_type, (int) gu_covered(g.gu_type), g.d_type, (int) d_covered(g.d_type),
                 (int) native_supported(g.gu_type, g.d_type), (int) fpx3_on());
    switch (g.gu_type) {
        case T_IQ2_XXS: launch<T_IQ2_XXS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ2_XS: launch<T_IQ2_XS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ2_S: launch<T_IQ2_S, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ3_XXS: launch<T_IQ3_XXS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ3_S: launch<T_IQ3_S, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        default: launch<T_IQ4_XS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
    }
    if (g.d_type == T_Q2_0) launch<T_Q2_0, false>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s);
    else if (g.d_type == T_Q4_0_ROCMFP4_FAST) launch<T_Q4_0_ROCMFP4_FAST, false>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s);
    else if (g.d_type == T_Q4_0_ROCMFP4) launch<T_Q4_0_ROCMFP4, false>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s);
    else if (g.d_type == T_Q3_0_ROCMFPX) launch<T_Q3_0_ROCMFPX, false>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s);
    else launch<T_IQ4_NL, false>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s);
    ck(cudaGetLastError(), "experts_native");
}

}  // namespace strata::prefill::fused
