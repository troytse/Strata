// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{quantize.cu,vecdotq.cuh,mmvq.cu,common.cuh}
// and ggml/src/ggml-common.h. See docs/native-mmvq.md for exact scope.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/rocmfp4.hpp"

#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/nv8211.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/rdna23_opt.hpp"
#include "strata/core/halo_q4.hpp"
#include "s26_tsum.cuh"
#if !defined(__HIPCC__)
#include "q8_1_il.cuh"
#endif
#include "strata/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <string>
#include <unordered_map>
#include <cstdio>
#include <vector>

namespace strata::kernels {

bool rdna_q6k_enabled();
bool rdna_q6k_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_kq_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q80_wmma_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q80_dpp_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);

namespace {

constexpr int QK = 256;
constexpr int Q8K = 32;
constexpr int QI = 32;
constexpr int VDR = 2;
constexpr int WARPS = 4;
constexpr int WARP = 32;
constexpr int QUANT_THREADS = 256;

struct Q5KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
struct Q20Block {
    half d;
    uint8_t qs[16];
};
struct Q3KBlock {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    half d;
};
struct IQ4XSBlock {
    half d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
struct Q4KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct Q6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};
struct Q40Block {
    half d;
    uint8_t qs[16];
};
struct Q50Block {
    half d;
    uint8_t qh[4];
    uint8_t qs[16];
};
struct Q80Block {
    half d;
    int8_t qs[32];
};
struct IQ4NLBlock {
    half d;
    uint8_t qs[16];
};
static_assert(sizeof(Q5KBlock) == 176 && alignof(Q5KBlock) == 4);
static_assert(sizeof(Q81Block) == 36 && alignof(Q81Block) == 4);
static_assert(sizeof(Q20Block) == 18 && alignof(Q20Block) == 2 && offsetof(Q20Block, qs) == 2);
static_assert(sizeof(Q3KBlock) == 110 && alignof(Q3KBlock) == 2 && offsetof(Q3KBlock, qs) == 32 &&
              offsetof(Q3KBlock, scales) == 96 && offsetof(Q3KBlock, d) == 108);
static_assert(sizeof(IQ4XSBlock) == 136 && alignof(IQ4XSBlock) == 2 &&
              offsetof(IQ4XSBlock, scales_h) == 2 && offsetof(IQ4XSBlock, scales_l) == 4 &&
              offsetof(IQ4XSBlock, qs) == 8);
static_assert(offsetof(Q5KBlock, scales) == 4 && offsetof(Q5KBlock, qh) == 16 &&
              offsetof(Q5KBlock, qs) == 48 && offsetof(Q81Block, qs) == 4);
static_assert(sizeof(Q4KBlock) == 144 && alignof(Q4KBlock) == 4 &&
              offsetof(Q4KBlock, scales) == 4 && offsetof(Q4KBlock, qs) == 16);
static_assert(sizeof(Q6KBlock) == 210 && alignof(Q6KBlock) == 2 &&
              offsetof(Q6KBlock, qh) == 128 && offsetof(Q6KBlock, scales) == 192 &&
              offsetof(Q6KBlock, d) == 208);
static_assert(sizeof(Q40Block) == 18 && alignof(Q40Block) == 2 && offsetof(Q40Block, qs) == 2);
static_assert(sizeof(Q50Block) == 22 && alignof(Q50Block) == 2 &&
              offsetof(Q50Block, qh) == 2 && offsetof(Q50Block, qs) == 6);
static_assert(sizeof(Q80Block) == 34 && alignof(Q80Block) == 2 && offsetof(Q80Block, qs) == 2);
static_assert(sizeof(IQ4NLBlock) == 18 && alignof(IQ4NLBlock) == 2 && offsetof(IQ4NLBlock, qs) == 2);

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, offset, WARP);
    }
    return x;
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, offset, WARP));
    }
    return x;
}

__launch_bounds__(QUANT_THREADS, 1)
__global__ void native_quantize_q8_1_kernel(const float* x_, Q81Block* y_, int n_in) {
    const float* STRATA_PDL_RESTRICT x = x_;   // __restrict__ below sm_70 only (pdl.hpp, #1469)
    Q81Block* STRATA_PDL_RESTRICT y = y_;
    pdl_trigger();   // PDL (pdl.hpp): the projection after this one may start loading its weights
    pdl_wait();
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (i >= n_in) return; // n_in is a multiple of 32: only whole warps return.
    const float xi = x[i];
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);   // #606: q8_1_finite.hpp - the same bits for every finite block
    const int8_t q = q8_1_quant(xi, d, amax);
    y[i / Q8K].qs[i % Q8K] = q;
    if (i % Q8K == 0) y[i / Q8K].ds = q8_1_ds(d, sum);
}

__launch_bounds__(QUANT_THREADS, 1)
__global__ void native_swiglu_quantize_q8_1_kernel(const float* __restrict__ gate,
                                                   const float* __restrict__ up,
                                                   Q81Block* __restrict__ y, int n_in) {
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (i >= n_in) return; // n_in is a multiple of 32: only whole warps return.
    const float gi = gate[i];
    const float xi = __fmul_rn(__fdividef(gi, __fadd_rn(1.0f, __expf(-gi))), up[i]);
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);   // #606, as native_quantize_q8_1_kernel: finite blocks bit for bit
    const int8_t q = q8_1_quant(xi, d, amax);
    y[i / Q8K].qs[i % Q8K] = q;
    if (i % Q8K == 0) y[i / Q8K].ds = q8_1_ds(d, sum);
}

// Exact pinned vec_dot_q5_K_q8_1_impl_vmmq expression and integer dot order.
__device__ __forceinline__ float q5_q8_dot_impl(
    const int* __restrict__ vl, const int* __restrict__ vh, const int* __restrict__ u,
    const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m, const half2& dm5,
    const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0f0f0f0f;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0f0f0f0f;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = STRATA_DP4A(v0i, u[2 * i], STRATA_DP4A(v1i, u[2 * i + 1], 0));
        const int dot2 = STRATA_DP4A(0x01010101, u[2 * i], STRATA_DP4A(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm5f = __half22float2(dm5);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

__device__ __forceinline__ float q5_q8_dot(const Q5KBlock* __restrict__ bq5,
                                          const Q81Block* __restrict__ bq8, int iqs) {
    int vl[2];
    int vh[2];
    int u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
    vl[0] = ql[0];
    vl[1] = ql[4];
    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;

    const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq5->scales);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    uint16_t aux[2];
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) |
                     ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) |
                     ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const Q81Block* bq8i = bq8 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return q5_q8_dot_impl(vl, vh, u, sc, m, bq5->dm, d8);
}

// The generic ncols=1 oracle uses 4 warps and 1 row (or 4 rows for small K),
// eight weight blocks per K iteration, warp-ascending shared sum, then XOR tree.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q5_k_mmvq_kernel(const Q5KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = VDR * WARPS * WARP / QI;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / QK;
    float tmp[ROWS] = {};
    for (int kbx = tid / (QI / VDR); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * (QK / Q8K);
        const int kqs = VDR * (tid % (QI / VDR));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            // The source assumes allocator padding for partial row groups. This
            // guard preserves every valid row's math without an out-of-bounds read.
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q5_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q2_0_q8_1: each thread handles one 32-element chunk.
// The weight block is only 2-byte aligned, so qs is intentionally loaded as
// int16_t, unlike the naturally 4-byte aligned activation codes.
__device__ __forceinline__ float q2_q8_dot(const Q20Block* __restrict__ w,
                                          const Q81Block* __restrict__ x, int iqs) {
    const float d2 = w->d;
    const int16_t* qs = reinterpret_cast<const int16_t*>(w->qs) + iqs * 4;
    const Q81Block* chunk = x + iqs;
    const int* q8 = reinterpret_cast<const int*>(chunk->qs);
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = qs[j];
        const int u = q8[j * 2];
        const int v = q8[j * 2 + 1];
        const int qe = __byte_perm(0x020100ff, 0x020100ff, q >> 0);
        const int qo = __byte_perm(0x020100ff, 0x020100ff, q >> 2);
        const int qx = __byte_perm(qe, qo, 0x5140);
        const int qy = __byte_perm(qe, qo, 0x7362);
        sumi = STRATA_DP4A(u, qx, sumi);
        sumi = STRATA_DP4A(v, qy, sumi);
    }
    const float d8 = __low2float(chunk->ds);
    return d2 * d8 * sumi;
}

// Q2_0 generic MMVQ: QK=64, QI=2, VDR=1, 64 blocks per iteration.
// Preserve the same outer accumulation and cross-warp reduction as the oracle.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q2_0_mmvq_kernel(const Q20Block* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 2;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 64;
    float tmp[ROWS] = {};
    for (int kbx = tid / 2; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 2;
        const int kqs = tid % 2;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q2_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Q3_K's 110-byte stride gives alternate blocks only two-byte alignment.
// #6526: on RDNA4 (gfx1200/gfx1201), __builtin_memcpy preserves align-2 semantics while letting AMDGPU lower
// unaligned 32-bit global loads directly instead of two 16-bit loads + shift + OR. Older targets and CUDA keep
// the pinned pair of 16-bit loads and little-endian combine.
__device__ __forceinline__ int load_int_b2(const void* ptr, int i32) {
#if defined(__HIPCC__) && (defined(__gfx1200__) || defined(__gfx1201__))
    int value;
    __builtin_memcpy(&value, static_cast<const uint16_t*>(ptr) + 2 * i32, sizeof(int));
    return value;
#else
    const auto* x = static_cast<const uint16_t*>(ptr);
    int value = x[2 * i32] << 0;
    value |= x[2 * i32 + 1] << 16;
    return value;
#endif
}

__device__ __forceinline__ float q3_q8_dot_impl(int vl, int vh, const int* __restrict__ u,
                                              const uint8_t* __restrict__ scales,
                                              int scale_offset, float d3,
                                              const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int isc = scale_offset + 2 * i;
        const int isc_low = isc % 8;
        const int sc_shift_low = 4 * (isc / 8);
        const int sc_low = (scales[isc_low] >> sc_shift_low) & 0xf;
        const int isc_high = isc % 4;
        const int sc_shift_high = 2 * (isc / 4);
        const int sc_high = ((scales[8 + isc_high] >> sc_shift_high) & 3) << 4;
        const int sc = (sc_low | sc_high) - 32;
        const int vil = (vl >> (2 * i)) & 0x03030303;
        const int vih = ((vh >> i) << 2) & 0x04040404;
        const int vi = __vsubss4(vil, vih);
        sumf += d8[i] * (STRATA_DP4A(vi, u[i], 0) * sc);
    }
    return d3 * sumf;
}

__device__ __forceinline__ float q3_q8_dot(const Q3KBlock* __restrict__ w,
                                          const Q81Block* __restrict__ x, int iqs) {
    const int bq8_offset = 4 * (iqs / 8);
    const int scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
    const float d = w->d;
    const int vl = load_int_b2(w->qs, iqs);
    const int vh = ~load_int_b2(w->hmask, iqs % 8) >> bq8_offset;
    int u[4];
    float d8[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        u[i] = reinterpret_cast<const int*>(x[bq8_offset + i].qs)[iqs % 8];
        d8[i] = __low2float(x[bq8_offset + i].ds);
    }
    return q3_q8_dot_impl(vl, vh, u, w->scales, scale_offset, d, d8);
}

// Q3_K generic MMVQ: QK=256, QI=16, VDR=1, eight blocks per iteration.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q3_k_mmvq_kernel(const Q3KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 16;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 16; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = tid % 16;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q3_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// The pinned nonlinear IQ4 codebook and its CUDA two-stage byte lookup. The
// explicit alignment satisfies the four 32-bit table loads; values are unchanged.
__device__ __align__(4) int8_t iq4nl_values[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ int2 iq4_table_lookup(int q4) {
#if defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    // AMD: llama.cpp's HIP lookup (see iq_kernels.cu get_int_from_table_16): 4 v_perm_b32 per 8 values
    const uint32_t* v32 = reinterpret_cast<const uint32_t*>(iq4nl_values);
    const uint32_t q_even = (uint32_t) q4, q_odd = (uint32_t) q4 >> 4;
    const uint32_t el = __builtin_amdgcn_perm(v32[1], v32[0], q_even & 0x07070707u);
    const uint32_t ol = __builtin_amdgcn_perm(v32[1], v32[0], q_odd & 0x07070707u);
    const uint32_t eh = __builtin_amdgcn_perm(v32[3], v32[2], q_even & 0x07070707u);
    const uint32_t oh = __builtin_amdgcn_perm(v32[3], v32[2], q_odd & 0x07070707u);
    return make_int2((int) __builtin_amdgcn_perm(eh, el, 0x03020100u | ((q_even & 0x08080808u) >> 1)),
                     (int) __builtin_amdgcn_perm(oh, ol, 0x03020100u | ((q_odd & 0x08080808u) >> 1)));
#else
    const uint32_t* table32 = reinterpret_cast<const uint32_t*>(iq4nl_values);
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = 0x32103210 | ((q4 & 0x88888888) >> 1);
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = __byte_perm(table32[0], table32[1], q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
#endif
}

// Exact pinned vec_dot_iq4_xs_q8_1: a lane consumes one 32-element subblock,
// computes integer dot products, applies signed scale in the integer domain,
// then multiplies the two half scales and integer sum in the original order.
__device__ __forceinline__ float iq4_xs_q8_dot(const IQ4XSBlock* __restrict__ w,
                                              const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = reinterpret_cast<const int*>(w->qs)[iqs + j];
        const int2 v = iq4_table_lookup(aux_q4);
        const int u0 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j];
        const int u1 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j + 4];
        sumi = STRATA_DP4A(v.x, u0, sumi);
        sumi = STRATA_DP4A(v.y, u1, sumi);
    }
    const int ls = ((w->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0f) |
                   (((w->scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;
    const float d = __half2float(w->d) * __low2float(x[iqs / 4].ds);
    return d * sumi;
}

// IQ4_XS generic MMVQ: QK=256, QI=32, VDR=4,16 blocks per iteration.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_iq4_xs_mmvq_kernel(const IQ4XSBlock* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 4 * WARPS * WARP / 32;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 8; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = 4 * (tid % 8);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += iq4_xs_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q4_K_q8_1_impl_vmmq expression and integer dot order.
__device__ __forceinline__ float q4_q8_dot_impl(
    const int* __restrict__ v, const int* __restrict__ u,
    const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m, const half2& dm4,
    const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0f0f0f0f;
        const int v1i = (v[1] >> (4 * i)) & 0x0f0f0f0f;
        const int dot1 = STRATA_DP4A(v1i, u[2 * i + 1], STRATA_DP4A(v0i, u[2 * i], 0));
        const int dot2 = STRATA_DP4A(0x01010101, u[2 * i + 1], STRATA_DP4A(0x01010101, u[2 * i], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm4f = __half22float2(dm4);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

__device__ __forceinline__ float q4_q8_dot(const Q4KBlock* __restrict__ bq4,
                                          const Q81Block* __restrict__ bq8, int iqs) {
    int v[2];
    int u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = reinterpret_cast<const int*>(bq4->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    v[0] = ql[0];
    v[1] = ql[4];

    const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq4->scales);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    uint16_t aux[2];
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) |
                     ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) |
                     ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const Q81Block* bq8i = bq8 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return q4_q8_dot_impl(v, u, sc, m, bq4->dm, d8);
}

// The generic ncols=1 oracle uses 4 warps and 1 row (or 4 rows for small K),
// eight weight blocks per K iteration, warp-ascending shared sum, then XOR tree.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q4_k_mmvq_kernel(const Q4KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = VDR * WARPS * WARP / QI;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / QK;
    float tmp[ROWS] = {};
    for (int kbx = tid / (QI / VDR); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * (QK / Q8K);
        const int kqs = VDR * (tid % (QI / VDR));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            // The source assumes allocator padding for partial row groups. This
            // guard preserves every valid row's math without an out-of-bounds read.
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q4_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q6_K_q8_1: keep signed per-16-element scales,
// signed-byte subtraction, DP4A order, and the float accumulation sequence.
__device__ __forceinline__ float q6_q8_dot_impl(int vl, int vh, const int* __restrict__ u,
                                              const int8_t* __restrict__ scales,
                                              float d, const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int sc = scales[4 * i];
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = __vsubss4(vil | vih, 0x20202020);
        sumf += d8[i] * (STRATA_DP4A(vi, u[i], 0) * sc);
    }
    return d * sumf;
}
// q6_q8_dot_impl with the two scales already in registers (#6526: shared by Q6KTraits on CUDA & HIP and by
// CUDA's interleaved kernels): the same expression in the same order
__device__ __forceinline__ float q6_q8_dot_sc(int vl, int vh, const int* __restrict__ u, int sc0, int sc1, float d,
                                            const float* __restrict__ d8) {
    float sumf = 0.0f;
    const int scs[2] = {sc0, sc1};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int sc = scs[i];
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = __vsubss4(vil | vih, 0x20202020);
        sumf += d8[i] * (STRATA_DP4A(vi, u[i], 0) * sc);
    }
    return d * sumf;
}
#if !defined(__HIPCC__)   // CUDA only: the native_mmvq_il_pf_kernel family below (itself CUDA only) is the only user

// P1: loads the compiler may not sink into a later branch (it moved the Q6_K scale and d loads of the hoisted group
// into the dot sections, where each one is a dependent L1 round trip); the same ld.global.nc the __restrict__ loads use
__device__ __forceinline__ int ldg_nc_u16(const void* p) { unsigned v; asm volatile("ld.global.nc.u16 %0, [%1];" : "=r"(v) : "l"(p)); return int(v); }
__device__ __forceinline__ int ldg_nc_s8(const void* p) { int v; asm volatile("ld.global.nc.s8 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ int ldg_nc_u8(const void* p) { unsigned v; asm volatile("ld.global.nc.u8 %0, [%1];" : "=r"(v) : "l"(p)); return int(v); }
__device__ __forceinline__ int ldg_nc_s32(const void* p) { int v; asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ int ldg_nc_b2(const void* p, int i32) {   // load_int_b2 pinned: two u16, little-endian
    const auto* x = static_cast<const uint16_t*>(p) + 2 * i32;
    return ldg_nc_u16(x) | (ldg_nc_u16(x + 1) << 16);
}
// P1: base + k * stride as one IMAD.WIDE.U32 (an asm so the front end does not share k * stride between pointers and
// turn each into a 64-bit add pair)
__device__ __forceinline__ const void* madw(const void* base, int k, int stride) {
    const void* r;
    asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(r) : "r"(k), "r"(stride), "l"(base));
    return r;
}
// P2: (float) p for |p| < 2^22 as an add on the FMA pipe instead of the quarter-rate I2F: p + 1.5 * 2^23
// as float bits is exactly 1.5 * 2^23 + p (unit ulp), and the subtraction is exact (Sterbenz), so the value is the
// conversion's, +0 included
__device__ __forceinline__ float i2f_small(int p_plus_magic) { return __int_as_float(p_plus_magic) - 12582912.0f; }
constexpr int kI2fMagic = 0x4B400000;
// P2: __vsubss4(x, 0x20202020) for bytes of x in [0, 63] (Q6_K's codes, so nothing saturates): x | 0x80 is x + 0x80 per
// byte, minus 0x20 never borrows (0x60..0x9f), and the xor takes the 0x80 back: the same int8 bytes, 2 instructions
// instead of ptxas's 8 for the saturating subtract sm_80 lacks
__device__ __forceinline__ int sub32_bytes(int x) { return (x + 0x60606060) ^ 0x80808080; }
// q6_q8_dot_sc with P2's integer forms: the dp4a inputs are the same 32-bit values, (dp * sc) the same int, and
// i2f_small its exact float (|dp * sc| <= 4 * 32 * 127 * 128 = 2.1M < 2^22), so every FFMA sees the bits q6_q8_dot_impl's does
__device__ __forceinline__ float q6_q8_dot_fast(int vl, int vh, const int* __restrict__ u, int sc0, int sc1, float d,
                                              const float* __restrict__ d8) {
    float sumf = 0.0f;
    const int scs[2] = {sc0, sc1};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = sub32_bytes(vil | vih);
        sumf += d8[i] * i2f_small(STRATA_DP4A(vi, u[i], 0) * scs[i] + kI2fMagic);
    }
    return d * sumf;
}
#endif  // !__HIPCC__

__device__ __forceinline__ float q6_q8_dot(const Q6KBlock* __restrict__ w,
                                          const Q81Block* __restrict__ x, int iqs) {
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int vl = load_int_b2(w->ql, iqs);
    const int vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
    int u[2];
    float d8[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        u[i] = reinterpret_cast<const int*>(x[bq8_offset + 2 * i].qs)[iqs % 8];
        d8[i] = __low2float(x[bq8_offset + 2 * i].ds);
    }
    return q6_q8_dot_impl(vl, vh, u, w->scales + scale_offset, w->d, d8);
}

// Q6_K generic MMVQ: QK=256, QI=32, VDR=1, four blocks per iteration.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q6_k_mmvq_kernel(const Q6KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 32;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 32; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = tid % 32;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q6_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// The four 32-element formats use native two-byte loads and VDR=2. The affine
// Q4_0/Q5_0 correction consumes the original-input sum stored in Q8_1, exactly
// as the pinned CUDA dot does; a signed-integer code substitution would differ.
__device__ __forceinline__ float small_q8_dot(const Q40Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = load_int_b2(w->qs, iqs + i);
        const int vi0 = (v >> 0) & 0x0f0f0f0f;
        const int vi1 = (v >> 4) & 0x0f0f0f0f;
        sumi = STRATA_DP4A(vi0, reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
        sumi = STRATA_DP4A(vi1, reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
    }
    const float2 ds = __half22float2(x->ds);
    const float d = w->d;
    return d * (sumi * ds.x - 4 * ds.y);
}

// ROCmFP4's codes are a signed codebook, so unlike the affine Q4_0/Q5_0 there is no correction term;
// the 18-byte block's two 16-weight halves carry their own scale and are summed separately.
__device__ __forceinline__ float small_q8_dot(const RocmFp4Block* __restrict__ w,
                                              const Q81Block* __restrict__ x, int iqs) {
    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = load_int_b2(w->qs, iqs + i);
        sumi0 = STRATA_DP4A(rocmfp4_codebook_pack4(v & 0x0f0f0f0f),
                            reinterpret_cast<const int*>(x->qs)[iqs + i], sumi0);
        sumi1 = STRATA_DP4A(rocmfp4_codebook_pack4((v >> 4) & 0x0f0f0f0f),
                            reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi1);
    }
    return __half22float2(x->ds).x * (rocmfp4_scale(w->e[0]) * sumi0 + rocmfp4_scale(w->e[1]) * sumi1);
}

__device__ __forceinline__ float small_q8_dot(const RocmFp4FastBlock* __restrict__ w,
                                              const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = load_int_b2(w->qs, iqs + i);
        sumi = STRATA_DP4A(rocmfp4_codebook_pack4(v & 0x0f0f0f0f),
                           reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
        sumi = STRATA_DP4A(rocmfp4_codebook_pack4((v >> 4) & 0x0f0f0f0f),
                           reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
    }
    return __half22float2(x->ds).x * rocmfp4_scale(w->e) * sumi;
}

// ---- Q2_0_ROCMFPX (ggml type 111) -------------------------------------------------------------------
//
// 32 values a block in 10 bytes: eight code bytes and two UE4M3 scales, one for each 16-value half.
// The codes are a 2-bit LSB-first stream over the fixed {-4, -1, 1, 4} codebook, so a byte holds four
// values and the dot has ROCmFP4's shape: expand the codes to int8, STRATA_DP4A them against the q8_1
// activations, then scale each half.  The values fit in int8 (magnitudes 1 and 4), which is why the
// codebook type can take the integer path at all.
struct Q2FpxBlock {
    uint8_t qs[8];   ///< codes 0..15 in qs[0..3], codes 16..31 in qs[4..7], four a byte, LSB first
    uint8_t e[2];    ///< one UE4M3 scale for each half
};

// Four 2-bit codes to the four int8 codebook values {-4, -1, 1, 4}, one per byte.  The 4-byte table is
// one immediate, so the arithmetic is the same on every backend (no perm instruction to guard).
__device__ __forceinline__ int q2fpx_codebook_pack4(int x) {
    const int lut = 0x0401FFFC;   // little endian bytes: -4, -1, 1, 4
    int r = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = (x >> (2 * i)) & 0x03;
        r |= ((lut >> (8 * c)) & 0xff) << (8 * i);
    }
    return r;
}

// The type-111 block dot, with the decoder known at compile time (rocmfpx_block_dot's semantics).
// The eight code bytes are two 32-bit words: the first holds codes 0..15, the second 16..31, four a
// byte.  `lut` is q2fpx_codebook_pack4 over all 256 byte values, built once per launch in shared
// memory: expanding a byte costs one load instead of the ~12 ALU ops the shifts take, which is the
// difference between this kernel and the IQ decoders that already reach the memory rate.
// q2fpx_codebook_pack4 over every byte value, statically: the 2-bit GEMV used to build this in shared memory on
// every launch (256 stores plus a __syncthreads), and a decode round issues several hundred of those calls.
__device__ const int g_q2fpx_lut[256] = {
(int) 0xfcfcfcfcu, (int) 0xfcfcfcffu, (int) 0xfcfcfc01u, (int) 0xfcfcfc04u, (int) 0xfcfcfffcu, (int) 0xfcfcffffu, (int) 0xfcfcff01u, (int) 0xfcfcff04u,
(int) 0xfcfc01fcu, (int) 0xfcfc01ffu, (int) 0xfcfc0101u, (int) 0xfcfc0104u, (int) 0xfcfc04fcu, (int) 0xfcfc04ffu, (int) 0xfcfc0401u, (int) 0xfcfc0404u,
(int) 0xfcfffcfcu, (int) 0xfcfffcffu, (int) 0xfcfffc01u, (int) 0xfcfffc04u, (int) 0xfcfffffcu, (int) 0xfcffffffu, (int) 0xfcffff01u, (int) 0xfcffff04u,
(int) 0xfcff01fcu, (int) 0xfcff01ffu, (int) 0xfcff0101u, (int) 0xfcff0104u, (int) 0xfcff04fcu, (int) 0xfcff04ffu, (int) 0xfcff0401u, (int) 0xfcff0404u,
(int) 0xfc01fcfcu, (int) 0xfc01fcffu, (int) 0xfc01fc01u, (int) 0xfc01fc04u, (int) 0xfc01fffcu, (int) 0xfc01ffffu, (int) 0xfc01ff01u, (int) 0xfc01ff04u,
(int) 0xfc0101fcu, (int) 0xfc0101ffu, (int) 0xfc010101u, (int) 0xfc010104u, (int) 0xfc0104fcu, (int) 0xfc0104ffu, (int) 0xfc010401u, (int) 0xfc010404u,
(int) 0xfc04fcfcu, (int) 0xfc04fcffu, (int) 0xfc04fc01u, (int) 0xfc04fc04u, (int) 0xfc04fffcu, (int) 0xfc04ffffu, (int) 0xfc04ff01u, (int) 0xfc04ff04u,
(int) 0xfc0401fcu, (int) 0xfc0401ffu, (int) 0xfc040101u, (int) 0xfc040104u, (int) 0xfc0404fcu, (int) 0xfc0404ffu, (int) 0xfc040401u, (int) 0xfc040404u,
(int) 0xfffcfcfcu, (int) 0xfffcfcffu, (int) 0xfffcfc01u, (int) 0xfffcfc04u, (int) 0xfffcfffcu, (int) 0xfffcffffu, (int) 0xfffcff01u, (int) 0xfffcff04u,
(int) 0xfffc01fcu, (int) 0xfffc01ffu, (int) 0xfffc0101u, (int) 0xfffc0104u, (int) 0xfffc04fcu, (int) 0xfffc04ffu, (int) 0xfffc0401u, (int) 0xfffc0404u,
(int) 0xfffffcfcu, (int) 0xfffffcffu, (int) 0xfffffc01u, (int) 0xfffffc04u, (int) 0xfffffffcu, (int) 0xffffffffu, (int) 0xffffff01u, (int) 0xffffff04u,
(int) 0xffff01fcu, (int) 0xffff01ffu, (int) 0xffff0101u, (int) 0xffff0104u, (int) 0xffff04fcu, (int) 0xffff04ffu, (int) 0xffff0401u, (int) 0xffff0404u,
(int) 0xff01fcfcu, (int) 0xff01fcffu, (int) 0xff01fc01u, (int) 0xff01fc04u, (int) 0xff01fffcu, (int) 0xff01ffffu, (int) 0xff01ff01u, (int) 0xff01ff04u,
(int) 0xff0101fcu, (int) 0xff0101ffu, (int) 0xff010101u, (int) 0xff010104u, (int) 0xff0104fcu, (int) 0xff0104ffu, (int) 0xff010401u, (int) 0xff010404u,
(int) 0xff04fcfcu, (int) 0xff04fcffu, (int) 0xff04fc01u, (int) 0xff04fc04u, (int) 0xff04fffcu, (int) 0xff04ffffu, (int) 0xff04ff01u, (int) 0xff04ff04u,
(int) 0xff0401fcu, (int) 0xff0401ffu, (int) 0xff040101u, (int) 0xff040104u, (int) 0xff0404fcu, (int) 0xff0404ffu, (int) 0xff040401u, (int) 0xff040404u,
(int) 0x01fcfcfcu, (int) 0x01fcfcffu, (int) 0x01fcfc01u, (int) 0x01fcfc04u, (int) 0x01fcfffcu, (int) 0x01fcffffu, (int) 0x01fcff01u, (int) 0x01fcff04u,
(int) 0x01fc01fcu, (int) 0x01fc01ffu, (int) 0x01fc0101u, (int) 0x01fc0104u, (int) 0x01fc04fcu, (int) 0x01fc04ffu, (int) 0x01fc0401u, (int) 0x01fc0404u,
(int) 0x01fffcfcu, (int) 0x01fffcffu, (int) 0x01fffc01u, (int) 0x01fffc04u, (int) 0x01fffffcu, (int) 0x01ffffffu, (int) 0x01ffff01u, (int) 0x01ffff04u,
(int) 0x01ff01fcu, (int) 0x01ff01ffu, (int) 0x01ff0101u, (int) 0x01ff0104u, (int) 0x01ff04fcu, (int) 0x01ff04ffu, (int) 0x01ff0401u, (int) 0x01ff0404u,
(int) 0x0101fcfcu, (int) 0x0101fcffu, (int) 0x0101fc01u, (int) 0x0101fc04u, (int) 0x0101fffcu, (int) 0x0101ffffu, (int) 0x0101ff01u, (int) 0x0101ff04u,
(int) 0x010101fcu, (int) 0x010101ffu, (int) 0x01010101u, (int) 0x01010104u, (int) 0x010104fcu, (int) 0x010104ffu, (int) 0x01010401u, (int) 0x01010404u,
(int) 0x0104fcfcu, (int) 0x0104fcffu, (int) 0x0104fc01u, (int) 0x0104fc04u, (int) 0x0104fffcu, (int) 0x0104ffffu, (int) 0x0104ff01u, (int) 0x0104ff04u,
(int) 0x010401fcu, (int) 0x010401ffu, (int) 0x01040101u, (int) 0x01040104u, (int) 0x010404fcu, (int) 0x010404ffu, (int) 0x01040401u, (int) 0x01040404u,
(int) 0x04fcfcfcu, (int) 0x04fcfcffu, (int) 0x04fcfc01u, (int) 0x04fcfc04u, (int) 0x04fcfffcu, (int) 0x04fcffffu, (int) 0x04fcff01u, (int) 0x04fcff04u,
(int) 0x04fc01fcu, (int) 0x04fc01ffu, (int) 0x04fc0101u, (int) 0x04fc0104u, (int) 0x04fc04fcu, (int) 0x04fc04ffu, (int) 0x04fc0401u, (int) 0x04fc0404u,
(int) 0x04fffcfcu, (int) 0x04fffcffu, (int) 0x04fffc01u, (int) 0x04fffc04u, (int) 0x04fffffcu, (int) 0x04ffffffu, (int) 0x04ffff01u, (int) 0x04ffff04u,
(int) 0x04ff01fcu, (int) 0x04ff01ffu, (int) 0x04ff0101u, (int) 0x04ff0104u, (int) 0x04ff04fcu, (int) 0x04ff04ffu, (int) 0x04ff0401u, (int) 0x04ff0404u,
(int) 0x0401fcfcu, (int) 0x0401fcffu, (int) 0x0401fc01u, (int) 0x0401fc04u, (int) 0x0401fffcu, (int) 0x0401ffffu, (int) 0x0401ff01u, (int) 0x0401ff04u,
(int) 0x040101fcu, (int) 0x040101ffu, (int) 0x04010101u, (int) 0x04010104u, (int) 0x040104fcu, (int) 0x040104ffu, (int) 0x04010401u, (int) 0x04010404u,
(int) 0x0404fcfcu, (int) 0x0404fcffu, (int) 0x0404fc01u, (int) 0x0404fc04u, (int) 0x0404fffcu, (int) 0x0404ffffu, (int) 0x0404ff01u, (int) 0x0404ff04u,
(int) 0x040401fcu, (int) 0x040401ffu, (int) 0x04040101u, (int) 0x04040104u, (int) 0x040404fcu, (int) 0x040404ffu, (int) 0x04040401u, (int) 0x04040404u
};


__device__ __forceinline__ float q2fpx_block_dot(const uint8_t* __restrict__ blk,
                                                 const Q81Block* __restrict__ x,
                                                 const int* __restrict__ lut) {
    const int* q8 = reinterpret_cast<const int*>(x->qs);
    const int v0 = load_int_b2(blk, 0);   // qs[0..3]: codes 0..15
    const int v1 = load_int_b2(blk, 1);   // qs[4..7]: codes 16..31
    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        sumi0 = STRATA_DP4A(lut[(v0 >> (8 * i)) & 0xff], q8[i], sumi0);
        sumi1 = STRATA_DP4A(lut[(v1 >> (8 * i)) & 0xff], q8[4 + i], sumi1);
    }
    return __half22float2(x->ds).x * (rocmfp4_scale(blk[8]) * (float) sumi0 +
                                      rocmfp4_scale(blk[9]) * (float) sumi1);
}

// The same dot in native_small_mmvq_kernel's form (Qi = 2 means one thread covers a whole 32-value
// block, so `iqs` is always 0).  This is the path the IQ and ROCmFP4 blocks take, with four warps and
// four rows a warp for latency hiding; the single-warp kernel above measured 28 tok/s against 51 for
// UD, and the decode arithmetic was ruled out byte for byte, so the occupancy is what is left.
// The UE4M3 scale byte as a float, precomputed (256 entries, 1 KB, L1-resident).  The bit-built form in
// rocmfp4.hpp costs ~5 operations and two branches, and a block of the family types needs two of them.
__device__ const uint32_t g_ue4m3_bits[256] = {
0x00000000u, 0x3a800000u, 0x3b000000u, 0x3b400000u, 0x3b800000u, 0x3ba00000u, 0x3bc00000u, 0x3be00000u,
0x3c000000u, 0x3c100000u, 0x3c200000u, 0x3c300000u, 0x3c400000u, 0x3c500000u, 0x3c600000u, 0x3c700000u,
0x3c800000u, 0x3c900000u, 0x3ca00000u, 0x3cb00000u, 0x3cc00000u, 0x3cd00000u, 0x3ce00000u, 0x3cf00000u,
0x3d000000u, 0x3d100000u, 0x3d200000u, 0x3d300000u, 0x3d400000u, 0x3d500000u, 0x3d600000u, 0x3d700000u,
0x3d800000u, 0x3d900000u, 0x3da00000u, 0x3db00000u, 0x3dc00000u, 0x3dd00000u, 0x3de00000u, 0x3df00000u,
0x3e000000u, 0x3e100000u, 0x3e200000u, 0x3e300000u, 0x3e400000u, 0x3e500000u, 0x3e600000u, 0x3e700000u,
0x3e800000u, 0x3e900000u, 0x3ea00000u, 0x3eb00000u, 0x3ec00000u, 0x3ed00000u, 0x3ee00000u, 0x3ef00000u,
0x3f000000u, 0x3f100000u, 0x3f200000u, 0x3f300000u, 0x3f400000u, 0x3f500000u, 0x3f600000u, 0x3f700000u,
0x3f800000u, 0x3f900000u, 0x3fa00000u, 0x3fb00000u, 0x3fc00000u, 0x3fd00000u, 0x3fe00000u, 0x3ff00000u,
0x40000000u, 0x40100000u, 0x40200000u, 0x40300000u, 0x40400000u, 0x40500000u, 0x40600000u, 0x40700000u,
0x40800000u, 0x40900000u, 0x40a00000u, 0x40b00000u, 0x40c00000u, 0x40d00000u, 0x40e00000u, 0x40f00000u,
0x41000000u, 0x41100000u, 0x41200000u, 0x41300000u, 0x41400000u, 0x41500000u, 0x41600000u, 0x41700000u,
0x41800000u, 0x41900000u, 0x41a00000u, 0x41b00000u, 0x41c00000u, 0x41d00000u, 0x41e00000u, 0x41f00000u,
0x42000000u, 0x42100000u, 0x42200000u, 0x42300000u, 0x42400000u, 0x42500000u, 0x42600000u, 0x42700000u,
0x42800000u, 0x42900000u, 0x42a00000u, 0x42b00000u, 0x42c00000u, 0x42d00000u, 0x42e00000u, 0x42f00000u,
0x43000000u, 0x43100000u, 0x43200000u, 0x43300000u, 0x43400000u, 0x43500000u, 0x43600000u, 0x00000000u,
0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u
};

__device__ __forceinline__ float ue4m3_scale(uint8_t e) { return __uint_as_float(g_ue4m3_bits[e]); }

__device__ __forceinline__ float small_q8_dot(const Q2FpxBlock* __restrict__ w,
                                              const Q81Block* __restrict__ x, int iqs) {
    (void) iqs;
    const int* q8 = reinterpret_cast<const int*>(x->qs);
    const int v0 = load_int_b2(w->qs, 0);   // codes 0..15
    const int v1 = load_int_b2(w->qs, 1);   // codes 16..31
    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        sumi0 = STRATA_DP4A(q2fpx_codebook_pack4((v0 >> (8 * i)) & 0xff), q8[i], sumi0);
        sumi1 = STRATA_DP4A(q2fpx_codebook_pack4((v1 >> (8 * i)) & 0xff), q8[4 + i], sumi1);
    }
    return __half22float2(x->ds).x * (ue4m3_scale(w->e[0]) * (float) sumi0 +
                                      ue4m3_scale(w->e[1]) * (float) sumi1);
}

__device__ __forceinline__ float small_q8_dot(const Q50Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl = load_int_b2(w->qs, iqs + i);
        const int vh = load_int_b2(w->qh, 0) >> (4 * (iqs + i));
        int vi0 = (vl >> 0) & 0x0f0f0f0f;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        sumi = STRATA_DP4A(vi0, reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
        int vi1 = (vl >> 4) & 0x0f0f0f0f;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = STRATA_DP4A(vi1, reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
    }
    const float2 ds = __half22float2(x->ds);
    const float d = w->d;
    return d * (sumi * ds.x - 8 * ds.y);
}

__device__ __forceinline__ float small_q8_dot(const Q80Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = load_int_b2(w->qs, iqs + i);
        const int u = reinterpret_cast<const int*>(x->qs)[iqs + i];
        sumi = STRATA_DP4A(v, u, sumi);
    }
    const float d0 = w->d;
    const float d1 = __low2float(x->ds);
    return d0 * d1 * float(sumi);
}

__device__ __forceinline__ float small_q8_dot(const IQ4NLBlock* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    const int* q8 = reinterpret_cast<const int*>(x->qs) + iqs;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int2 v = iq4_table_lookup(load_int_b2(w->qs, iqs + i));
        sumi = STRATA_DP4A(v.x, q8[i], sumi);
        sumi = STRATA_DP4A(v.y, q8[i + 4], sumi);
    }
    const float d = __half2float(w->d) * __low2float(x->ds);
    return d * sumi;
}

// QI=4 for Q4_0/Q5_0/IQ4_NL and QI=8 for Q8_0. With VDR=2 this preserves
// the pinned 64/32-block iteration and 2048/1024-element small-K thresholds.
template<typename Weight, int Qi, bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_small_mmvq_kernel(const Weight* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 2 * WARPS * WARP / Qi;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 32;
    float tmp[ROWS] = {};
    for (int kbx = tid / (Qi / 2); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kqs = 2 * (tid % (Qi / 2));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += small_q8_dot(w + block, x + kbx, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// ============================ plan v0.3 P3: ncols = 2..8 (speculative verify, small batches) ============================
//
// One generic kernel for every format, parameterized by the format's iteration traits below, which are
// transcribed from the ncols = 1 kernels above (same thread-to-block mapping, same blocks per iteration, same
// small-K rule). Column j reads activation blocks x + j * (n_in / 32) and writes y + j * n_out. Each (column,
// row) value is accumulated over kbx in the same order, summed across warps in the same order and reduced with
// the same warp tree as the ncols = 1 kernel, so every column is BITWISE equal to a single-column call on that
// column (checked by bench/micro/native_mmvq_multi.cpp). The ncols = 1 kernels are untouched.
// Columns one launch takes: 8, the 0.2.7 limit, or 16 where windows are wide (window_limits.hpp: the cases 9..16 are
// compiled only then, so an engine built with STRATA_WINDOW_MAX_T=8 has exactly the kernels it had).  A window has one
// column per row.  The wide launches read every weight once for all their columns; running 16 columns as two 8-column
// passes (native_mmvq below does it for more than MAX_NCOLS) reads the dense weights twice and measured slower than 8 rows.
constexpr int MAX_NCOLS = STRATA_VERIFY_MAX_T > 16 ? 16 : (STRATA_VERIFY_MAX_T > 8 ? STRATA_VERIFY_MAX_T : 8);

// Each format splits its dot product into `load` (everything that depends only on the weight block: codes,
// unpacked scales, block scale) and `apply` (the activation loads and the original *_impl expression). `load` runs
// once per (row, block) and `apply` once per column, so adding columns adds only activation work. `apply` calls
// the same impl functions, in the same order, with the same values as the ncols = 1 dot, which is what keeps
// every column bitwise equal to it.
#if defined(__HIPCC__) || (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 900))
#define STRATA_PDL_RESTRICT_SM90 __restrict__
#else
#define STRATA_PDL_RESTRICT_SM90
#endif

struct Q5KTraits {
    using Block = Q5KBlock;
    [[maybe_unused]] static constexpr int TYPE = 13;   // ggml type
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * WARP / QI;
    __device__ static int kqs(int tid) { return VDR * (tid % (QI / VDR)); }
    struct W { int vl[2], vh[2]; uint16_t aux[2]; half2 dm; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ bq5, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
        r.vl[0] = ql[0];
        r.vl[1] = ql[4];
        r.vh[0] = qh[0] >> r.bq8_offset;
        r.vh[1] = qh[4] >> r.bq8_offset;
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq5->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq5->dm;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* STRATA_PDL_RESTRICT_SM90 bq8, int iqs) {
        int u[4];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bq8i = bq8 + r.bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        return q5_q8_dot_impl(r.vl, r.vh, u, sc, sc + 2, r.dm, d8);
    }
};
struct Q4KTraits {
    using Block = Q4KBlock;
    [[maybe_unused]] static constexpr int TYPE = 12;   // ggml type
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * WARP / QI;
    __device__ static int kqs(int tid) { return VDR * (tid % (QI / VDR)); }
    struct W { int v[2]; uint16_t aux[2]; half2 dm; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ bq4, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq4->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        r.v[0] = ql[0];
        r.v[1] = ql[4];
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq4->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq4->dm;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* STRATA_PDL_RESTRICT_SM90 bq8, int iqs) {
        int u[4];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bq8i = bq8 + r.bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        return q4_q8_dot_impl(r.v, u, sc, sc + 2, r.dm, d8);
    }
};
struct Q20Traits {
    using Block = Q20Block;
    static constexpr int DIV = 64, T = 2, KBY = 2, BPI = WARPS * WARP / 2;
    __device__ static int kqs(int tid) { return tid % 2; }
    struct W { int qx[4], qy[4]; float d2; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.d2 = w->d;
        const int16_t* qs = reinterpret_cast<const int16_t*>(w->qs) + iqs * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = qs[j];
            const int qe = __byte_perm(0x020100ff, 0x020100ff, q >> 0);
            const int qo = __byte_perm(0x020100ff, 0x020100ff, q >> 2);
            r.qx[j] = __byte_perm(qe, qo, 0x5140);
            r.qy[j] = __byte_perm(qe, qo, 0x7362);
        }
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* STRATA_PDL_RESTRICT_SM90 x, int iqs) {
        const Q81Block* chunk = x + iqs;
        const int* q8 = reinterpret_cast<const int*>(chunk->qs);
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = STRATA_DP4A(q8[j * 2], r.qx[j], sumi);
            sumi = STRATA_DP4A(q8[j * 2 + 1], r.qy[j], sumi);
        }
        const float d8 = __low2float(chunk->ds);
        return r.d2 * d8 * sumi;
    }
};
struct Q3KTraits {
    using Block = Q3KBlock;
    [[maybe_unused]] static constexpr int TYPE = 11;   // ggml type
    static constexpr int DIV = 256, T = 16, KBY = 8, BPI = WARPS * WARP / 16;
    __device__ static int kqs(int tid) { return tid % 16; }
    struct W { int vl, vh; float d; const uint8_t* scales; int scale_offset, bq8_offset; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 8);
        r.scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
        r.d = w->d;
        r.vl = load_int_b2(w->qs, iqs);
        r.vh = ~load_int_b2(w->hmask, iqs % 8) >> r.bq8_offset;
        r.scales = w->scales;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* STRATA_PDL_RESTRICT_SM90 x, int iqs) {
        int u[4];
        float d8[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            u[i] = reinterpret_cast<const int*>(x[r.bq8_offset + i].qs)[iqs % 8];
            d8[i] = __low2float(x[r.bq8_offset + i].ds);
        }
        return q3_q8_dot_impl(r.vl, r.vh, u, r.scales, r.scale_offset, r.d, d8);
    }
};
struct Q6KTraits {
    using Block = Q6KBlock;
    [[maybe_unused]] static constexpr int TYPE = 14;   // ggml type
    static constexpr int DIV = 256, T = 32, KBY = 8, BPI = WARPS * WARP / 32;
    __device__ static int kqs(int tid) { return tid % 32; }
    struct W { int vl, vh, sc0, sc1; float d; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        const int vh_shift = 2 * ((iqs % 16) / 8);
        r.vl = load_int_b2(w->ql, iqs);
        r.vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
        r.sc0 = w->scales[scale_offset];
        r.sc1 = w->scales[scale_offset + 4];
        r.d = w->d;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* STRATA_PDL_RESTRICT_SM90 x, int iqs) {
        int u[2];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            u[i] = reinterpret_cast<const int*>(x[r.bq8_offset + 2 * i].qs)[iqs % 8];
            d8[i] = __low2float(x[r.bq8_offset + 2 * i].ds);
        }
        return q6_q8_dot_sc(r.vl, r.vh, u, r.sc0, r.sc1, r.d, d8);
    }
};
struct IQ4XSTraits {
    using Block = IQ4XSBlock;
    [[maybe_unused]] static constexpr int TYPE = 23;   // ggml type
    static constexpr int DIV = 256, T = 8, KBY = 8, BPI = 4 * WARPS * WARP / 32;
    __device__ static int kqs(int tid) { return 4 * (tid % 8); }
    struct W { int2 v[4]; int ls; float dw; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.v[j] = iq4_table_lookup(reinterpret_cast<const int*>(w->qs)[iqs + j]);
        r.ls = ((w->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0f) | (((w->scales_h >> (iqs / 2)) & 0x03) << 4);
        r.dw = __half2float(w->d);
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* STRATA_PDL_RESTRICT_SM90 x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u0 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j];
            const int u1 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j + 4];
            sumi = STRATA_DP4A(r.v[j].x, u0, sumi);
            sumi = STRATA_DP4A(r.v[j].y, u1, sumi);
        }
        sumi *= r.ls - 32;
        const float d = r.dw * __low2float(x[iqs / 4].ds);
        return d * sumi;
    }
};
// The four 32-element formats: `load` decodes the two 32-bit weight chunks and block scale once per (row, block),
// and `apply` runs the exact same STRATA_DP4A and scale arithmetic per activation column as `small_q8_dot`.
template<typename Weight, int Qi>
struct SmallTraits;

template<>
struct SmallTraits<Q40Block, 4> {
    using Block = Q40Block;
    static constexpr int DIV = 32, T = 2, KBY = 1, BPI = 2 * WARPS * WARP / 4;
    __device__ static int kqs(int tid) { return 2 * (tid % 2); }
    struct W { int vi0[2], vi1[2]; float d; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int v = load_int_b2(w->qs, iqs + i);
            r.vi0[i] = (v >> 0) & 0x0f0f0f0f;
            r.vi1[i] = (v >> 4) & 0x0f0f0f0f;
        }
        r.d = w->d;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* STRATA_PDL_RESTRICT_SM90 x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sumi = STRATA_DP4A(r.vi0[i], reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
            sumi = STRATA_DP4A(r.vi1[i], reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
        }
        const float2 ds = __half22float2(x->ds);
        return r.d * (sumi * ds.x - 4 * ds.y);
    }
};

template<>
struct SmallTraits<RocmFp4Block, 4> {
    using Block = RocmFp4Block;
    static constexpr int DIV = 32, T = 2, KBY = 1, BPI = 2 * WARPS * WARP / 4;
    __device__ static int kqs(int tid) { return 2 * (tid % 2); }
    struct W { int vi0[2], vi1[2]; float d0, d1; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int v = load_int_b2(w->qs, iqs + i);
            r.vi0[i] = rocmfp4_codebook_pack4(v & 0x0f0f0f0f);
            r.vi1[i] = rocmfp4_codebook_pack4((v >> 4) & 0x0f0f0f0f);
        }
        r.d0 = rocmfp4_scale(w->e[0]);
        r.d1 = rocmfp4_scale(w->e[1]);
        return r;
    }
    // The codebook is signed, so no unsigned-offset term as in Q4_0; each 16-weight half has its own scale.
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi0 = 0;
        int sumi1 = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sumi0 = STRATA_DP4A(r.vi0[i], reinterpret_cast<const int*>(x->qs)[iqs + i], sumi0);
            sumi1 = STRATA_DP4A(r.vi1[i], reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi1);
        }
        const float2 ds = __half22float2(x->ds);
        return ds.x * (r.d0 * sumi0 + r.d1 * sumi1);
    }
};

template<>
struct SmallTraits<RocmFp4FastBlock, 4> {
    using Block = RocmFp4FastBlock;
    static constexpr int DIV = 32, T = 2, KBY = 1, BPI = 2 * WARPS * WARP / 4;
    __device__ static int kqs(int tid) { return 2 * (tid % 2); }
    struct W { int vi0[2], vi1[2]; float d; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int v = load_int_b2(w->qs, iqs + i);
            r.vi0[i] = rocmfp4_codebook_pack4(v & 0x0f0f0f0f);
            r.vi1[i] = rocmfp4_codebook_pack4((v >> 4) & 0x0f0f0f0f);
        }
        r.d = rocmfp4_scale(w->e);
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sumi = STRATA_DP4A(r.vi0[i], reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
            sumi = STRATA_DP4A(r.vi1[i], reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
        }
        return __half22float2(x->ds).x * r.d * sumi;
    }
};

template<>
struct SmallTraits<Q2FpxBlock, 2> {
    using Block = Q2FpxBlock;
    static constexpr int DIV = 32, T = 2, KBY = 1, BPI = 2 * WARPS * WARP / 2;
    // Qi = 2: a whole 32-value block is one thread's work, so the intra-block start is always 0.
    __device__ static int kqs(int tid) { (void) tid; return 0; }
    struct W { int v[8]; float d0, d1; };   // the eight code bytes, expanded to int8 codebook values
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        (void) iqs;
        W r;
        const int v0 = load_int_b2(w->qs, 0);   // codes 0..15
        const int v1 = load_int_b2(w->qs, 1);   // codes 16..31
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            r.v[i] = q2fpx_codebook_pack4((v0 >> (8 * i)) & 0xff);
            r.v[4 + i] = q2fpx_codebook_pack4((v1 >> (8 * i)) & 0xff);
        }
        r.d0 = rocmfp4_scale(w->e[0]);
        r.d1 = rocmfp4_scale(w->e[1]);
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        (void) iqs;
        const int* q8 = reinterpret_cast<const int*>(x->qs);
        int sumi0 = 0;
        int sumi1 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sumi0 = STRATA_DP4A(r.v[i], q8[i], sumi0);
            sumi1 = STRATA_DP4A(r.v[4 + i], q8[4 + i], sumi1);
        }
        return __half22float2(x->ds).x * (r.d0 * (float) sumi0 + r.d1 * (float) sumi1);
    }
};

template<>
struct SmallTraits<Q50Block, 4> {
    using Block = Q50Block;
    static constexpr int DIV = 32, T = 2, KBY = 1, BPI = 2 * WARPS * WARP / 4;
    __device__ static int kqs(int tid) { return 2 * (tid % 2); }
    struct W { int vi0[2], vi1[2]; float d; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        const int qh = load_int_b2(w->qh, 0);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int vl = load_int_b2(w->qs, iqs + i);
            const int vh = qh >> (4 * (iqs + i));
            int vi0 = (vl >> 0) & 0x0f0f0f0f;
            vi0 |= (vh << 4) & 0x00000010;
            vi0 |= (vh << 11) & 0x00001000;
            vi0 |= (vh << 18) & 0x00100000;
            vi0 |= (vh << 25) & 0x10000000;
            r.vi0[i] = vi0;
            int vi1 = (vl >> 4) & 0x0f0f0f0f;
            vi1 |= (vh >> 12) & 0x00000010;
            vi1 |= (vh >> 5) & 0x00001000;
            vi1 |= (vh << 2) & 0x00100000;
            vi1 |= (vh << 9) & 0x10000000;
            r.vi1[i] = vi1;
        }
        r.d = w->d;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* STRATA_PDL_RESTRICT_SM90 x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sumi = STRATA_DP4A(r.vi0[i], reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
            sumi = STRATA_DP4A(r.vi1[i], reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
        }
        const float2 ds = __half22float2(x->ds);
        return r.d * (sumi * ds.x - 8 * ds.y);
    }
};

template<>
struct SmallTraits<Q80Block, 8> {
    using Block = Q80Block;
    static constexpr int DIV = 32, T = 4, KBY = 1, BPI = 2 * WARPS * WARP / 8;
    __device__ static int kqs(int tid) { return 2 * (tid % 4); }
    struct W { int v[2]; float d0; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) r.v[i] = load_int_b2(w->qs, iqs + i);
        r.d0 = w->d;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* STRATA_PDL_RESTRICT_SM90 x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int u = reinterpret_cast<const int*>(x->qs)[iqs + i];
            sumi = STRATA_DP4A(r.v[i], u, sumi);
        }
        const float d1 = __low2float(x->ds);
        return r.d0 * d1 * float(sumi);
    }
};

template<>
struct SmallTraits<IQ4NLBlock, 4> {
    using Block = IQ4NLBlock;
    static constexpr int DIV = 32, T = 2, KBY = 1, BPI = 2 * WARPS * WARP / 4;
    __device__ static int kqs(int tid) { return 2 * (tid % 2); }
    struct W { int2 v[2]; float dw; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) r.v[i] = iq4_table_lookup(load_int_b2(w->qs, iqs + i));
        r.dw = __half2float(w->d);
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* STRATA_PDL_RESTRICT_SM90 x, int iqs) {
        const int* q8 = reinterpret_cast<const int*>(x->qs) + iqs;
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sumi = STRATA_DP4A(r.v[i].x, q8[i], sumi);
            sumi = STRATA_DP4A(r.v[i].y, q8[i + 4], sumi);
        }
        const float d = r.dw * __low2float(x->ds);
        return d * sumi;
    }
};

// NW warps per block and ROWS rows per block. The EXACT layout (NW = 4, ROWS = 1, or 4 for small K) is the
// ncols = 1 layout and keeps every column bitwise equal to a single-column call. The UPSTREAM layout is
// llama.cpp's generic multi-column table (ncols 2-4: 4 warps; 5-8: 2 warps; always 2 rows per block): faster,
// equal to ncols = 1 only to float rounding (the cross-warp reduction groups partial sums differently).
bool g_multi_exact = true;   // until the upstream layout is timed on an idle GPU (plan rule: default only what is measured)
// B6 STRATA_B6_MMVQ_ROWS (lab, default 0 = off): see native_mmvq_set_b6_rows
// read at first use (not at load): a per-architecture default set at start (nv_defaults.hpp) must be seen
int g_b6_rows = -1;
int b6_rows_mode() { if (g_b6_rows < 0) { const char* v = std::getenv("STRATA_B6_MMVQ_ROWS"); g_b6_rows = v ? std::atoi(v) : 0; } return g_b6_rows; }

// S26 STRATA_TSUM=1 (TS): warp 0's NCOLS x ROWS sums as one transposed butterfly (s26_tsum.cuh), bitwise the same
static bool s26_tsum_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_TSUM"); return v && v[0] == '1'; }();
    return on;
}

// S26 STRATA_LFUSE (PAIR): blocks n_out.. compute the same rows of w2 into y2 (two matrices of one shape on one
// input in one launch; each output's code is the single matrix's)
template<typename F, int NCOLS, int NW, int ROWS, bool TS = false, bool PAIR = false>
__launch_bounds__(NW * WARP, (ROWS <= 2 ? 4 : 1))
__global__ void native_mmvq_multi_kernel(const typename F::Block* __restrict__ w, const Q81Block* x_, float* y_,
                                         int n_in, int n_out,
                                         const typename F::Block* __restrict__ w2 = nullptr, float* __restrict__ y2 = nullptr) {
    const Q81Block* STRATA_PDL_RESTRICT x = x_;   // __restrict__ below sm_70 only (pdl.hpp, #1469)
    float* STRATA_PDL_RESTRICT y = y_;
    constexpr int BPI = F::BPI * NW / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    int bxi = int(blockIdx.x);
    if constexpr (PAIR) {
        if (bxi >= n_out / ROWS) { bxi -= n_out / ROWS; w = w2; y = y2; }
    }
    const int row0 = ROWS * bxi;
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[NCOLS][ROWS] = {};
    int kbx = tid / F::T;
    if constexpr (kPdlPrefetch) {
        // PDL (pdl.hpp): the first block's weights are loaded before waiting for the activations, then that block
        // is applied exactly as the loop below would apply it (the same rows, columns and order)
        typename F::W w0[ROWS];
        const int kqs = F::kqs(tid);
        if (kbx < blocks_per_row) {
#pragma unroll
            for (int i = 0; i < ROWS; ++i)
                if (row0 + i < n_out) w0[i] = F::load(w + std::size_t(row0 + i) * blocks_per_row + kbx, kqs);
        }
        pdl_trigger();
        pdl_wait();
        if (kbx < blocks_per_row) {
            const int kby = kbx * F::KBY;
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                if (row0 + i < n_out) {
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j)
                        tmp[j][i] += F::apply(w0[i], x + std::size_t(j) * x_stride + kby, kqs);
                }
            }
        }
        kbx += BPI;
    }
    for (; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * F::KBY;
        const int kqs = F::kqs(tid);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename F::W wv = F::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < NCOLS; ++j)                         // then per column
                    tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[NW - 1 > 0 ? NW - 1 : 1][NCOLS][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
    if constexpr (TS) {
        constexpr int V = NCOLS * ROWS, P = s26ts::pow2_ceil(V);
        float v[P];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
#pragma unroll
                for (int l = 0; l < NW - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
                v[j * ROWS + i] = tmp[j][i];
            }
#pragma unroll
        for (int k = V; k < P; ++k) v[k] = 0.0f;
        const float sum = s26ts::tsum<P>(v, int(threadIdx.x));
        const int k = s26ts::tsum_token<P>(int(threadIdx.x));
        const int j = k / ROWS, i = k % ROWS;
        if (int(threadIdx.x) == s26ts::tsum_lane<P>(k) && k < V && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = sum;
        return;
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < NW - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

// MODEL-UPDATE: the dense Q8_0 projections of Unsloth's files (all of attention, SSM and the shared expert are Q8_0
// there) take one row per block where that was measured faster - the same per-row sums and reduction as two rows per
// block (each row its own partials), so every output is the same bits.  q8_gemv_bench, 2-4 columns:
//   gfx1201 (R9700): n_in <= 4096 with n_out >= 4096 (qkv 2560->10240 73-79% -> 83-84% of the 644 GB/s, gate 2560->6144
//     51-68% -> 76-78%, q 2560->12288 74-80% -> 85-86%); 6144->2560 is slower there (79% -> 55-59%) and keeps two rows.
//   sm_86 (RTX A4000): every n_out >= 2048 (+1-4% at 2-4 columns, 6144->2560 at 6 columns 70% -> 76%).
//   sm_120 (RTX 5090, BW-6a, STRATA_Q80_ROWS1=1, opt-in): every shape the one-row kernel exists for (n_in / 32 >= 4 blocks per
//     iteration); the gains are in the 2-6 column table of q8_gemv_bench (phaseA-tests/bw/RESULTS-BW-C.md).
// Other cards keep two rows until measured (STRATA_NO_MMVQ_ROWS2=1 forces one row everywhere; =0 keeps two everywhere).
int dev_class() {   // 1 = gfx12, 2 = sm_86, 3 = sm_120, 0 = the rest; per device
    static int cls[16];   // 0 unknown, else class + 1
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 0;
    if (cls[dev] == 0) {
        int c = 0;
#if defined(__HIPCC__)
        cudaDeviceProp p;
        if (cudaGetDeviceProperties(&p, dev) == cudaSuccess && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName)) c = 1;
#else
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess && major == 8 && minor == 6)
            c = 2;
        else if (major == 12 && minor == 0)
            c = 3;
#endif
        (void) cudaGetLastError();
        cls[dev] = c + 1;
    }
    return cls[dev] - 1;
}
template<typename F>
bool q8_0_rows1(int n_in, int n_out) {
    if constexpr (!std::is_same_v<F, SmallTraits<Q80Block, 8>>) {
        (void) n_in; (void) n_out;
        return false;
    } else {
        static const int env = [] {
            const char* v = std::getenv("STRATA_NO_MMVQ_ROWS2");
            return v == nullptr || v[0] == '\0' ? -1 : v[0] != '0';
        }();
        if (env == 0) return false;
        const int c = dev_class();
        static const bool sm120_rows1 = [] {   // BW-6a: opt-in until the engine A/B is read
            const char* v = std::getenv("STRATA_Q80_ROWS1");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        return (c == 1 && n_in <= 4096 && n_out >= 4096) || (c == 2 && n_out >= 2048) || (c == 3 && sm120_rows1);
    }
}

// ---- B6 STRATA_B6_MMVQ_ROWS (lab, opt-in): the exact multi-column layout with each column's activation fragment
// loaded ONCE per weight block and reused across ROWS rows of the block (the default kernel reloads it for every row
// it applies it to, and the K-quant scales once per column).  A thread keeps the same blocks (kbx = tid / T, stride
// BPI with WARPS warps), each (row, column) sum adds the same per-block values in the same order, and the cross-warp
// and warp reductions are the default kernel's: every output is bitwise the default exact layout's, so bitwise a
// single-column call.  Only the formats with a B6X below; the others keep the default kernel.
template<typename F> struct B6X { static constexpr bool ok = false; };
template<> struct B6X<Q6KTraits> {
    static constexpr bool ok = true;
    struct X { int u[2]; float d8[2]; };
    struct W { int vl, vh, sc[2]; float d; };
    __device__ static X xload(const Q81Block* x, int iqs) {
        X r;
        const int off = 4 * (iqs / 16) + (iqs % 16) / 8;   // Q6KTraits::load's bq8_offset
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            r.u[i] = reinterpret_cast<const int*>(x[off + 2 * i].qs)[iqs % 8];
            r.d8[i] = __low2float(x[off + 2 * i].ds);
        }
        return r;
    }
    __device__ static W wload(const Q6KBlock* __restrict__ w, int iqs) {
        const Q6KTraits::W t = Q6KTraits::load(w, iqs);
        W r;
        r.vl = t.vl;
        r.vh = t.vh;
        r.sc[0] = t.sc0;
        r.sc[1] = t.sc1;
        r.d = t.d;
        return r;
    }
    __device__ static float dot(const W& w, const X& x) {   // q6_q8_dot_impl, the scales already in registers
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int vil = (w.vl >> (4 * i)) & 0x0f0f0f0f;
            const int vih = ((w.vh >> (4 * i)) << 4) & 0x30303030;
            const int vi = __vsubss4(vil | vih, 0x20202020);
            sumf += x.d8[i] * (STRATA_DP4A(vi, x.u[i], 0) * w.sc[i]);
        }
        return w.d * sumf;
    }
};
template<typename T, int KIND> struct B6XK {   // Q4_K (KIND 4) and Q5_K (KIND 5): the same activation fragment
    static constexpr bool ok = true;
    struct X { int u[4]; float d8[2]; };
    using W = typename T::W;
    __device__ static X xload(const Q81Block* bq8, int iqs) {
        X r;
        const int off = 2 * ((iqs / 2) / 4);   // the traits' bq8_offset
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bq8i = bq8 + off + i;
            r.d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            r.u[2 * i] = q8[0];
            r.u[2 * i + 1] = q8[4];
        }
        return r;
    }
    __device__ static W wload(const typename T::Block* __restrict__ w, int iqs) { return T::load(w, iqs); }
    __device__ static float dot(const W& w, const X& x) {
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(w.aux);
        if constexpr (KIND == 4) return q4_q8_dot_impl(w.v, x.u, sc, sc + 2, w.dm, x.d8);
        else return q5_q8_dot_impl(w.vl, w.vh, x.u, sc, sc + 2, w.dm, x.d8);
    }
};
template<> struct B6X<Q4KTraits> : B6XK<Q4KTraits, 4> {};
template<> struct B6X<Q5KTraits> : B6XK<Q5KTraits, 5> {};
template<> struct B6X<IQ4XSTraits> {
    static constexpr bool ok = true;
    struct X { int u0[4], u1[4]; float dx; };
    using W = IQ4XSTraits::W;
    __device__ static X xload(const Q81Block* x, int iqs) {
        X r;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            r.u0[j] = reinterpret_cast<const int*>(x[iqs / 4].qs)[j];
            r.u1[j] = reinterpret_cast<const int*>(x[iqs / 4].qs)[j + 4];
        }
        r.dx = __low2float(x[iqs / 4].ds);
        return r;
    }
    __device__ static W wload(const IQ4XSBlock* __restrict__ w, int iqs) { return IQ4XSTraits::load(w, iqs); }
    __device__ static float dot(const W& w, const X& x) {   // IQ4XSTraits::apply
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = STRATA_DP4A(w.v[j].x, x.u0[j], sumi);
            sumi = STRATA_DP4A(w.v[j].y, x.u1[j], sumi);
        }
        sumi *= w.ls - 32;
        const float d = w.dw * x.dx;
        return d * sumi;
    }
};
template<> struct B6X<SmallTraits<Q80Block, 8>> {
    static constexpr bool ok = true;
    struct X { int u0, u1; float dx; };
    using W = SmallTraits<Q80Block, 8>::W;
    __device__ static X xload(const Q81Block* x, int iqs) {
        X r;
        const int* qs = reinterpret_cast<const int*>(x->qs) + iqs;
        r.u0 = qs[0];
        r.u1 = qs[1];
        r.dx = __low2float(x->ds);
        return r;
    }
    __device__ static W wload(const Q80Block* __restrict__ w, int iqs) {
        return SmallTraits<Q80Block, 8>::load(w, iqs);
    }
    __device__ static float dot(const W& w, const X& x) {
        int sumi = 0;
        sumi = STRATA_DP4A(w.v[0], x.u0, sumi);
        sumi = STRATA_DP4A(w.v[1], x.u1, sumi);
        return w.d0 * x.dx * float(sumi);
    }
};

template<typename F, int NCOLS, int ROWS>
__device__ __forceinline__ void b6_mmvq_rows_impl(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                                    float* __restrict__ y, int n_in, int n_out) {
    using XB = B6X<F>;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;
    const int kqs = F::kqs(tid);
    float tmp[NCOLS][ROWS] = {};
    for (int kbx = tid / F::T; kbx < blocks_per_row; kbx += F::BPI) {
        const int kby = kbx * F::KBY;
        typename XB::X xv[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) xv[j] = XB::xload(x + std::size_t(j) * x_stride + kby, kqs);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const typename XB::W wv = XB::wload(w + std::size_t(row0 + i) * blocks_per_row + kbx, kqs);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) tmp[j][i] += XB::dot(wv, xv[j]);
            }
        }
    }
    __shared__ float partial[WARPS - 1][NCOLS][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < WARPS - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

template<typename F, int NCOLS, int ROWS>
__launch_bounds__(WARPS * WARP, 1)
__global__ void b6_mmvq_rows_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                    float* __restrict__ y, int n_in, int n_out) {
    b6_mmvq_rows_impl<F, NCOLS, ROWS>(w, x, y, n_in, n_out);
}

#if defined(__HIPCC__)
template<typename F, int NCOLS, int ROWS>
__launch_bounds__(WARPS * WARP, 4)
__global__ void b6_mmvq_rows_hip_occ_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                            float* __restrict__ y, int n_in, int n_out) {
    b6_mmvq_rows_impl<F, NCOLS, ROWS>(w, x, y, n_in, n_out);
}
#endif

// the B6 launch for a format that has a B6X: true when it ran.  g_b6_rows: 1 = 2 rows per block (the fastest on both
// cards in b6_mmvq_bench), else 2 / 4 / 8 rows.
template<typename F, int NCOLS>
bool b6_launch(const typename F::Block* w, const Q81Block* x, float* y, int n_in, int n_out, cudaStream_t s) {
    if constexpr (!B6X<F>::ok) {
        return false;
    } else {
        if constexpr (std::is_same_v<F, SmallTraits<Q80Block, 8>>) {
            if (!strata::core::rdna23_active()) return false;
        }
        // b6_rows_mode() > 0 takes precedence over s26_tsum_on() on B6 formats so STRATA_TSUM=1 stays active on
        // HC Q8 (fused_gr.cu), BF16, and non-B6 MMVQ formats.
        if (b6_rows_mode() <= 0 || !g_multi_exact || n_in / F::DIV < 1) return false;
        const int rows = b6_rows_mode() == 1 ? 2 : b6_rows_mode();
        const dim3 threads(WARP, WARPS);
        if (rows == 2) {
#if defined(__HIPCC__)
            if (strata::core::rdna23_active())
                b6_mmvq_rows_hip_occ_kernel<F, NCOLS, 2><<<unsigned((n_out + 1) / 2), threads, 0, s>>>(w, x, y, n_in, n_out);
            else
                b6_mmvq_rows_kernel<F, NCOLS, 2><<<unsigned((n_out + 1) / 2), threads, 0, s>>>(w, x, y, n_in, n_out);
#else
            b6_mmvq_rows_kernel<F, NCOLS, 2><<<unsigned((n_out + 1) / 2), threads, 0, s>>>(w, x, y, n_in, n_out);
#endif
        } else if (rows == 8)
            b6_mmvq_rows_kernel<F, NCOLS, 8><<<unsigned((n_out + 7) / 8), threads, 0, s>>>(w, x, y, n_in, n_out);
        else
            b6_mmvq_rows_kernel<F, NCOLS, 4><<<unsigned((n_out + 3) / 4), threads, 0, s>>>(w, x, y, n_in, n_out);
        return true;
    }
}

#if !defined(__HIPCC__)
// ---- STRATA_Q8_V70=1 (opt-in, Volta sm_70 only): the dense Q8_0 GEMV of 2..4 columns with its block loop unrolled.
// The default multi-column kernel (native_mmvq_multi_kernel<SmallTraits<Q80Block, 8>, NCOLS, WARPS, 2>) walks a row's
// blocks in a loop whose trip count is only known at run time, so a thread has one block of weights in flight at a time;
// with the 34-byte blocks (16-bit loads) a V100 reads Flash-Next's 6144 -> 2560 projections (ssm_out, attn_output) at
// 540-570 GB/s for 3 columns.  Here the trip count NIT = n_in / 1024 is a template parameter and every iteration's
// weights are loaded (F::load) before the first dot.  Each thread keeps the default kernel's blocks (kbx = tid / 4 +
// 32 it, the same two ints), adds F::apply's values in the same order per (column, row), and the cross-warp sum and xor
// tree are the default's, so every output is bitwise the default kernel's (and so a single-column call's).
// Taken for 2..4 columns, n_in a multiple of 1024 (2..8 x 1024) and an even n_out, not with STRATA_TSUM (another
// reduction; STRATA_B6_MMVQ_ROWS has no Q8_0 kernel, b6_launch declines it first).  Device code for sm_70 only (an
// empty kernel elsewhere, never launched: q8_v70_on asks for compute capability 7.0).
template<typename F, int NCOLS, int NIT>
__launch_bounds__(WARPS * WARP, 4)
__global__ void q8_v70_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x, float* __restrict__ y,
                              int n_in, int n_out) {
    static_assert(F::BPI == 32 && F::T == 4, "the Q8_0 traits' thread layout");
    static_assert(NCOLS >= 2 && NCOLS <= 4 && NIT >= 2 && NIT <= 8, "q8_v70_launch's instantiations");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 700
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out;
#else
    constexpr int ROWS = 2;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;
    const int kqs = F::kqs(tid);
    typename F::W wv[NIT][ROWS];
#pragma unroll
    for (int it = 0; it < NIT; ++it)
#pragma unroll
        for (int i = 0; i < ROWS; ++i)
            wv[it][i] = F::load(w + std::size_t(row0 + i) * blocks_per_row + tid / F::T + it * F::BPI, kqs);
    float tmp[NCOLS][ROWS] = {};
#pragma unroll
    for (int it = 0; it < NIT; ++it) {
        const int kby = (tid / F::T + it * F::BPI) * F::KBY;
#pragma unroll
        for (int i = 0; i < ROWS; ++i)
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) tmp[j][i] += F::apply(wv[it][i], x + std::size_t(j) * x_stride + kby, kqs);
    }
    __shared__ float partial[WARPS - 1][NCOLS][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < WARPS - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
#endif
}
bool q8_v70_on() {
    static const bool env = [] { const char* v = std::getenv("STRATA_Q8_V70"); return v != nullptr && std::atoi(v) != 0; }();
    if (!env) return false;
    static int per_dev[16];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) { cudaGetLastError(); return false; }
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = ok && maj == 7 && mnr == 0 ? 2 : 1;
        if (per_dev[dev] == 2) std::fprintf(stderr, "strata: STRATA_Q8_V70=1: the unrolled Q8_0 GEMV for 2-4 columns on CUDA%d "
                                                    "(bitwise the default kernel)\n", dev);
    }
    return per_dev[dev] == 2;
}
template<typename F, int NCOLS>
bool q8_v70_launch(const typename F::Block* w, const Q81Block* x, float* y, int n_in, int n_out, cudaStream_t s) {
    if constexpr (!std::is_same_v<F, SmallTraits<Q80Block, 8>> || NCOLS < 2 || NCOLS > 4) {
        (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) s;
        return false;
    } else {
        if (!g_multi_exact || s26_tsum_on() || n_in % 1024 != 0 || n_out % 2 != 0) return false;
        const int nit = n_in / 1024;
        if (nit < 2 || nit > 8 || !q8_v70_on()) return false;
        const dim3 threads(WARP, WARPS), blocks(unsigned(n_out / 2));
        switch (nit) {
        case 2: q8_v70_kernel<F, NCOLS, 2><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out); break;
        case 3: q8_v70_kernel<F, NCOLS, 3><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out); break;
        case 4: q8_v70_kernel<F, NCOLS, 4><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out); break;
        case 5: q8_v70_kernel<F, NCOLS, 5><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out); break;
        case 6: q8_v70_kernel<F, NCOLS, 6><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out); break;
        case 7: q8_v70_kernel<F, NCOLS, 7><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out); break;
        case 8: q8_v70_kernel<F, NCOLS, 8><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out); break;
        default: return false;
        }
        return true;
    }
}
#endif
template<typename F, int NCOLS>
void launch_multi_n(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, cudaStream_t s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    if (b6_launch<F, NCOLS>(w, x, y, n_in, n_out, s)) return;   // STRATA_B6_MMVQ_ROWS
#if !defined(__HIPCC__)
    if (q8_v70_launch<F, NCOLS>(w, x, y, n_in, n_out, s)) return;   // STRATA_Q8_V70 (Volta)
#endif
    if (!g_multi_exact) {
        constexpr int NW = NCOLS <= 4 ? 4 : 2;
        const unsigned blocks = unsigned((std::size_t(n_out) + 1) / 2);
        launch_pdl(native_mmvq_multi_kernel<F, NCOLS, NW, 2, false, false>, dim3(blocks), dim3(WARP, NW), 0, s, w, x, y, n_in, n_out,
                   (const typename F::Block*) nullptr, (float*) nullptr);
        return;
    }
    const dim3 threads(WARP, WARPS);
    // the PAIR arguments, unused here (launch_pdl passes every parameter)
    const typename F::Block* const no_w2 = nullptr;
    float* const no_y2 = nullptr;
    // #783 PR-h (stuchapin909): two rows per block for every K, not only small K - each row keeps its own partial sums and
    // reduction, so a row's result does not depend on its neighbour; STRATA_NO_MMVQ_ROWS2=1 keeps one row for large K
    static const bool rows1 = [] {
        const char* v = std::getenv("STRATA_NO_MMVQ_ROWS2");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    if ((rows1 || q8_0_rows1<F>(n_in, n_out)) && n_in / F::DIV >= F::BPI) {
        if (s26_tsum_on()) launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, true, false>, dim3(unsigned(n_out)), threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2);
        else launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, false, false>, dim3(unsigned(n_out)), threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2);
        return;
    }
    constexpr int ROWS = 2;
    const unsigned blocks = unsigned((std::size_t(n_out) + ROWS - 1) / ROWS);
    if (s26_tsum_on()) launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, ROWS, true, false>, dim3(blocks), threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2);
    else launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, ROWS, false, false>, dim3(blocks), threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2);
}

template<typename F>
void launch_multi(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                  void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    // Avoid instantiating NCOLS=9..16 (which spill registers in b6_mmvq_rows_kernel / native_mmvq_multi_kernel).
    // Supported dense formats (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS) already run single-pass ncols=9..16 in dense_i8_tc_mmvq;
    // any remaining fallback splits ncols > 8 into <= 8-column chunks (2..8 here, or single-column if rem == 1).
    if (ncols > 8) {
        const std::size_t x_col_bytes = std::size_t(n_in / 32) * sizeof(Q81Block);
        const auto* xb = static_cast<const uint8_t*>(x_q8_1);
        int c0 = 0;
        while (c0 < ncols) {
            int rem = ncols - c0;
            int chunk = rem > 8 ? (rem == 9 ? 5 : 8) : rem;
            launch_multi<F>(weights, xb + std::size_t(c0) * x_col_bytes, y + std::size_t(c0) * std::size_t(n_out),
                            n_in, n_out, chunk, stream);
            c0 += chunk;
        }
        return;
    }
    switch (ncols) {
        case 2: launch_multi_n<F, 2>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 3: launch_multi_n<F, 3>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 4: launch_multi_n<F, 4>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 5: launch_multi_n<F, 5>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 6: launch_multi_n<F, 6>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 7: launch_multi_n<F, 7>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 8: launch_multi_n<F, 8>(weights, x_q8_1, y, n_in, n_out, s); break;
        default: throw std::invalid_argument("native MMVQ multi-column launch requires 2 <= ncols <= MAX_NCOLS");
    }
}

#if !defined(__HIPCC__)   // CUDA only: the HIP paths keep native_mmvq's kernels
// ============================ ncols = 2..4 from interleaved activations (fork F4, Eddoursul) ============================
//
// `native_quantize_q8_1_il` also writes the columns interleaved (native_mmvq.hpp), so one load reads the same int of
// every column. A warp takes R rows and walks their blocks in the chunks of the exact layout above - its lane l's chunk
// m is what thread 32 (m % 4) + l does in iteration m / 4 - with a sum per virtual warp, added in warp order before the
// xor tree; each weight block is decoded once (the traits' `load`) and every column takes the single-column dot's own
// expression (the same *_q8_dot_impl calls), so each value is bitwise the multi-column kernel's. K-quants read the
// block-major copy; IQ4_XS, whose lanes read the same int of consecutive blocks, the position-major one.
struct IlIQ4XS {
    using F = IQ4XSTraits;
    static constexpr bool PM = true;
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        const int b = kby + iqs / 4;
        int u0[4][NC], u1[4][NC];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x.u(b, j, u0[j]);
            x.u(b, j + 4, u1[j]);
        }
        float d8[NC];
        x.scales(b, d8);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sumi = STRATA_DP4A(r.v[j].x, u0[j][c], sumi);
                sumi = STRATA_DP4A(r.v[j].y, u1[j][c], sumi);
            }
            sumi *= r.ls - 32;
            const float d = r.dw * d8[c];
            out[c] = d * sumi;
        }
    }
    // P1 (native_mmvq_il_pf_kernel): the block's bytes as loaded, the table lookup and the scale decode deferred to
    // applyr so the loads of a whole group issue before any of them is consumed; the same integers and floats as apply
    static constexpr bool HAS_PF = true;
    struct RP { const uint8_t *qs, *sl, *blk; };   // a row's blocks for this lane: its qs ints, its scales_l byte, the block
    __device__ static RP rowptrs(const F::Block* __restrict__ row, int iqs) {
        const auto* b = reinterpret_cast<const uint8_t*>(row);
        return {b + 8 + 4 * iqs, b + 4 + iqs / 8, b};
    }
    struct WR { int q[4]; int sl, sh, d; };
    // the pointers of block kbx (RP::at), and the loads of block kbx + dv from them (dv a compile-time offset, so the
    // group's loads share one pointer set and differ by an immediate)
    __device__ static RP at(const RP& rp, int kbx) {
        constexpr int S = int(sizeof(F::Block));
        return {static_cast<const uint8_t*>(madw(rp.qs, kbx, S)), static_cast<const uint8_t*>(madw(rp.sl, kbx, S)),
                static_cast<const uint8_t*>(madw(rp.blk, kbx, S))};
    }
    __device__ static WR loadr(const RP& rp, int dv) {
        constexpr int S = int(sizeof(F::Block));
        const auto* qs = reinterpret_cast<const int*>(rp.qs + dv * S);
        WR r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.q[j] = ldg_nc_s32(qs + j);
        r.sl = ldg_nc_u8(rp.sl + dv * S);
        r.sh = ldg_nc_u16(rp.blk + dv * S + 2);
        r.d = ldg_nc_u16(rp.blk + dv * S);
        return r;
    }
    // the activations: position-major (every int of the 8 at a stride of nb), so the kernel's block pointers are not used
    __device__ static int xb(int) { return 0; }
    __device__ static int xp(int) { return 0; }
    template <int NC, bool FAST, class X>
    __device__ static void applyr(const WR& rr, const X& x, const int*, const float*, int kby, int iqs, float (&out)[NC]) {
        F::W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.v[j] = iq4_table_lookup(rr.q[j]);
        r.ls = ((rr.sl >> (iqs & 0x04)) & 0x0f) | (((rr.sh >> (iqs / 2)) & 0x03) << 4);
        r.dw = __half2float(__ushort_as_half((unsigned short) rr.d));
        if constexpr (!FAST) {
            apply<NC>(r, x, kby, iqs, out);
        } else {
            // P2: sumi (|sumi| <= 32 * 127 * 127 = 516K < 2^22) through i2f_small, then times (float)(ls - 32): the product
            // |sumi * (ls - 32)| < 2^24 is exact in fp32, so it is the float of the int apply() converts; the same d * sumi
            const int b = kby + iqs / 4;
            int u0[4][NC], u1[4][NC];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                x.u(b, j, u0[j]);
                x.u(b, j + 4, u1[j]);
            }
            float d8[NC];
            x.scales(b, d8);
            const float fls = float(r.ls - 32);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                int sumi = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sumi = STRATA_DP4A(r.v[j].x, u0[j][c], sumi);
                    sumi = STRATA_DP4A(r.v[j].y, u1[j][c], sumi);
                }
                const float fsumi = i2f_small(sumi + kI2fMagic) * fls;
                const float d = r.dw * d8[c];
                out[c] = d * fsumi;
            }
        }
    }
};
struct IlQ4K {
    using F = Q4KTraits;
    static constexpr bool PM = false;
    static constexpr bool HAS_PF = true;   // P1: F::W holds every byte of the block already (no pointer into it)
    struct RP { const uint8_t *qs, *sc, *blk; int iqs; };   // this lane's ql ints, its scale words, the block (dm)
    __device__ static RP rowptrs(const F::Block* __restrict__ row, int iqs) {
        const auto* b = reinterpret_cast<const uint8_t*>(row);
        const int bq8_offset = 2 * ((iqs / 2) / 4), jm = (bq8_offset / 2) & 1;
        return {b + 16 + 16 * bq8_offset + 4 * ((iqs / 2) % 4), b + 4 + 2 * jm, b, iqs};
    }
    using WR = F::W;
    __device__ static RP at(const RP& rp, int kbx) {
        constexpr int S = int(sizeof(F::Block));
        return {static_cast<const uint8_t*>(madw(rp.qs, kbx, S)), static_cast<const uint8_t*>(madw(rp.sc, kbx, S)),
                static_cast<const uint8_t*>(madw(rp.blk, kbx, S)), rp.iqs};
    }
    __device__ static WR loadr(const RP& rp, int dv) {   // F::load's bytes and aux arithmetic, block dv past rp's
        constexpr int S = int(sizeof(F::Block));
        const auto* ql = reinterpret_cast<const int*>(rp.qs + dv * S);
        const auto* sc = rp.sc + dv * S;
        WR r;
        r.bq8_offset = 2 * ((rp.iqs / 2) / 4);
        r.v[0] = ldg_nc_s32(ql);
        r.v[1] = ldg_nc_s32(ql + 4);
        const uint32_t s0 = ldg_nc_u16(sc), s2 = ldg_nc_u16(sc + 4), s4 = ldg_nc_u16(sc + 8);
        const int dm = ldg_nc_s32(rp.blk + dv * S);
        const int j = r.bq8_offset / 2;
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        { half2 h; std::memcpy(&h, &dm, 4); r.dm = h; }
        return r;
    }
    __device__ static int xb(int iqs) { return 2 * ((iqs / 2) / 4); }   // the lane's q8_1 block and int within a 256-chunk
    __device__ static int xp(int iqs) { return (iqs / 2) % 4; }
    template <int NC, bool FAST, class X>
    __device__ static void applyr(const WR& r, const X& x, const int* qb, const float* db, int kby, int iqs, float (&out)[NC]) {
        if constexpr (!FAST) {
            apply<NC>(r, x, kby, iqs, out);
        } else {   // P2: q4_q8_dot_impl with (dot1 * sc), (dot2 * m) through i2f_small (|dot1 * sc| <= 15240 * 63, |dot2 * m| <= 1016 * 63)
            int u[4][NC];
            float d8[2][NC];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                x.qat(qb + i * X::QB, u[2 * i]);
                x.qat(qb + i * X::QB + x.qp(4), u[2 * i + 1]);
                x.dat(db + i * X::DB, d8[i]);
            }
            const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
            const uint8_t* m = sc + 2;
            const float2 dm4f = __half22float2(r.dm);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float sumf_d = 0.0f;
                float sumf_m = 0.0f;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int v0i = (r.v[0] >> (4 * i)) & 0x0f0f0f0f;
                    const int v1i = (r.v[1] >> (4 * i)) & 0x0f0f0f0f;
                    const int dot1 = STRATA_DP4A(v1i, u[2 * i + 1][c], STRATA_DP4A(v0i, u[2 * i][c], 0));
                    const int dot2 = STRATA_DP4A(0x01010101, u[2 * i + 1][c], STRATA_DP4A(0x01010101, u[2 * i][c], 0));
                    sumf_d += d8[i][c] * i2f_small(dot1 * sc[i] + kI2fMagic);
                    sumf_m += d8[i][c] * i2f_small(dot2 * m[i] + kI2fMagic);
                }
                out[c] = dm4f.x * sumf_d - dm4f.y * sumf_m;
            }
        }
    }
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        int u[4][NC];
        float d8[2][NC];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int b = kby + r.bq8_offset + i;
            x.u(b, (iqs / 2) % 4, u[2 * i]);
            x.u(b, (iqs / 2) % 4 + 4, u[2 * i + 1]);
            x.scales(b, d8[i]);
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int uc[4] = {u[0][c], u[1][c], u[2][c], u[3][c]};
            const float dc[2] = {d8[0][c], d8[1][c]};
            out[c] = q4_q8_dot_impl(r.v, uc, sc, sc + 2, r.dm, dc);
        }
    }
};
struct IlQ5K {
    using F = Q5KTraits;
    static constexpr bool PM = false;
    static constexpr bool HAS_PF = true;   // P1: as IlQ4K
    struct RP { const uint8_t *qs, *qh, *sc, *blk; int iqs; };
    __device__ static RP rowptrs(const F::Block* __restrict__ row, int iqs) {
        const auto* b = reinterpret_cast<const uint8_t*>(row);
        const int bq8_offset = 2 * ((iqs / 2) / 4), jm = (bq8_offset / 2) & 1;
        return {b + 48 + 16 * bq8_offset + 4 * ((iqs / 2) % 4), b + 16 + 4 * ((iqs / 2) % 4), b + 4 + 2 * jm, b, iqs};
    }
    using WR = F::W;
    __device__ static RP at(const RP& rp, int kbx) {
        constexpr int S = int(sizeof(F::Block));
        return {static_cast<const uint8_t*>(madw(rp.qs, kbx, S)), static_cast<const uint8_t*>(madw(rp.qh, kbx, S)),
                static_cast<const uint8_t*>(madw(rp.sc, kbx, S)), static_cast<const uint8_t*>(madw(rp.blk, kbx, S)), rp.iqs};
    }
    __device__ static WR loadr(const RP& rp, int dv) {   // F::load's bytes and aux arithmetic, block dv past rp's
        constexpr int S = int(sizeof(F::Block));
        const auto* ql = reinterpret_cast<const int*>(rp.qs + dv * S);
        const auto* qh = reinterpret_cast<const int*>(rp.qh + dv * S);
        const auto* sc = rp.sc + dv * S;
        WR r;
        r.bq8_offset = 2 * ((rp.iqs / 2) / 4);
        r.vl[0] = ldg_nc_s32(ql);
        r.vl[1] = ldg_nc_s32(ql + 4);
        r.vh[0] = ldg_nc_s32(qh) >> r.bq8_offset;
        r.vh[1] = ldg_nc_s32(qh + 4) >> r.bq8_offset;
        const uint32_t s0 = ldg_nc_u16(sc), s2 = ldg_nc_u16(sc + 4), s4 = ldg_nc_u16(sc + 8);
        const int dm = ldg_nc_s32(rp.blk + dv * S);
        const int j = r.bq8_offset / 2;
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        { half2 h; std::memcpy(&h, &dm, 4); r.dm = h; }
        return r;
    }
    __device__ static int xb(int iqs) { return 2 * ((iqs / 2) / 4); }
    __device__ static int xp(int iqs) { return (iqs / 2) % 4; }
    template <int NC, bool FAST, class X>
    __device__ static void applyr(const WR& r, const X& x, const int* qb, const float* db, int kby, int iqs, float (&out)[NC]) {
        if constexpr (!FAST) {
            apply<NC>(r, x, kby, iqs, out);
        } else {   // P2: q5_q8_dot_impl with (dot1 * sc), (dot2 * m) through i2f_small (|dot1 * sc| <= 31496 * 63 < 2^22)
            int u[4][NC];
            float d8[2][NC];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                x.qat(qb + i * X::QB, u[2 * i]);
                x.qat(qb + i * X::QB + x.qp(4), u[2 * i + 1]);
                x.dat(db + i * X::DB, d8[i]);
            }
            const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
            const uint8_t* m = sc + 2;
            const float2 dm5f = __half22float2(r.dm);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float sumf_d = 0.0f;
                float sumf_m = 0.0f;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int vl0i = (r.vl[0] >> (4 * i)) & 0x0f0f0f0f;
                    const int vl1i = (r.vl[1] >> (4 * i)) & 0x0f0f0f0f;
                    const int vh0i = ((r.vh[0] >> i) << 4) & 0x10101010;
                    const int vh1i = ((r.vh[1] >> i) << 4) & 0x10101010;
                    const int v0i = vl0i | vh0i;
                    const int v1i = vl1i | vh1i;
                    const int dot1 = STRATA_DP4A(v0i, u[2 * i][c], STRATA_DP4A(v1i, u[2 * i + 1][c], 0));
                    const int dot2 = STRATA_DP4A(0x01010101, u[2 * i][c], STRATA_DP4A(0x01010101, u[2 * i + 1][c], 0));
                    sumf_d += d8[i][c] * i2f_small(dot1 * sc[i] + kI2fMagic);
                    sumf_m += d8[i][c] * i2f_small(dot2 * m[i] + kI2fMagic);
                }
                out[c] = dm5f.x * sumf_d - dm5f.y * sumf_m;
            }
        }
    }
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        int u[4][NC];
        float d8[2][NC];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int b = kby + r.bq8_offset + i;
            x.u(b, (iqs / 2) % 4, u[2 * i]);
            x.u(b, (iqs / 2) % 4 + 4, u[2 * i + 1]);
            x.scales(b, d8[i]);
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int uc[4] = {u[0][c], u[1][c], u[2][c], u[3][c]};
            const float dc[2] = {d8[0][c], d8[1][c]};
            out[c] = q5_q8_dot_impl(r.vl, r.vh, uc, sc, sc + 2, r.dm, dc);
        }
    }
};
// Q3_K (143-dense): the Q2_0 pack's dense projections are mostly Q3_K, which only had the exact layout's kernel. The
// dot is q3_q8_dot_impl, the multi-column kernel's own call, on the same four blocks' ints and scales.
struct IlQ3K {
    using F = Q3KTraits;
    static constexpr bool PM = false;
    static constexpr bool HAS_PF = false;   // the Q2_0 pack's type: keeps native_mmvq_il_kernel (F::W points into the block)
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        int u[4][NC];
        float d8[4][NC];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int b = kby + r.bq8_offset + i;
            x.u(b, iqs % 8, u[i]);
            x.scales(b, d8[i]);
        }
        // q3_q8_dot_impl's arithmetic with the column-independent part done once: the four scales, and the four sets of
        // signed values (vil - vih, vih = 4 where the high bit is set, is vil | 0xFC in that byte: vil is 0..3, so nothing
        // saturates and it is __vsubss4's result)
        int vi[4], sc[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int isc = r.scale_offset + 2 * i;
            const int isc_low = isc % 8;
            const int sc_shift_low = 4 * (isc / 8);
            const int sc_low = (r.scales[isc_low] >> sc_shift_low) & 0xf;
            const int isc_high = isc % 4;
            const int sc_shift_high = 2 * (isc / 4);
            const int sc_high = ((r.scales[8 + isc_high] >> sc_shift_high) & 3) << 4;
            sc[i] = (sc_low | sc_high) - 32;
            vi[i] = ((r.vl >> (2 * i)) & 0x03030303) | (((r.vh >> i) & 0x01010101) * 252);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float sumf = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) sumf += d8[i][c] * (STRATA_DP4A(vi[i], u[i][c], 0) * sc[i]);
            out[c] = r.d * sumf;
        }
    }
};
struct IlQ6K {
    using F = Q6KTraits;
    static constexpr bool PM = false;
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        int u[2][NC];
        float d8[2][NC];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            x.u(kby + r.bq8_offset + 2 * i, iqs % 8, u[i]);
            x.scales(kby + r.bq8_offset + 2 * i, d8[i]);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int uc[2] = {u[0][c], u[1][c]};
            const float dc[2] = {d8[0][c], d8[1][c]};
            out[c] = q6_q8_dot_sc(r.vl, r.vh, uc, r.sc0, r.sc1, r.d, dc);
        }
    }
    // P1: the two scale bytes loaded with the rest (F::W keeps a pointer into the block, which would put their loads
    // in the compute phase); q6_q8_dot_sc is q6_q8_dot_impl's expression
    static constexpr bool HAS_PF = true;
    // a row's four lane-adjusted byte pointers (ql, qh, scales, d): a block's loads are then one IMAD.WIDE each from kbx
    struct RP { const uint8_t *ql, *qh, *sc, *d; };
    __device__ static RP rowptrs(const F::Block* __restrict__ row, int iqs) {
        const auto* b = reinterpret_cast<const uint8_t*>(row);
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        return {b + 4 * iqs, b + 128 + 4 * (8 * (iqs / 16) + iqs % 8), b + 192 + scale_offset, b + 208};   // load_int_b2's int iqs
    }
    struct WR { int vl, vh, sc0, sc1, d; };
    __device__ static RP at(const RP& rp, int kbx) {
        constexpr int S = int(sizeof(F::Block));
        return {static_cast<const uint8_t*>(madw(rp.ql, kbx, S)), static_cast<const uint8_t*>(madw(rp.qh, kbx, S)),
                static_cast<const uint8_t*>(madw(rp.sc, kbx, S)), static_cast<const uint8_t*>(madw(rp.d, kbx, S))};
    }
    __device__ static WR loadr(const RP& rp, int dv) {   // block dv past rp's: immediates off its four pointers
        constexpr int S = int(sizeof(F::Block));
        WR r;
        r.vl = ldg_nc_b2(rp.ql + dv * S, 0);
        r.vh = ldg_nc_b2(rp.qh + dv * S, 0);
        r.sc0 = ldg_nc_s8(rp.sc + dv * S);
        r.sc1 = ldg_nc_s8(rp.sc + dv * S + 4);
        r.d = ldg_nc_u16(rp.d + dv * S);
        return r;
    }
    __device__ static int xb(int iqs) { return 4 * (iqs / 16) + (iqs % 16) / 8; }
    __device__ static int xp(int iqs) { return iqs % 8; }
    template <int NC, bool FAST, class X>
    __device__ static void applyr(const WR& r, const X& x, const int* qb, const float* db, int kby, int iqs, float (&out)[NC]) {
        const int vh = r.vh >> (2 * ((iqs % 16) / 8));
        int u[2][NC];
        float d8[2][NC];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            x.qat(qb + 2 * i * X::QB, u[i]);
            x.dat(db + 2 * i * X::DB, d8[i]);
        }
        const float d = __half2float(__ushort_as_half((unsigned short) r.d));
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int uc[2] = {u[0][c], u[1][c]};
            const float dc[2] = {d8[0][c], d8[1][c]};
            out[c] = FAST ? q6_q8_dot_fast(r.vl, vh, uc, r.sc0, r.sc1, d, dc) : q6_q8_dot_sc(r.vl, vh, uc, r.sc0, r.sc1, d, dc);
        }
    }
};

// P1: native_mmvq_il_kernel with every weight load of a group (the 4 virtual warps x R rows) issued
// before any of the group's dots - the four `if (kbx < bpr)` sections of the kernel below each sit behind their own
// branch, so a warp had one 2-row x 1-block group in flight (ncu: 432 GB/s on the qkv Q6_K matrix).  The addresses are
// clamped to the row's last block (a tail re-reads it; its dot is skipped), and with DB the next group's loads are
// issued before this group's dots (two register sets, ping-pong, no copies).  The per-lane accumulation order is the
// kernel below's: acc[v] += block(4m + v) in ascending m, ((acc0 + acc1) + acc2) + acc3, warp_sum - the same bits.
// STRATA_MMVQ_IL_PF=1: hoisted group loads (4 blocks a SM); =3: + P2's exact integer forms (the traits' applyr<FAST>);
// =4: as 3 at 5 blocks a SM; =2 / =5: as 3 / 4 with the ring (DB 2: a section's registers reloaded with the next group's
// blocks right after its dots); unset / 0: the kernel below.
template <typename I, int NC, int R, int DB, int MINB, bool FAST>
__launch_bounds__(4 * WARP, MINB)
__global__ void native_mmvq_il_pf_kernel(const typename I::F::Block* __restrict__ w, const int* __restrict__ xq,
                                         const float* __restrict__ xd, float* __restrict__ y, int n_in, int n_out) {
    using F = typename I::F;
    using WR = typename I::WR;
    constexpr int SUB = WARP / F::T;   // weight blocks a chunk covers
    const int lane = int(threadIdx.x) & (WARP - 1);
    const auto x = q8_1_cols<NC, I::PM>(xq, xd, n_in / Q8K);
    using X = std::remove_const_t<decltype(x)>;
    const int bpr = n_in / F::DIV;
    const int kqs = F::kqs(lane);
    const int sub = lane / F::T;
    const int nm = (bpr + SUB - 1) / SUB;
    for (int grp = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5); grp * R < n_out; grp += int(gridDim.x) * 4) {
        const int row0 = grp * R;
        typename I::RP wr[R];
#pragma unroll
        for (int i = 0; i < R; ++i) wr[i] = I::rowptrs(w + std::size_t(min(row0 + i, n_out - 1)) * bpr, kqs);   // a partial last group recomputes its last row
        float acc[4][R][NC];
#pragma unroll
        for (int v = 0; v < 4; ++v)
#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int c = 0; c < NC; ++c) acc[v][i][c] = 0.0f;
        // the groups whose four chunks are whole blocks for every lane run with no branch at all (ptxas sinks a load
        // whose only use sits behind a branch into it, which is what put the scale loads back into the dot sections);
        // the tail group clamps its loads and predicates its dots
        const int m_full = bpr / SUB;
        // a full group's 4 x R blocks: one pointer set per row at the group's first block, the other three at immediates
        // (v * SUB blocks on); a clamped (tail) group addresses each block on its own
        auto load_group = [&](int m0, bool clamp, WR (&wv)[4][R]) {
            if (!clamp) {
#pragma unroll
                for (int i = 0; i < R; ++i) {
                    const typename I::RP p0 = I::at(wr[i], SUB * m0 + sub);
#pragma unroll
                    for (int v = 0; v < 4; ++v) wv[v][i] = I::loadr(p0, v * SUB);
                }
            } else {
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const int kbx = min(SUB * (m0 + v) + sub, bpr - 1);
#pragma unroll
                    for (int i = 0; i < R; ++i) wv[v][i] = I::loadr(I::at(wr[i], kbx), 0);
                }
            }
        };
        // the lane's activation ints and scales of the group's first chunk; a section's are an immediate on
        const int* xq0 = x.qbase(I::xb(kqs) + sub * F::KBY, I::xp(kqs));
        const float* xd0 = x.dbase(I::xb(kqs) + sub * F::KBY);
        auto dot_group = [&](int m0, bool pred, const WR (&wv)[4][R]) {
            const int* qg = static_cast<const int*>(madw(xq0, SUB * m0 * F::KBY, X::QB * 4));
            const float* dg = static_cast<const float*>(madw(xd0, SUB * m0 * F::KBY, X::DB * 4));
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int kbx = SUB * (m0 + v) + sub;
                if (!pred || kbx < bpr) {
#pragma unroll
                    for (int i = 0; i < R; ++i) {
                        float o[NC];
                        I::template applyr<NC, FAST>(wv[v][i], x, qg + v * SUB * F::KBY * X::QB, dg + v * SUB * F::KBY * X::DB,
                                                     kbx * F::KBY, kqs, o);
#pragma unroll
                        for (int c = 0; c < NC; ++c) acc[v][i][c] += o[c];
                    }
                }
            }
        };
        int m0 = 0;
        if constexpr (DB == 0) {
            for (; m0 + 4 <= m_full; m0 += 4) {
                WR wv[4][R];
                load_group(m0, false, wv);
                dot_group(m0, false, wv);
            }
        } else if constexpr (DB == 2) {
            // a ring: after a section's dots its registers take the next group's blocks of that section, so the warp
            // always has about a group's worth of loads in flight at the register cost of one group (the loads sit
            // behind a uniform branch whose consumers are in the next iteration, so nothing can sink)
            WR wv[4][R];
            if (m0 + 4 <= m_full) load_group(0, false, wv);
            for (; m0 + 4 <= m_full; m0 += 4) {
                const bool more = m0 + 8 <= m_full;
                typename I::RP pn[R];
                if (more) {
#pragma unroll
                    for (int i = 0; i < R; ++i) pn[i] = I::at(wr[i], SUB * (m0 + 4) + sub);
                }
                const int* qg = static_cast<const int*>(madw(xq0, SUB * m0 * F::KBY, X::QB * 4));
                const float* dg = static_cast<const float*>(madw(xd0, SUB * m0 * F::KBY, X::DB * 4));
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const int kbx = SUB * (m0 + v) + sub;
#pragma unroll
                    for (int i = 0; i < R; ++i) {
                        float o[NC];
                        I::template applyr<NC, FAST>(wv[v][i], x, qg + v * SUB * F::KBY * X::QB, dg + v * SUB * F::KBY * X::DB,
                                                     kbx * F::KBY, kqs, o);
#pragma unroll
                        for (int c = 0; c < NC; ++c) acc[v][i][c] += o[c];
                    }
                    if (more) {
#pragma unroll
                        for (int i = 0; i < R; ++i) wv[v][i] = I::loadr(pn[i], v * SUB);
                    }
                }
            }
        } else {   // two register sets: a group's loads issue before the previous group's dots; no branch inside the loop
            WR wa[4][R], wb[4][R];
            if (m0 + 4 <= m_full) load_group(0, false, wa);
            for (; m0 + 12 <= m_full; m0 += 8) {
                load_group(m0 + 4, false, wb);
                dot_group(m0, false, wa);
                load_group(m0 + 8, false, wa);
                dot_group(m0 + 4, false, wb);
            }
            if (m0 + 8 <= m_full) {
                load_group(m0 + 4, false, wb);
                dot_group(m0, false, wa);
                dot_group(m0 + 4, false, wb);
                m0 += 8;
            } else if (m0 + 4 <= m_full) {
                dot_group(m0, false, wa);
                m0 += 4;
            }
        }
        if (m0 < nm) {
            WR wv[4][R];
            load_group(m0, true, wv);
            dot_group(m0, true, wv);
        }
#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float s = acc[0][i][c];
                s += acc[1][i][c];
                s += acc[2][i][c];
                s += acc[3][i][c];
                s = warp_sum(s);
                if (lane == 0 && row0 + i < n_out) y[std::size_t(c) * n_out + row0 + i] = s;
            }
    }
}

// NOUT < NC (BW-NEXT, STRATA_IL_PAD): the kernel of NC columns computes a column that is not wanted and stores only the first NOUT; each column's value is
// its own sum, so the stored ones are bitwise those of the NOUT-column kernel.  5 columns of IQ4_XS run as 6 (the 5-column instantiation is 15-40% slower).
template <typename I, int NC, int R, int NOUT = NC>
__launch_bounds__(4 * WARP)
__global__ void native_mmvq_il_kernel(const typename I::F::Block* __restrict__ w, const int* __restrict__ xq,
                                      const float* __restrict__ xd, float* __restrict__ y, int n_in, int n_out) {
    using F = typename I::F;
    constexpr int SUB = WARP / F::T;   // weight blocks a chunk covers
    const int lane = int(threadIdx.x) & (WARP - 1);
    const auto x = q8_1_cols<NC, I::PM>(xq, xd, n_in / Q8K);
    const int bpr = n_in / F::DIV;
    const int kqs = F::kqs(lane);
    const int nm = (bpr + SUB - 1) / SUB;
    // A grid-stride loop over the row groups, though the grid gives each warp one: without it ptxas gives several
    // instances fewer registers (the fork measured Q6_K's at 3 columns 10-50% slower).
    for (int grp = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5); grp * R < n_out; grp += int(gridDim.x) * 4) {
        const int row0 = grp * R;
        float acc[4][R][NC];
#pragma unroll
        for (int v = 0; v < 4; ++v)
#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int c = 0; c < NC; ++c) acc[v][i][c] = 0.0f;
        for (int m0 = 0; m0 < nm; m0 += 4) {
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int kbx = SUB * (m0 + v) + lane / F::T;
                if (kbx < bpr) {
#pragma unroll
                    for (int i = 0; i < R; ++i) {
                        const int row = min(row0 + i, n_out - 1);   // a partial last group recomputes its last row
                        const typename F::W wv = F::load(w + std::size_t(row) * bpr + kbx, kqs);
                        float o[NC];
                        I::template apply<NC>(wv, x, kbx * F::KBY, kqs, o);
#pragma unroll
                        for (int c = 0; c < NC; ++c) acc[v][i][c] += o[c];
                    }
                }
            }
        }
#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float s = acc[0][i][c];
                s += acc[1][i][c];
                s += acc[2][i][c];
                s += acc[3][i][c];
                s = warp_sum(s);
                if (c < NOUT && lane == 0 && row0 + i < n_out) y[std::size_t(c) * n_out + row0 + i] = s;
            }
    }
}

int g_il_pf = -1;   // native_mmvq_il_pf (tests, benchmarks): the variant for every launch; -1: STRATA_MMVQ_IL_PF
int il_pf_env() {
    static const int env = [] { const char* v = std::getenv("STRATA_MMVQ_IL_PF"); return v ? std::atoi(v) : -1; }();
    return env;
}
int il_pf_table(int type, int ncols, int n_out);   // per-arch table below: pf << 4 | rows, 0 = today's kernel and table
bool il_pf_default_on(int type, int ncols);
// the variant of one launch (g_il_pf, else STRATA_MMVQ_IL_PF: 0 today's kernel, 1 the measured table, 2-6 that variant
// for every type and shape; unset takes the card's default table where enabled), and with the table its rows a warp
int il_pf_for(int type, int ncols, int n_out, int* rows) {
    *rows = 0;
    if (g_il_pf >= 0) return g_il_pf;
    const int env = il_pf_env();
    if (env >= 0) {
        if (env != 1) return env;
    } else if (!il_pf_default_on(type, ncols)) {
        return 0;
    }
    const int t = il_pf_table(type, ncols, n_out);
    *rows = t & 15;
    return t >> 4;
}
// one (type, columns, rows) launch: today's kernel, or the variant il_pf_for names for a type that has them
template <typename I, int NC, int R, int NOUT = NC>
void launch_il_one(unsigned blocks, const typename I::F::Block* w, const int* xq, const float* xd, float* y, int n_in, int n_out,
                   cudaStream_t s, int pf) {
    if constexpr (I::HAS_PF && NOUT == NC) {
        switch (pf) {
        case 6: native_mmvq_il_pf_kernel<I, NC, R, 0, 4, false><<<blocks, 4 * WARP, 0, s>>>(w, xq, xd, y, n_in, n_out); return;
        case 2: native_mmvq_il_pf_kernel<I, NC, R, 2, 4, true><<<blocks, 4 * WARP, 0, s>>>(w, xq, xd, y, n_in, n_out); return;
        case 3: native_mmvq_il_pf_kernel<I, NC, R, 0, 4, true><<<blocks, 4 * WARP, 0, s>>>(w, xq, xd, y, n_in, n_out); return;
        case 4: native_mmvq_il_pf_kernel<I, NC, R, 0, 5, true><<<blocks, 4 * WARP, 0, s>>>(w, xq, xd, y, n_in, n_out); return;
        case 5: native_mmvq_il_pf_kernel<I, NC, R, 2, 5, true><<<blocks, 4 * WARP, 0, s>>>(w, xq, xd, y, n_in, n_out); return;
        default: break;
        }
    }
    native_mmvq_il_kernel<I, NC, R, NOUT><<<blocks, 4 * WARP, 0, s>>>(w, xq, xd, y, n_in, n_out);
}

// STRATA_IL_PAD (bit 0: IQ4_XS 5 columns as 6; default on, 0 off): bitwise, see native_mmvq_il_kernel
int il_pad() {
    static const int v = [] { const char* e = std::getenv("STRATA_IL_PAD"); return e != nullptr ? std::atoi(e) : 1; }();
    return v;
}

template <typename I, int R>
void launch_il(const void* weights, const void* x_il, float* y, int n_in, int n_out, int ncols, cudaStream_t s, int pf) {
    const auto* w = static_cast<const typename I::F::Block*>(weights);
    const unsigned blocks = unsigned(((n_out + R - 1) / R + 3) / 4);
    if (ncols == 1) {   // 143-dense: one column reads the plain q8_1 blocks (x_il is then the caller's x_q8_1)
        launch_il_one<I, 1, R>(blocks, w, static_cast<const int*>(x_il), nullptr, y, n_in, n_out, s, pf);
        return;
    }
    const Q81IlParts parts = q8_1_il_parts(x_il, n_in, ncols);
    const int* xq = I::PM ? parts.pm : parts.bm;
    const float* xd = parts.d;
    switch (ncols) {
#define STRATA_IL_CASE(N) case N: launch_il_one<I, N, R>(blocks, w, xq, xd, y, n_in, n_out, s, pf); break;
        STRATA_IL_CASE(2) STRATA_IL_CASE(3) STRATA_IL_CASE(4)
#undef STRATA_IL_CASE
        // 147-verify: 5..8 columns (the cp = 8 copy) at 1 or 2 rows a warp; launch_il_rows maps 4 rows to 2 there
#define STRATA_IL_CASE(N) case N: if constexpr (R <= 2) launch_il_one<I, N, R>(blocks, w, xq, xd, y, n_in, n_out, s, pf); break;
        STRATA_IL_CASE(6) STRATA_IL_CASE(7) STRATA_IL_CASE(8)
#undef STRATA_IL_CASE
    case 5:
        if constexpr (R <= 2) {
            if constexpr (std::is_same_v<I, IlIQ4XS>) {
                if ((il_pad() & 1) != 0) { launch_il_one<I, 6, R, 5>(blocks, w, xq, xd, y, n_in, n_out, s, 0); break; }
            }
            launch_il_one<I, 5, R>(blocks, w, xq, xd, y, n_in, n_out, s, pf);
        }
        break;
        default: throw std::invalid_argument("native_mmvq_il requires 1 <= ncols <= 8");
    }
}

template <typename I>
void launch_il_rows(int r, const void* weights, const void* x_il, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    int pf_rows = 0;
    const int pf = il_pf_for(I::F::TYPE, ncols, n_out, &pf_rows);
    if (pf_rows != 0) r = pf_rows;   // the pf table measured its rows with its kernel
    if (ncols > 4 && r == 4) r = 2;   // 5..8 columns: 1 or 2 rows a warp
    switch (r) {
    case 1: launch_il<I, 1>(weights, x_il, y, n_in, n_out, ncols, s, pf); break;
    case 4: launch_il<I, 4>(weights, x_il, y, n_in, n_out, ncols, s, pf); break;
    default: launch_il<I, 2>(weights, x_il, y, n_in, n_out, ncols, s, pf); break;
    }
}

// The interleaved copy (native_mmvq.hpp) of columns already quantized into plain q8_1 blocks, whoever wrote them (the
// quantizer, a fused norm): the same bytes, one int of a block a thread.
__global__ void native_q8_1_interleave_kernel(const Q81Block* __restrict__ y, int* __restrict__ bm, int* __restrict__ pm,
                                              float* __restrict__ dl, int nb, int n_total, int cp) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i >= n_total) return;
    const int c = i / (nb * 8), r = i - c * nb * 8, b = r / 8, p = r % 8;
    const Q81Block& blk = y[std::size_t(c) * nb + b];
    const int q = reinterpret_cast<const int*>(blk.qs)[p];
    bm[(std::size_t(b) * 8 + p) * cp + c] = q;
    pm[(std::size_t(p) * nb + b) * cp + c] = q;
    if (p == 0) dl[std::size_t(b) * cp + c] = __low2float(blk.ds);
}

// native_quantize_q8_1_kernel and native_q8_1_interleave_kernel in one launch: the same q8_1 blocks, and the
// interleaved copy's ints and scales (an int is four codes, gathered from lanes 4p..4p+3 with two shuffles).
__global__ void native_quantize_q8_1_il_kernel(const float* __restrict__ x, Q81Block* __restrict__ y,
                                               int* __restrict__ bm, int* __restrict__ pm, float* __restrict__ dl,
                                               int n_in, int n_total, int cp) {
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (i >= n_total) return;   // n_total is a multiple of 32: only whole warps return
    const float xi = x[i];
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);
    const int8_t q = q8_1_quant(xi, d, amax);
    y[i / Q8K].qs[i % Q8K] = q;
    const auto ds = q8_1_ds(d, sum);
    if (i % Q8K == 0) y[i / Q8K].ds = ds;
    const int lane = int(threadIdx.x) & 31;
    unsigned v = unsigned(uint8_t(q)) << (8 * (lane & 3));
    v |= __shfl_xor_sync(0xffffffffu, v, 1);
    v |= __shfl_xor_sync(0xffffffffu, v, 2);
    const int nb = n_in / Q8K, c = i / n_in, b = (i - c * n_in) / Q8K, pp = lane >> 2;
    if ((lane & 3) == 0) {
        bm[(std::size_t(b) * 8 + pp) * cp + c] = int(v);
        pm[(std::size_t(pp) * nb + b) * cp + c] = int(v);
    }
    if (lane == 0) dl[std::size_t(b) * cp + c] = __low2float(ds);
}

#endif  // !__HIPCC__

void validate_shape(int n_in, int ncols, int block_elems = Q8K, int max_cols = MAX_NCOLS) {
    if (n_in <= 0 || n_in % block_elems != 0) {
        throw std::invalid_argument("native MMVQ requires n_in > 0 and divisible by its block element count");
    }
    if (ncols < 1 || ncols > max_cols) throw std::invalid_argument("native MMVQ requires 1 <= ncols <= MAX_NCOLS");
}
void validate_pointer(const void* p) {
    if (!p || reinterpret_cast<std::uintptr_t>(p) % 4 != 0) {
        throw std::invalid_argument("native MMVQ requires non-null 4-byte aligned device pointers");
    }
}
void validate_stream(void* stream) {
    if (!stream) throw std::invalid_argument("native MMVQ requires an explicit non-null CUDA stream");
}
void launch_check() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("native MMVQ launch: ") + cudaGetErrorString(error));
    }
}


#if defined(STRATA_HIP_GFX906)
// ---- AMD (wave64) layout: one wavefront per R rows, four wavefronts per block, the row's blocks strided over the
// 64 lanes exactly as the CUDA kernels stride them over a block (kbx = lane / T, stride 64 / T), and a 64-lane
// butterfly instead of the LDS partials and __syncthreads of the one-block-per-row layout: on gfx906 a block per
// 2 KB row spent most of its time being launched and joined.  The SAME kernel serves every column count 1..8, so a
// column's sums do not depend on how many columns (verify tokens) ride along.  STRATA_MMVQ_WAVE=0: the CUDA layout.
bool g_wave_off = std::getenv("STRATA_MMVQ_WAVE") && std::string(std::getenv("STRATA_MMVQ_WAVE")) == "0";
template<typename F, int NCOLS, int R>
__launch_bounds__(256)
__global__ void native_mmvq_wave_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPIW = 64 / F::T;
    static_assert(64 % F::T == 0, "a block's threads must tile the wavefront");
    const int lane = int(threadIdx.x) & 63;
    const int row0 = (int(blockIdx.x) * 4 + (int(threadIdx.x) >> 6)) * R;
    if (row0 >= n_out) return;
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;
    const int kqs = F::kqs(lane);
    float tmp[NCOLS][R] = {};
    for (int kbx = lane / F::T; kbx < blocks_per_row; kbx += BPIW) {
        const int kby = kbx * F::KBY;
#pragma unroll
        for (int i = 0; i < R; ++i) {
            if (row0 + i < n_out) {
                const typename F::W wv = F::load(w + std::size_t(row0 + i) * blocks_per_row + kbx, kqs);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j)
#pragma unroll
        for (int i = 0; i < R; ++i) {
            float v = tmp[j][i];
#pragma unroll
            for (int off = 32; off > 0; off >>= 1) v += __shfl_xor(v, off, 64);
            if (lane == 0 && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = v;
        }
}
template<typename F, int NCOLS>
void wave_launch_n(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, cudaStream_t s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    constexpr int R = 1;
    const unsigned blocks = unsigned((std::size_t(n_out) + 4 * R - 1) / (4 * R));
    native_mmvq_wave_kernel<F, NCOLS, R><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out);
}
template<typename F>
void wave_launch(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 1: wave_launch_n<F, 1>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 2: wave_launch_n<F, 2>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 3: wave_launch_n<F, 3>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 4: wave_launch_n<F, 4>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 5: wave_launch_n<F, 5>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 6: wave_launch_n<F, 6>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 7: wave_launch_n<F, 7>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 8: wave_launch_n<F, 8>(weights, x_q8_1, y, n_in, n_out, s); break;
#if STRATA_VERIFY_MAX_T > 8
        case 9: wave_launch_n<F, 9>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 10: wave_launch_n<F, 10>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 11: wave_launch_n<F, 11>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 12: wave_launch_n<F, 12>(weights, x_q8_1, y, n_in, n_out, s); break;
#if STRATA_VERIFY_MAX_T > 12
        case 13: wave_launch_n<F, 13>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 14: wave_launch_n<F, 14>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 15: wave_launch_n<F, 15>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 16: wave_launch_n<F, 16>(weights, x_q8_1, y, n_in, n_out, s); break;
#endif
#endif
        default: throw std::invalid_argument("native MMVQ (wave) requires 1 <= ncols <= MAX_NCOLS");
    }
}
#define STRATA_WAVE_MMVQ(...) \
    if (!g_wave_off) { wave_launch<__VA_ARGS__>(weights, x_q8_1, y, n_in, n_out, ncols, stream); launch_check(); return; }
#else
#define STRATA_WAVE_MMVQ(...)
#endif

template<typename Weight, int Qi>
void small_mmvq(const void* weights, const void* x_q8_1, float* y,
                int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    STRATA_WAVE_MMVQ(SmallTraits<Weight, Qi>)
    if (ncols > 1) {
        launch_multi<SmallTraits<Weight, Qi>>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Weight*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 32 < 2 * WARPS * WARP / Qi) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_small_mmvq_kernel<Weight, Qi, true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_small_mmvq_kernel<Weight, Qi, false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

template<typename Weight, int Qi>
void small_f32(const void* weights, const float* x, void* scratch_q8_1,
               float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    small_mmvq<Weight, Qi>(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

// STRATA_Q8_SM60=1 (opt-in, written for Pascal GP100): every Q8_0 dense matrix and the head get the packed planes
// below and run q8sm60::kernel on them (q8_sm60.cuh) instead of the exact kernels.
bool q8_sm60_on() {
#if defined(__HIPCC__)
    return false;   // a CUDA kernel for one NVIDIA chip: HIP builds never compile it
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q8_SM60");
        const bool yes = v && v[0] == '1' && v[1] == '\0';
        if (yes) std::fprintf(stderr, "strata q8 sm60: Q8_0 decode GEMVs on the Pascal kernel (STRATA_Q8_SM60=1)\n");
        return yes;
    }();
    return on;
#endif
}
bool q8_inplace_on() {
#if defined(__HIPCC__)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q8_INPLACE");
        const bool yes = v && v[0] == '1' && v[1] == '\0';
        if (yes) std::fprintf(stderr, "strata q8 inplace: eligible dense Q8_0 matrices packed in-place (+0 MiB VRAM)\n");
        return yes;
    }();
    return on;
#endif
}
int q8_inplace_min_out() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_Q8_INPLACE_MIN_OUT");
        const int n = e ? std::atoi(e) : 0;
        return n >= 1 ? n : 640;
    }();
    return v;
}
#if !defined(__HIPCC__)
#include "q8_sm60.cuh"
#endif

// ============================ STRATA_Q8_PACKED=1: the packed Q8_0 decode layout (opt-in) ============================
//
// A lossless load-time repack of a Q8_0 matrix: the SAME int8 values in a qs plane (row-major, n_in bytes per row)
// followed by the SAME fp16 scales in a d plane (row-major, n_in / 32 per row) - no requantization, same bytes.
// The GGUF's 34-byte blocks leave every int 2-byte aligned (load_int_b2 = two 16-bit loads); the planes give each
// thread one aligned 8-byte run, read with streaming (non-temporal) loads. Every thread owns exactly the bytes of
// the ncols = 1 / multi-column EXACT layout (block kbx = tid / 4 + 32 i, ints 2 (tid % 4) and +1), accumulates them
// in the same order with the same expression, and the cross-warp sum and XOR tree are the same: every output is
// BITWISE equal to native_small_mmvq_kernel / native_mmvq_multi_kernel<SmallTraits<Q80Block, 8>, NC, 4, 1>.
// Eligible: 1024 <= n_in <= 4096 and n_out >= 2048, run as 640 persistent workgroups (a grid-stride over rows, two
// partial buffers). Measured on gfx1151 (S26, 8 real UD-IQ4_XS layers per shape, paired, 1-5 columns): 2560 ->
// 6144/10240/12288 +10-12% per call (engine trace: -10.7% on those calls). 6144 -> 2560 (one workgroup per row)
// was +2-4% standalone but -3% in the engine, and rows < 2048 lose: neither is packed.
#if defined(__HIPCC__)
#define STRATA_Q8P_LOAD(p) __builtin_nontemporal_load(p)
#else
#define STRATA_Q8P_LOAD(p) __ldcs(p)
#endif
constexpr int Q8P_PERSIST_GRID = 640;
constexpr int Q8P_PERSIST_MAX_IN = 4096;

template<int NCOLS, bool TS = false>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q8_0_packed_kernel(const int8_t* __restrict__ qs, const half* __restrict__ dpl,
                                          const Q81Block* __restrict__ x, float* __restrict__ y,
                                          int n_in, int n_out, int row_step) {
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int nb = n_in / 32;
    const int kqs = 2 * (tid % 4);
    __shared__ float partial[2][WARPS - 1][NCOLS][WARP];
    int buf = 0;
    for (int row = int(blockIdx.x); row < n_out; row += row_step, buf ^= 1) {
        float tmp[NCOLS] = {};
        for (int kbx = tid / 4; kbx < nb; kbx += 2 * WARPS * WARP / 8) {
            const std::size_t block = std::size_t(row) * nb + kbx;
            const int* p = reinterpret_cast<const int*>(qs + block * 32) + kqs;
            const int v0 = STRATA_Q8P_LOAD(p);
            const int v1 = STRATA_Q8P_LOAD(p + 1);
            const float d0 = dpl[block];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const Q81Block* xb = x + std::size_t(j) * nb + kbx;
                const int* u = reinterpret_cast<const int*>(xb->qs);
                int sumi = 0;
                sumi = STRATA_DP4A(v0, u[kqs], sumi);
                sumi = STRATA_DP4A(v1, u[kqs + 1], sumi);
                const float d1 = __low2float(xb->ds);
                tmp[j] += d0 * d1 * float(sumi);
            }
        }
        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) partial[buf][threadIdx.y - 1][j][threadIdx.x] = tmp[j];
        }
        __syncthreads();
        if (TS && threadIdx.y == 0) {   // S26 STRATA_TSUM=1: one transposed butterfly, bitwise the same sums
            constexpr int P = s26ts::pow2_ceil(NCOLS);
            float v[P];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[buf][l][j][threadIdx.x];
                v[j] = tmp[j];
            }
#pragma unroll
            for (int j = NCOLS; j < P; ++j) v[j] = 0.0f;
            const float sum = s26ts::tsum<P>(v, int(threadIdx.x));
            const int j = s26ts::tsum_token<P>(int(threadIdx.x));
            if (int(threadIdx.x) == s26ts::tsum_lane<P>(j) && j < NCOLS) y[std::size_t(j) * n_out + row] = sum;
        } else if (threadIdx.y == 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[buf][l][j][threadIdx.x];
                tmp[j] = warp_sum(tmp[j]);
                if (threadIdx.x == 0) y[std::size_t(j) * n_out + row] = tmp[j];
            }
        }
    }
}

struct Q8Packed { const int8_t* qs; const half* d; int n_in, n_out; };
std::unordered_map<const void*, Q8Packed>& q8_packed_registry() {
    static std::unordered_map<const void*, Q8Packed> registry;
    return registry;
}

template<int NCOLS>
void q8_packed_launch(const Q8Packed& w, const Q81Block* x, float* y, cudaStream_t s) {
    const bool persist = w.n_in <= Q8P_PERSIST_MAX_IN;
    const int grid = persist ? (std::min)(w.n_out, Q8P_PERSIST_GRID) : w.n_out;
    if (s26_tsum_on())
        native_q8_0_packed_kernel<NCOLS, true><<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(w.qs, w.d, x, y, w.n_in, w.n_out,
                                                                                          persist ? grid : w.n_out);
    else
        native_q8_0_packed_kernel<NCOLS><<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(w.qs, w.d, x, y, w.n_in, w.n_out,
                                                                                    persist ? grid : w.n_out);
}

bool q8_packed_shape(int n_in, int n_out) {   // the shapes native_q8_0_packed_kernel was measured on
    return n_in > 0 && n_in % 32 == 0 && n_in / 32 >= 2 * WARPS * WARP / 8 && n_in <= Q8P_PERSIST_MAX_IN &&
           n_out >= 2048;
}

bool q8_packed_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    auto& registry = q8_packed_registry();
#if !defined(__HIPCC__)
    if ((q8_sm60_on() || q8_inplace_on()) && !registry.empty()) {
        const auto found = registry.find(weights);
        if (found != registry.end() && found->second.n_in == n_in && found->second.n_out == n_out) {
            validate_pointer(x_q8_1);
            validate_pointer(y);
            validate_stream(stream);
            // (the kernel takes at most q8sm60::MAX_COLS columns; a 9..16-row window is run in passes, each column bitwise
            // the one-column result, as native_mmvq does for more than MAX_NCOLS)
            bool all = true;
            for (int j = 0; all && j < ncols; j += q8sm60::MAX_COLS) {
                const int nj = ncols - j < q8sm60::MAX_COLS ? ncols - j : q8sm60::MAX_COLS;
                all = q8sm60::launch(found->second.qs, found->second.d,
                                     static_cast<const Q81Block*>(x_q8_1) + std::size_t(j) * std::size_t(n_in / Q8K),
                                     y + std::size_t(j) * std::size_t(n_out), n_in, n_out, nj, static_cast<cudaStream_t>(stream));
            }
            if (all) {
                launch_check();
                return true;
            }
            if (static_cast<const void*>(found->second.qs) == weights) {
                std::fprintf(stderr, "strata q8 inplace: q8sm60 declined in-place tensor (%d x %d, ncols=%d)\n",
                             n_out, n_in, ncols);
                std::abort();
            }
            // a shape the Pascal kernel declines: the exact packed kernel only where it was measured, else the GGUF layout
            if (!q8_packed_shape(n_in, n_out)) return false;
        }
    }
#endif
    if (registry.empty() || (ncols > 1 && !g_multi_exact)) return false;   // packed = the EXACT layout only
    const auto found = registry.find(weights);
    if (found == registry.end() || found->second.n_in != n_in || found->second.n_out != n_out) return false;
    validate_shape(n_in, ncols, 32);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 1: q8_packed_launch<1>(found->second, x, y, s); break;
        case 2: q8_packed_launch<2>(found->second, x, y, s); break;
        case 3: q8_packed_launch<3>(found->second, x, y, s); break;
        case 4: q8_packed_launch<4>(found->second, x, y, s); break;
        case 5: q8_packed_launch<5>(found->second, x, y, s); break;
        case 6: q8_packed_launch<6>(found->second, x, y, s); break;
        case 7: q8_packed_launch<7>(found->second, x, y, s); break;
        case 8: q8_packed_launch<8>(found->second, x, y, s); break;
#if STRATA_VERIFY_MAX_T > 8
        case 9: q8_packed_launch<9>(found->second, x, y, s); break;
        case 10: q8_packed_launch<10>(found->second, x, y, s); break;
        case 11: q8_packed_launch<11>(found->second, x, y, s); break;
        case 12: q8_packed_launch<12>(found->second, x, y, s); break;
#if STRATA_VERIFY_MAX_T > 12
        case 13: q8_packed_launch<13>(found->second, x, y, s); break;
        case 14: q8_packed_launch<14>(found->second, x, y, s); break;
        case 15: q8_packed_launch<15>(found->second, x, y, s); break;
        case 16: q8_packed_launch<16>(found->second, x, y, s); break;
#endif
#endif
        default: throw std::invalid_argument("native MMVQ requires 1 <= ncols <= MAX_NCOLS");
    }
    launch_check();
    return true;
}


// ============================ STRATA_Q6_PACKED=1: the packed Q6_K head layout (opt-in) ============================
//
// The output heads (the main head, 248320 rows, and the MTP draft head's row subset) are Q6_K matrices of 2560-wide
// rows: 10 blocks of 210 bytes each, so every int load is 2-byte aligned and a row is 2100 bytes. The packed copy
// holds the SAME bytes as four planes - ql (128 B per block), qh (64 B), scales (16 B), d (2 B) - so a thread's
// two words are aligned dword loads (non-temporal). Thread ownership (block tid / 32 + 4 i, word tid % 32), the
// q6_q8_dot_impl expression, the per-thread order and the reduction are those of native_q6_k_mmvq_kernel<false> /
// native_mmvq_multi_kernel<Q6KTraits, NC, 4, 1>: every output is bitwise equal. Persistent workgroups.
int g_q6p_grid_override = 0;   // the self-test's grid sweep (STRATA_Q6P_SELFTEST=2)
int q6p_grid() {
    if (g_q6p_grid_override > 0) return g_q6p_grid_override;
    static const int grid = [] {
        const char* v = std::getenv("STRATA_Q6P_GRID");
        const int g = v ? std::atoi(v) : 0;
        return g > 0 ? g : 640;
    }();
    return grid;
}

template<int NCOLS, bool TS = false>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q6_k_packed_kernel(const int* __restrict__ ql, const int* __restrict__ qh,
                                          const int8_t* __restrict__ sc, const half* __restrict__ dpl,
                                          const Q81Block* __restrict__ x, float* __restrict__ y,
                                          int n_in, int n_out, int row_step) {
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int nb = n_in / 256;
    const int x_stride = n_in / Q8K;
    const int iqs = tid % 32;
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int qh_word = 8 * (iqs / 16) + iqs % 8;
    __shared__ float partial[2][WARPS - 1][NCOLS][WARP];
    int buf = 0;
    for (int row = int(blockIdx.x); row < n_out; row += row_step, buf ^= 1) {
        float tmp[NCOLS] = {};
        for (int kbx = tid / 32; kbx < nb; kbx += WARPS * WARP / 32) {
            const std::size_t block = std::size_t(row) * nb + kbx;
            const int vl = STRATA_Q8P_LOAD(ql + block * 32 + iqs);
            const int vh = STRATA_Q8P_LOAD(qh + block * 16 + qh_word) >> vh_shift;
            const int8_t* scales = sc + block * 16 + scale_offset;
            const float d = dpl[block];
            const int kby = kbx * 8;
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const Q81Block* xb = x + std::size_t(j) * x_stride + kby;
                int u[2];
                float d8[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    u[i] = reinterpret_cast<const int*>(xb[bq8_offset + 2 * i].qs)[iqs % 8];
                    d8[i] = __low2float(xb[bq8_offset + 2 * i].ds);
                }
                tmp[j] += q6_q8_dot_impl(vl, vh, u, scales, d, d8);
            }
        }
        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) partial[buf][threadIdx.y - 1][j][threadIdx.x] = tmp[j];
        }
        __syncthreads();
        if (TS && threadIdx.y == 0) {   // S26 STRATA_TSUM=1: one transposed butterfly, bitwise the same sums
            constexpr int P = s26ts::pow2_ceil(NCOLS);
            float v[P];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[buf][l][j][threadIdx.x];
                v[j] = tmp[j];
            }
#pragma unroll
            for (int j = NCOLS; j < P; ++j) v[j] = 0.0f;
            const float sum = s26ts::tsum<P>(v, int(threadIdx.x));
            const int j = s26ts::tsum_token<P>(int(threadIdx.x));
            if (int(threadIdx.x) == s26ts::tsum_lane<P>(j) && j < NCOLS) y[std::size_t(j) * n_out + row] = sum;
        } else if (threadIdx.y == 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[buf][l][j][threadIdx.x];
                tmp[j] = warp_sum(tmp[j]);
                if (threadIdx.x == 0) y[std::size_t(j) * n_out + row] = tmp[j];
            }
        }
    }
}

bool g_q6_bypass = false;   // the load-time self-test times the GGUF-layout kernels with the copy registered

// the packed planes of one Q6_K matrix (owned: allocated by native_q6_k_pack, freed by native_q6_k_unpack)
struct Q6Packed { void* base; const int* ql; const int* qh; const int8_t* sc; const half* d; int n_in, n_out; };
std::unordered_map<const void*, Q6Packed>& q6_packed_registry() {
    static std::unordered_map<const void*, Q6Packed> registry;
    return registry;
}

template<int NCOLS>
void q6_packed_launch(const Q6Packed& w, const Q81Block* x, float* y, cudaStream_t s) {
    const int grid = (std::min)(w.n_out, q6p_grid());
    if (s26_tsum_on())
        native_q6_k_packed_kernel<NCOLS, true><<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(w.ql, w.qh, w.sc, w.d, x, y, w.n_in,
                                                                                          w.n_out, grid);
    else
        native_q6_k_packed_kernel<NCOLS><<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(w.ql, w.qh, w.sc, w.d, x, y, w.n_in,
                                                                                    w.n_out, grid);
}

bool q6_packed_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    auto& registry = q6_packed_registry();
    if (registry.empty() || g_q6_bypass || (ncols > 1 && !g_multi_exact)) return false;
    const auto found = registry.find(weights);
    if (found == registry.end() || found->second.n_in != n_in || found->second.n_out != n_out) return false;
    validate_shape(n_in, ncols, 256);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 1: q6_packed_launch<1>(found->second, x, y, s); break;
        case 2: q6_packed_launch<2>(found->second, x, y, s); break;
        case 3: q6_packed_launch<3>(found->second, x, y, s); break;
        case 4: q6_packed_launch<4>(found->second, x, y, s); break;
        case 5: q6_packed_launch<5>(found->second, x, y, s); break;
        case 6: q6_packed_launch<6>(found->second, x, y, s); break;
        case 7: q6_packed_launch<7>(found->second, x, y, s); break;
        case 8: q6_packed_launch<8>(found->second, x, y, s); break;
#if STRATA_VERIFY_MAX_T > 8
        case 9: q6_packed_launch<9>(found->second, x, y, s); break;
        case 10: q6_packed_launch<10>(found->second, x, y, s); break;
        case 11: q6_packed_launch<11>(found->second, x, y, s); break;
        case 12: q6_packed_launch<12>(found->second, x, y, s); break;
#if STRATA_VERIFY_MAX_T > 12
        case 13: q6_packed_launch<13>(found->second, x, y, s); break;
        case 14: q6_packed_launch<14>(found->second, x, y, s); break;
        case 15: q6_packed_launch<15>(found->second, x, y, s); break;
        case 16: q6_packed_launch<16>(found->second, x, y, s); break;
#endif
#endif
        default: throw std::invalid_argument("native MMVQ requires 1 <= ncols <= MAX_NCOLS");
    }
    launch_check();
    return true;
}
} // namespace

bool native_q8_0_packed_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_Q8_PACKED");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return enabled || q8_sm60_on();
}

bool native_q8_0_packed_eligible(int n_in, int n_out) {
    if (q8_sm60_on()) return n_in >= 128 && n_in % 32 == 0 && n_out > 0;   // the Pascal kernel takes any of them
    if (q8_inplace_on() && native_q8_0_inplace_eligible(n_in, n_out)) return true;
    return q8_packed_shape(n_in, n_out);
}

bool native_q8_0_inplace_enabled() {
#if defined(__HIPCC__)
    return false;
#else
    return q8_inplace_on();
#endif
}

bool native_q8_0_inplace_eligible(int n_in, int n_out) {
#if defined(__HIPCC__)
    (void) n_in; (void) n_out;
    return false;
#else
    return n_in >= 128 && n_in % 32 == 0 && n_out >= q8_inplace_min_out() &&
           q8sm60::smem_bytes(q8sm60::MAX_COLS, n_in) <= q8sm60::device_max_smem();
#endif
}

bool native_q8_0_packed_lookup(const void* gguf_weights, const int8_t** qs, const void** d_half,
                               int* n_in, int* n_out) {
    auto& reg = q8_packed_registry();
    if (reg.empty() || !gguf_weights) return false;
    const auto it = reg.find(gguf_weights);
    if (it == reg.end()) return false;
    if (qs) *qs = it->second.qs;
    if (d_half) *d_half = it->second.d;
    if (n_in) *n_in = it->second.n_in;
    if (n_out) *n_out = it->second.n_out;
    return true;
}

namespace {
// packed copies made here (the head), freed by release; null: packed in place (release only unregisters it)
std::unordered_map<const void*, void*>& q8_sm60_owned() {
    static std::unordered_map<const void*, void*> owned;
    return owned;
}
bool q8_sm60_pack_impl(const void* weights, int n_in, int n_out, const char* what, bool quiet);
} // namespace

bool native_q8_0_sm60_pack(const void* weights, int n_in, int n_out, const char* what) {
    return q8_sm60_pack_impl(weights, n_in, n_out, what, false);
}
bool native_q8_0_sm60_pack_quiet(const void* weights, int n_in, int n_out, const char* what) {
    return q8_sm60_pack_impl(weights, n_in, n_out, what, true);
}

namespace {
bool q8_sm60_pack_impl(const void* weights, int n_in, int n_out, const char* what, bool quiet) {
#if defined(__HIPCC__)
    (void) weights; (void) n_in; (void) n_out; (void) what; (void) quiet;
    return false;
#else
    if (!q8_sm60_on() || !weights || !native_q8_0_packed_eligible(n_in, n_out)) return false;
    if (q8_packed_registry().count(weights)) return true;
    const std::size_t count = std::size_t(n_in / 32) * std::size_t(n_out);
    const std::size_t bytes = count * 34;
    void* packed = nullptr;
    if (cudaMalloc(&packed, bytes) != cudaSuccess) {
        cudaGetLastError();
        std::fprintf(stderr, "strata q8 sm60: no VRAM for the packed %s (%.0f MiB); it keeps the GGUF layout\n", what,
                     double(bytes) / 1048576.0);
        return false;
    }
    auto* qs = static_cast<int8_t*>(packed);
    auto* d = reinterpret_cast<half*>(qs + std::size_t(n_in) * n_out);
    q8sm60::pack_kernel<<<unsigned((count + 255) / 256), 256>>>(static_cast<const Q80Block*>(weights), qs, d, count);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        cudaGetLastError();
        cudaFree(packed);
        std::fprintf(stderr, "strata q8 sm60: packing the %s failed; it keeps the GGUF layout\n", what);
        return false;
    }
    q8_packed_registry()[weights] = Q8Packed{qs, d, n_in, n_out};
    q8_sm60_owned()[weights] = packed;
    if (!quiet)
        std::fprintf(stderr, "strata q8 sm60: packed %s (%d x %d, %.0f MiB more VRAM)\n", what, n_out, n_in,
                     double(bytes) / 1048576.0);
    return true;
#endif
}
} // namespace

void native_q8_0_sm60_release(const void* weights) {
    auto& owned = q8_sm60_owned();
    const auto it = owned.find(weights);
    if (it == owned.end()) return;
    q8_packed_registry().erase(weights);
    if (it->second) cudaFree(it->second);
    owned.erase(it);
}

void native_q8_0_pack_host(const void* gguf_blocks, void* out, int n_in, int n_out) {
    const auto* blocks = static_cast<const Q80Block*>(gguf_blocks);
    auto* qs = static_cast<int8_t*>(out);
    auto* d = reinterpret_cast<half*>(qs + std::size_t(n_in) * n_out);
    const std::size_t count = std::size_t(n_in / 32) * n_out;
    for (std::size_t b = 0; b < count; ++b) {
        std::memcpy(qs + b * 32, blocks[b].qs, 32);
        std::memcpy(d + b, &blocks[b].d, sizeof(half));
    }
}

void native_q8_0_packed_register(const void* gguf_weights, const void* packed, int n_in, int n_out) {
    validate_pointer(gguf_weights);
    validate_pointer(packed);
    if (!native_q8_0_packed_eligible(n_in, n_out)) throw std::invalid_argument("Q8_0 packed: ineligible shape");
    const auto* qs = static_cast<const int8_t*>(packed);
    q8_packed_registry()[gguf_weights] =
        Q8Packed{qs, reinterpret_cast<const half*>(qs + std::size_t(n_in) * n_out), n_in, n_out};
}

void native_q8_0_packed_unregister(const void* gguf_weights) { q8_packed_registry().erase(gguf_weights); }

bool native_q8_0_sm60_pack_in_place(void* weights, int n_in, int n_out, const char* what) {
#if defined(__HIPCC__)
    (void) weights; (void) n_in; (void) n_out; (void) what;
    return false;
#else
    if (!q8_sm60_on() || !weights || !native_q8_0_packed_eligible(n_in, n_out)) return false;
    if (q8_packed_registry().count(weights)) return true;
    // The GGUF blocks are gone afterwards, so only where q8_packed_mmvq can never fall back to the GGUF-layout kernels
    // (every column count fits the kernel's shared-memory planes) and its 16-byte weight loads stay aligned
    if (q8sm60::smem_bytes(q8sm60::MAX_COLS, n_in) > q8sm60::MAX_SMEM || reinterpret_cast<std::uintptr_t>(weights) % 16 != 0)
        return native_q8_0_sm60_pack(weights, n_in, n_out, what);
    const std::size_t bytes = std::size_t(n_in / 32) * std::size_t(n_out) * 34;   // both layouts: 34 bytes per 32
    std::vector<uint8_t> blocks(bytes), planes(bytes);
    if (cudaMemcpy(blocks.data(), weights, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        std::fprintf(stderr, "strata q8 sm60: reading the %s failed; it keeps the GGUF layout\n", what);
        return false;
    }
    native_q8_0_pack_host(blocks.data(), planes.data(), n_in, n_out);
    if (cudaMemcpy(weights, planes.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        // a partial write leaves neither layout: put the blocks back
        const bool restored = cudaMemcpy(weights, blocks.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess;
        cudaGetLastError();
        std::fprintf(stderr, "strata q8 sm60: writing the packed %s failed; %s\n", what,
                     restored ? "it keeps the GGUF layout" : "its GGUF blocks could not be restored either");
        return false;
    }
    native_q8_0_packed_register(weights, weights, n_in, n_out);
    q8_sm60_owned()[weights] = nullptr;
    return true;   // the caller says what it packed
#endif
}

bool native_q6_k_packed_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_Q6_PACKED");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return enabled;
}

bool native_q6_k_pack(const void* weights, int n_in, int n_out, const char* what) {
    if (!weights || n_in <= 0 || n_in % 256 || n_in / 256 < WARPS * WARP / 32 || n_out < 2048) return false;
    if (q6_packed_registry().count(weights)) return true;
    const std::size_t nb = std::size_t(n_in / 256) * std::size_t(n_out);
    const std::size_t bytes = nb * sizeof(Q6KBlock);
    std::vector<Q6KBlock> host(nb);
    if (cudaMemcpy(host.data(), weights, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) { cudaGetLastError(); return false; }
    // planes: ql | qh | scales | d, each 256-byte aligned
    const std::size_t o_qh = (nb * 128 + 255) & ~std::size_t(255);
    const std::size_t o_sc = (o_qh + nb * 64 + 255) & ~std::size_t(255);
    const std::size_t o_d = (o_sc + nb * 16 + 255) & ~std::size_t(255);
    const std::size_t total = o_d + nb * 2;
    std::vector<uint8_t> packed(total, 0);
    for (std::size_t b = 0; b < nb; ++b) {
        std::memcpy(packed.data() + b * 128, host[b].ql, 128);
        std::memcpy(packed.data() + o_qh + b * 64, host[b].qh, 64);
        std::memcpy(packed.data() + o_sc + b * 16, host[b].scales, 16);
        std::memcpy(packed.data() + o_d + b * 2, &host[b].d, 2);
    }
    void* dev = nullptr;
    if (cudaMalloc(&dev, total) != cudaSuccess) { cudaGetLastError(); return false; }
    if (cudaMemcpy(dev, packed.data(), total, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(dev); cudaGetLastError(); return false;
    }
    auto* base = static_cast<uint8_t*>(dev);
    q6_packed_registry()[weights] = Q6Packed{dev, reinterpret_cast<const int*>(base),
                                             reinterpret_cast<const int*>(base + o_qh),
                                             reinterpret_cast<const int8_t*>(base + o_sc),
                                             reinterpret_cast<const half*>(base + o_d), n_in, n_out};
    std::fprintf(stderr, "strata: STRATA_Q6_PACKED=1 packed the %s (%d x %d, +%.1f MiB)\n", what, n_out, n_in,
                 total / 1048576.0);
    // STRATA_Q6P_SELFTEST=1: bitwise check against the GGUF-layout kernels (1..4 columns) and paired timings
    if (const char* v = std::getenv("STRATA_Q6P_SELFTEST"); v && (v[0] == '1' || v[0] == '2')) {
        cudaStream_t s = nullptr;
        cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
        const int nq = n_in / Q8K;
        std::vector<Q81Block> hx(std::size_t(4) * nq);
        uint32_t r = 12345u;
        for (auto& blk : hx) {
            for (auto& q : blk.qs) { r = r * 1664525u + 1013904223u; q = int8_t(int((r >> 24) & 255u) - 128); }
            r = r * 1664525u + 1013904223u;
            blk.ds = __floats2half2_rn(0.001f + float(r >> 8) * 1e-9f, 0.0f);
        }
        void *dx = nullptr, *ya = nullptr, *yb = nullptr;
        cudaMalloc(&dx, hx.size() * sizeof(Q81Block));
        cudaMalloc(&ya, std::size_t(4) * n_out * 4);
        cudaMalloc(&yb, std::size_t(4) * n_out * 4);
        cudaMemcpy(dx, hx.data(), hx.size() * sizeof(Q81Block), cudaMemcpyHostToDevice);
        std::vector<float> a(std::size_t(4) * n_out), c(std::size_t(4) * n_out);
        bool same = true;
        for (int nc = 1; nc <= 4; ++nc) {
            g_q6_bypass = true;
            native_q6_k_mmvq(weights, dx, (float*) ya, n_in, n_out, nc, s);
            g_q6_bypass = false;
            native_q6_k_mmvq(weights, dx, (float*) yb, n_in, n_out, nc, s);
            cudaStreamSynchronize(s);
            cudaMemcpy(a.data(), ya, std::size_t(nc) * n_out * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(c.data(), yb, std::size_t(nc) * n_out * 4, cudaMemcpyDeviceToHost);
            same = same && std::memcmp(a.data(), c.data(), std::size_t(nc) * n_out * 4) == 0;
        }
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        for (int nc : {1, 2, 4}) {
            std::vector<float> tb, tc;
            for (int k = 0; k < 11; ++k) {
                for (int pass = 0; pass < 2; ++pass) {
                    const bool cand = (pass == 0) == (k % 2 == 1);
                    g_q6_bypass = !cand;
                    cudaEventRecord(e0, s);
                    for (int it = 0; it < 5; ++it) native_q6_k_mmvq(weights, dx, (float*) (cand ? yb : ya), n_in, n_out, nc, s);
                    cudaEventRecord(e1, s);
                    cudaEventSynchronize(e1);
                    float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
                    (cand ? tc : tb).push_back(ms * 1000.0f / 5);
                }
            }
            g_q6_bypass = false;
            std::sort(tb.begin(), tb.end()); std::sort(tc.begin(), tc.end());
            std::fprintf(stderr, "strata: Q6_K packed self-test %s ncols %d: GGUF %.1f us (%.1f-%.1f), packed %.1f us "
                         "(%.1f-%.1f), 11 paired samples\n", what, nc, tb[5], tb[0], tb[10], tc[5], tc[0], tc[10]);
        }
        std::fprintf(stderr, "strata: Q6_K packed self-test %s: outputs %s (1-4 columns)\n", what,
                     same ? "BITWISE EQUAL" : "DIFFER");
        if (v[0] == '2') {   // grid sweep of the packed kernel
            for (int grid : {160, 320, 640, 1280, 2560, 5120, 20480}) {
                g_q6p_grid_override = grid;
                for (int nc : {1, 2, 4}) {
                    std::vector<float> tc;
                    for (int k = 0; k < 7; ++k) {
                        cudaEventRecord(e0, s);
                        for (int it = 0; it < 5; ++it) native_q6_k_mmvq(weights, dx, (float*) yb, n_in, n_out, nc, s);
                        cudaEventRecord(e1, s);
                        cudaEventSynchronize(e1);
                        float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
                        tc.push_back(ms * 1000.0f / 5);
                    }
                    std::sort(tc.begin(), tc.end());
                    std::fprintf(stderr, "strata: Q6_K packed grid sweep %s grid %d ncols %d: %.1f us (%.1f-%.1f)\n",
                                 what, grid, nc, tc[3], tc[0], tc[6]);
                }
            }
            g_q6p_grid_override = 0;
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(dx); cudaFree(ya); cudaFree(yb);
        cudaStreamDestroy(s);
        if (!same) { native_q6_k_unpack(weights); return false; }
    }
    return true;
}

void native_q6_k_unpack(const void* weights) {
    auto& registry = q6_packed_registry();
    const auto found = registry.find(weights);
    if (found == registry.end()) return;
    cudaFree(found->second.base);
    registry.erase(found);
}

void native_mmvq_set_multi_exact(bool exact) { g_multi_exact = exact; }
bool native_mmvq_multi_exact() { return g_multi_exact; }
void native_mmvq_set_b6_rows(int mode) { g_b6_rows = mode; }
int native_mmvq_b6_rows() { return b6_rows_mode(); }

std::size_t native_q8_1_bytes(int n_in, int ncols) {
    validate_shape(n_in, ncols, Q8K, STRATA_VERIFY_MAX_T);
    return std::size_t(ncols) * std::size_t(n_in / Q8K) * sizeof(Q81Block);
}

void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols, Q8K, STRATA_VERIFY_MAX_T);
    validate_pointer(x);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    // Columns are contiguous and n_in is a multiple of 32, so ncols columns quantize as one vector of
    // ncols * n_in elements: every 32-element block stays inside one column.
    const int n_total = n_in * ncols;
    const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
    launch_pdl(native_quantize_q8_1_kernel, dim3(blocks), dim3(QUANT_THREADS), 0, static_cast<cudaStream_t>(stream), x,
               static_cast<Q81Block*>(x_q8_1), n_total);
    launch_check();
}

void native_swiglu_quantize_q8_1(const float* gate, const float* up, void* x_q8_1,
                                 int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols, Q8K, STRATA_VERIFY_MAX_T);
    validate_pointer(gate);
    validate_pointer(up);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    const int n_total = n_in * ncols;
    const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
    native_swiglu_quantize_q8_1_kernel<<<blocks, QUANT_THREADS, 0,
                                         static_cast<cudaStream_t>(stream)>>>(
        gate, up, static_cast<Q81Block*>(x_q8_1), n_total);
    launch_check();
}

void native_q5_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, QK);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (rdna_kq_mmvq(13, weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
    STRATA_WAVE_MMVQ(Q5KTraits)
    if (ncols > 1) {
        launch_multi<Q5KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q5KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / QK < VDR * WARPS * WARP / QI) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q5_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q5_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q5_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    // Validate all outputs before enqueueing the first operation.
    validate_shape(n_in, ncols, QK);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q5_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

namespace {
// Turing: Q2_0 one to four columns with one warp per RPW rows.  The exact layout gives each row four warps, a chunk of
// a 64-weight block per thread and a cross-warp reduction; at the engine's 2560 inputs (40 blocks a row) 48 of the 128
// threads have no chunk and the reduction is most of the time (QSA attn_q 2560x12288 at 3 columns: 80 us, 110 GB/s on
// an RTX 2080 Ti).  Here lane l runs the chunks of the exact kernel's threads l, 32+l, 64+l and 96+l in their loop
// order, adds the four sums as warp 0 adds the other warps' partials, then the same warp_sum: every output is bit for
// bit native_q2_0_mmvq_kernel's (one column) and launch_multi's exact layout (two to four).  80 -> 31 us at three
// columns, 37 -> 25 us at one.  STRATA_Q2_WARP=0 keeps the old kernels; =1 takes this one on any CUDA card.
constexpr int kQ20WarpRows = 4;
template <int NCOLS>
__global__ void __launch_bounds__(WARPS * WARP) q2_0_warp_rows_kernel(const Q20Block* __restrict__ w,
                                                                      const Q81Block* __restrict__ x,
                                                                      float* __restrict__ y, int n_in, int n_out) {
    using F = Q20Traits;
    constexpr int RPW = kQ20WarpRows;
    static_assert(F::T == 2 && F::BPI == WARPS * WARP / 2, "the lanes play the exact layout's threads");
    const int lane = int(threadIdx.x) & (WARP - 1);
    const int row0 = (int(blockIdx.x) * WARPS + int(threadIdx.x) / WARP) * RPW;
    if (row0 >= n_out) return;
    const int bpr = n_in / F::DIV, x_stride = n_in / Q8K;
    float acc[NCOLS][RPW];
#pragma unroll
    for (int v = 0; v < WARPS; ++v) {   // the exact kernel's thread WARP * v + lane
        const int tid = WARP * v + lane;
        const int kqs = F::kqs(tid);
        float tmp[NCOLS][RPW] = {};
        for (int kbx = tid / F::T; kbx < bpr; kbx += F::BPI) {
            const int kby = kbx * F::KBY;
#pragma unroll
            for (int i = 0; i < RPW; ++i) {
                if (row0 + i < n_out) {
                    const F::W wv = F::load(w + std::size_t(row0 + i) * bpr + kbx, kqs);
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < RPW; ++i) acc[j][i] = v == 0 ? tmp[j][i] : acc[j][i] + tmp[j][i];
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j)
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const float sum = warp_sum(acc[j][i]);
            if (lane == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = sum;
        }
}
bool q2_0_warp_rows_on() {
    static int on[16] = {};   // by device ordinal: 0 unknown, 1 yes, -1 no
    static const int env = [] { const char* v = std::getenv("STRATA_Q2_WARP"); return v ? (v[0] == '0' ? 0 : 1) : -1; }();
    if (env >= 0) return env == 1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (on[dev] == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        on[dev] = ok && strata::sm75_default(maj, mnr) ? 1 : -1;   // Turing only, with STRATA_SM75_PERF=1
    }
    return on[dev] > 0;
}
}  // namespace

void native_q2_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 64);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    STRATA_WAVE_MMVQ(Q20Traits)
#if !defined(__HIPCC__)
    // one column always (bitwise the single-column kernel); two to four only where the exact layout is the one in use
    if (ncols <= 4 && (ncols == 1 || g_multi_exact) && q2_0_warp_rows_on()) {
        const auto* w = static_cast<const Q20Block*>(weights);
        const auto* x = static_cast<const Q81Block*>(x_q8_1);
        const auto s = static_cast<cudaStream_t>(stream);
        const int warps = (n_out + kQ20WarpRows - 1) / kQ20WarpRows;
        const unsigned blocks = unsigned((warps + WARPS - 1) / WARPS);
        switch (ncols) {
            case 1: q2_0_warp_rows_kernel<1><<<blocks, WARPS * WARP, 0, s>>>(w, x, y, n_in, n_out); break;
            case 2: q2_0_warp_rows_kernel<2><<<blocks, WARPS * WARP, 0, s>>>(w, x, y, n_in, n_out); break;
            case 3: q2_0_warp_rows_kernel<3><<<blocks, WARPS * WARP, 0, s>>>(w, x, y, n_in, n_out); break;
            default: q2_0_warp_rows_kernel<4><<<blocks, WARPS * WARP, 0, s>>>(w, x, y, n_in, n_out); break;
        }
        launch_check();
        return;
    }
#endif
    if (ncols > 1) {
        launch_multi<Q20Traits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q20Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 64 < WARPS * WARP / 2) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q2_0_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q2_0_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q2_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 64);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q2_0_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q3_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    STRATA_WAVE_MMVQ(Q3KTraits)
    if (ncols > 1) {
        launch_multi<Q3KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q3KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 16) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q3_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q3_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q3_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q3_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_iq4_xs_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (rdna_kq_mmvq(23, weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
    STRATA_WAVE_MMVQ(IQ4XSTraits)
    if (ncols > 1) {
        launch_multi<IQ4XSTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const IQ4XSBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < 4 * WARPS * WARP / 32) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_iq4_xs_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_iq4_xs_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_iq4_xs_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_iq4_xs_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q4_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (rdna_kq_mmvq(12, weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
    STRATA_WAVE_MMVQ(Q4KTraits)
    if (ncols > 1) {
        launch_multi<Q4KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q4KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 16) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q4_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q4_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q4_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q4_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q6_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if (strata::core::halo_q4_fast() && rdna_q6k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
#endif
    if (q6_packed_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) return;   // STRATA_Q6_PACKED=1 heads
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (rdna_q6k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
    STRATA_WAVE_MMVQ(Q6KTraits)
    if (ncols > 1) {
        launch_multi<Q6KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q6KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 32) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q6_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q6_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q6_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q6_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q4_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<Q40Block, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q4_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<Q40Block, 4>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_rocmfp4_mmvq(const void* weights, const void* x_q8_1, float* y,
                         int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<RocmFp4Block, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_rocmfp4_f32(const void* weights, const float* x, void* scratch_q8_1,
                        float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<RocmFp4Block, 4>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_rocmfp4_fast_mmvq(const void* weights, const void* x_q8_1, float* y,
                              int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<RocmFp4FastBlock, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_rocmfp4_fast_f32(const void* weights, const float* x, void* scratch_q8_1,
                             float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<RocmFp4FastBlock, 4>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q5_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<Q50Block, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q5_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<Q50Block, 4>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

template<int NCOLS>
void q8_0_pair_launch(const Q80Block* w1, const Q80Block* w2, const Q81Block* x, float* y1, float* y2, int n_in, int n_out,
                      cudaStream_t s) {
    using F = SmallTraits<Q80Block, 8>;
    const dim3 threads(WARP, WARPS);
    if (s26_tsum_on())
        native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, true, true><<<unsigned(2 * n_out), threads, 0, s>>>(w1, x, y1, n_in, n_out, w2, y2);
    else
        native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, false, true><<<unsigned(2 * n_out), threads, 0, s>>>(w1, x, y1, n_in, n_out, w2, y2);
}

// The 2-bit family type's pair form: gate and up share one activation, so the pair kernel reads it once.  Reuses the
// generic multi-column kernel (which already takes a second matrix and output) with the 2-bit traits.
template <int NCOLS>
void q2fpx_pair_launch(const Q2FpxBlock* w1, const Q2FpxBlock* w2, const Q81Block* x, float* y1, float* y2,
                       int n_in, int n_out, cudaStream_t s) {
    using F = SmallTraits<Q2FpxBlock, 2>;
    const dim3 threads(WARP, WARPS);
    native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, false, true><<<unsigned(2 * n_out), threads, 0, s>>>(w1, x, y1, n_in, n_out, w2, y2);
}

bool native_mmvq_pair(int ggml_type, const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2,
                      int n_in, int n_out, int ncols, void* stream) {
    using F = SmallTraits<Q80Block, 8>;
    // only where both calls would run native_mmvq_multi_kernel<F, ncols, WARPS, 1> (exact layout, not packed)
    if ((ggml_type != 8 && ggml_type != 111) || !g_multi_exact || ncols < 2 || ncols > 8 || n_out <= 0 || n_in <= 0 ||
        n_in % 32 != 0 || n_in / F::DIV < F::BPI || !w1 || !w2 || !x_q8_1 || !y1 || !y2 || !stream)
        return false;
    if (ggml_type == 111) {   // the family's 2-bit form: same geometry, its own traits
        if (n_in / SmallTraits<Q2FpxBlock, 2>::DIV < SmallTraits<Q2FpxBlock, 2>::BPI) return false;
        const auto* a = static_cast<const Q2FpxBlock*>(w1);
        const auto* b = static_cast<const Q2FpxBlock*>(w2);
        const auto* x = static_cast<const Q81Block*>(x_q8_1);
        const auto s2 = static_cast<cudaStream_t>(stream);
        switch (ncols) {
            case 2: q2fpx_pair_launch<2>(a, b, x, y1, y2, n_in, n_out, s2); break;
            case 3: q2fpx_pair_launch<3>(a, b, x, y1, y2, n_in, n_out, s2); break;
            case 4: q2fpx_pair_launch<4>(a, b, x, y1, y2, n_in, n_out, s2); break;
            case 5: q2fpx_pair_launch<5>(a, b, x, y1, y2, n_in, n_out, s2); break;
            case 6: q2fpx_pair_launch<6>(a, b, x, y1, y2, n_in, n_out, s2); break;
            case 7: q2fpx_pair_launch<7>(a, b, x, y1, y2, n_in, n_out, s2); break;
            default: q2fpx_pair_launch<8>(a, b, x, y1, y2, n_in, n_out, s2); break;
        }
        launch_check();
        return true;
    }
    const auto& reg = q8_packed_registry();
    if (reg.count(w1) || reg.count(w2)) return false;
    const auto* a = static_cast<const Q80Block*>(w1);
    const auto* b = static_cast<const Q80Block*>(w2);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 2: q8_0_pair_launch<2>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 3: q8_0_pair_launch<3>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 4: q8_0_pair_launch<4>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 5: q8_0_pair_launch<5>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 6: q8_0_pair_launch<6>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 7: q8_0_pair_launch<7>(a, b, x, y1, y2, n_in, n_out, s); break;
        default: q8_0_pair_launch<8>(a, b, x, y1, y2, n_in, n_out, s); break;
    }
    launch_check();
    return true;
}

void native_q8_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if (strata::core::halo_q4_fast()) {
        if (ncols >= 8 && rdna_q80_wmma_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
        if (ncols >= 1 && ncols <= 7 && rdna_q80_dpp_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
    }
#endif
    if (q8_packed_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) return;   // STRATA_Q8_PACKED=1 tensors
    if (ncols >= 8 && rdna_q80_wmma_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
    small_mmvq<Q80Block, 8>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q8_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if (strata::core::halo_q4_fast()) {
        validate_shape(n_in, ncols, 32);
        if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
        validate_pointer(weights);
        validate_pointer(x);
        validate_pointer(scratch_q8_1);
        validate_pointer(y);
        validate_stream(stream);
        native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
        native_q8_0_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
        return;
    }
#endif
    if (!q8_packed_registry().empty() && q8_packed_registry().count(weights)) {
        validate_shape(n_in, ncols, 32);
        if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
        validate_pointer(weights);
        validate_pointer(x);
        validate_pointer(scratch_q8_1);
        validate_pointer(y);
        validate_stream(stream);
        native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
        native_q8_0_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
        return;
    }
    small_f32<Q80Block, 8>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_iq4_nl_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<IQ4NLBlock, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_iq4_nl_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<IQ4NLBlock, 4>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

bool native_mmvq_supported(int ggml_type) noexcept {
    return ggml_type == 2 || ggml_type == 6 || ggml_type == 7 || ggml_type == 8 || ggml_type == 11 ||
           ggml_type == 12 || ggml_type == 13 || ggml_type == 14 || ggml_type == 20 ||
           ggml_type == 23 || ggml_type == 42 || ggml_type == 16 || ggml_type == 17 || ggml_type == 18 ||
           ggml_type == 21 || ggml_type == 22 || ggml_type == 29 || ggml_type == 100 ||
           ggml_type == 101 || (ggml_type >= 102 && ggml_type <= 111);
}

std::size_t native_mmvq_weight_bytes(int ggml_type, int n_in, int n_out) {
    int block_elems, block_bytes;
    switch (ggml_type) {
    case 2: block_elems = 32; block_bytes = 18; break;
    case 6: block_elems = 32; block_bytes = 22; break;
    case 7: block_elems = 32; block_bytes = 24; break;
    case 8: block_elems = 32; block_bytes = 34; break;
    case 20: block_elems = 32; block_bytes = 18; break;
    case 11: block_elems = 256; block_bytes = 110; break;
    case 12: block_elems = 256; block_bytes = 144; break;
    case 13: block_elems = 256; block_bytes = 176; break;
    case 14: block_elems = 256; block_bytes = 210; break;
    case 23: block_elems = 256; block_bytes = 136; break;
    case 42: block_elems = 64; block_bytes = 18; break;
    case 16: case 17: case 18: case 19: case 21: case 22: case 29:
        block_elems = 256; block_bytes = (int) iq_row_bytes(ggml_type, 256); break;
    default: throw std::invalid_argument("unsupported native MMVQ GGML type");
    }
    validate_shape(n_in, 1, block_elems);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    const std::size_t row_bytes = std::size_t(n_in / block_elems) * block_bytes;
    if (row_bytes > std::numeric_limits<std::size_t>::max() / std::size_t(n_out)) {
        throw std::length_error("native MMVQ weight byte count overflows size_t");
    }
    return row_bytes * std::size_t(n_out);
}

static int dense_i8_tc_min_t() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_DENSE_I8_TC_MIN_T");
        return (e != nullptr && e[0] != '\0') ? std::max(1, std::atoi(e)) : 9;
    }();
    return v;
}

// The rest of the ROCmFPX family (types 102-111): one warp a row, each lane walking its own blocks
// through the family decoder in strata/kernels/rocmfp4.hpp. Correct for every type; the per-format
// kernels above are the faster specializations.
__global__ void rocmfpx_family_kernel(const uint8_t* __restrict__ w, const Q81Block* __restrict__ x,
                                      float* __restrict__ y, int type, int nb, int bb, int n_out) {
    const int row = blockIdx.x, col = blockIdx.y;
    if (row >= n_out) return;
    const int lane = threadIdx.x;
    const uint8_t* wr = w + (size_t) row * nb * bb;
    const Q81Block* xc = x + (size_t) col * nb;
    float s = 0.0f;
    for (int b = lane; b < nb; b += WARP) s += rocmfpx_block_dot(type, wr + (size_t) b * bb, xc + b);
    s = warp_sum(s);
    if (lane == 0) y[(size_t) col * n_out + row] = s;
}

// The family dot with the type as a compile-time constant: rocmfpx_format's and rocmfpx_code_value's
// switches fold away while the arithmetic and the launch geometry stay the family kernel's.  This is
// the low-risk way to speed up the family's other types (8i15: moving type 104 to small_mmvq with an
// ALU expansion in front of the DP4A was 33% slower, so its geometry, not the switch, is what suits it).
template<int TY>
__device__ __forceinline__ float rocmfpx_block_dot_t(const uint8_t* __restrict__ blk,
                                                     const Q81Block* __restrict__ x) {
    RocmFpxFormat f{};
    rocmfpx_format(TY, f);
    const int8_t* q8 = reinterpret_cast<const int8_t*>(x->qs);
    const float d8 = __half22float2(x->ds).x;
    if (f.scales == 1) {
        int s = 0;
#pragma unroll
        for (int i = 0; i < 32; ++i) s += rocmfpx_code_value(TY, rocmfpx_block_code(blk, f, i)) * (int) q8[i];
        return d8 * rocmfp4_scale(blk[f.qs_bytes]) * (float) s;
    }
    int s0 = 0;
    int s1 = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) s0 += rocmfpx_code_value(TY, rocmfpx_block_code(blk, f, i)) * (int) q8[i];
#pragma unroll
    for (int i = 16; i < 32; ++i) s1 += rocmfpx_code_value(TY, rocmfpx_block_code(blk, f, i)) * (int) q8[i];
    return d8 * (rocmfp4_scale(blk[f.qs_bytes]) * (float) s0 +
                 rocmfp4_scale(blk[f.qs_bytes + 1]) * (float) s1);
}

// Eight 3-bit codes (three bytes) as two int8x4 words: LSB-first, the layout rocmfpx_fp3_unpack8 produces.
// Twelve bits of the 3-bit stream (four codes) -> the four int8 values, precomputed.  The 24-bit group is two of
// these, so a group is two loads instead of ~20 shift/mask/select steps, and a block eight loads against 8 DP4A.
__device__ const uint32_t g_fp3_nib4_tab[4096] = {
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

__device__ __forceinline__ void rocmfpx_fp3_codes8(const uint8_t* b, int& lo, int& hi) {
    // One unaligned 32-bit read instead of three byte loads: the groups sit at 0, 3, 6 and 9 of a 14-byte block, so even
    // the last one reads bytes 9..12 and never leaves the block.
    const uint32_t key = __ldg(reinterpret_cast<const uint32_t*>(b)) & 0xFFFFFFu;   // 24 bits = eight codes
    lo = (int) g_fp3_nib4_tab[key & 0xFFFu];          // codes 0..3
    hi = (int) g_fp3_nib4_tab[(key >> 12) & 0xFFFu];  // codes 4..7
}

// The 3-bit family type's block dot in DP4A form (8 instructions a block instead of 32 scalar steps).
__device__ __forceinline__ float rocmfpx_block_dot_dp4a(const uint8_t* __restrict__ blk,
                                                        const Q81Block* __restrict__ x) {
    const int* q8w = reinterpret_cast<const int*>(x->qs);
    int s0 = 0, s1 = 0;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        int lo, hi;
        rocmfpx_fp3_codes8(blk + 3 * g, lo, hi);
        int& acc = g < 2 ? s0 : s1;
        acc = STRATA_DP4A(lo, q8w[2 * g], acc);
        acc = STRATA_DP4A(hi, q8w[2 * g + 1], acc);
    }
    return __half22float2(x->ds).x * (ue4m3_scale(blk[12]) * (float) s0 + ue4m3_scale(blk[13]) * (float) s1);
}

// Multi-column expert kernel: a verify window hands the GEMV several token positions at once, and the weight block is the
// same for all of them.  Reading it once and doing NCOLS dots removes the NCOLS-fold weight re-read that dispatching each
// column as its own block leaves in.
template <int TY, int NCOLS>
__global__ void rocmfpx_family_rows_mc_kernel(const uint8_t* __restrict__ w, const Q81Block* __restrict__ x,
                                              float* __restrict__ y, int nb, int bb, int n_out) {
    const int lane = threadIdx.x & (WARP - 1);
    const int li = lane & 15, slot = lane >> 4;
    const int r0 = blockIdx.x * 4 + 2 * slot;
    const uint8_t* wr[2];
    wr[0] = (r0 + 0 < n_out) ? w + (size_t) (r0 + 0) * nb * bb : nullptr;
    wr[1] = (r0 + 1 < n_out) ? w + (size_t) (r0 + 1) * nb * bb : nullptr;
    float acc[2][NCOLS] = {};
    for (int b = li; b < nb; b += 16) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (!wr[r]) continue;
            const uint8_t* blk = wr[r] + (size_t) b * bb;
#pragma unroll
            for (int c = 0; c < NCOLS; ++c)
                acc[r][c] += rocmfpx_block_dot_dp4a(blk, x + (size_t) c * nb + b);
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) acc[r][c] += __shfl_down_sync(0xffffffffu, acc[r][c], off, 16);
        }
    if (li == 0) {
#pragma unroll
        for (int r = 0; r < 2; ++r)
            if (wr[r]) {
#pragma unroll
                for (int c = 0; c < NCOLS; ++c) y[(size_t) c * n_out + r0 + r] = acc[r][c];
            }
    }
}

// The PLE shape (n_in = 160, five blocks a row) leaves eleven of sixteen lanes idle in the kernel below, so it gets its own
// form: eight lanes a row and four rows a warp, i.e. five active lanes a row and twenty a warp against five.
template <int TY>
__global__ void rocmfpx_family_nb8_kernel(const uint8_t* __restrict__ w, const Q81Block* __restrict__ x,
                                          float* __restrict__ y, int nb, int bb, int n_out) {
    const int lane = threadIdx.x & (WARP - 1);
    const int li = lane & 7, slot = lane >> 3;            // eight lanes a row, four rows a warp
    const int row = blockIdx.x * 4 + slot;
    const Q81Block* xc = x + (size_t) blockIdx.y * nb;
    float s = 0.0f;
    if (row < n_out) {
        const uint8_t* wr = w + (size_t) row * nb * bb;
        for (int b = li; b < nb; b += 8) s += rocmfpx_block_dot_dp4a(wr + (size_t) b * bb, xc + b);
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off, 8);
    if (li == 0 && row < n_out) y[(size_t) blockIdx.y * n_out + row] = s;
}

// Eight rows a warp: 16 lanes cover the block range and each lane carries FOUR rows, so an activation block is decoded
// once and reused four times (the register blocking the dedicated kernels do; the first version did two rows a lane).
template <int TY>
__global__ void rocmfpx_family_rows_kernel(const uint8_t* __restrict__ w, const Q81Block* __restrict__ x,
                                           float* __restrict__ y, int nb, int bb, int n_out) {
    const int lane = threadIdx.x & (WARP - 1);
    const int li = lane & 15, slot = lane >> 4;          // slot 0: rows r0..r0+3, slot 1: r0+4..r0+7
    const int r0 = blockIdx.x * 8 + 4 * slot;
    const Q81Block* xc = x + (size_t) blockIdx.y * nb;
    const uint8_t* wr[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int r = 0; r < 4; ++r) wr[r] = (r0 + r < n_out) ? w + (size_t) (r0 + r) * nb * bb : nullptr;
    for (int b = li; b < nb; b += 16) {
        const Q81Block* xb = xc + b;
#pragma unroll
        for (int r = 0; r < 4; ++r)
            if (wr[r]) acc[r] += rocmfpx_block_dot_dp4a(wr[r] + (size_t) b * bb, xb);
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) acc[r] += __shfl_down_sync(0xffffffffu, acc[r], off, 16);
    }
    if (li == 0) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
            if (wr[r]) y[(size_t) blockIdx.y * n_out + r0 + r] = acc[r];
    }
}


template<int TY>
__global__ void rocmfpx_family_kernel_t(const uint8_t* __restrict__ w, const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int nb, int bb, int n_out) {
    const int row = blockIdx.x, col = blockIdx.y;
    if (row >= n_out) return;
    const int lane = threadIdx.x;
    const uint8_t* wr = w + (size_t) row * nb * bb;
    const Q81Block* xc = x + (size_t) col * nb;
    float s = 0.0f;
    for (int b = lane; b < nb; b += WARP) s += rocmfpx_block_dot_t<TY>(wr + (size_t) b * bb, xc + b);
    s = warp_sum(s);
    if (lane == 0) y[(size_t) col * n_out + row] = s;
}

void native_rocmfpx_family_mmvq(int type, const void* weights, const void* x_q8_1, float* y,
                                int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    RocmFpxFormat f{};
    if (!rocmfpx_format(type, f)) throw std::invalid_argument("not a ROCmFPX family type");
    const int bb = f.qs_bytes + f.scales, nb = n_in / 32;
    const dim3 grid((unsigned) n_out, (unsigned) ncols);
    // The type as a compile-time constant: the format and codebook switches fold, the geometry does not
    // change.  Unknown types keep the runtime kernel (the family is closed, so this is a safety net).
    const uint8_t* wp = static_cast<const uint8_t*>(weights);
    const Q81Block* xq = static_cast<const Q81Block*>(x_q8_1);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    switch (type) {
    case 102: rocmfpx_family_kernel_t<102><<<grid, WARP, 0, st>>>(wp, xq, y, nb, bb, n_out); break;
    case 103: rocmfpx_family_kernel_t<103><<<grid, WARP, 0, st>>>(wp, xq, y, nb, bb, n_out); break;
    case 104:
        if (ncols >= 2) {
            const dim3 g((n_out + 3) / 4);
            switch (ncols) {
                case 2: rocmfpx_family_rows_mc_kernel<104, 2><<<g, WARP, 0, st>>>(wp, xq, y, nb, bb, n_out); break;
                case 3: rocmfpx_family_rows_mc_kernel<104, 3><<<g, WARP, 0, st>>>(wp, xq, y, nb, bb, n_out); break;
                default: rocmfpx_family_rows_mc_kernel<104, 4><<<g, WARP, 0, st>>>(wp, xq, y, nb, bb, n_out); break;
            }
        } else if (nb <= 8) rocmfpx_family_nb8_kernel<104><<<dim3((n_out + 3) / 4, 1), WARP, 0, st>>>(wp, xq, y, nb, bb, n_out);
        else rocmfpx_family_rows_kernel<104><<<dim3((n_out + 7) / 8, 1), WARP, 0, st>>>(wp, xq, y, nb, bb, n_out);
        break;
    case 107: rocmfpx_family_kernel_t<107><<<grid, WARP, 0, st>>>(wp, xq, y, nb, bb, n_out); break;
    case 108: rocmfpx_family_kernel_t<108><<<grid, WARP, 0, st>>>(wp, xq, y, nb, bb, n_out); break;
    case 109: rocmfpx_family_kernel_t<109><<<grid, WARP, 0, st>>>(wp, xq, y, nb, bb, n_out); break;
    case 110: rocmfpx_family_kernel_t<110><<<grid, WARP, 0, st>>>(wp, xq, y, nb, bb, n_out); break;
    case 111: rocmfpx_family_kernel_t<111><<<grid, WARP, 0, st>>>(wp, xq, y, nb, bb, n_out); break;
    default:
        rocmfpx_family_kernel<<<grid, WARP, 0, st>>>(wp, xq, y, type, nb, bb, n_out); break;
    }
    launch_check();
}

// Type 111's own kernel: the family kernel's warp reduction and output write, with the block
// arithmetic specialised (no runtime `type`, no per-value codebook function call) and FOUR rows a
// launch instead of one.  The decode fires one launch per routed expert per layer - 480 a token at ten
// experts over 48 layers - and each one covers a single row, so the launch and the activation read are
// paid per row; four rows a block quarters both and reuses the q8_1 block four times.
__global__ void q2fpx_mmvq_kernel(const uint8_t* __restrict__ w, const Q81Block* __restrict__ x,
                                  float* __restrict__ y, int nb, int n_out) {
    constexpr int kRowPerBlock = 4;   // rows a launch
    constexpr int kBlockBytes = 10;   // Q2FpxBlock: 8 code bytes + 2 scales
    const int row0 = blockIdx.x * kRowPerBlock, col = blockIdx.y;
    const int lane = threadIdx.x;
    const int* lut = g_q2fpx_lut;   // static, so no per-launch build and no __syncthreads
    const Q81Block* xc = x + (size_t) col * nb;
    float acc[kRowPerBlock] = {};
    for (int b = lane; b < nb; b += WARP) {
        const Q81Block* xb = xc + b;
        for (int r = 0; r < kRowPerBlock; ++r) {
            const int row = row0 + r;
            if (row < n_out) acc[r] += q2fpx_block_dot(w + ((size_t) row * nb + b) * kBlockBytes, xb, lut);
        }
    }
    for (int r = 0; r < kRowPerBlock; ++r) {
        const float s = warp_sum(acc[r]);
        if (lane == 0 && row0 + r < n_out) y[(size_t) col * n_out + row0 + r] = s;
    }
}

// STRATA_Q2FPX_GENERIC=1 routes type 111 back through the family kernel, so the two can be compared on
// the same run without rebuilding.
// The 2-bit expert GEMV over a verify window: the columns share the weight block, so one block reads it once and does
// NCOLS dots (the same fusion that earned +8.5% on the 3-bit side).
template <int TY, int NCOLS>
__global__ void q2fpx_rows_mc_kernel(const Q2FpxBlock* __restrict__ w, const Q81Block* __restrict__ x,
                                     float* __restrict__ y, int nb, int n_out) {
    const int lane = threadIdx.x & (WARP - 1);
    const int li = lane & 15, slot = lane >> 4;
    const int r0 = blockIdx.x * 4 + 2 * slot;
    const Q2FpxBlock* wr[2];
    wr[0] = (r0 + 0 < n_out) ? w + (size_t) (r0 + 0) * nb : nullptr;
    wr[1] = (r0 + 1 < n_out) ? w + (size_t) (r0 + 1) * nb : nullptr;
    float acc[2][NCOLS] = {};
    for (int b = li; b < nb; b += 16) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (!wr[r]) continue;
            const uint8_t* blk = reinterpret_cast<const uint8_t*>(wr[r] + b);
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) acc[r][c] += q2fpx_block_dot(blk, x + (size_t) c * nb + b, g_q2fpx_lut);
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int c = 0; c < NCOLS; ++c)
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) acc[r][c] += __shfl_down_sync(0xffffffffu, acc[r][c], off, 16);
    if (li == 0) {
#pragma unroll
        for (int r = 0; r < 2; ++r)
            if (wr[r]) {
#pragma unroll
                for (int c = 0; c < NCOLS; ++c) y[(size_t) c * n_out + r0 + r] = acc[r][c];
            }
    }
}

void native_q2_0_rocmfpx_mmvq(const void* weights, const void* x_q8_1, float* y,
                              int n_in, int n_out, int ncols, void* stream) {
    // An expert row (n_in 640) over a verify window: the columns share the weight block, so one block reads it once.
    if (n_in <= 1024 && ncols >= 2 && n_in % 32 == 0) {
        const int nb = n_in / 32;
        const dim3 g((n_out + 3) / 4);
        const auto* wp = static_cast<const Q2FpxBlock*>(weights);
        const auto* xp = static_cast<const Q81Block*>(x_q8_1);
        const auto st = static_cast<cudaStream_t>(stream);
        switch (ncols) {
            case 2: q2fpx_rows_mc_kernel<111, 2><<<g, WARP, 0, st>>>(wp, xp, y, nb, n_out); break;
            case 3: q2fpx_rows_mc_kernel<111, 3><<<g, WARP, 0, st>>>(wp, xp, y, nb, n_out); break;
            default: q2fpx_rows_mc_kernel<111, 4><<<g, WARP, 0, st>>>(wp, xp, y, nb, n_out); break;
        }
        launch_check();
        return;
    }
    static const bool generic = [] {
        const char* v = std::getenv("STRATA_Q2FPX_GENERIC");
        return v != nullptr && v[0] == '1';
    }();
    if (generic) {
        native_rocmfpx_family_mmvq(111, weights, x_q8_1, y, n_in, n_out, ncols, stream);
        return;
    }
    validate_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    small_mmvq<Q2FpxBlock, 2>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

// STRATA_MMVQ_TIMING=1: per-type decode GEMV time and call count, so the split between the dense GEMMs and the expert
// types can be seen instead of guessed.  One event pair per call, read at exit; the events are on the stream the call
// already runs on, and the read happens after a sync that the engine would do anyway at shutdown.
namespace {
struct MmvqTiming {
    static constexpr int kSlots = 9;
    const char* name[kSlots] = {"other", "Q2_0_ROCMFPX(111)", "Q3_0_ROCMFPX(104)",
                                "iq/mmq fast types", "Q8_0", "IQ4_NL", "k_large", "ple", "x"};
    double ms[kSlots] = {};
    long calls[kSlots] = {};
    double bytes[kSlots] = {};
    bool on = false;
    MmvqTiming() {
        const char* v = std::getenv("STRATA_MMVQ_TIMING");
        on = v != nullptr && v[0] == '1';
        if (on) std::atexit([] { MmvqTiming& t = inst(); t.dump(); });
    }
    static MmvqTiming& inst() { static MmvqTiming t; return t; }
    int slot(int ty, int n_in) const {
        if (ty == 111) return 1;
        if (ty == 104) return n_in <= 256 ? 7 : 2;      // the PLE gathers n_in = 160
        if (ty == 8) return 4;
        if (ty == 20) return 5;
        if (ty == 42 || ty == 17 || ty == 16 || ty == 18 || ty == 23) return 3;
        return 0;
    }
    void dump() {
        double total = 0;
        for (int i = 0; i < kSlots; ++i) total += ms[i];
        std::fprintf(stderr, "\nstrata mmvq timing (%.1f ms total):\n", total);
        for (int i = 0; i < kSlots; ++i)
            if (calls[i]) std::fprintf(stderr, "  %-20s %8ld calls  %9.2f ms  %5.1f%%  %7.1f GB/s\n", name[i], calls[i], ms[i],
                                       total > 0 ? 100.0 * ms[i] / total : 0.0, ms[i] > 0 ? bytes[i] / (ms[i] * 1e6) : 0.0);
    }
};
}  // namespace


void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                 int n_in, int n_out, int ncols, void* stream) {
    // Clean-room MIT coalesced INT8 Tensor Core path (sm_80+: RTX 3090 & RTX 5090):
    // Evaluates T >= min_t (default 3; STRATA_DENSE_I8_TC=0 disables; STRATA_DENSE_I8_TC_MIN_T overrides)
    // up to T=16 in a single coalesced smem-staged weight pass using mma.m16n8k32/k16.
    if (n_out >= 256 && ncols >= dense_i8_tc_min_t() && ncols <= 64 &&
        dense_i8_tc_type_ok(ggml_type) && dense_i8_tc_decode_enabled()) {
        if (dense_i8_tc_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream)) {
            strata::dispatch::kernel(strata::dispatch::kDense, 30, ggml_type, n_in, n_out, ncols);
            return;
        }
    }
    // more columns than one launch takes: ceil(ncols / MAX_NCOLS) passes over the same weights.  Every column of a
    // multi-column pass is bitwise the single-column result (bench/micro/native_mmvq_multi.cpp), so the split changes no
    // arithmetic.  Column j starts at activation block j * (n_in / Q8K) and writes y + j * n_out.  (Never reached by a
    // window of up to 16 rows in a wide build, nor of up to 8 in a narrow one: a guard for a caller that asks for more.)
    if (ncols > MAX_NCOLS) {
        const std::size_t col_blocks = std::size_t(n_in / Q8K);
        for (int j = 0; j < ncols; j += MAX_NCOLS) {
            const int nj = (ncols - j < MAX_NCOLS) ? (ncols - j) : MAX_NCOLS;
            native_mmvq(ggml_type, weights, static_cast<const Q81Block*>(x_q8_1) + std::size_t(j) * col_blocks,
                        y + std::size_t(j) * std::size_t(n_out), n_in, n_out, nj, stream);
        }
        return;
    }
    strata::dispatch::kernel(strata::dispatch::kDense, 0, ggml_type, n_in, n_out, ncols);   // BW-MEASURE: the multi-column MMVQ kernels
    switch (ggml_type) {
    case 2: native_q4_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 6: native_q5_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 7: iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 8: native_q8_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 20: native_iq4_nl_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 11: native_q3_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 12: native_q4_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 13: native_q5_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 14: native_q6_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 23: native_iq4_xs_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 42: native_q2_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 21:
        if (rdna_kq_mmvq(21, weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); break; }
        iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 100: native_rocmfp4_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 101: native_rocmfp4_fast_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 102: case 103: case 104: case 107: case 108: case 109: case 110:
        native_rocmfpx_family_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 111:
        native_q2_0_rocmfpx_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 16: case 17: case 18: case 19: case 22: case 29:

        iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    default: throw std::invalid_argument("unsupported native MMVQ GGML type");
    }
}

#if !defined(__HIPCC__)
std::size_t native_q8_1_il_bytes(int n_in, int ncols) {
    validate_shape(n_in, ncols, Q8K, STRATA_VERIFY_MAX_T);
    return std::size_t(n_in / Q8K) * std::size_t(native_q8_1_il_cp(ncols)) * (16 * sizeof(int) + sizeof(float));
}

void native_quantize_q8_1_il(const float* x, void* x_q8_1, void* x_il, int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols);
    if (ncols < 2 || ncols > 4) throw std::invalid_argument("native_quantize_q8_1_il requires 2 <= ncols <= 4");
    validate_pointer(x);
    validate_pointer(x_q8_1);
    validate_pointer(x_il);
    validate_stream(stream);
    const int cp = native_q8_1_il_cp(ncols);
    const Q81IlParts parts = q8_1_il_parts(x_il, n_in, ncols);
    const int n_total = n_in * ncols;
    native_quantize_q8_1_il_kernel<<<unsigned((n_total + QUANT_THREADS - 1) / QUANT_THREADS), QUANT_THREADS, 0,
                                     static_cast<cudaStream_t>(stream)>>>(
        x, static_cast<Q81Block*>(x_q8_1), const_cast<int*>(parts.bm), const_cast<int*>(parts.pm),
        const_cast<float*>(parts.d), n_in, n_total, cp);
    launch_check();
}

void native_q8_1_interleave(const void* x_q8_1, void* x_il, int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols);
    if (ncols < 2 || ncols > 8) throw std::invalid_argument("native_q8_1_interleave requires 2 <= ncols <= 8");
    validate_pointer(x_q8_1);
    validate_pointer(x_il);
    validate_stream(stream);
    const int nb = n_in / Q8K, cp = native_q8_1_il_cp(ncols);
    const Q81IlParts parts = q8_1_il_parts(x_il, n_in, ncols);
    const int n_total = nb * 8 * ncols;
    native_q8_1_interleave_kernel<<<unsigned((n_total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const Q81Block*>(x_q8_1), const_cast<int*>(parts.bm), const_cast<int*>(parts.pm),
        const_cast<float*>(parts.d), nb, n_total, cp);
    launch_check();
}

namespace {
// Rows a warp at 2-4 columns ([ncols - 2]) by the matrix's row count, in classes: below 2048 (the keys' 512), 4096 (the
// output projections' 2560), 8192 (the gate projection's 6144), 12288 (qkv's 10240), and more (the queries' 12288, the
// head's 248K); 0: native_mmvq's kernels. The fork tuned its table on an RTX 3090. This one is read off
// mmvq_il_parity --bench on an RTX 3060 (sm_86) and an RTX 5070 (sm_120) together: per cell the rows count (1/2/4) whose
// worse card still takes at least 3% off native_mmvq's time, else 0; classes without a measured shape take their
// neighbour's value. Every choice is bitwise the same output, so the table is only speed.
struct IlRows { int type; uint8_t r[3][5]; };
constexpr IlRows kIlRowsShared[] = {   // sm_86 + sm_120, and the fallback for every other sm_80+ card
    {23, {{0, 0, 0, 0, 0}, {0, 0, 2, 4, 4}, {0, 1, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 0, 1, 1, 1}, {0, 1, 1, 1, 1}, {0, 1, 1, 1, 1}}},   // Q4_K
    {13, {{0, 0, 1, 1, 1}, {0, 4, 1, 1, 1}, {0, 1, 1, 1, 2}}},   // Q5_K
    {14, {{0, 0, 1, 1, 0}, {0, 0, 1, 1, 2}, {0, 0, 1, 1, 1}}},   // Q6_K
};
// Per-architecture tables (P10).  A card whose compute capability (major * 10 + minor) is listed here uses its own table;
// every other sm_80+ card uses kIlRowsShared.  sm_89 (Ada) has an opt-in table (kIlRows_89, below; STRATA_MMVQ_IL_89=1).  To add one, run
// `mmvq_il_parity --bench --emit-table` on the card (docs/MMVQ_IL_TABLE.md), paste the printed block as a
// `constexpr IlRows kIlRows_<cc>[]` and add {<cc>, kIlRows_<cc>, sizeof(kIlRows_<cc>) / sizeof(IlRows)} below.  Each choice
// is bitwise the same output, so a table is only speed.  Without a rebuild: STRATA_MMVQ_IL_ROWS (see il_env_rows).
// Volta (sm_70): read off mmvq_il_parity --bench on a V100-SXM2-32GB (two runs, mean) and re-verified on a
// V100-SXM2-16GB (200W/1020MHz, two runs agree; Q3_K added), the same 3% rule. Bitwise equal to native_mmvq.
constexpr IlRows kIlRows_70[] = {
    {23, {{0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 4, 2, 2, 2}}},   // IQ4_XS
    {12, {{0, 2, 4, 4, 4}, {0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}}},   // Q4_K
    {13, {{0, 2, 2, 4, 2}, {0, 2, 2, 2, 2}, {0, 1, 1, 2, 2}}},   // Q5_K
    {14, {{0, 1, 1, 1, 2}, {0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}}},   // Q6_K
    {11, {{0, 1, 2, 2, 2}, {0, 1, 2, 2, 2}, {0, 1, 1, 2, 2}}},   // Q3_K
};
// Pascal (sm_60), read off mmvq_il_parity --bench --emit-table on a Tesla P100-PCIE-16GB (three runs, identical
// tables), the same 3% rule.  Pascal has no dp4a (strata_dp4a: four vmad), so the kernels are compute-bound and more rows a
// warp (weights and activations reused across rows) win 15-35% on the large shapes.  Bitwise equal to native_mmvq.
constexpr IlRows kIlRows_60[] = {
    {23, {{0, 4, 4, 4, 4}, {2, 4, 2, 4, 4}, {1, 1, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 4, 4, 4, 4}, {0, 2, 2, 2, 2}, {0, 0, 0, 4, 4}}},   // Q4_K
    {13, {{0, 2, 2, 2, 2}, {0, 4, 2, 2, 4}, {0, 2, 2, 2, 2}}},   // Q5_K
    {14, {{0, 2, 2, 2, 4}, {0, 0, 0, 4, 4}, {0, 0, 0, 4, 4}}},   // Q6_K
};
// Pascal with dp4a (sm_61), read off mmvq_il_parity --bench --emit-table on a Tesla P40 (three runs: a cell is non-zero
// only where every run picked a rows count that takes at least 3% off native_mmvq's time; where the runs disagreed on
// the count, the one that won twice).  E.g. IQ4_XS 2560x10240 at 2 columns 112 -> 65 us, Q6_K 12288x2560 at 4
// columns 189 -> 127 us, the Q5_K head at 3 columns 2545 -> 1766 us.  Bitwise equal to native_mmvq.
constexpr IlRows kIlRows_61[] = {
    {23, {{2, 4, 4, 4, 4}, {4, 4, 4, 4, 4}, {2, 2, 2, 2, 2}}},   // IQ4_XS
    {12, {{2, 0, 4, 4, 4}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}}},   // Q4_K
    {13, {{2, 0, 4, 4, 4}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}}},   // Q5_K
    {14, {{0, 0, 2, 2, 2}, {0, 4, 4, 4, 4}, {2, 4, 2, 2, 2}}},   // Q6_K
    {11, {{2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {1, 1, 1, 1, 1}}},   // Q3_K
};
// RTX 30-series (sm_86), 143-dense: read off mmvq_il_parity --bench --emit-table on an RTX A4000 with the engine's real
// shapes (the output projections have 6144 inputs, not 4096), per cell the rows count whose worst measured shape is under
// 0.97 of native_mmvq's time. The four older rows are the shared table's; Q3_K (the Q2_0 pack's main dense type) is new.
constexpr IlRows kIlRows_86[] = {
    {23, {{0, 0, 0, 0, 0}, {0, 0, 2, 4, 4}, {0, 1, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 0, 1, 1, 1}, {0, 1, 1, 1, 1}, {0, 1, 1, 1, 1}}},   // Q4_K
    {13, {{0, 0, 1, 1, 1}, {0, 4, 1, 1, 1}, {0, 1, 1, 1, 2}}},   // Q5_K
    {14, {{0, 0, 1, 1, 0}, {0, 0, 1, 1, 2}, {0, 0, 1, 1, 1}}},   // Q6_K
    {11, {{1, 2, 2, 2, 2}, {1, 1, 1, 2, 2}, {1, 1, 1, 1, 1}}},   // Q3_K (two runs; 2560x10240 at 4 columns 120 -> 70 us)
};
// RTX PRO 5000 Blackwell (sm_120), 147-verify: read off mmvq_il_parity --bench --emit-table with the engine's shapes, the
// same 3% rule; it takes the interleaved kernels in more cells than the shared table (e.g. the Q5_K head at 2 columns
// 507 -> 367 us, IQ4_XS 2560x10240 at 3 columns 20.7 -> 14.9 us).  Bitwise equal to native_mmvq.
constexpr IlRows kIlRows_120[] = {
    {23, {{0, 1, 2, 2, 2}, {0, 4, 4, 4, 4}, {0, 2, 2, 4, 2}}},   // IQ4_XS
    {12, {{0, 0, 2, 1, 1}, {0, 2, 4, 2, 2}, {0, 2, 2, 2, 2}}},   // Q4_K
    {13, {{0, 1, 2, 1, 1}, {0, 1, 4, 2, 4}, {0, 1, 2, 1, 2}}},   // Q5_K
    {14, {{0, 0, 2, 1, 1}, {0, 0, 4, 2, 4}, {0, 2, 2, 2, 2}}},   // Q6_K
    {11, {{0, 1, 2, 2, 2}, {0, 2, 4, 2, 2}, {0, 2, 2, 2, 2}}},   // Q3_K
};
// Ada (sm_89): the cells where two cards agree.  mmvq_il_parity --bench --emit-table was run on an RTX 4070 (46 SMs,
// #3453) and on an RTX 4080 (48 SMs, same issue); a cell is kept only where both runs give the same rows count, else 0
// (the plain kernel), so a card that disagrees never gets a split it did not measure.  The 5-8 column table of that
// issue is not taken: the 4080 reproduced the 2-4 column table byte for byte in four runs, and the 5-8 column table
// changed in 10-14 of 20 entries between runs.  Bitwise equal to native_mmvq, so the table is only speed.
// mmvq_il_parity's check_tables rebuilds the table from the two source runs and compares.
constexpr IlRows kIlRows_89[] = {
    {23, {{0, 0, 0, 0, 0}, {0, 0, 1, 1, 1}, {0, 0, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 0, 1, 1, 1}, {0, 0, 1, 1, 1}, {0, 0, 1, 1, 1}}},   // Q4_K
    {13, {{0, 0, 1, 1, 0}, {0, 0, 1, 1, 0}, {0, 0, 1, 0, 0}}},   // Q5_K
    {14, {{0, 0, 0, 0, 0}, {0, 0, 1, 0, 0}, {0, 0, 0, 1, 1}}},   // Q6_K
    {11, {{0, 0, 1, 0, 1}, {0, 1, 1, 1, 1}, {0, 1, 1, 1, 1}}},   // Q3_K
};
// sm_80: read off mmvq_il_parity --bench --emit-table on a CMP 170HX (GA100, 70 SMs, HBM2e 1.5 TB/s), the same 3% rule;
// bitwise equal to native_mmvq (the tool checks every case).
constexpr IlRows kIlRows_80[] = {
    {23, {{0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 2, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 0, 4, 4, 4}, {0, 0, 2, 2, 2}, {0, 0, 2, 2, 2}}},   // Q4_K
    {13, {{0, 0, 2, 2, 4}, {0, 0, 2, 2, 2}, {0, 0, 2, 2, 2}}},   // Q5_K
    {14, {{0, 0, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 2, 4, 2, 2}}},   // Q6_K
    {11, {{1, 2, 2, 2, 2}, {1, 1, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q3_K
};
// sm_80 P1/P2: the hoisted-load / exact-integer kernel variant and its rows a warp per cell, pf << 4 | rows
// (0x32 = variant 3 at 2 rows a warp; 0 = today's kernel with kIlRows_80), read off mmvq_il_parity --bench --emit-table
// --pf 0,3,4 on the CMP 170HX with the same 3% rule against native_mmvq; STRATA_MMVQ_IL_PF=1 takes it.  Every variant is
// bitwise native_mmvq (the tool checks every case, T 1-8, rows 1/2/4, each variant).
struct IlPf { int type; uint8_t v[3][5]; };
struct IlPf58 { int type; uint8_t v[4][5]; };
// Only Q6_K: the same variants are bitwise and measured for Q4_K / Q5_K / IQ4_XS too, but there they tie today's kernel
// within the run-to-run noise (their emitted cells flip between 0 and a variant), so those types keep kIlRows_80.
constexpr IlPf kIlPf_80[] = {
    {14, {{0x31, 0x42, 0x32, 0x42, 0x42}, {0x31, 0x41, 0x32, 0x32, 0x41}, {0x31, 0x41, 0x32, 0x32, 0x32}}},   // Q6_K
};
constexpr IlPf58 kIlPf58_80[] = {   // (rows 4 runs as 2 at 5+ columns, so the emitted 0x34 cells are written 0x32)
    {14, {{0x31, 0x42, 0x32, 0x32, 0x32}, {0x31, 0x31, 0x32, 0x32, 0x32}, {0x31, 0x31, 0x02, 0x32, 0x02}, {0x31, 0x31, 0x31, 0x31, 0x31}}},   // Q6_K
};
// Volta (sm_70): V100-SXM2-16GB (200W/1020MHz), mmvq_il_parity --bench --emit-table --pf 0,3,4; cells take pf3/pf4 where
// it beats both native_mmvq and pf0, else pf0 (0x02). Opt-in via STRATA_MMVQ_IL_PF=1 (+ STRATA_SM70_TABLE=1).
constexpr IlPf kIlPf_70[] = {
    {14, {{0x31, 0x32, 0x32, 0x32, 0x32}, {0x31, 0x31, 0x02, 0x02, 0x02}, {0x31, 0x32, 0x41, 0x41, 0x41}}},   // Q6_K
};
constexpr IlPf58 kIlPf58_70[] = {
    {14, {{0x31, 0x32, 0x02, 0x02, 0x02}, {0x31, 0x32, 0x02, 0x02, 0x02}, {0x00, 0x02, 0x02, 0x02, 0x02}, {0x31, 0x31, 0x31, 0x02, 0x02}}},   // Q6_K
};
// sm_120 (80+ SMs, il_cc == 1201): Q6_K cls=1 (n_out 2048..3999) at T=4..8 only.
// T=4..6 take PF=3 at 1 row/warp (0x31, zero stack spill and 512 CTAs for n_out=2048), T=7 keeps R=2 PF=0 (0x00),
// and T=8 takes R=1 PF=0 (0x01, zero stack spill). T=1..3, other n_out classes, and other types keep kIlRows_120.
constexpr IlPf kIlPf_120[] = {
    {14, {{0x00, 0x00, 0x00, 0x00, 0x00}, {0x00, 0x00, 0x00, 0x00, 0x00}, {0x00, 0x31, 0x00, 0x00, 0x00}}},   // Q6_K
};
constexpr IlPf58 kIlPf58_120[] = {
    {14, {{0x00, 0x31, 0x00, 0x00, 0x00}, {0x00, 0x31, 0x00, 0x00, 0x00}, {0x00, 0x00, 0x00, 0x00, 0x00}, {0x00, 0x01, 0x00, 0x00, 0x00}}},   // Q6_K
};
// Turing (sm_75): read off mmvq_il_parity --bench --emit-table on an RTX 2080 Ti 22 GB (SM 1650 MHz), the same 3% rule.
// The plain multi-column kernels are bound by dp4a throughput on Turing from 2 columns on (IQ4_XS 2560x10240 at 4
// columns 81.1 -> 37.4 us, the Q5_K head 1671 -> 1045 us); bitwise equal to native_mmvq.  No one-column table here:
// the engine's dedicated single-column kernels (native_q3_k_mmvq) sum in another order, and the gain was 0.5%.
constexpr IlRows kIlRows_75[] = {
    {23, {{2, 2, 2, 2, 2}, {2, 2, 4, 2, 4}, {2, 2, 2, 2, 2}}},   // IQ4_XS
    {12, {{0, 4, 2, 4, 4}, {1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q4_K
    {13, {{0, 4, 2, 2, 4}, {1, 4, 2, 2, 2}, {1, 1, 2, 2, 2}}},   // Q5_K
    {14, {{0, 0, 1, 2, 1}, {0, 2, 2, 4, 4}, {0, 4, 4, 4, 4}}},   // Q6_K
    {11, {{1, 2, 4, 4, 4}, {1, 2, 4, 4, 4}, {1, 2, 2, 2, 2}}},   // Q3_K
};
// 147-verify: 5-8 columns (a verify window of 5+ rows) by n_out class, per architecture; 0 = native_mmvq's kernels.  Every
// choice is bitwise native_mmvq's output (mmvq_il_parity, T 1-8), so a table is only speed.  Measured on an RTX PRO 5000
// Blackwell (sm_120) with mmvq_il_parity --bench --emit-table; other cards have no table yet and keep native_mmvq's
// kernels at 5+ columns.  STRATA_MMVQ_IL_WIDE=0 turns the 5-8 column path off.
struct IlRows58 { int type; uint8_t r[4][5]; };
constexpr IlRows58 kIlRows58_120[] = {   // 4 = 2 rows a warp here (launch_il_rows)
    {23, {{0, 4, 4, 4, 4}, {0, 4, 2, 4, 2}, {0, 4, 2, 4, 2}, {0, 4, 2, 2, 2}}},   // IQ4_XS
    {12, {{0, 2, 4, 4, 4}, {0, 4, 4, 4, 4}, {0, 2, 2, 2, 2}, {0, 4, 2, 4, 4}}},   // Q4_K
    {13, {{0, 2, 2, 2, 4}, {0, 4, 2, 4, 2}, {0, 2, 4, 2, 2}, {0, 2, 4, 2, 2}}},   // Q5_K
    {14, {{0, 2, 4, 4, 4}, {0, 4, 2, 4, 2}, {0, 2, 4, 2, 2}, {0, 4, 4, 4, 2}}},   // Q6_K
    {11, {{0, 2, 4, 2, 4}, {0, 2, 2, 4, 4}, {0, 2, 2, 2, 4}, {0, 4, 2, 2, 2}}},   // Q3_K
};
constexpr IlRows58 kIlRows58_80[] = {   // CMP 170HX, as kIlRows_80
    {23, {{0, 4, 4, 2, 2}, {0, 2, 4, 4, 4}, {0, 2, 4, 1, 1}, {1, 4, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 0, 4, 2, 2}, {0, 2, 4, 2, 2}, {0, 2, 4, 4, 4}, {0, 2, 2, 4, 4}}},   // Q4_K
    {13, {{0, 0, 4, 2, 2}, {0, 4, 2, 2, 2}, {0, 4, 4, 2, 4}, {0, 2, 4, 4, 2}}},   // Q5_K
    {14, {{0, 0, 4, 2, 4}, {0, 0, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 0, 4, 2, 4}}},   // Q6_K
    {11, {{0, 0, 4, 2, 4}, {0, 0, 4, 1, 4}, {0, 0, 1, 1, 1}, {1, 1, 1, 1, 1}}},   // Q3_K
};
constexpr IlRows58 kIlRows58_70[] = {   // V100-SXM2-16GB (200W/1020MHz, two runs agree; rows 4 runs as 2 at 5+ cols)
    {23, {{0, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // IQ4_XS
    {12, {{0, 1, 2, 2, 2}, {0, 2, 2, 2, 2}, {1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q4_K
    {13, {{0, 1, 2, 2, 2}, {0, 2, 2, 2, 2}, {1, 2, 2, 2, 2}, {0, 2, 2, 2, 2}}},   // Q5_K
    {14, {{0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}}},   // Q6_K
    {11, {{0, 1, 2, 1, 1}, {1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}, {1, 2, 1, 1, 1}}},   // Q3_K
};
struct Il58Arch { int cc; const IlRows58* t; size_t n; };
constexpr Il58Arch kIl58Arch[] = {
    {70, kIlRows58_70, sizeof(kIlRows58_70) / sizeof(IlRows58)},
    {80, kIlRows58_80, sizeof(kIlRows58_80) / sizeof(IlRows58)},
    {120, kIlRows58_120, sizeof(kIlRows58_120) / sizeof(IlRows58)},
    {1201, kIlRows58_120, sizeof(kIlRows58_120) / sizeof(IlRows58)},   // a 12.0 card with 80+ SMs (il_cc)
};
// One column: rows a warp by n_out class, 0 = native_mmvq's single-column kernels (STRATA_MMVQ_IL_T1=0 turns this off).
struct Il1Rows { int type; uint8_t r[5]; };
constexpr Il1Rows kIl1Rows_86[] = {
    {11, {0, 1, 1, 1, 1}},   // Q3_K: 2560x10240 60 -> 43 us, 6144x2560 30 -> 26 us on the A4000
};
// Ada (sm_89): the RTX 4070 and the RTX 4080 runs gave the same one-column row (only Q3_K takes the interleaved kernel)
constexpr Il1Rows kIl1Rows_89[] = {
    {11, {0, 0, 1, 1, 1}},   // Q3_K
};
// Tesla P40 (sm_61), the same three runs: IQ4_XS 2560x10240 102 -> 58 us, the Q5_K head 1754 -> 1507 us
constexpr Il1Rows kIl1Rows_61[] = {
    {23, {2, 2, 4, 4, 4}},   // IQ4_XS
    {13, {0, 0, 0, 2, 2}},   // Q5_K
    {11, {0, 0, 2, 2, 2}},   // Q3_K
};
constexpr Il1Rows kIl1Rows_80[] = {   // CMP 170HX, as kIlRows_80
    {23, {0, 0, 1, 4, 1}},   // IQ4_XS
    {12, {0, 0, 2, 2, 2}},   // Q4_K
    {13, {0, 0, 0, 4, 1}},   // Q5_K
    {11, {0, 0, 2, 2, 2}},   // Q3_K
};
constexpr Il1Rows kIl1Rows_70[] = {   // V100-SXM2-16GB (200W/1020MHz, two runs agree)
    {23, {1, 0, 4, 1, 1}},   // IQ4_XS
    {12, {0, 0, 4, 2, 2}},   // Q4_K
    {13, {0, 0, 4, 4, 4}},   // Q5_K
    {11, {0, 2, 2, 2, 2}},   // Q3_K
};
struct Il1Arch { int cc; const Il1Rows* t; size_t n; };
constexpr Il1Arch kIl1Arch[] = {
    {70, kIl1Rows_70, sizeof(kIl1Rows_70) / sizeof(Il1Rows)},
    {80, kIl1Rows_80, sizeof(kIl1Rows_80) / sizeof(Il1Rows)},
    {61, kIl1Rows_61, sizeof(kIl1Rows_61) / sizeof(Il1Rows)},
    {86, kIl1Rows_86, sizeof(kIl1Rows_86) / sizeof(Il1Rows)},
    {89, kIl1Rows_89, sizeof(kIl1Rows_89) / sizeof(Il1Rows)},   // Ada: the RTX 4070 and 4080 agree
};
bool il_env_on(const char* name) {
    const char* v = std::getenv(name);
    return v == nullptr || v[0] != '0';
}
bool il_t1_on() { static const bool on = il_env_on("STRATA_MMVQ_IL_T1"); return on; }
bool il_q3k_on() { static const bool on = il_env_on("STRATA_MMVQ_IL_Q3K"); return on; }
// #3453: sm_89's own tables (kIlRows_89 / kIl1Rows_89) are ON by default on compute capability 8.9 only (owner decision, 0.2.7; no sm_89 card
// has run mmvq_il_parity or an end-to-end A/B for us, the reporter tests and reports back).  STRATA_MMVQ_IL_89=0 gives an Ada card what it
// answered before (the shared table, no one-column row) and so does STRATA_DEFAULTS=026; STRATA_MMVQ_IL_89=1 wins over that master switch
// (sm120_series.hpp mmvq_il_89_resolve).  Cached once; the lookup runs on the host once a launch.
bool il_89_opt_in() {
    static const bool on = strata::mmvq_il_89_resolve(std::getenv("STRATA_MMVQ_IL_89"), false, 89, strata::qwen_defaults_026());
    return on;
}
struct IlArch { int cc; const IlRows* t; size_t n; };
constexpr IlArch kIlArch[] = {
    {60, kIlRows_60, sizeof(kIlRows_60) / sizeof(IlRows)},   // Pascal GP100: measured on a Tesla P100
    {61, kIlRows_61, sizeof(kIlRows_61) / sizeof(IlRows)},   // Pascal with dp4a: measured on a Tesla P40
    {75, kIlRows_75, sizeof(kIlRows_75) / sizeof(IlRows)},   // Turing: measured on an RTX 2080 Ti
    {70, kIlRows_70, sizeof(kIlRows_70) / sizeof(IlRows)},   // Volta: PR 1401, measured on a V100-SXM2
    {80, kIlRows_80, sizeof(kIlRows_80) / sizeof(IlRows)},   // sm_80: measured on a CMP 170HX
    {86, kIlRows_86, sizeof(kIlRows_86) / sizeof(IlRows)},   // 143-dense: RTX A4000 with the real shapes (Q3_K added)
    {89, kIlRows_89, sizeof(kIlRows_89) / sizeof(IlRows)},   // Ada: the cells where an RTX 4070 and an RTX 4080 agree
    // 147-verify: RTX PRO 5000 Blackwell (110 SMs).  Only 12.0 cards with 80+ SMs (il_cc's 1201) take it: the shared table
    // was measured on an RTX 5070 (48 SMs) and stays that card's
    {1201, kIlRows_120, sizeof(kIlRows_120) / sizeof(IlRows)},
};
// STRATA_MMVQ_IL_ROWS="type:ncols:r0,r1,r2,r3,r4;..." overrides single rows of the table for every card (type = ggml
// type 23/12/13/14, ncols 2-4, r* = rows a warp 0/1/2/4 for the five n_out classes).  Parsed once.
struct IlEnvRow { int type, ncols; uint8_t r[5]; };
const std::vector<IlEnvRow>& il_env_rows() {
    static const std::vector<IlEnvRow> v = [] {
        std::vector<IlEnvRow> out;
        const char* e = std::getenv("STRATA_MMVQ_IL_ROWS");
        if (!e) return out;
        std::string str(e);
        size_t pos = 0;
        while (pos < str.size()) {
            size_t end = str.find(';', pos);
            if (end == std::string::npos) end = str.size();
            int t = 0, n = 0, r[5] = {0, 0, 0, 0, 0}, used = 0;
            if (std::sscanf(str.substr(pos, end - pos).c_str(), "%d:%d:%d,%d,%d,%d,%d%n", &t, &n, &r[0], &r[1], &r[2], &r[3],
                            &r[4], &used) >= 7 && n >= 1 && n <= 4) {
                IlEnvRow x{t, n, {}};
                bool ok = true;
                for (int i = 0; i < 5; ++i) { ok = ok && (r[i] == 0 || r[i] == 1 || r[i] == 2 || r[i] == 4); x.r[i] = (uint8_t) r[i]; }
                if (ok) out.push_back(x);
                else std::fprintf(stderr, "strata: STRATA_MMVQ_IL_ROWS: rows must be 0/1/2/4 - entry ignored\n");
            } else {
                std::fprintf(stderr, "strata: STRATA_MMVQ_IL_ROWS: cannot read '%s' (type:ncols:r0,r1,r2,r3,r4) - ignored\n",
                             str.substr(pos, end - pos).c_str());
            }
            pos = end + 1;
        }
        return out;
    }();
    return v;
}
}  // namespace
// The rows a warp for a card of compute capability `cc` (major * 10 + minor); 0: native_mmvq's kernels.  Pure, so a test
// can check every architecture's table without that card.
int native_mmvq_il_rows_for(int cc, int type, int ncols, int n_out) {
    if (ncols < 1 || ncols > 8) return 0;
    const int cls = n_out < 2048 ? 0 : n_out < 4096 ? 1 : n_out < 8192 ? 2 : n_out < 12288 ? 3 : 4;
    if (ncols > 4) {   // 147-verify: 5..8 columns, only where a card measured its table
        static const bool wide = il_env_on("STRATA_MMVQ_IL_WIDE");
        if (!wide) return 0;
        if (type == 11 && !il_q3k_on()) return 0;
        for (const Il58Arch& a : kIl58Arch)
            if (a.cc == cc)
                for (size_t i = 0; i < a.n; ++i)
                    if (a.t[i].type == type) return a.t[i].r[ncols - 5][cls];
        return 0;
    }
    for (const IlEnvRow& e : il_env_rows())
        if (e.type == type && e.ncols == ncols) return e.r[cls];
    if (ncols == 1) {   // 143-dense: one column (the plain q8_1 blocks, no interleaved copy); STRATA_MMVQ_IL_T1=0 turns it off
        if (!il_t1_on()) return 0;
        for (const Il1Arch& a : kIl1Arch)
            if (a.cc == cc && (cc != 89 || il_89_opt_in()))
                for (size_t i = 0; i < a.n; ++i)
                    if (a.t[i].type == type) return a.t[i].r[cls];
        return 0;
    }
    if (type == 11 && !il_q3k_on()) return 0;   // STRATA_MMVQ_IL_Q3K=0: Q3_K keeps native_mmvq's kernels
    const IlRows* t = kIlRowsShared;
    size_t n = sizeof(kIlRowsShared) / sizeof(IlRows);
    static const bool own120 = il_env_on("STRATA_MMVQ_IL_120");   // 147-verify: =0 gives a big 12.0 card the shared table again
    for (const IlArch& a : kIlArch)
        if (a.cc == cc && a.t != nullptr && (cc != 1201 || own120) && (cc != 89 || il_89_opt_in())) { t = a.t; n = a.n; }
    for (size_t i = 0; i < n; ++i)
        if (t[i].type == type) return t[i].r[ncols - 2][cls];
    return 0;
}
namespace {
int il_cc() {
    static int cc[16] = {};   // by device ordinal, 0 unknown
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 0;
    if (cc[dev] == 0) {
        int maj = 0, mnr = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) { cudaGetLastError(); return 0; }
        cc[dev] = maj * 10 + mnr;
        // 147-verify: a 12.0 card with 80+ SMs (RTX PRO 5000 / 6000, RTX 5080 / 5090) answers 1201, its own table's key;
        // a smaller one (RTX 5070: 48 SMs) keeps 120 and the shared table it was measured into
        int sms = 0;
        if (cc[dev] == 120 && cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms >= 80)
            cc[dev] = 1201;
        // STRATA_MMVQ_IL_SM80=0: an sm_80 card takes the shared table as before kIlRows_80 (A/B)
        if (cc[dev] == 80 && !strata::sm80_default_on(std::getenv("STRATA_MMVQ_IL_SM80"), strata::qwen_defaults_026())) cc[dev] = 81;   // =0 or STRATA_DEFAULTS=026
        if (cc[dev] == 72) cc[dev] = 70;   // Jetson Xavier (sm_72) uses the Volta (sm_70) interleaved tables
        cudaGetLastError();
    }
    return cc[dev];
}
int il_rows(int type, int ncols, int n_out) { return native_mmvq_il_rows_for(il_cc(), type, ncols, n_out); }
int il_pf_table(int type, int ncols, int n_out) {
    const int cc = il_cc();
    if ((cc != 80 && cc != 70 && cc != 1201) || ncols < 2 || ncols > 8) return 0;
    const int cls = n_out < 2048 ? 0 : n_out < 4096 ? 1 : n_out < 8192 ? 2 : n_out < 12288 ? 3 : 4;
    if (ncols <= 4) {
        const IlPf* tbl = cc == 70 ? kIlPf_70 : cc == 1201 ? kIlPf_120 : kIlPf_80;
        const size_t n = cc == 70 ? sizeof(kIlPf_70) / sizeof(IlPf) : cc == 1201 ? sizeof(kIlPf_120) / sizeof(IlPf) : sizeof(kIlPf_80) / sizeof(IlPf);
        for (size_t i = 0; i < n; ++i)
            if (tbl[i].type == type) return tbl[i].v[ncols - 2][cls];
    } else {
        const IlPf58* tbl = cc == 70 ? kIlPf58_70 : cc == 1201 ? kIlPf58_120 : kIlPf58_80;
        const size_t n = cc == 70 ? sizeof(kIlPf58_70) / sizeof(IlPf58) : cc == 1201 ? sizeof(kIlPf58_120) / sizeof(IlPf58) : sizeof(kIlPf58_80) / sizeof(IlPf58);
        for (size_t i = 0; i < n; ++i)
            if (tbl[i].type == type) return tbl[i].v[ncols - 5][cls];
    }
    return 0;
}
int g_tune_rows = 0;   // native_mmvq_il_tune (tests, benchmarks): rows a warp for every shape (0: the table)
bool il_pf_default_on(int type, int ncols) {
    if (g_tune_rows != 0 || il_cc() != 1201 || strata::qwen_defaults_026() || !strata::sm120_series() || !strata::nv8211_current()) return false;
    static const bool own120 = il_env_on("STRATA_MMVQ_IL_120");
    if (!own120) return false;
    for (const IlEnvRow& e : il_env_rows())
        if (e.type == type && e.ncols == ncols) return false;
    return true;
}
}  // namespace
void native_mmvq_il_tune(int rows) { g_tune_rows = rows; }
void native_mmvq_il_pf(int pf) { g_il_pf = pf; }

namespace {
// sm_80 and newer (measured on sm_86 and sm_120), Volta (sm_70) and Pascal (sm_60, sm_61), each with its own table
// above; Turing keeps native_mmvq's kernels unless STRATA_SM75_PERF=1 (kIlRows_75)
// Volta (PR 1401): opt-in with STRATA_SM70_TABLE=1 until the author confirms on a V100 with the final code
bool sm70_opt_in() { const char* v = std::getenv("STRATA_SM70_TABLE"); return v != nullptr && std::atoi(v) != 0; }
// Pascal (sm_60, GP100): the same interleaved kernels (bitwise equal to native_mmvq's, mmvq_il_parity), its own table
// kIlRows_60.  STRATA_SM60_TABLE=0 keeps native_mmvq's kernels on a P100; any other value (or unset) uses the table.
// STRATA_SM75_IL=0 / 1 forces the table off / on; unset it follows STRATA_SM75_PERF=1 (Turing only)
bool sm75_il_on(int major, int minor) { return strata::sm75_switch("STRATA_SM75_IL", major, minor); }
bool sm60_table_on() { const char* v = std::getenv("STRATA_SM60_TABLE"); return v == nullptr || std::atoi(v) != 0; }
// Pascal (sm_61: Tesla P40 / P4, GTX 10 series; native dp4a): the same interleaved kernels (bitwise equal to
// native_mmvq's, mmvq_il_parity), its own table kIlRows_61.  STRATA_SM61_TABLE=0 keeps native_mmvq's kernels.
bool sm61_table_on() { const char* v = std::getenv("STRATA_SM61_TABLE"); return v == nullptr || std::atoi(v) != 0; }
bool il_arch_ok() {
    static int ok[16] = {};   // 0 unknown, 1 yes, -1 no, by device ordinal
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (ok[dev] == 0) {
        int major = 0;
        int minor = 0;
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        ok[dev] = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                   (major >= 8 || (major == 7 && minor < 5 && sm70_opt_in()) || (major == 7 && minor == 5 && sm75_il_on(major, minor)) ||
                    (major == 6 && minor == 0 && sm60_table_on()) || (major == 6 && minor == 1 && sm61_table_on()))) ? 1 : -1;
    }
    return ok[dev] > 0;
}
}  // namespace

bool native_mmvq_il_supported(int ggml_type, int ncols, int n_out) {
    if (ncols < 1 || ncols > 8 || !g_multi_exact || !il_arch_ok()) return false;
    // When coalesced INT8 Tensor Core dense GEMM covers this shape (T >= min_t, n_out >= 1024), decline native_mmvq_il
    // so callers skip the redundant q8_1_interleave launch and dispatch straight into dense_i8_tc_mmvq via native_mmvq.
    if (g_tune_rows == 0 && n_out >= 256 && ncols >= dense_i8_tc_min_t() && ncols <= 64 &&
        dense_i8_tc_type_ok(ggml_type) && dense_i8_tc_decode_enabled()) {
        return false;
    }
    return (g_tune_rows ? g_tune_rows : il_rows(ggml_type, ncols, n_out)) != 0 &&
           (ggml_type == 23 || ggml_type == 12 || ggml_type == 13 || ggml_type == 14 || ggml_type == 11);
}

void native_mmvq_il(int ggml_type, const void* weights, const void* x_q8_1, const void* x_il, float* y, int n_in,
                    int n_out, int ncols, void* stream) {
    if (!native_mmvq_il_supported(ggml_type, ncols, n_out)) {
        native_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream);
        return;
    }
    const int r = g_tune_rows ? g_tune_rows : il_rows(ggml_type, ncols, n_out);
    strata::dispatch::kernel(strata::dispatch::kDense, 10 + r, ggml_type, n_in, n_out, ncols);   // BW-MEASURE: the interleaved MMVQ, r rows a warp
    validate_shape(n_in, ncols, QK);
    validate_pointer(weights);
    if (ncols == 1) x_il = x_q8_1;   // one column: the plain blocks, no interleaved copy
    validate_pointer(x_il);
    validate_pointer(y);
    validate_stream(stream);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ggml_type) {
    case 23: launch_il_rows<IlIQ4XS>(r, weights, x_il, y, n_in, n_out, ncols, s); break;
    case 12: launch_il_rows<IlQ4K>(r, weights, x_il, y, n_in, n_out, ncols, s); break;
    case 13: launch_il_rows<IlQ5K>(r, weights, x_il, y, n_in, n_out, ncols, s); break;
    case 14: launch_il_rows<IlQ6K>(r, weights, x_il, y, n_in, n_out, ncols, s); break;
    case 11: launch_il_rows<IlQ3K>(r, weights, x_il, y, n_in, n_out, ncols, s); break;
    }
    launch_check();
}

#else  // HIP: no interleaved path
std::size_t native_q8_1_il_bytes(int n_in, int ncols) { return native_q8_1_bytes(n_in, ncols) * 2; }
void native_quantize_q8_1_il(const float*, void*, void*, int, int, void*) {
    throw std::invalid_argument("native_quantize_q8_1_il is CUDA only");
}
void native_q8_1_interleave(const void*, void*, int, int, void*) {
    throw std::invalid_argument("native_q8_1_interleave is CUDA only");
}
bool native_mmvq_il_supported(int, int, int) { return false; }
int native_mmvq_il_rows_for(int, int, int, int) { return 0; }
void native_mmvq_il(int ggml_type, const void* weights, const void* x_q8_1, const void*, float* y, int n_in, int n_out,
                    int ncols, void* stream) {
    native_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream);
}
void native_mmvq_il_tune(int) {}
void native_mmvq_il_pf(int) {}
#endif  // !__HIPCC__

} // namespace strata::kernels
