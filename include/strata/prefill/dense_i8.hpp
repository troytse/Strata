// INT8 WMMA dense projections - the entry point of src/prefill/dense_i8.cu.
//
// Verified in isolation before this header existed: 0/16384 outputs differ against a CPU integer-dot reference, 0 relative
// error with per-row scales, and 40 TOP/s on every real dense shape at 19K rows (docs/HEADROOM-Q4.md 6.8-6.13).
#pragma once
#include <cstdint>
#include <hip/hip_fp16.h>
namespace strata::prefill::dense_i8 {
bool enabled();     // STRATA_PF_DENSE_I8=1
// Y[T][N] = (B[N][K] * bx) x (A[T][K] * ax); every operand is per-row scaled int8.  false = shape not covered, caller falls
// through to the F16 path unchanged.
bool run_i8(const int8_t* A, const float* ax, const int8_t* B, const float* bx, float* Y,
            long long T, long long N, long long K, long long ldy, void* stream);
// f16 rows -> int8 with one scale a row, on the device.
bool run_quant(const _Float16* X, long long T, long long K, long long ldx, int8_t* q8, float* sx, void* stream);
}  // namespace strata::prefill::dense_i8
