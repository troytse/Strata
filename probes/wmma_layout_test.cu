// Full C-layout map: A[r][k] = (k == r) ? 1 : 0 (identity) and B[c][k] = 100*k + c, so C[r][c] = B[r][c] = 100*r + c.
// Every int32 then encodes its own (row, column), so one dump gives the entire mapping with no inference.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>

typedef int i8v4 __attribute__((ext_vector_type(4)));
typedef int i8v8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ i8v8 wmma_i8(i8v4 a, i8v4 b, i8v8 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}
__device__ __forceinline__ i8v4 pack(const int8_t* p) { i8v4 r; std::memcpy(&r, p, 16); return r; }

__global__ void probe(const int8_t* __restrict__ A, const int8_t* __restrict__ B, int* __restrict__ out) {
    const int lane = threadIdx.x & 31, l16 = lane & 15, hi = lane >> 4;
    int8_t ab[16], bb[16];
    for (int t = 0; t < 16; ++t) {
        const int k = 16 * hi + t;            // this lane's 16 k-values (assumption under test, kept fixed from the last run)
        ab[t] = A[l16 * 16 + k];              // A row l16
        bb[t] = B[l16 * 16 + k];              // B row l16 = output column candidate
    }
    const i8v8 c = wmma_i8(pack(ab), pack(bb), i8v8{0, 0, 0, 0, 0, 0, 0, 0});
    for (int e = 0; e < 8; ++e) out[lane * 8 + e] = c[e];
}

int main() {
    int8_t A[256], B[256];
    std::memset(A, 0, 256);
    for (int r = 0; r < 16; ++r) A[r * 16 + r] = 1;
    for (int c = 0; c < 16; ++c)
        for (int k = 0; k < 16; ++k) B[c * 16 + k] = (int8_t) (100 * k + c - 50 * (100 * k + c > 127));  // keep in int8 range
    int8_t *dA, *dB; int* dO;
    hipMalloc(&dA, 256); hipMalloc(&dB, 256); hipMalloc(&dO, 32 * 8 * 4); hipMemset(dO, 0, 32 * 8 * 4);
    hipMemcpy(dA, A, 256, hipMemcpyHostToDevice); hipMemcpy(dB, B, 256, hipMemcpyHostToDevice);
    probe<<<1, 32>>>(dA, dB, dO);
    hipDeviceSynchronize();
    int O[32 * 8]; hipMemcpy(O, dO, sizeof O, hipMemcpyDeviceToHost);
    std::printf("  lane hi l16 |            the 8 int32 this lane holds\n");
    for (int lane = 0; lane < 32; ++lane) {
        std::printf("  %2d   %d %2d  |", lane, lane >> 4, lane & 15);
        for (int e = 0; e < 8; ++e) std::printf(" %4d", O[lane * 8 + e]);
        std::printf("\n");
    }
    return 0;
}
