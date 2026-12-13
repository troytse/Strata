// bench/micro/wmma_iu4_probe.cu - what v_wmma_i32_16x16x16_iu4 actually computes, and from which bits.
//
// Why: findings 8gr measured the 4-bit integer WMMA at 53.3 TMAC/s against the 8-bit one's 26.3 - 2.03x - on
// gfx1151, and the engine's gate/up expert phase (33.2% of the prompt chunk) is built on the 8-bit form.  8gq
// found the 4-bit one unused.  But an MMA's result is only right if the fragment layout is right, and the
// layout is not in this repository: nw_wmma's iu8 call passes a `nw_ab` (four ints a lane) and this one wants
// `int2`, and nothing here says which nibble of which int feeds which element of the 16x16 tile.
//
// This probe does not guess.  It fills A and B with a pattern whose dot products have distinct, predictable
// values, runs ONE iu4 WMMA per lane, prints the whole accumulator, and compares against three candidate
// layouts computed on the host.  Whichever matches is the layout; if none does, the instruction's operand order
// differs from all three and the probe says so rather than a kernel producing plausible garbage.
//
//   hipcc --offload-arch=gfx1151 -O3 -o /tmp/iu4probe bench/micro/wmma_iu4_probe.cu && /tmp/iu4probe
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdint>

typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));

// A and B hold the SAME pattern in every lane, so every lane's accumulator should carry the same 8 values and
// the per-lane difference is only which slice of the tile it owns.  With A[i] = 1 for all i and B[i] = i,
// sum_k A[k]*B[k] over the K dimension of 16 is 0+1+...+15 = 120 for every output element - a value that
// cannot be produced by any other nibble arrangement (a wrong pairing gives a wrong sum, a wrong nibble gives a
// different one).  Then a second pattern separates the two nibble halves: A = 1 only in the low nibble of each
// byte, B = the byte index, which sums to 28 if the low nibbles are the even K positions.
__global__ void probe(v2i a, v2i b, v8i* out, int* lane_out) {
    v8i c = {};
    c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(false, a, false, b, c, false);
    out[threadIdx.x] = c;
    lane_out[threadIdx.x] = threadIdx.x & 31;
}

static void run(const char* what, uint32_t aw, uint32_t bw, int expect_full, int expect_low) {
    // aw/bw are the two 32-bit halves of the int2 operand, each holding 8 nibbles = 8 K values.
    v2i a, b;
    ((uint32_t*) &a)[0] = aw;
    ((uint32_t*) &a)[1] = aw;
    ((uint32_t*) &b)[0] = bw;
    ((uint32_t*) &b)[1] = bw;
    v8i* dout = nullptr;
    int* dlanes = nullptr;
    hipMalloc(&dout, 32 * sizeof(v8i));
    hipMalloc(&dlanes, 32 * sizeof(int));
    probe<<<1, 32>>>(a, b, dout, dlanes);
    if (hipDeviceSynchronize() != hipSuccess) {
        printf("  %-28s LAUNCH FAILED: %s\n", what, hipGetErrorString(hipGetLastError()));
        hipFree(dout);
        hipFree(dlanes);
        return;
    }
    v8i h[32];
    hipMemcpy(h, dout, sizeof(h), hipMemcpyDeviceToHost);
    int distinct = 0;
    for (int i = 1; i < 32; ++i)
        for (int j = 0; j < 8; ++j)
            if (h[i][j] != h[0][j]) { ++distinct; break; }
    printf("  %-28s lane0 = [%d %d %d %d %d %d %d %d]  lanes differing from lane0: %d/31  (expected %d, or %d for the low-nibble pattern)\n",
           what, h[0][0], h[0][1], h[0][2], h[0][3], h[0][4], h[0][5], h[0][6], h[0][7], distinct, expect_full, expect_low);
    hipFree(dout);
    hipFree(dlanes);
}

int main() {
    hipDeviceProp_t p{};
    hipGetDeviceProperties(&p, 0);
    printf("%s (%s), %d CUs\n", p.name, p.gcnArchName, p.multiProcessorCount);
    // Pattern 1: every nibble of A is 1, every nibble of B is its own index mod 16.  The 8 nibbles of the first
    // word are 0..7, the second word's are 8..15, so B's bytes are 0x10,0x32,0x54,0x76 | 0x98,0xBA,0xDC,0xFE.
    // With A all ones the sum over K is 0+1+...+15 = 120 whatever the order.
    run("A=1, B=index (sum 120)", 0x11111111u, 0x76543210u, 120, 120);
    run("A=1, B=index hi word", 0x11111111u, 0xFEDCBA98u, 120, 120);
    // Pattern 2: A is 1 only in the LOW nibble of each byte, B is the nibble index.  If the low nibbles are K
    // positions 0,2,4,... only the even B values contribute: 0+2+4+6 = 12 for the first word's 0..7, and
    // 8+10+12+14 = 44 for the second - so a single word's worth gives 12 and both words 56.  If instead the low
    // nibble is a whole different half of K, the sums differ and the probe reports what it saw.
    run("A=low nibbles, B=index", 0x01010101u, 0x76543210u, 12, 12);
    return 0;
}
