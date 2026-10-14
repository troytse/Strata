// bench/micro/q4k_decode_cycles.cu - what one Q4_K sub-block costs to decode INTO REGISTERS.
//
// The question this settles (docs/ROCMFP4-STRATA-FINDINGS.md 8e, 8m, 8n, 8o): an FP16 expert kernel beats the
// int8 one iff building a WMMA's fragments by decoding Q4_K to FP16 costs less than the ~36-cycle per-output
// epilogue it deletes.  A 16x16x16 WMMA consumes 512 weight values, so the budget is
//
//     512 values of register-resident decode  <  36 SIMD cycles        (8m)
//
// Four earlier estimates failed; the last (8n) failed because it ran the *streaming* dequant_f16, which writes
// 42 MB of FP16 to memory per call and pays a per-thread integer division.  This kernel does neither: it
// decodes blocks from memory into registers, accumulates them, and writes one value per thread.  That is the
// instruction mix an in-kernel fragment dequant would have, minus the fragment packing and the WMMA.
//
//   hipcc --offload-arch=gfx1151 -O3 -o /tmp/q4k bench/micro/q4k_decode_cycles.cu && /tmp/q4k
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

// ggml's block_q4_K: half d, half dmin, uint8_t scales[12], uint8_t qs[128] = 144 bytes / 256 values
struct __align__(2) block_q4_K {
    unsigned short d, dmin;
    unsigned char scales[12];
    unsigned char qs[128];
};

__device__ __forceinline__ void get_scale_min_k4(int j, const unsigned char* q, unsigned char& d,
                                                 unsigned char& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (unsigned char) ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = (unsigned char) ((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
    }
}

__device__ __forceinline__ float half_bits_to_f(unsigned short h) {
    return __half2float(*reinterpret_cast<__half*>(&h));
}

// One 32-value sub-block, decoded the way ggml's dequantize_q4_K does it, into registers.
__device__ __forceinline__ void decode_sub(const unsigned char* blk, int j, float& acc) {
    const block_q4_K* b = reinterpret_cast<const block_q4_K*>(blk);
    unsigned char sc, mn;
    get_scale_min_k4(j, b->scales, sc, mn);
    const float d = half_bits_to_f(b->d) * (float) sc;
    const float dm = half_bits_to_f(b->dmin) * (float) mn;
    const unsigned char* qs = b->qs + j * 16;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int q = qs[k];
        acc += d * (float) (q & 0xF) - dm;
        acc += d * (float) (q >> 4) - dm;
    }
}

// Each thread decodes BLOCKS blocks (256 values each) per iteration, into registers only.
__global__ void decode_regs(int iters, const unsigned char* __restrict__ blocks, long long nblocks,
                            float* __restrict__ out) {
    const long long tid = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned char* base = blocks + (tid % nblocks) * 144;
    float acc = 0.0f;
    for (int it = 0; it < iters; ++it) {
        const unsigned char* blk = blocks + ((tid + it) % nblocks) * 144;
#pragma unroll
        for (int j = 0; j < 8; ++j) decode_sub(blk, j, acc);
    }
    if (acc == 123456789.0f) out[tid] = acc;   // never taken: keeps the loop alive
    (void) base;
}

int main(int argc, char** argv) {
    hipDeviceProp_t p{};
    hipGetDeviceProperties(&p, 0);
    printf("%s (%s), %d CUs, clock %.0f MHz\n", p.name, p.gcnArchName, p.multiProcessorCount, p.clockRate / 1000.0);
    const long long nblocks = 1 << 20;                       // 1M blocks = 256M values = 144 MB
    std::vector<unsigned char> h((size_t) nblocks * 144, 0x37);
    unsigned char* d = nullptr;
    float* o = nullptr;
    hipMalloc(&d, (size_t) nblocks * 144);
    hipMalloc(&o, 1024 * sizeof(float));
    hipMemcpy(d, h.data(), (size_t) nblocks * 144, hipMemcpyHostToDevice);
    const int iters = 64, threads = 256, blocks = 1024;
    decode_regs<<<blocks, threads>>>(iters, d, nblocks, o);
    hipDeviceSynchronize();
    hipEvent_t t0, t1;
    hipEventCreate(&t0);
    hipEventCreate(&t1);
    hipEventRecord(t0);
    decode_regs<<<blocks, threads>>>(iters, d, nblocks, o);
    hipEventRecord(t1);
    hipEventSynchronize(t1);
    float ms = 0;
    hipEventElapsedTime(&ms, t0, t1);
    const double vals = (double) blocks * threads * iters * 256.0;
    const double sec = ms / 1000.0;
    const double per512_cycles = 512.0 / (vals / sec) * 2.9e9;
    const double traffic_gb = (double) blocks * threads * iters * 144.0 / 1e9;
    printf("  %d threads x %d blocks x %d iters: %.2f ms, %.1f Mval/s, %.1f GB/s\n", blocks, threads, iters, ms,
           vals / sec / 1e6, traffic_gb / sec);
    printf("  register-resident Q4_K decode: %.1f cycles per 512 values (budget 36, 8m)\n", per512_cycles);
    printf("  => the FP16 expert route %s for gate/up\n", per512_cycles < 36.0 ? "FITS" : "DOES NOT FIT");
    hipFree(d);
    hipFree(o);
    return 0;
}
