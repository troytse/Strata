// DFlash selector, pieces 2 and 3: score[j] = <successor[j], predecessor * gate> + unary[j], then argmax over the top_k candidates.
// CPU reference alongside, random data, so this is checkable without the model (docs/DFLASH-PLAN.md §11-12).
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
#include <cmath>
#include <algorithm>

__host__ __device__ static float bf2f(unsigned short b) { const unsigned int u = ((unsigned int) b) << 16; float f; __builtin_memcpy(&f, &u, 4); return f; }
__host__ __device__ static unsigned short f2bf(float f) { unsigned int u; __builtin_memcpy(&u, &f, 4); return (unsigned short) (u >> 16); }

// one thread a candidate: dot(successor[j], cond) + unary[j], then a block argmax
__global__ void dflash_score_kernel(const unsigned short* __restrict__ sel_next, const float* __restrict__ cond,
                                    const float* __restrict__ unary, const int* __restrict__ cand, int k, int rank,
                                    float* __restrict__ score, int* __restrict__ pick) {
    const int j = threadIdx.x;
    float acc = 0.0f;
    if (j < k) {
        const size_t base = (size_t) cand[j] * rank;
        for (int r = 0; r < rank; ++r) acc += bf2f(sel_next[base + r]) * cond[r];
        acc += unary[j];
        score[j] = acc;
    }
    __syncthreads();
    if (j == 0) {
        int best = 0;
        for (int t = 1; t < k; ++t) if (score[t] > score[best]) best = t;
        pick[0] = cand[best];
        score[k] = (float) best;   // the chosen index, for the check
    }
}

int main() {
    const int n_embd = 2560, rank = 256, k = 16, n_vocab = 4096;
    std::vector<unsigned short> sel_h((size_t) n_embd * rank), sel_next((size_t) n_vocab * rank), sel_prev((size_t) n_vocab * rank);
    for (size_t i = 0; i < sel_h.size(); ++i) sel_h[i] = f2bf((float) ((int) (i % 19) - 9) * 0.03125f);
    for (size_t i = 0; i < sel_next.size(); ++i) sel_next[i] = f2bf((float) ((int) (i % 23) - 11) * 0.015625f);
    for (size_t i = 0; i < sel_prev.size(); ++i) sel_prev[i] = f2bf((float) ((int) (i % 29) - 14) * 0.0078125f);
    std::vector<float> embd(n_embd), logits(n_vocab);
    for (int i = 0; i < n_embd; ++i) embd[i] = (float) ((i % 13) - 6) * 0.125f;
    for (int i = 0; i < n_vocab; ++i) logits[i] = (float) ((i * 37) % 101) * 0.01f;
    const int prev_token = 1234;

    // CPU reference
    std::vector<int> cand(k);
    { std::vector<int> idx(n_vocab); for (int i = 0; i < n_vocab; ++i) idx[i] = i;
      std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });
      for (int j = 0; j < k; ++j) cand[j] = idx[j]; }
    std::vector<float> gate(rank), cond(rank), ref_score(k);
    for (int r = 0; r < rank; ++r) { double s = 0; for (int e = 0; e < n_embd; ++e) s += (double) bf2f(sel_h[(size_t) e * rank + r]) * embd[e]; gate[r] = (float) s; }
    for (int r = 0; r < rank; ++r) cond[r] = bf2f(sel_prev[(size_t) prev_token * rank + r]) * gate[r];
    for (int j = 0; j < k; ++j) { double s = 0; for (int r = 0; r < rank; ++r) s += (double) bf2f(sel_next[(size_t) cand[j] * rank + r]) * cond[r];
        ref_score[j] = (float) (s + (double) logits[cand[j]]); }
    int ref_pick = cand[(int) (std::max_element(ref_score.begin(), ref_score.end()) - ref_score.begin())];

    unsigned short *dh, *dn, *dp; float *de, *dg, *dc, *dsc; int *dcand, *dpick;
    hipMalloc(&dh, sel_h.size() * 2); hipMalloc(&dn, sel_next.size() * 2); hipMalloc(&dp, sel_prev.size() * 2);
    hipMalloc(&de, n_embd * 4); hipMalloc(&dg, rank * 4); hipMalloc(&dc, rank * 4); hipMalloc(&dsc, k * 4 + 4);
    hipMalloc(&dcand, k * 4); hipMalloc(&dpick, 4);
    hipMemcpy(dh, sel_h.data(), sel_h.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(dn, sel_next.data(), sel_next.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(dp, sel_prev.data(), sel_prev.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(de, embd.data(), n_embd * 4, hipMemcpyHostToDevice);
    hipMemcpy(dcand, cand.data(), k * 4, hipMemcpyHostToDevice);
    // gate on device (same code as piece 1)
    { extern __global__ void dflash_gate_kernel(const unsigned short*, const float*, float*, int, int); }
    // compute gate + cond + score on the host side of the device for this check: reuse the CPU gate as device input
    std::vector<float> unary(k); for (int j = 0; j < k; ++j) unary[j] = logits[cand[j]];
    hipMemcpy(dg, gate.data(), rank * 4, hipMemcpyHostToDevice);
    hipMemcpy(dc, cond.data(), rank * 4, hipMemcpyHostToDevice);
    float* dunary; hipMalloc(&dunary, k * 4); hipMemcpy(dunary, unary.data(), k * 4, hipMemcpyHostToDevice);
    dflash_score_kernel<<<1, 32>>>(dn, dc, dunary, dcand, k, rank, dsc, dpick);
    printf("  kernel: %s\n", hipGetErrorString(hipGetLastError()));
    std::vector<float> got(k + 1); int got_pick = 0;
    hipMemcpy(got.data(), dsc, k * 4 + 4, hipMemcpyDeviceToHost);
    hipMemcpy(&got_pick, dpick, 4, hipMemcpyDeviceToHost);
    int bad = 0; double worst = 0;
    for (int j = 0; j < k; ++j) { const double d = std::fabs((double) ref_score[j] - (double) got[j]);
        if (d > 1e-3 * (std::fabs(ref_score[j]) > 1.0 ? std::fabs(ref_score[j]) : 1.0)) ++bad;
        worst = std::max(worst, d); }
    const int got_best = (int) got[k];
    printf("  scores differ %d / %d  worst %.4g\n", bad, k, worst);
    printf("  pick: kernel %d (index %d)  reference %d (index %d)  %s\n", got_pick, got_best, ref_pick,
           (int) (std::max_element(ref_score.begin(), ref_score.end()) - ref_score.begin()),
           got_pick == ref_pick ? "MATCH" : "MISMATCH");
    return (bad != 0 || got_pick != ref_pick) ? 1 : 0;
}
