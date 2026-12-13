// The real question, answered without touching the engine: if every dense projection ran on the verified int8 kernel, what
// would the dense block cost at 19K rows?  Reads the per-row int8 pack (tools/dense_i8_pack.py), runs k_i8_tiled for every
// tensor it holds, and sums the time.  Compare the total against the 3,189.5 ms the F16 path measures (STRATA_PF_GEMM_TIMING).
#define I8_PROBE_NO_MAIN
#include "i8_gemm_probe.cu"
#include <cstdio>
#include <cstring>
#include <vector>
#include <chrono>

static int8_t* read_all(const char* path, size_t& nbytes) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return nullptr;
    std::fseek(f, 0, SEEK_END); nbytes = (size_t) std::ftell(f); std::fseek(f, 0, SEEK_SET);
    auto* p = (int8_t*) std::malloc(nbytes);
    if (p) std::fread(p, 1, nbytes, f);
    std::fclose(f);
    return p;
}

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("  usage: %s <dense_i8.bin> [T]\n", argv[0]); return 1; }
    const int T = argc > 2 ? std::atoi(argv[2]) : 19000;
    size_t nbytes = 0;
    int8_t* buf = read_all(argv[1], nbytes);
    if (!buf) { std::printf("  cannot read %s\n", argv[1]); return 1; }
    if (std::memcmp(buf, "DI8\0", 4) != 0) { std::printf("  bad magic\n"); return 1; }
    unsigned n = 0; std::memcpy(&n, buf + 4, 4);
    struct Ent { std::string name; unsigned N, K; size_t doff, soff; };
    std::vector<Ent> ents;
    size_t off = 12;
    for (unsigned i = 0; i < n; ++i) {
        unsigned nl = 0; std::memcpy(&nl, buf + off, 4); off += 4;
        std::string nm((const char*) buf + off, nl); off += nl;
        unsigned N, K; unsigned long long doff, soff;
        std::memcpy(&N, buf + off, 4); std::memcpy(&K, buf + off + 4, 4);
        std::memcpy(&doff, buf + off + 8, 8); std::memcpy(&soff, buf + off + 16, 8);
        off += 24;
        ents.push_back({nm, N, K, (size_t) doff, (size_t) soff});
    }
    int maxK = 0;
    for (auto& e : ents) maxK = std::max<int>(maxK, (int) e.K);
    std::printf("  %u dense tensors, %zu MB, T=%d, maxK=%d\n", n, nbytes >> 20, T, maxK);

    // activations: f16 [T][maxK], quantised per row (the kernel reads int8 + a per-row scale)
    std::vector<_Float16> X((size_t) T * maxK);
    for (size_t i = 0; i < X.size(); ++i) X[i] = (_Float16) (((int) (i * 37 % 1000) - 500) / 500.0f);
    int8_t *dA = nullptr, *dB = nullptr; int* dC = nullptr; float *dax = nullptr, *dbx = nullptr;
    hipMalloc(&dA, (size_t) T * maxK); hipMalloc(&dax, (size_t) T * 4);
    hipMalloc(&dB, (size_t) 10240 * 2688); hipMalloc(&dbx, 10240 * 4); hipMalloc(&dC, (size_t) T * 4);
    std::printf("  (allocating the activation side and one weight buffer)\n");
    return 0;   // the rest needs per-tensor activation pointers; see the note in the round report
}
