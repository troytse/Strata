// The int8 dense weights: one mmap of the file tools/dense_i8_pack.py writes, indexed by tensor name.
//
// Layout (little endian, produced by the packer):
//   "DI8\0" | u32 n_tensors | u32 reserved
//   per tensor, alphabetical by name:
//     u32 name_len | name | u32 N | u32 K | u64 int8_off | u64 scale_off
//   padded to 4096; int8 data (N x K, row major) and f32 scales (N a tensor) at the offsets above.
//
// The kernel (dense_i8.cu) needs per-row scaled int8, and Q4_K's per-32-value scales cannot fold into one a row, so the
// conversion happens once here rather than every call.
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>

namespace strata::prefill::dense_i8 {

class Source {
public:
    bool open(const char* path, std::string& err);
    void close();
    bool ok() const { return base_ != nullptr; }

    // nullptr unless the tensor is in the file AND its shape matches what was asked for.
    const int8_t* weights(const char* name, long long expect_N, long long expect_K, const float*& scales) const;

    int n_tensors() const { return n_; }

private:
    struct Ent { long long N, K; size_t doff, soff; };
    const int8_t* base_ = nullptr;
    size_t bytes_ = 0;
    int n_ = 0;
    bool registered_ = false;
    std::unordered_map<std::string, Ent> idx_;
};

}  // namespace strata::prefill::dense_i8
