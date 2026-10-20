// DFlash2 draft forward: five target layer states in, eight hidden rows out (docs/DFLASH-PLAN.md §14-17).
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>

namespace strata {
namespace dflash {
/// The draft gguf as a name -> device pointer map, plus the buffers the forward needs.  Everything here is self contained: the
/// draft's weights are BF16 and the engine's mm() only takes quantized types, so the forward carries its own matmul.
struct Weights {
    std::unordered_map<std::string, const void*> p;
    const void* operator()(const char* n) const {
        auto it = p.find(n);
        return it == p.end() ? nullptr : it->second;
    }
};
/// Scratch the forward allocates once.  Sizes are for a block of `T` positions.
struct Scratch;
/// states5: [5][T][n_embd] (target layers 6, 16, 26, 36, 46); out: [T][n_embd] (the rows head_rows() turns into logits).
/// Returns false if a weight is missing or a launch fails.
bool forward(const Weights& w, const float* states5, float* out, int T, void* stream);
/// The live map, filled by whoever loads the draft (generate.cpp) and read by the forward.
inline Weights* g_weights = nullptr;
}  // namespace dflash
}  // namespace strata
