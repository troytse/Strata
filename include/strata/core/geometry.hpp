// include/strata/core/geometry.hpp - the model's geometry: one struct for the shape a model file declares and
// the shape the kernels are compiled for.
//
// A model file's geometry is read from its own metadata (`strata::read_geometry`, gguf_reader.hpp), and the
// engine passes that struct everywhere it needs a dimension.  The CUDA/HIP kernels still fix most of these
// numbers at compile time (`constexpr int N = 2560` and the like); `kCompiledGeometry` is that shape, written
// once, and each kernel that pins a number `static_assert`s it against this struct.  So a kernel and this file
// cannot drift apart without the build failing, and a model file of another shape is refused at load with the
// metadata key that differs (`strata::geometry_unsupported`) instead of mis-running.
//
// Dependency-free on purpose: the kernels include it.
#pragma once

#include "strata/artifact/model_family.hpp"

#include <cstdint>

// The model shape the kernels are compiled for.  `-DSTRATA_GEOMETRY=<name>` (cmake/strata_geometry.cmake) picks one
// of include/strata/core/geometries/<name>.hpp and defines the matching STRATA_GEOM_* macro here; with no flag the
// default is Flash-Next, the shape this engine shipped with, and the build is unchanged.
#if defined(STRATA_GEOM_QWEN4_35B)
#include "strata/core/geometries/qwen4_35b.hpp"
#else
#include "strata/core/geometries/flash_next.hpp"
#endif

namespace strata::core {

/// Every field is a number a kernel depends on, so a change to the compiled values is a change to a kernel
/// contract and not a tuning knob.  The defaults are Qwen3.8-Flash-Next's (qwen4exp), the shape the kernels
/// are compiled for; the GGUF key each field is read from is named beside it.
struct ModelGeometry {
    int64_t n_embd = geom::N_EMBD;            ///< embedding_length
    int64_t n_layers = geom::N_LAYERS;        ///< block_count (the trunk; an in-file MTP block is counted in n_mtp_layers)
    int64_t qsa_interval = geom::QSA_INTERVAL;///< full_attention_interval: every 4th layer is full attention
    int64_t n_vocab = geom::N_VOCAB;          ///< the length of tokenizer.ggml.tokens
    double rms_eps = geom::RMS_EPS;           ///< attention.layer_norm_rms_epsilon

    // GDN (36 layers)
    int64_t ssm_state_size = geom::SSM_STATE;        ///< ssm.state_size: the key head width, and the value head width
    int64_t ssm_k_heads = geom::SSM_K_HEADS;            ///< ssm.group_count
    int64_t ssm_v_heads = geom::SSM_V_HEADS;            ///< ssm.time_step_rank
    int64_t ssm_d_conv = geom::SSM_CONV_K;              ///< ssm.conv_kernel
    int64_t ssm_conv_channels = geom::QKV_WIDTH;   ///< 2*128*16 + 128*48, derived
    int64_t ssm_value_dim = geom::SSM_VALUE_DIM;        ///< ssm.inner_size, 128 * 48

    // QSA (12 layers)
    int64_t n_head = geom::N_HEAD;            ///< attention.head_count
    int64_t n_head_kv = geom::N_HEAD_KV;          ///< attention.head_count_kv
    int64_t head_dim = geom::HEAD_DIM;         ///< attention.key_length (= attention.value_length)
    int64_t n_rot = geom::N_ROT;             ///< rope.dimension_count: the rotated slice of head_dim and of idx_key_dim
    int64_t idx_q_heads = geom::IDX_Q_HEADS;        ///< attention.indexer.head_count
    int64_t idx_key_dim = geom::IDX_KEY_DIM;      ///< attention.indexer.key_length
    int64_t idx_block = geom::IDX_BLOCK;          ///< the non-zero attention.compress_ratios entry: one pooled key per 4 cells
    int64_t idx_top_k = geom::IDX_TOP_K;       ///< attention.indexer.top_k: cells of selection budget

    // gated residual, on every layer
    int64_t hc = geom::HC;                 ///< hyper_connection.count
    int64_t hc_lr = geom::HC_LR;            ///< hyper_connection.low_rank

    // MoE, on every layer
    int64_t n_expert = geom::N_EXPERT;         ///< expert_count; pruned variants (GSQ-RCO Coder) ship fewer
    int64_t n_expert_used = geom::N_EXPERT_USED;     ///< expert_used_count
    int64_t n_ff = geom::N_FF;             ///< expert_feed_forward_length (= expert_shared_feed_forward_length)

    // appended for the model families (Qwen3.6 = qwen35moe); the defaults keep Flash-Next's values
    int64_t n_ff_shexp = geom::N_FF;       ///< the shared expert's FFN width (qwen4exp: equal to n_ff, read_geometry checks)
    ModelFamily family = ModelFamily::Qwen4Exp;
    int64_t n_mtp_layers = 0;       ///< MTP blocks inside the model file, after the trunk (qwen35moe: blk.40)

    constexpr bool has_indexer() const { return idx_q_heads > 0; }              ///< false: dense attention only
    constexpr bool has_hyper_connections() const { return hc > 0; }             ///< false: plain pre-norm residual
    constexpr int64_t hc_dim() const { return hc * n_embd; }
    /// `layer % qsa_interval == qsa_interval - 1` is full attention.  Derived, not a second list.
    constexpr int64_t n_qsa_layers() const { return n_layers / qsa_interval; }
    constexpr int64_t n_gdn_layers() const { return n_layers - n_qsa_layers(); }
};

/// The shape the kernels are compiled for.  A kernel that fixes a dimension at compile time asserts it here.
/// Built from the selected geometry header; the field order is this struct's declaration order.
inline constexpr ModelGeometry kCompiledGeometry{};

/// True for the full-attention layers.  `docs/semantics.md` gives this twice over - `full_attention_interval
/// = 4` and an explicit `attention.compress_ratios` array - and `read_geometry` checks that the two agree.
inline bool is_qsa_layer(const ModelGeometry& g, int64_t layer) {
    return layer % g.qsa_interval == g.qsa_interval - 1;
}

}  // namespace strata::core
