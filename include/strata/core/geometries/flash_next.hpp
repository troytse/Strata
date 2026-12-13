// include/strata/core/geometries/flash_next.hpp - the model shape this engine was originally compiled for:
// Qwen3.8-Flash-Next (qwen4exp, 48 layers, 2560 wide, 512 experts), the default.
//
// Every number here comes from the artifact's GGUF metadata (qwen4exp.* keys) and is a KERNEL CONTRACT: a kernel
// that fixes a dimension at compile time reads it from here, and `ModelGeometry` is built from these values.
#pragma once

namespace strata::core::geom {

inline constexpr int64_t N_EMBD = 2560;        // qwen4exp.embedding_length
inline constexpr int64_t N_LAYERS = 48;        // qwen4exp.block_count (trunk)
inline constexpr int64_t QSA_INTERVAL = 4;     // qwen4exp.full_attention_interval
inline constexpr int64_t N_VOCAB = 248320;     // tokenizer.ggml.tokens
inline constexpr double RMS_EPS = 1e-6;        // qwen4exp.attention.layer_norm_rms_epsilon

// GDN (linear attention)
inline constexpr int64_t SSM_STATE = 128;      // ssm.state_size
inline constexpr int64_t SSM_K_HEADS = 16;     // ssm.group_count
inline constexpr int64_t SSM_V_HEADS = 48;     // ssm.time_step_rank
inline constexpr int64_t SSM_CONV_K = 4;       // ssm.conv_kernel
inline constexpr int64_t SSM_VALUE_DIM = 6144; // ssm.inner_size

// QSA (full attention) + indexer
inline constexpr int64_t N_HEAD = 24;          // attention.head_count
inline constexpr int64_t N_HEAD_KV = 2;        // attention.head_count_kv
inline constexpr int64_t HEAD_DIM = 256;       // attention.key_length
inline constexpr int64_t N_ROT = 64;           // rope.dimension_count
inline constexpr int64_t IDX_Q_HEADS = 4;      // attention.indexer.head_count
inline constexpr int64_t IDX_KEY_DIM = 128;    // attention.indexer.key_length
inline constexpr int64_t IDX_BLOCK = 4;        // the non-zero attention.compress_ratios entry
inline constexpr int64_t IDX_TOP_K = 2048;     // attention.indexer.top_k

// hyper-connections
inline constexpr int64_t HC = 4;               // hyper_connection.count
inline constexpr int64_t HC_LR = 320;          // hyper_connection.low_rank

// MoE
inline constexpr int64_t N_EXPERT = 512;       // expert_count
inline constexpr int64_t N_EXPERT_USED = 10;   // expert_used_count
inline constexpr int64_t N_FF = 640;           // expert_feed_forward_length (= shared)

// PLE (per-layer embeddings), read by the kernels in kernels/ngram.hpp
inline constexpr int64_t PLE_HEAD_DIM = 160;   // embedding_length_per_layer_input
inline constexpr int64_t PLE_TABLE_ROWS = 320001536;  // the PLE table's rows (head-slowest flatten)
inline constexpr int64_t PLE_HEADS = 16;       // (ple.ngram_size - 1) * ple.heads_per_ngram
inline constexpr int64_t PLE_ROW_TYPE = 1;     // 1 = IQ4_NL (90 B/row at head_dim 160)

// PLE n-gram hash: the artifact's own numbers (ple.head_offsets / ple.head_vocab_sizes / layer_multipliers).
// `ngram.cpp` reads them from here, so a geometry with different head sizes gets its own rows.
inline constexpr uint64_t PLE_MULT[3] = {23703573157769ull, 20109073645365ull, 8052911324071ull};
inline constexpr uint64_t PLE_VOCAB[16] = {
    20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
    20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171};
inline constexpr uint64_t PLE_OFFSET[16] = {
    0,        20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
    160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275};

// derived
inline constexpr int64_t HC_DIM = HC * N_EMBD;
inline constexpr int64_t QKV_WIDTH = 2 * SSM_STATE * SSM_K_HEADS + SSM_VALUE_DIM;

}  // namespace strata::core::geom
