// include/strata/core/geometries/qwen4_35b.hpp - Qwen4-35B-A3B (qwen4exp): the same architecture family as
// Flash-Next at a smaller shape, plus llama.cpp's fused tensor layout (handled outside this header).
//
// Source: /home/troy/llm_models/Qwen4-35B-A3B/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf, qwen4exp.* keys.
//   block_count 40, embedding_length 2048, expert_count 256 / used 8, expert_feed_forward_length 512,
//   ssm: state 128, group 16, time_step_rank 32, inner_size 4096; attention: 16 heads, kv 2, head_dim 256;
//   hyper_connection: count 4, low_rank 256; ple: embedding_length_per_layer_input 128, 16 heads, Q5_0 table.
#pragma once

namespace strata::core::geom {

inline constexpr int64_t N_EMBD = 2048;        // qwen4exp.embedding_length
inline constexpr int64_t N_LAYERS = 40;        // qwen4exp.block_count (trunk)
inline constexpr int64_t QSA_INTERVAL = 4;     // qwen4exp.full_attention_interval
inline constexpr int64_t N_VOCAB = 248320;     // tokenizer.ggml.tokens
inline constexpr double RMS_EPS = 1e-6;        // qwen4exp.attention.layer_norm_rms_epsilon

// GDN (linear attention)
inline constexpr int64_t SSM_STATE = 128;      // ssm.state_size
inline constexpr int64_t SSM_K_HEADS = 16;     // ssm.group_count
inline constexpr int64_t SSM_V_HEADS = 32;     // ssm.time_step_rank
inline constexpr int64_t SSM_CONV_K = 4;       // ssm.conv_kernel
inline constexpr int64_t SSM_VALUE_DIM = 4096; // ssm.inner_size

// QSA (full attention) + indexer
inline constexpr int64_t N_HEAD = 16;          // attention.head_count
inline constexpr int64_t N_HEAD_KV = 2;        // attention.head_count_kv
inline constexpr int64_t HEAD_DIM = 256;       // attention.key_length
inline constexpr int64_t N_ROT = 64;           // rope.dimension_count
inline constexpr int64_t IDX_Q_HEADS = 4;      // attention.indexer.head_count
inline constexpr int64_t IDX_KEY_DIM = 128;    // attention.indexer.key_length
inline constexpr int64_t IDX_BLOCK = 4;        // attention.compress_ratios
inline constexpr int64_t IDX_TOP_K = 2048;     // attention.indexer.top_k

// hyper-connections
inline constexpr int64_t HC = 4;               // hyper_connection.count
inline constexpr int64_t HC_LR = 256;          // hyper_connection.low_rank

// MoE
inline constexpr int64_t N_EXPERT = 256;       // expert_count
inline constexpr int64_t N_EXPERT_USED = 8;    // expert_used_count
inline constexpr int64_t N_FF = 512;           // expert_feed_forward_length (= shared)

// PLE (per-layer embeddings)
inline constexpr int64_t PLE_HEAD_DIM = 128;   // embedding_length_per_layer_input
inline constexpr int64_t PLE_TABLE_ROWS = 160003584;  // per_layer_token_embd rows
inline constexpr int64_t PLE_HEADS = 16;       // head_vocab_sizes has 16 entries
inline constexpr int64_t PLE_ROW_TYPE = 2;     // 2 = Q5_0 (Q5_0 row = 22 B per 32 values)

// PLE n-gram hash: Qwen4-35B-A3B's own numbers (ple.layer_multipliers / head_vocab_sizes / head_offsets).
inline constexpr uint64_t PLE_MULT[3] = {23703573157769ull, 20109073645365ull, 8052911324071ull};
inline constexpr uint64_t PLE_VOCAB[16] = {
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339};
inline constexpr uint64_t PLE_OFFSET[16] = {
    0,        10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
    80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747};

// derived
inline constexpr int64_t HC_DIM = HC * N_EMBD;
inline constexpr int64_t QKV_WIDTH = 2 * SSM_STATE * SSM_K_HEADS + SSM_VALUE_DIM;

}  // namespace strata::core::geom
