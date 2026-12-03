#ifndef LFM2_GQA_ATTENTION_H
#define LFM2_GQA_ATTENTION_H

#include "lfm2_types.h"

// ============================================================================
// Universal 4-in-1 Accelerated Long-Context Grouped-Query Attention (GQA)
// Dynamically supports:
//   - LFM2-350M / Vision: 16Q / 8KV, head_dim = 64  (KV_DIM = 512)
//   - LFM3-VL-2B / Omni : 16Q / 4KV, head_dim = 128 (KV_DIM = 512, 2x64 sub-blocks)
//   - Full Causal Attention (`sliding_window = 0`) & Sliding Window (`sliding_window = 256`)
//   - LFM3 Per-Head Sigmoid Output Gate (`use_attn_gate = true`, folded into `inv_l`)
//   - 4-in-1 Long-Context Acceleration:
//       (1) 3-Port Concurrent Burst Load (`k_cache_ddr` + `v_cache_ddr` + `kv_scale_ddr`)
//       (2) Hoisted Query Preload (`q_all_local` loaded once outside block loop)
//       (3) Fused `EXP + PV_SCALE + VALUE_ACC` single-pass `II=1` pipeline
//       (4) URAM-bound block tile buffers
// ============================================================================

float pwl_exp_neg_lut(float x);

void gqa_kv_cache_manage(
    int attn_slot,
    LayerOpMode mode,
    int seq_len,
    int kv_seq_cap,
    w256_t* k_cache_ddr,
    w256_t* v_cache_ddr,
    float* kv_scale_ddr,
    ap_uint<64>* state_io_ddr
);

void gqa_kv_online_attention_batch_core(
    const act_t q_rope_batch[lfm2_hw::MAX_PREFILL_BATCH * (lfm2_hw::MAX_HIDDEN_SIZE + lfm2_hw::KV_DIM)],
    const act_t k_rope_batch[lfm2_hw::MAX_PREFILL_BATCH * lfm2_hw::KV_DIM],
    const act_t v_proj_batch[lfm2_hw::MAX_PREFILL_BATCH * lfm2_hw::MAX_INTERMEDIATE_SIZE],
    w256_t* k_cache_ddr,
    w256_t* v_cache_ddr,
    float* kv_scale_ddr,
    act_t attn_ctx_out_batch[lfm2_hw::MAX_PREFILL_BATCH * lfm2_hw::MAX_INTERMEDIATE_SIZE],
    int attn_slot,
    int pos_id,
    int batch_tokens,
    int kv_seq_cap,
    int head_dim,
    int sliding_window,
    const float head_gate[lfm2_hw::MAX_PREFILL_BATCH][lfm2_hw::NUM_Q_HEADS],
    bool use_attn_gate
);

void gqa_kv_online_attention_core(
    const act_t q_rope[lfm2_hw::MAX_HIDDEN_SIZE],
    const act_t k_rope[lfm2_hw::MAX_HIDDEN_SIZE],
    const act_t v_proj[lfm2_hw::MAX_HIDDEN_SIZE],
    w256_t* k_cache_ddr,
    w256_t* v_cache_ddr,
    float* kv_scale_ddr,
    act_t attn_ctx_out[lfm2_hw::MAX_HIDDEN_SIZE],
    int attn_slot,
    int pos_id,
    int kv_seq_cap,
    int head_dim,
    int sliding_window,
    const float head_gate[lfm2_hw::NUM_Q_HEADS],
    bool use_attn_gate
);

inline void gqa_kv_online_attention(
    const act_t q_rope[lfm2_hw::MAX_HIDDEN_SIZE],
    const act_t k_rope[lfm2_hw::MAX_HIDDEN_SIZE],
    const act_t v_proj[lfm2_hw::MAX_HIDDEN_SIZE],
    w256_t* k_cache_ddr,
    w256_t* v_cache_ddr,
    float* kv_scale_ddr,
    act_t attn_ctx_out[lfm2_hw::MAX_HIDDEN_SIZE],
    int attn_slot,
    int pos_id,
    int kv_seq_cap
) {
#pragma HLS INLINE
    float dummy_gate[lfm2_hw::NUM_Q_HEADS];
#pragma HLS ARRAY_PARTITION variable=dummy_gate complete dim=1
    for (int i = 0; i < lfm2_hw::NUM_Q_HEADS; ++i) {
#pragma HLS UNROLL
        dummy_gate[i] = 1.0f;
    }
    gqa_kv_online_attention_core(
        q_rope, k_rope, v_proj,
        k_cache_ddr, v_cache_ddr, kv_scale_ddr,
        attn_ctx_out, attn_slot, pos_id, kv_seq_cap,
        lfm2_hw::HEAD_DIM, 0, dummy_gate, false
    );
}

#endif  // LFM2_GQA_ATTENTION_H
