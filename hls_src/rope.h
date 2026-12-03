#ifndef LFM2_ROPE_H
#define LFM2_ROPE_H

#include "lfm2_types.h"

// ============================================================================
// Universal Hardware Rotary Position Embedding (RoPE) Module
// Dynamically supports:
//   - ROPE_MODE_LFM2_64       (0): head_dim=64,  16Q/8KV, theta=1e6, partial=1.0
//   - ROPE_MODE_LFM3_FULL_128 (1): head_dim=128, 16Q/4KV, theta=1e6, partial=0.5
//                                  (first 32 pairs rotated, upper 32 pairs identity)
//   - ROPE_MODE_LFM3_SWA_128  (2): head_dim=128, 16Q/4KV, theta=1e4, partial=1.0
//                                  (all 64 pairs rotated)
// ============================================================================

void rope_compute_cos_sin(
    int pos_id,
    float cos_vec[lfm2_hw::MAX_HEAD_DIM],
    float sin_vec[lfm2_hw::MAX_HEAD_DIM],
    int rope_mode = lfm2_hw::ROPE_MODE_LFM2_64
);

void rope_apply_heads(
    const act_t* in_heads,
    const float cos_vec[lfm2_hw::MAX_HEAD_DIM],
    const float sin_vec[lfm2_hw::MAX_HEAD_DIM],
    act_t* out_heads,
    int num_heads,
    int head_dim = lfm2_hw::HEAD_DIM
);

void rope_apply_qk(
    const act_t* q_in,
    const act_t* k_in,
    act_t q_out[lfm2_hw::MAX_HIDDEN_SIZE],
    act_t k_out[lfm2_hw::MAX_HIDDEN_SIZE],
    int pos_id,
    int rope_mode = lfm2_hw::ROPE_MODE_LFM2_64,
    int q_offset = 0,
    int k_offset = 0
);

#endif  // LFM2_ROPE_H
