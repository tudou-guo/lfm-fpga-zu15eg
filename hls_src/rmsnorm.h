#ifndef LFM2_RMSNORM_H
#define LFM2_RMSNORM_H

#include "lfm2_types.h"

// ============================================================================
// Time-Multiplexed Multi-Granularity RMSNorm Engine (LUT + PWL rsqrt)
// Dynamically switches between:
//   - dim = 1024 (num_vecs = 1)  for operator_norm and ffn_norm
//   - dim = 64   (num_vecs = 16 or 8) for per-head q_layernorm and k_layernorm
// ============================================================================

enum RmsNormMode {
    RMSNORM_HIDDEN_1024 = 0,
    RMSNORM_HEAD_64     = 1
};

float pwl_rsqrt_lut(float v);

void rmsnorm(
    const act_t* x,
    const act_t* weight,
    act_t* out,
    int num_vecs,
    int dim,
    float eps = lfm2_hw::DEFAULT_NORM_EPS,
    int out_offset = 0
);

// Explicit mode-driven wrapper for multi-granularity hardware dispatch
void rmsnorm_multi_granularity(
    const act_t* x,
    const act_t* weight,
    act_t* out,
    RmsNormMode mode,
    int num_heads = 1,
    float eps = lfm2_hw::DEFAULT_NORM_EPS
);

#endif  // LFM2_RMSNORM_H
