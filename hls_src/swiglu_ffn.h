#ifndef LFM2_SWIGLU_FFN_H
#define LFM2_SWIGLU_FFN_H

#include "lfm2_types.h"

float pwl_sigmoid_fp(act_t x);
act_t pwl_silu_lut(act_t x);

void swiglu_gate_eval(
    const act_t gate_buf[lfm2_hw::MAX_PREFILL_BATCH * lfm2_hw::MAX_INTERMEDIATE_SIZE],
    const act_t up_buf[lfm2_hw::MAX_PREFILL_BATCH * lfm2_hw::MAX_INTERMEDIATE_SIZE],
    act_t out_buf[lfm2_hw::MAX_PREFILL_BATCH * lfm2_hw::MAX_INTERMEDIATE_SIZE],
    int batch_tokens = 1,
    int ffn_dim = lfm2_hw::INTERMEDIATE_SIZE
);

void swiglu_gate_inplace(
    act_t gate_act_buf[lfm2_hw::MAX_INTERMEDIATE_SIZE],
    const act_t up_buf[lfm2_hw::MAX_INTERMEDIATE_SIZE],
    int ffn_dim = lfm2_hw::INTERMEDIATE_SIZE
);

#endif  // LFM2_SWIGLU_FFN_H
