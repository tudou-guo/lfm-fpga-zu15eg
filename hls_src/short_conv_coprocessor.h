#ifndef LFM2_SHORT_CONV_COPROCESSOR_H
#define LFM2_SHORT_CONV_COPROCESSOR_H

#include "lfm2_types.h"

void short_conv_state_manage(
    int conv_slot,
    LayerOpMode mode,
    ap_uint<64>* state_io_ddr,
    int hidden_dim = lfm2_hw::HIDDEN_SIZE,
    int conv_kernel = lfm2_hw::CONV_KERNEL_SIZE
);

void short_conv_eval_core(
    const act_t in_proj_buf[lfm2_hw::MAX_PREFILL_BATCH * lfm2_hw::MAX_INTERMEDIATE_SIZE],
    const w128_t* param_ddr,
    uint32_t conv_w_offset,
    act_t gated_out[lfm2_hw::MAX_PREFILL_BATCH * lfm2_hw::MAX_INTERMEDIATE_SIZE],
    int conv_slot,
    int batch_tokens = 1,
    int hidden_dim = lfm2_hw::HIDDEN_SIZE,
    int conv_kernel = lfm2_hw::CONV_KERNEL_SIZE,
    int rollback_steps = 0
);

#endif  // LFM2_SHORT_CONV_COPROCESSOR_H
