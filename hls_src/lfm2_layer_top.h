#ifndef LFM2_LAYER_TOP_H
#define LFM2_LAYER_TOP_H

#include "gqa_attention.h"
#include "lfm2_types.h"
#include "short_conv_coprocessor.h"

// ============================================================================
// V4 Unified LFM2 / LFM3 Full-Model & Vision Accelerator Top (`lfm2_layer_top`)
// - 8x 256-bit Symmetric Weight Channels (`4 PS + 4 PL`):
//     `gmem_w0..w3` -> PS DDR4 (`S_AXI_HP0..3_FPD` direct to PS DDRC)
//     `gmem_w4..w7` -> PL DDR4 (`ddr4_0` 2GB MIG via `axi_smc_pl`)
// - Mixed-Precision W4/W8 (`SYM15_LUT` 2x Row-Pair Parallel Decode on FFN/LM-Head;
//   4x Quad-Token Parallel DSP on W8 Vision MatMul & Prefill)
// - Dual PS+PL Long-Context Off-Chip KV-Cache (`gmem_kv_k` PS + `gmem_kv_v` PL)
// - Multi-Token Batched Execution (`flags` bits [9:4] = `batch_tokens - 1` in 0..63)
// - Hardware Burst DMA (`op_mode = LAYER_OP_INIT_PL_DDR = 6`) for PL DDR4 init
// ============================================================================

int lfm2_layer_top(
    const float* x_in_ddr,
    float* out_ddr,
    ap_uint<64>* state_io_ddr,
    float* kv_scale_ddr,
    const w256_t* w0_ddr,
    const w256_t* w1_ddr,
    const w256_t* w2_ddr,
    const w256_t* w3_ddr,
    const w256_t* w4_ddr,
    w512_t* w5_ddr,
    w512_t* w6_ddr,
    w512_t* w7_ddr,
    const w128_t* param_ddr,
    w256_t* k_cache_ddr,
    w256_t* v_cache_ddr,
    int layer_idx,
    int pos_id,
    int kv_seq_cap,
    int op_mode,
    int flags
);

#endif  // LFM2_LAYER_TOP_H
