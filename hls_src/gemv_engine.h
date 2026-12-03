#ifndef LFM2_GEMV_ENGINE_H
#define LFM2_GEMV_ENGINE_H

#include "lfm2_types.h"

// ============================================================================
// V5 8-Channel WP486 Quad-Lane Dual-MAC Streaming DATAFLOW W4/W8 GEMV Engine
// - Stripes every matrix [out_dim, in_dim] across 8 Symmetric AXI channels:
//     ch0..ch4 -> PS DDR4 (5 independent PS DDRC ports: HP0, HP1, HPC0, HP3, LPD)
//     ch5..ch7 -> PL DDR4 (512-bit Column-Aligned Super-Burst via MIG c0_ddr4)
// - WP486 DSP48E2 27x18 Signed Dual-MAC (`dot32_dual_w8a8_dsp`):
//     Packs 2 signed INT8 tokens (`x0`, `x1`) per DSP48E2 across 2 row units
//     (`row_even`, `row_odd`), achieving `1,024` INT8 MACs/cycle (`512` GB/s eq.)
//     using only `512` multiplication DSPs (`II = 1`):
//       - W4 `Batch=1` & `Batch=2`: 100% single-pass compute (`w_ch` cycles)!
//       - W4 `Batch=3..4`: 2-pass compute (`2 * w_ch` cycles < DDR transfer)!
//       - W8 `Batch=1..32`: `(num_pairs + 1)`-phase dual-row x dual-token!
// - 128-bit `param_ddr` (`4` FP32 scales/cycle) + 4-Wide Bank-Conflict-Free
//   URAM Merge + In-Place 16-Logit/Cycle `LM-Head` Multi-Token Argmax.
// ============================================================================

void quantize_x_8ch(
    const act_t x[lfm2_hw::MAX_ACT_ELEMS],
    w512_t x_pack0[lfm2_hw::MAX_PAIR_PACKS],
    w512_t x_pack1[lfm2_hw::MAX_PAIR_PACKS],
    w512_t x_pack2[lfm2_hw::MAX_PAIR_PACKS],
    w512_t x_pack3[lfm2_hw::MAX_PAIR_PACKS],
    w512_t x_pack4[lfm2_hw::MAX_PAIR_PACKS],
    w512_t x_pack5[lfm2_hw::MAX_PAIR_PACKS],
    w512_t x_pack6[lfm2_hw::MAX_PAIR_PACKS],
    w512_t x_pack7[lfm2_hw::MAX_PAIR_PACKS],
    scale_t x_scale_out[lfm2_hw::MAX_MATMUL_BATCH],
    int in_dim,
    int batch_tokens = 1
);

void gemv_8ch_exec(
    const w512_t x_pack0[lfm2_hw::MAX_PAIR_PACKS],
    const w512_t x_pack1[lfm2_hw::MAX_PAIR_PACKS],
    const w512_t x_pack2[lfm2_hw::MAX_PAIR_PACKS],
    const w512_t x_pack3[lfm2_hw::MAX_PAIR_PACKS],
    const w512_t x_pack4[lfm2_hw::MAX_PAIR_PACKS],
    const w512_t x_pack5[lfm2_hw::MAX_PAIR_PACKS],
    const w512_t x_pack6[lfm2_hw::MAX_PAIR_PACKS],
    const w512_t x_pack7[lfm2_hw::MAX_PAIR_PACKS],
    const scale_t x_scale[lfm2_hw::MAX_MATMUL_BATCH],
    const w256_t* w0_ddr,
    const w256_t* w1_ddr,
    const w256_t* w2_ddr,
    const w256_t* w3_ddr,
    const w256_t* w4_ddr,
    const w512_t* w5_ddr,
    const w512_t* w6_ddr,
    const w512_t* w7_ddr,
    uint32_t w_offset,
    const w128_t* wscale_ddr,
    uint32_t p_offset,
    act_t y[lfm2_hw::MAX_ACT_ELEMS],
    int in_dim,
    int out_dim,
    bool is_w4,
    int batch_tokens,
    bool argmax_only,
    int vocab_chunk_base,
    bool init_argmax,
    act_t best_val_io[lfm2_hw::MAX_PREFILL_BATCH],
    int best_id_io[lfm2_hw::MAX_PREFILL_BATCH]
);

#endif  // LFM2_GEMV_ENGINE_H
