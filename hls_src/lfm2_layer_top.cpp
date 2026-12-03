#include "lfm2_layer_top.h"
#include "gemv_engine.h"
#include "rmsnorm.h"
#include "rope.h"
#include "swiglu_ffn.h"

namespace {

constexpr uint32_t calc_w_off(uint32_t n_sc, uint32_t n_gqa) {
    return n_sc * lfm2_hw::SC_LAYER_W_STRIDE + n_gqa * lfm2_hw::GQA_LAYER_W_STRIDE;
}

constexpr uint32_t calc_p_off(uint32_t n_sc, uint32_t n_gqa) {
    return n_sc * lfm2_hw::SC_LAYER_P_STRIDE + n_gqa * lfm2_hw::GQA_LAYER_P_STRIDE;
}

inline uint32_t w_words_ch(int out_dim, int in_dim, bool is_w4) {
#pragma HLS INLINE
    const uint32_t words_w8 = static_cast<uint32_t>(out_dim >> 3) * static_cast<uint32_t>(in_dim >> 5);
    return is_w4 ? (words_w8 >> 1) : words_w8;
}

// Persistent On-Chip Programmable Header & 32-Layer Micro-Instruction Table
// Pre-initialized to exact LFM2-350M 16-layer configuration for 100% power-on compatibility!
static lfm2_hw::NpuProgHeader g_prog_header = {
    16,                             // num_layers = 16
    16,                             // lm_head_num_chunks = 16
    4096,                           // lm_head_chunk_vocab = 4096 (16 * 4096 = 65536)
    0,                              // sliding_window = 0
    1024,                           // model_hidden_dim = 1024
    lfm2_hw::LM_HEAD_W_BASE,        // lm_head_w_base = 679,936
    lfm2_hw::FINAL_NORM_P_BASE      // final_norm_p_base = 287,488
};

#define LFM2_SC_DESC(slot_id, n_sc, n_gqa) \
    { lfm2_hw::NPU_LAYER_SHORT_CONV, lfm2_hw::ROPE_MODE_LFM2_64, lfm2_hw::DESC_FLAG_W4_FFN, \
      slot_id, 3, 8, 1024, 4608, calc_w_off(n_sc, n_gqa), calc_p_off(n_sc, n_gqa) }

#define LFM2_GQA_DESC(slot_id, n_sc, n_gqa) \
    { lfm2_hw::NPU_LAYER_FULL_GQA, lfm2_hw::ROPE_MODE_LFM2_64, lfm2_hw::DESC_FLAG_W4_FFN, \
      slot_id, 3, 8, 1024, 4608, calc_w_off(n_sc, n_gqa), calc_p_off(n_sc, n_gqa) }

static lfm2_hw::NpuLayerDesc g_prog_table[lfm2_hw::MAX_PROG_LAYERS] = {
    LFM2_SC_DESC(0, 0, 0),   // Layer 0:  ShortConv slot 0
    LFM2_SC_DESC(1, 1, 0),   // Layer 1:  ShortConv slot 1
    LFM2_GQA_DESC(0, 2, 0),  // Layer 2:  Full GQA  slot 0
    LFM2_SC_DESC(2, 2, 1),   // Layer 3:  ShortConv slot 2
    LFM2_SC_DESC(3, 3, 1),   // Layer 4:  ShortConv slot 3
    LFM2_GQA_DESC(1, 4, 1),  // Layer 5:  Full GQA  slot 1
    LFM2_SC_DESC(4, 4, 2),   // Layer 6:  ShortConv slot 4
    LFM2_SC_DESC(5, 5, 2),   // Layer 7:  ShortConv slot 5
    LFM2_GQA_DESC(2, 6, 2),  // Layer 8:  Full GQA  slot 2
    LFM2_SC_DESC(6, 6, 3),   // Layer 9:  ShortConv slot 6
    LFM2_GQA_DESC(3, 7, 3),  // Layer 10: Full GQA  slot 3
    LFM2_SC_DESC(7, 7, 4),   // Layer 11: ShortConv slot 7
    LFM2_GQA_DESC(4, 8, 4),  // Layer 12: Full GQA  slot 4
    LFM2_SC_DESC(8, 8, 5),   // Layer 13: ShortConv slot 8
    LFM2_GQA_DESC(5, 9, 5),  // Layer 14: Full GQA  slot 5
    LFM2_SC_DESC(9, 9, 6),   // Layer 15: ShortConv slot 9
    // Layers 16..31 (unused in LFM2-350M, populated dynamically by LAYER_OP_LOAD_PROG for LFM3-2B)
    LFM2_SC_DESC(0, 0, 0), LFM2_SC_DESC(0, 0, 0), LFM2_SC_DESC(0, 0, 0), LFM2_SC_DESC(0, 0, 0),
    LFM2_SC_DESC(0, 0, 0), LFM2_SC_DESC(0, 0, 0), LFM2_SC_DESC(0, 0, 0), LFM2_SC_DESC(0, 0, 0),
    LFM2_SC_DESC(0, 0, 0), LFM2_SC_DESC(0, 0, 0), LFM2_SC_DESC(0, 0, 0), LFM2_SC_DESC(0, 0, 0),
    LFM2_SC_DESC(0, 0, 0), LFM2_SC_DESC(0, 0, 0), LFM2_SC_DESC(0, 0, 0), LFM2_SC_DESC(0, 0, 0)
};

}  // namespace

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
) {
    // ========================================================================
    // AXI4-Lite Control & Non-Contending m_axi Bundles (`5 PS + 3 PL 512b Super-Burst`):
    //   PS DDR4 (`S_AXI_HP0, HP1, HPC0, HP3, HPC1_FPD` 5 Independent DDRC Ports):
    //     HP0  (DDRC Port 3): SI0 = `gmem_w0` (GEMV ch0), SI1 = `gmem_kv_k` (Attn K-Cache)
    //     HP1  (DDRC Port 4): SI0 = `gmem_w1` (GEMV ch1)
    //     HPC0 (DDRC Port 1): SI0 = `gmem_w2` (GEMV ch2)
    //     HP2  (DDRC Port 4): SI0 = `gmem_param` (Scales & Norms)
    //     HP3  (DDRC Port 5): SI0 = `gmem_w3` (GEMV ch3), SI1 = `gmem_act`  (x_in/out/kv_scale)
    //     HPC1 (DDRC Port 2): SI0 = `gmem_w4` (GEMV ch4)
    //   PL DDR4 (`ddr4_0/C0_DDR4_S_AXI` 2GB MIG via `axi_smc_pl`):
    //     PL_SMC: SI0 = `gmem_w5` (512-bit 3-Ch Column-Aligned Interleaved Super-Burst ch5..ch7),
    //             SI1 = `gmem_kv_v` (Attn V-Cache)
    // ========================================================================
#pragma HLS INTERFACE s_axilite port=return bundle=control
#pragma HLS INTERFACE s_axilite port=layer_idx bundle=control
#pragma HLS INTERFACE s_axilite port=pos_id bundle=control
#pragma HLS INTERFACE s_axilite port=kv_seq_cap bundle=control
#pragma HLS INTERFACE s_axilite port=op_mode bundle=control
#pragma HLS INTERFACE s_axilite port=flags bundle=control

#pragma HLS INTERFACE m_axi port=w0_ddr offset=slave bundle=gmem_w0 depth=81920 max_read_burst_length=128 num_read_outstanding=8
#pragma HLS INTERFACE m_axi port=w1_ddr offset=slave bundle=gmem_w1 depth=81920 max_read_burst_length=128 num_read_outstanding=8
#pragma HLS INTERFACE m_axi port=w2_ddr offset=slave bundle=gmem_w2 depth=81920 max_read_burst_length=128 num_read_outstanding=8
#pragma HLS INTERFACE m_axi port=w3_ddr offset=slave bundle=gmem_w3 depth=81920 max_read_burst_length=128 num_read_outstanding=8
#pragma HLS INTERFACE m_axi port=w4_ddr offset=slave bundle=gmem_w4 depth=81920 max_read_burst_length=128 num_read_outstanding=8

#pragma HLS INTERFACE m_axi port=w5_ddr offset=slave bundle=gmem_w5 depth=245760 max_read_burst_length=64 max_write_burst_length=32 num_read_outstanding=4 num_write_outstanding=2
#pragma HLS INTERFACE m_axi port=w6_ddr offset=slave bundle=gmem_w5 depth=81920 max_read_burst_length=64 max_write_burst_length=32 num_read_outstanding=4 num_write_outstanding=2
#pragma HLS INTERFACE m_axi port=w7_ddr offset=slave bundle=gmem_w5 depth=81920 max_read_burst_length=64 max_write_burst_length=32 num_read_outstanding=4 num_write_outstanding=2

#pragma HLS INTERFACE m_axi port=k_cache_ddr offset=slave bundle=gmem_kv_k depth=24576 max_read_burst_length=128 max_write_burst_length=64 num_read_outstanding=8
#pragma HLS INTERFACE m_axi port=v_cache_ddr offset=slave bundle=gmem_kv_v depth=24576 max_read_burst_length=128 max_write_burst_length=64 num_read_outstanding=8

#pragma HLS INTERFACE m_axi port=param_ddr offset=slave bundle=gmem_param depth=102400 max_read_burst_length=256 num_read_outstanding=8

#pragma HLS INTERFACE m_axi port=x_in_ddr offset=slave bundle=gmem_act depth=81920 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=out_ddr offset=slave bundle=gmem_act depth=81920 max_write_burst_length=64
#pragma HLS INTERFACE m_axi port=state_io_ddr offset=slave bundle=gmem_act depth=65536 max_read_burst_length=64 max_write_burst_length=64
#pragma HLS INTERFACE m_axi port=kv_scale_ddr offset=slave bundle=gmem_act depth=24576 max_read_burst_length=64 max_write_burst_length=64

    using namespace lfm2_hw;
    const LayerOpMode mode = static_cast<LayerOpMode>(op_mode);
    const int eff_kv_cap = (kv_seq_cap > 0) ? kv_seq_cap : MAX_SEQ_LEN;

    // ------------------------------------------------------------------------
    // Mode 7: Load Programmable Micro-Instruction Table (`NpuProgHeader` + `NpuLayerDesc`)
    // ------------------------------------------------------------------------
    if (mode == LAYER_OP_LOAD_PROG) {
        const ap_uint<64> hw0 = state_io_ddr[0];
        const ap_uint<64> hw1 = state_io_ddr[1];
        const NpuProgHeader hdr = unpack_prog_header(hw0, hw1);
        g_prog_header = hdr;
        const int n_prog = (hdr.num_layers > MAX_PROG_LAYERS)
                               ? MAX_PROG_LAYERS
                               : static_cast<int>(hdr.num_layers);
    LOAD_PROG_TABLE_LOOP:
        for (int i = 0; i < n_prog; ++i) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=32 avg=24
#pragma HLS PIPELINE II=1
            const ap_uint<64> lo = state_io_ddr[2 + 2 * i + 0];
            const ap_uint<64> hi = state_io_ddr[2 + 2 * i + 1];
            g_prog_table[i] = unpack_layer_desc(lo, hi);
        }
        return n_prog;
    }

    // ------------------------------------------------------------------------
    // Mode 6: Hardware Column-Aligned 512-Bit Interleaved Super-Burst DMA Init of PL DDR4
    //   Interleaves 3 PL channels (`w5, w6, w7` staged in `w0..w2`) into a
    //   contiguous 512-bit (`w512_t`) column-aligned super-burst array in `w5_ddr`:
    //     3 x `w512_t` beats per 2 x `w256_t` words of `(w5, w6, w7)`.
    //   Eliminates PL DDR4 row-buffer thrashing and cuts PL HLS read cycles by 2.67x!
    // ------------------------------------------------------------------------
    if (mode == LAYER_OP_INIT_PL_DDR) {
        const uint32_t dst_off512 = (layer_idx > 0) ? ((static_cast<uint32_t>(layer_idx) >> 1) * 3u) : 0u;
        const int n_words = (pos_id > 0) ? pos_id : static_cast<int>(TOTAL_W_WORDS_CH);
        if ((flags & 2) == 0) {
            w256_t init_c0[2][64];
            w256_t init_c1[2][64];
            w256_t init_c2[2][64];
#pragma HLS ARRAY_PARTITION variable=init_c0 complete dim=1
#pragma HLS ARRAY_PARTITION variable=init_c1 complete dim=1
#pragma HLS ARRAY_PARTITION variable=init_c2 complete dim=1
            const uint32_t total_pairs = static_cast<uint32_t>(n_words) >> 1;
        INIT_PL_DDR_TILE_LOOP:
            for (uint32_t pair_base = 0; pair_base < total_pairs; pair_base += 64u) {
#pragma HLS LOOP_TRIPCOUNT min=64 max=26380 avg=6336
                const uint32_t rem_pairs = total_pairs - pair_base;
                const int chunk_pairs = (rem_pairs > 64u) ? 64 : static_cast<int>(rem_pairs);
                const int chunk_words = chunk_pairs << 1;
                const int chunk_beats = chunk_pairs * 3;
                const uint32_t w256_base = pair_base << 1;
                const uint32_t w512_base = dst_off512 + pair_base * 3u;

            INIT_PL_READ_3CH:
                for (int j = 0; j < chunk_words; ++j) {
#pragma HLS LOOP_TRIPCOUNT min=128 max=128 avg=128
#pragma HLS PIPELINE II=1
                    const int odd = j & 1;
                    const int p = j >> 1;
                    init_c0[odd][p] = w0_ddr[w256_base + static_cast<uint32_t>(j)];
                    init_c1[odd][p] = w1_ddr[w256_base + static_cast<uint32_t>(j)];
                    init_c2[odd][p] = w2_ddr[w256_base + static_cast<uint32_t>(j)];
                }

                int p_idx = 0;
                ap_uint<2> ph = 0;
            INIT_PL_WRITE_512:
                for (int b = 0; b < chunk_beats; ++b) {
#pragma HLS LOOP_TRIPCOUNT min=192 max=192 avg=192
#pragma HLS PIPELINE II=1
                    w512_t out_512 = 0;
                    if (ph == 0) {
                        out_512.range(255, 0)   = init_c0[0][p_idx];
                        out_512.range(511, 256) = init_c1[0][p_idx];
                        ph = 1;
                    } else if (ph == 1) {
                        out_512.range(255, 0)   = init_c2[0][p_idx];
                        out_512.range(511, 256) = init_c0[1][p_idx];
                        ph = 2;
                    } else {
                        out_512.range(255, 0)   = init_c1[1][p_idx];
                        out_512.range(511, 256) = init_c2[1][p_idx];
                        ph = 0;
                        p_idx = p_idx + 1;
                    }
                    w5_ddr[w512_base + static_cast<uint32_t>(b)] = out_512;
                }
            }
        } else {
            w512_t d0 = 0;
            w512_t d1 = 0;
            d0.range(255, 0) = w0_ddr[0];
            d1.range(255, 0) = w1_ddr[0];
            w6_ddr[dst_off512] = d0;
            w7_ddr[dst_off512] = d1;
        }
        return n_words;
    }

    const int active_layers = (g_prog_header.num_layers > 0 && g_prog_header.num_layers <= MAX_PROG_LAYERS)
                                  ? static_cast<int>(g_prog_header.num_layers)
                                  : NUM_LAYERS;
    const int clamped_idx = (layer_idx < 0)
                                ? 0
                                : ((layer_idx >= active_layers) ? (active_layers - 1) : layer_idx);

    // ------------------------------------------------------------------------
    // Mode 1 / 2 / 3: State Reset, Preload, or Readback
    // ------------------------------------------------------------------------
    if (mode == LAYER_OP_RESET || mode == LAYER_OP_LOAD || mode == LAYER_OP_DUMP) {
        if (mode == LAYER_OP_RESET && layer_idx < 0) {
            short_conv_state_manage(-1, LAYER_OP_RESET, state_io_ddr, MAX_HIDDEN_SIZE, MAX_CONV_KERNEL_SIZE);
            return 0;
        }
        const NpuLayerDesc desc = g_prog_table[clamped_idx];
        const bool is_attn = (desc.layer_type != NPU_LAYER_SHORT_CONV);
        const int slot = static_cast<int>(desc.slot);
        if (is_attn) {
            gqa_kv_cache_manage(slot, mode, pos_id, eff_kv_cap, k_cache_ddr, v_cache_ddr, kv_scale_ddr, state_io_ddr);
        } else {
            short_conv_state_manage(
                slot, mode, state_io_ddr,
                static_cast<int>(desc.hidden_dim),
                static_cast<int>(desc.conv_kernel)
            );
        }
        return 0;
    }

    if (mode != LAYER_OP_DECODE && mode != LAYER_OP_LM_HEAD &&
        mode != LAYER_OP_FULL_STEP && mode != LAYER_OP_MATMUL) {
        return 0;
    }

    // ------------------------------------------------------------------------
    // Uniform Shared On-Chip BRAM / URAM Buffers (Single-Call-Site Sequencer)
    // ------------------------------------------------------------------------
    act_t res_buf[MAX_PREFILL_BATCH * MAX_HIDDEN_SIZE];
    act_t norm_w_buf[MAX_HIDDEN_SIZE];
    act_t q_norm_buf[MAX_PREFILL_BATCH * (MAX_HIDDEN_SIZE + KV_DIM)];
    act_t k_norm_buf[MAX_PREFILL_BATCH * KV_DIM];
    act_t q_tok_buf[MAX_HIDDEN_SIZE];
    act_t k_tok_buf[MAX_HIDDEN_SIZE];
    act_t q_rope_buf[MAX_HIDDEN_SIZE];
    act_t k_rope_buf[MAX_HIDDEN_SIZE];
    float head_gate_buf[MAX_PREFILL_BATCH][NUM_Q_HEADS];
#pragma HLS ARRAY_PARTITION variable=head_gate_buf complete dim=2

    act_t buf_a[MAX_ACT_ELEMS];
    act_t gemv_out_buf[MAX_ACT_ELEMS];
    act_t gate_buf[MAX_PREFILL_BATCH * MAX_INTERMEDIATE_SIZE];

    w512_t x_pack0[MAX_PAIR_PACKS];
    w512_t x_pack1[MAX_PAIR_PACKS];
    w512_t x_pack2[MAX_PAIR_PACKS];
    w512_t x_pack3[MAX_PAIR_PACKS];
    w512_t x_pack4[MAX_PAIR_PACKS];
    w512_t x_pack5[MAX_PAIR_PACKS];
    w512_t x_pack6[MAX_PAIR_PACKS];
    w512_t x_pack7[MAX_PAIR_PACKS];

#pragma HLS BIND_STORAGE variable=res_buf type=ram_2p impl=uram latency=3
#pragma HLS BIND_STORAGE variable=norm_w_buf type=ram_2p impl=bram latency=2
#pragma HLS BIND_STORAGE variable=q_norm_buf type=ram_2p impl=uram latency=3
#pragma HLS BIND_STORAGE variable=k_norm_buf type=ram_2p impl=bram latency=2
#pragma HLS BIND_STORAGE variable=q_tok_buf type=ram_t2p impl=bram latency=2
#pragma HLS BIND_STORAGE variable=k_tok_buf type=ram_t2p impl=bram latency=2
#pragma HLS BIND_STORAGE variable=q_rope_buf type=ram_2p impl=bram latency=2
#pragma HLS BIND_STORAGE variable=k_rope_buf type=ram_2p impl=bram latency=2

#pragma HLS BIND_STORAGE variable=buf_a type=ram_2p impl=uram latency=3
#pragma HLS BIND_STORAGE variable=gemv_out_buf type=ram_2p impl=uram latency=3
#pragma HLS BIND_STORAGE variable=gate_buf type=ram_2p impl=uram latency=3

#pragma HLS ARRAY_PARTITION variable=res_buf cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=norm_w_buf cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=q_norm_buf cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=k_norm_buf cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=q_tok_buf cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=k_tok_buf cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=q_rope_buf cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=k_rope_buf cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=buf_a cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=gemv_out_buf cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=gate_buf cyclic factor=4 dim=1

#pragma HLS BIND_STORAGE variable=x_pack0 type=ram_2p impl=bram latency=2
#pragma HLS BIND_STORAGE variable=x_pack1 type=ram_2p impl=bram latency=2
#pragma HLS BIND_STORAGE variable=x_pack2 type=ram_2p impl=bram latency=2
#pragma HLS BIND_STORAGE variable=x_pack3 type=ram_2p impl=bram latency=2
#pragma HLS BIND_STORAGE variable=x_pack4 type=ram_2p impl=bram latency=2
#pragma HLS BIND_STORAGE variable=x_pack5 type=ram_2p impl=bram latency=2
#pragma HLS BIND_STORAGE variable=x_pack6 type=ram_2p impl=bram latency=2
#pragma HLS BIND_STORAGE variable=x_pack7 type=ram_2p impl=bram latency=2

    const int req_batch = 1 + ((flags >> FLAG_BATCH_SHIFT) & FLAG_BATCH_MASK);
    const int matmul_batch = (req_batch > MAX_MATMUL_BATCH) ? MAX_MATMUL_BATCH : req_batch;
    const int prefill_batch = (req_batch > MAX_PREFILL_BATCH) ? MAX_PREFILL_BATCH : req_batch;
    const bool spec_verify_req = ((flags & FLAG_SPEC_VERIFY) != 0);
    const int batch_tokens = (mode == LAYER_OP_MATMUL)
                                 ? matmul_batch
                                 : ((mode == LAYER_OP_LM_HEAD && !spec_verify_req) ? 1 : prefill_batch);
    const bool force_w8_all = ((flags & FLAG_FORCE_W8_ALL) != 0);

    const int start_layer = (mode == LAYER_OP_FULL_STEP) ? 0 : clamped_idx;
    const int end_layer   = (mode == LAYER_OP_FULL_STEP) ? (active_layers - 1) : clamped_idx;
    const int hdr_hidden_dim = (g_prog_header.model_hidden_dim > MAX_HIDDEN_SIZE)
                                   ? MAX_HIDDEN_SIZE
                                   : ((g_prog_header.model_hidden_dim > 0)
                                          ? static_cast<int>(g_prog_header.model_hidden_dim)
                                          : HIDDEN_SIZE);
    const int start_layer_h = (g_prog_table[start_layer].hidden_dim > MAX_HIDDEN_SIZE)
                                  ? MAX_HIDDEN_SIZE
                                  : ((g_prog_table[start_layer].hidden_dim > 0)
                                         ? static_cast<int>(g_prog_table[start_layer].hidden_dim)
                                         : HIDDEN_SIZE);
    const int io_hidden_dim = (mode == LAYER_OP_MATMUL)
                                  ? layer_idx
                                  : ((mode == LAYER_OP_LM_HEAD) ? hdr_hidden_dim : start_layer_h);

    // 1. Burst-load input vector (`[batch_tokens * io_hidden_dim]` FP32)
    if (mode == LAYER_OP_MATMUL) {
    LOAD_X_IN_MATMUL:
        for (int i = 0; i < matmul_batch * io_hidden_dim; ++i) {
#pragma HLS LOOP_TRIPCOUNT min=1024 max=32768 avg=16384
#pragma HLS PIPELINE II=1
            buf_a[i & 0x7FFF] = fp32_to_act_t(x_in_ddr[i]);
        }
    } else {
        const int dec_in_dim = (mode == LAYER_OP_LM_HEAD) ? hdr_hidden_dim : start_layer_h;
    LOAD_X_IN:
        for (int i = 0; i < batch_tokens * dec_in_dim; ++i) {
#pragma HLS LOOP_TRIPCOUNT min=1024 max=8192 avg=1024
#pragma HLS PIPELINE II=1
            res_buf[i & 0x1FFF] = fp32_to_act_t(x_in_ddr[i]);
        }
    }

    const bool zero_layer_base = (mode == LAYER_OP_DECODE) && ((flags & FLAG_SINGLE_ZERO_BASE) != 0);
    const bool zero_lm_base    = (mode == LAYER_OP_LM_HEAD) && ((flags & FLAG_SINGLE_ZERO_BASE) != 0);

    const uint32_t lm_w_base  = zero_lm_base ? 0u : g_prog_header.lm_head_w_base;
    const uint32_t fn_p_base  = zero_lm_base ? 0u : g_prog_header.final_norm_p_base;
    const uint32_t lms_p_base = fn_p_base + static_cast<uint32_t>(hdr_hidden_dim);

    const int raw_lm_chunk_vocab = (g_prog_header.lm_head_chunk_vocab > 0)
                                       ? static_cast<int>(g_prog_header.lm_head_chunk_vocab)
                                       : LM_HEAD_CHUNK_VOCAB;
    const int lm_chunk_vocab = (raw_lm_chunk_vocab > MAX_LM_HEAD_CHUNK_VOCAB)
                                   ? MAX_LM_HEAD_CHUNK_VOCAB
                                   : raw_lm_chunk_vocab;
    const int hdr_num_chunks = (g_prog_header.lm_head_num_chunks > 0)
                                   ? static_cast<int>(g_prog_header.lm_head_num_chunks)
                                   : LM_HEAD_NUM_CHUNKS;

    const bool run_lm_after_layers = (mode == LAYER_OP_FULL_STEP) && ((flags & FLAG_SKIP_LM_HEAD) == 0);
    const bool write_full_logits   = ((flags & FLAG_RETURN_FULL_LOGITS) != 0);
    const bool spec_verify         = ((flags & FLAG_SPEC_VERIFY) != 0);
    const int spec_rollback_steps  = (flags >> FLAG_SPEC_ROLLBACK_SHIFT) & FLAG_SPEC_ROLLBACK_MASK;
    const int lm_batch             = spec_verify ? prefill_batch : 1;
    const int num_chunks = (mode == LAYER_OP_LM_HEAD && pos_id > 0 && pos_id <= MAX_LM_HEAD_NUM_CHUNKS)
                               ? pos_id
                               : hdr_num_chunks;

    int cur_layer = (mode == LAYER_OP_LM_HEAD || mode == LAYER_OP_MATMUL) ? 0 : start_layer;
    const bool start_ffn_only = ((g_prog_table[cur_layer].flags & DESC_FLAG_FFN_ONLY) != 0);
    int sub       = (mode == LAYER_OP_MATMUL)
                        ? 9
                        : ((mode == LAYER_OP_LM_HEAD) ? 7 : (start_ffn_only ? 4 : 0));
    int v_blk     = 0;

    scale_t x_scale[MAX_MATMUL_BATCH];
    act_t best_logit_act[MAX_PREFILL_BATCH];
    int best_token_id[MAX_PREFILL_BATCH];
#pragma HLS ARRAY_PARTITION variable=best_logit_act complete dim=1
#pragma HLS ARRAY_PARTITION variable=best_token_id complete dim=1
    for (int b = 0; b < MAX_PREFILL_BATCH; ++b) {
#pragma HLS UNROLL
        x_scale[b] = 1.0f;
        best_logit_act[b] = static_cast<act_t>(-127.0f);
        best_token_id[b] = 0;
        for (int qh = 0; qh < NUM_Q_HEADS; ++qh) {
#pragma HLS UNROLL
            head_gate_buf[b][qh] = 1.0f;
        }
    }

    bool write_hidden_at_end = false;
    int out_hidden_dim = io_hidden_dim;

    bool exec_done = false;
UNIFIED_EXEC_LOOP:
    for (int u_step = 0; u_step < 1024; ++u_step) {
#pragma HLS PIPELINE off
#pragma HLS LOOP_FLATTEN off
#pragma HLS LOOP_TRIPCOUNT min=1 max=240 avg=100
        if (exec_done) {
            break;
        }
        const NpuLayerDesc desc = g_prog_table[cur_layer];
        const bool is_attn = (desc.layer_type != NPU_LAYER_SHORT_CONV);
        const bool is_swa  = (desc.layer_type == NPU_LAYER_SWA_GQA);
        const int slot     = static_cast<int>(desc.slot) & 0xF;
        const int H        = (desc.hidden_dim > MAX_HIDDEN_SIZE)
                                 ? MAX_HIDDEN_SIZE
                                 : ((desc.hidden_dim > 0) ? static_cast<int>(desc.hidden_dim) : HIDDEN_SIZE);
        const int F        = (desc.ffn_dim > MAX_INTERMEDIATE_SIZE)
                                 ? MAX_INTERMEDIATE_SIZE
                                 : ((desc.ffn_dim > 0) ? static_cast<int>(desc.ffn_dim) : INTERMEDIATE_SIZE);
        const int K        = (desc.conv_kernel > MAX_CONV_KERNEL_SIZE)
                                 ? MAX_CONV_KERNEL_SIZE
                                 : ((desc.conv_kernel > 0) ? static_cast<int>(desc.conv_kernel) : CONV_KERNEL_SIZE);
        const int kv_heads = (desc.num_kv_heads == 4) ? 4 : 8;
        const int D        = (kv_heads == 4) ? 128 : 64;
        const int rope_m   = static_cast<int>(desc.rope_mode);
        const int swa_win  = is_swa ? static_cast<int>(g_prog_header.sliding_window) : 0;

        const bool op_w4  = (!force_w8_all) && ((desc.flags & DESC_FLAG_W4_OP) != 0);
        const bool ffn_w4 = (!force_w8_all) && ((desc.flags & DESC_FLAG_W4_FFN) != 0);
        const bool use_sandwich_norm = ((desc.flags & DESC_FLAG_SANDWICH_NORM) != 0);
        const bool use_attn_gate     = ((desc.flags & DESC_FLAG_ATTN_GATE) != 0);

        const uint32_t w_base = zero_layer_base ? 0u : desc.w_base;
        const uint32_t p_base = zero_layer_base ? 0u : desc.p_base;
        const int tok_batch   = (sub == 7) ? lm_batch : prefill_batch;
        const int eff_batch   = (sub == 9) ? matmul_batch : tok_batch;
        out_hidden_dim = H;

        // Algebraic per-layer relative weight offsets (`w256_t`)
        const uint32_t w_sc_in   = 0u;
        const uint32_t w_sc_out  = w_sc_in  + w_words_ch(3 * H, H, op_w4);
        const uint32_t w_sc_w1   = w_sc_out + w_words_ch(H, H, op_w4);
        const uint32_t w_sc_w3   = w_sc_w1  + w_words_ch(F, H, ffn_w4);
        const uint32_t w_sc_w2   = w_sc_w3  + w_words_ch(F, H, ffn_w4);

        const uint32_t w_gqa_q   = 0u;
        const uint32_t w_gqa_k   = w_gqa_q  + w_words_ch(H, H, op_w4);
        const uint32_t w_gqa_v   = w_gqa_k  + w_words_ch(KV_DIM, H, op_w4);
        const uint32_t w_gqa_o   = w_gqa_v  + w_words_ch(KV_DIM, H, op_w4);
        const uint32_t w_gqa_w1  = w_gqa_o  + w_words_ch(H, H, op_w4);
        const uint32_t w_gqa_w3  = w_gqa_w1 + w_words_ch(F, H, ffn_w4);
        const uint32_t w_gqa_w2  = w_gqa_w3 + w_words_ch(F, H, ffn_w4);
        const uint32_t w_gqa_gt  = w_gqa_w2 + w_words_ch(H, F, ffn_w4);

        // Algebraic per-layer relative parameter offsets (`float`)
        const uint32_t UH = static_cast<uint32_t>(H);
        const uint32_t UF = static_cast<uint32_t>(F);
        const uint32_t UK = static_cast<uint32_t>(K);
        const uint32_t UD = static_cast<uint32_t>(D);

        const uint32_t p_sc_in_ws   = 2u * UH;
        const uint32_t p_sc_conv_w  = 5u * UH;
        const uint32_t p_sc_out_ws  = (5u + UK) * UH;
        const uint32_t p_sc_w1_ws   = (6u + UK) * UH;
        const uint32_t p_sc_w3_ws   = p_sc_w1_ws + UF;
        const uint32_t p_sc_w2_ws   = p_sc_w3_ws + UF;
        const uint32_t p_sc_post_op = p_sc_w2_ws + UH;
        const uint32_t p_sc_post_fn = p_sc_post_op + UH;

        const uint32_t p_gqa_qn     = 2u * UH;
        const uint32_t p_gqa_kn     = p_gqa_qn + UD;
        const uint32_t p_gqa_q_ws   = p_gqa_kn + UD;
        const uint32_t p_gqa_k_ws   = p_gqa_q_ws + UH;
        const uint32_t p_gqa_v_ws   = p_gqa_k_ws + static_cast<uint32_t>(KV_DIM);
        const uint32_t p_gqa_o_ws   = p_gqa_v_ws + static_cast<uint32_t>(KV_DIM);
        const uint32_t p_gqa_w1_ws  = p_gqa_o_ws + UH;
        const uint32_t p_gqa_w3_ws  = p_gqa_w1_ws + UF;
        const uint32_t p_gqa_w2_ws  = p_gqa_w3_ws + UF;
        const uint32_t p_gqa_post_op = p_gqa_w2_ws + UH;
        const uint32_t p_gqa_post_fn = p_gqa_post_op + UH;
        const uint32_t p_gqa_gt_ws  = p_gqa_post_fn + UH;

        // --------------------------------------------------------------------
        // Phase 1: Single Call Site for Pre-GEMV Hidden RMSNorm (`res_buf` -> `buf_a`)
        // --------------------------------------------------------------------
        bool do_pre_norm = false;
        uint32_t pre_norm_poff = 0u;
        int pre_norm_dim = H;
        if (sub == 0) {
            do_pre_norm = true;
            pre_norm_poff = p_base;
        } else if (sub == 4) {
            do_pre_norm = true;
            pre_norm_poff = p_base + UH;
        } else if (sub == 7 && v_blk == 0) {
            do_pre_norm = true;
            pre_norm_poff = fn_p_base;
            pre_norm_dim = hdr_hidden_dim;
            if (prefill_batch > 1 && !spec_verify) {
                const int last_base_q = ((prefill_batch - 1) * pre_norm_dim) >> 2;
#pragma HLS DEPENDENCE variable=res_buf inter false
            SELECT_LAST_BATCH_TOK_4X:
                for (int i4 = 0; i4 < (pre_norm_dim >> 2); ++i4) {
#pragma HLS LOOP_TRIPCOUNT min=256 max=512 avg=512
#pragma HLS PIPELINE II=1
                    const int sq = (last_base_q + i4) & 0x7FF;
                    const int dq = i4 & 0x1FF;
                    res_buf[(dq << 2) + 0] = res_buf[(sq << 2) + 0];
                    res_buf[(dq << 2) + 1] = res_buf[(sq << 2) + 1];
                    res_buf[(dq << 2) + 2] = res_buf[(sq << 2) + 2];
                    res_buf[(dq << 2) + 3] = res_buf[(sq << 2) + 3];
                }
            }
        }

        if (do_pre_norm) {
            const uint32_t pre_p128 = pre_norm_poff >> 2;
        LOAD_PRE_NORM_W_128:
            for (int i4 = 0; i4 < (pre_norm_dim >> 2); ++i4) {
#pragma HLS LOOP_TRIPCOUNT min=256 max=512 avg=256
#pragma HLS PIPELINE II=1
                const int wq = i4 & 0x1FF;
                float f0, f1, f2, f3;
                unpack_w128_fp32(param_ddr[pre_p128 + static_cast<uint32_t>(i4)], f0, f1, f2, f3);
                norm_w_buf[(wq << 2) + 0] = fp32_to_act_t(f0);
                norm_w_buf[(wq << 2) + 1] = fp32_to_act_t(f1);
                norm_w_buf[(wq << 2) + 2] = fp32_to_act_t(f2);
                norm_w_buf[(wq << 2) + 3] = fp32_to_act_t(f3);
            }
            rmsnorm(res_buf, norm_w_buf, buf_a, tok_batch, pre_norm_dim, DEFAULT_NORM_EPS);
        }

        // --------------------------------------------------------------------
        // Phase 2: Single Call Site for `quantize_x_8ch` (`buf_a` -> `x_pack0..7`, `x_scale`)
        // --------------------------------------------------------------------
        bool do_quant = false;
        int quant_in_dim = H;
        if (sub == 0 || sub == 3 || sub == 4) {
            do_quant = true;
            quant_in_dim = H;
        } else if (sub == 6) {
            do_quant = true;
            quant_in_dim = F;
        } else if (sub == 7 && v_blk == 0) {
            do_quant = true;
            quant_in_dim = hdr_hidden_dim;
        } else if (sub == 9) {
            do_quant = true;
            quant_in_dim = layer_idx;
        }

        if (do_quant) {
            quantize_x_8ch(
                buf_a,
                x_pack0, x_pack1, x_pack2, x_pack3, x_pack4, x_pack5, x_pack6, x_pack7,
                x_scale, quant_in_dim, eff_batch
            );
        }

        // --------------------------------------------------------------------
        // Phase 3: Single Call Site for `gemv_8ch_exec` (`x_pack0..7` -> `gemv_out_buf`)
        // --------------------------------------------------------------------
        uint32_t cur_woff = 0u;
        uint32_t cur_poff = 0u;
        int gemv_in_dim = H;
        int gemv_out_dim = H;
        bool cur_is_w4 = false;

        if (sub == 0) {
            if (is_attn) {
                cur_woff = w_base + w_gqa_q;
                cur_poff = p_base + p_gqa_q_ws;
                gemv_out_dim = H;
            } else {
                cur_woff = w_base + w_sc_in;
                cur_poff = p_base + p_sc_in_ws;
                gemv_out_dim = 3 * H;
            }
            cur_is_w4 = op_w4;
        } else if (sub == 1) {
            cur_woff = w_base + w_gqa_k;
            cur_poff = p_base + p_gqa_k_ws;
            gemv_out_dim = KV_DIM;
            cur_is_w4 = op_w4;
        } else if (sub == 8) {
            // LFM3 `gate_proj` [16, H] (always W8, 2 rows per channel!)
            cur_woff = w_base + w_gqa_gt;
            cur_poff = p_base + p_gqa_gt_ws;
            gemv_out_dim = NUM_Q_HEADS;
            cur_is_w4 = false;
        } else if (sub == 2) {
            cur_woff = w_base + w_gqa_v;
            cur_poff = p_base + p_gqa_v_ws;
            gemv_out_dim = KV_DIM;
            cur_is_w4 = op_w4;
        } else if (sub == 3) {
            cur_woff = w_base + (is_attn ? w_gqa_o : w_sc_out);
            cur_poff = p_base + (is_attn ? p_gqa_o_ws : p_sc_out_ws);
            gemv_out_dim = H;
            cur_is_w4 = op_w4;
        } else if (sub == 4) {
            cur_woff = w_base + (is_attn ? w_gqa_w1 : w_sc_w1);
            cur_poff = p_base + (is_attn ? p_gqa_w1_ws : p_sc_w1_ws);
            gemv_out_dim = F;
            cur_is_w4 = ffn_w4;
        } else if (sub == 5) {
            cur_woff = w_base + (is_attn ? w_gqa_w3 : w_sc_w3);
            cur_poff = p_base + (is_attn ? p_gqa_w3_ws : p_sc_w3_ws);
            gemv_out_dim = F;
            cur_is_w4 = ffn_w4;
        } else if (sub == 6) {
            cur_woff = w_base + (is_attn ? w_gqa_w2 : w_sc_w2);
            cur_poff = p_base + (is_attn ? p_gqa_w2_ws : p_sc_w2_ws);
            gemv_in_dim = F;
            gemv_out_dim = H;
            cur_is_w4 = ffn_w4;
        } else if (sub == 9) {
            const bool zero_mm_base = ((flags & FLAG_SINGLE_ZERO_BASE) != 0);
            cur_woff = zero_mm_base ? 0u : g_prog_header.lm_head_w_base;
            cur_poff = zero_mm_base ? 0u : g_prog_header.final_norm_p_base;
            gemv_in_dim = layer_idx;
            gemv_out_dim = pos_id;
            cur_is_w4 = !force_w8_all;
        } else {
            const int lm_in_dim = hdr_hidden_dim;
            const uint32_t lm_chunk_w_ch = w_words_ch(lm_chunk_vocab, lm_in_dim, !force_w8_all);
            cur_woff = lm_w_base + static_cast<uint32_t>(v_blk) * lm_chunk_w_ch;
            cur_poff = lms_p_base + static_cast<uint32_t>(v_blk * lm_chunk_vocab);
            gemv_in_dim = lm_in_dim;
            gemv_out_dim = lm_chunk_vocab;
            cur_is_w4 = !force_w8_all;
        }

        const bool cur_argmax_only = (sub == 7) && (!write_full_logits);
        const int cur_vocab_base = v_blk * lm_chunk_vocab;
        const bool cur_init_argmax = (v_blk == 0);
        gemv_8ch_exec(
            x_pack0, x_pack1, x_pack2, x_pack3, x_pack4, x_pack5, x_pack6, x_pack7, x_scale,
            w0_ddr, w1_ddr, w2_ddr, w3_ddr, w4_ddr, w5_ddr, w6_ddr, w7_ddr, cur_woff,
            param_ddr, cur_poff,
            gemv_out_buf, gemv_in_dim, gemv_out_dim, cur_is_w4, eff_batch,
            cur_argmax_only, cur_vocab_base, cur_init_argmax,
            best_logit_act, best_token_id
        );

        // --------------------------------------------------------------------
        // Phase 4a: Single Unified Post-GEMV `rmsnorm` Call Site
        //   Handles `q_norm` (sub==0), `k_norm` (sub==1),
        //   `post_operator_norm` (sub==3), and `post_ffn_norm` (sub==6)!
        // --------------------------------------------------------------------
        bool do_post_norm = false;
        uint32_t post_norm_poff = 0u;
        int post_norm_vecs = 1;
        int post_norm_dim = D;
        if (sub == 0 && is_attn) {
            do_post_norm = true;
            post_norm_poff = p_base + p_gqa_qn;
            post_norm_vecs = tok_batch * NUM_Q_HEADS;
            post_norm_dim = D;
        } else if (sub == 1) {
            do_post_norm = true;
            post_norm_poff = p_base + p_gqa_kn;
            post_norm_vecs = tok_batch * kv_heads;
            post_norm_dim = D;
        } else if (sub == 3 && use_sandwich_norm) {
            do_post_norm = true;
            post_norm_poff = p_base + (is_attn ? p_gqa_post_op : p_sc_post_op);
            post_norm_vecs = tok_batch;
            post_norm_dim = H;
        } else if (sub == 6 && use_sandwich_norm) {
            do_post_norm = true;
            post_norm_poff = p_base + (is_attn ? p_gqa_post_fn : p_sc_post_fn);
            post_norm_vecs = tok_batch;
            post_norm_dim = H;
        }

        if (do_post_norm) {
            const uint32_t post_p128 = post_norm_poff >> 2;
        LOAD_POST_NORM_W_128:
            for (int d4 = 0; d4 < (post_norm_dim >> 2); ++d4) {
#pragma HLS LOOP_TRIPCOUNT min=16 max=512 avg=32
#pragma HLS PIPELINE II=1
                const int wq = d4 & 0x1FF;
                float f0, f1, f2, f3;
                unpack_w128_fp32(param_ddr[post_p128 + static_cast<uint32_t>(d4)], f0, f1, f2, f3);
                norm_w_buf[(wq << 2) + 0] = fp32_to_act_t(f0);
                norm_w_buf[(wq << 2) + 1] = fp32_to_act_t(f1);
                norm_w_buf[(wq << 2) + 2] = fp32_to_act_t(f2);
                norm_w_buf[(wq << 2) + 3] = fp32_to_act_t(f3);
            }
            rmsnorm(
                gemv_out_buf, norm_w_buf,
                q_norm_buf,
                post_norm_vecs, post_norm_dim, DEFAULT_NORM_EPS,
                (sub == 1) ? (MAX_PREFILL_BATCH * MAX_HIDDEN_SIZE) : 0
            );
        }

        // --------------------------------------------------------------------
        // Phase 4b: Post-GEMV Non-Linear Operator & Micro-Op State Transition
        // --------------------------------------------------------------------
        if (sub == 0) {
            if (is_attn) {
                sub = 1;
            } else {
                short_conv_eval_core(
                    gemv_out_buf,
                    param_ddr,
                    p_base + p_sc_conv_w,
                    buf_a,
                    slot,
                    tok_batch,
                    H,
                    K,
                    spec_rollback_steps
                );
                sub = 3;
            }
        } else if (sub == 1) {
            sub = use_attn_gate ? 8 : 2;
        } else if (sub == 8) {
        EVAL_HEAD_GATE_SIGMOID:
            for (int b = 0; b < tok_batch; ++b) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=4 avg=1
                for (int qh = 0; qh < NUM_Q_HEADS; ++qh) {
#pragma HLS PIPELINE II=1
                    head_gate_buf[b][qh] = pwl_sigmoid_fp(gemv_out_buf[(b * NUM_Q_HEADS + qh) & 0x7FFF]);
                }
            }
            sub = 2;
        } else if (sub == 2) {
            const int h_quads = H >> 2;
            const int kv_quads = KV_DIM >> 2;
        GQA_ROPE_BATCH_LOOP:
            for (int b = 0; b < tok_batch; ++b) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=4 avg=1
#pragma HLS PIPELINE off
                const int q_base_q = b * h_quads;
                const int kv_base_q = b * kv_quads;
            STAGE_Q_TOK_4X:
                for (int i4 = 0; i4 < h_quads; ++i4) {
#pragma HLS LOOP_TRIPCOUNT min=256 max=512 avg=256
#pragma HLS PIPELINE II=1
                    const int sq = (q_base_q + i4) & 0x7FF;
                    const int dq = i4 & 0x1FF;
                    q_tok_buf[(dq << 2) + 0] = q_norm_buf[(sq << 2) + 0];
                    q_tok_buf[(dq << 2) + 1] = q_norm_buf[(sq << 2) + 1];
                    q_tok_buf[(dq << 2) + 2] = q_norm_buf[(sq << 2) + 2];
                    q_tok_buf[(dq << 2) + 3] = q_norm_buf[(sq << 2) + 3];
                }
            STAGE_K_TOK_4X:
                for (int i4 = 0; i4 < kv_quads; ++i4) {
#pragma HLS PIPELINE II=1
                    const int k_sq = 2048 + ((kv_base_q + i4) & 0x1FF);
                    const int dq = i4 & 0x1FF;
                    k_tok_buf[(dq << 2) + 0] = q_norm_buf[(k_sq << 2) + 0];
                    k_tok_buf[(dq << 2) + 1] = q_norm_buf[(k_sq << 2) + 1];
                    k_tok_buf[(dq << 2) + 2] = q_norm_buf[(k_sq << 2) + 2];
                    k_tok_buf[(dq << 2) + 3] = q_norm_buf[(k_sq << 2) + 3];
                }
                rope_apply_qk(q_tok_buf, k_tok_buf, q_rope_buf, k_rope_buf, pos_id + b, rope_m);
            UNSTAGE_ROPE_Q_4X:
                for (int i4 = 0; i4 < h_quads; ++i4) {
#pragma HLS LOOP_TRIPCOUNT min=256 max=512 avg=256
#pragma HLS PIPELINE II=1
                    const int sq = (q_base_q + i4) & 0x7FF;
                    const int dq = i4 & 0x1FF;
                    q_norm_buf[(sq << 2) + 0] = q_rope_buf[(dq << 2) + 0];
                    q_norm_buf[(sq << 2) + 1] = q_rope_buf[(dq << 2) + 1];
                    q_norm_buf[(sq << 2) + 2] = q_rope_buf[(dq << 2) + 2];
                    q_norm_buf[(sq << 2) + 3] = q_rope_buf[(dq << 2) + 3];
                }
            UNSTAGE_ROPE_K_4X:
                for (int i4 = 0; i4 < kv_quads; ++i4) {
#pragma HLS PIPELINE II=1
                    const int sq = (kv_base_q + i4) & 0x1FF;
                    const int dq = i4 & 0x1FF;
                    k_norm_buf[(sq << 2) + 0] = k_rope_buf[(dq << 2) + 0];
                    k_norm_buf[(sq << 2) + 1] = k_rope_buf[(dq << 2) + 1];
                    k_norm_buf[(sq << 2) + 2] = k_rope_buf[(dq << 2) + 2];
                    k_norm_buf[(sq << 2) + 3] = k_rope_buf[(dq << 2) + 3];
                }
            }
            // Single Q-Block Fused GQA Call for all 1..4 tokens in batch!
            gqa_kv_online_attention_batch_core(
                q_norm_buf, k_norm_buf, gemv_out_buf,
                k_cache_ddr, v_cache_ddr, kv_scale_ddr,
                buf_a, slot, pos_id, tok_batch, eff_kv_cap,
                D, swa_win, head_gate_buf, use_attn_gate
            );
            sub = 3;
        } else if (sub == 3) {
#pragma HLS DEPENDENCE variable=res_buf inter false
        ADD_RES1_4X:
            for (int i4 = 0; i4 < ((tok_batch * H) >> 2); ++i4) {
#pragma HLS LOOP_TRIPCOUNT min=256 max=2048 avg=512
#pragma HLS PIPELINE II=1
                const int rq = i4 & 0x7FF;
                const act_t a0 = use_sandwich_norm ? q_norm_buf[(rq << 2) + 0] : gemv_out_buf[(rq << 2) + 0];
                const act_t a1 = use_sandwich_norm ? q_norm_buf[(rq << 2) + 1] : gemv_out_buf[(rq << 2) + 1];
                const act_t a2 = use_sandwich_norm ? q_norm_buf[(rq << 2) + 2] : gemv_out_buf[(rq << 2) + 2];
                const act_t a3 = use_sandwich_norm ? q_norm_buf[(rq << 2) + 3] : gemv_out_buf[(rq << 2) + 3];
                res_buf[(rq << 2) + 0] = static_cast<act_t>(res_buf[(rq << 2) + 0] + a0);
                res_buf[(rq << 2) + 1] = static_cast<act_t>(res_buf[(rq << 2) + 1] + a1);
                res_buf[(rq << 2) + 2] = static_cast<act_t>(res_buf[(rq << 2) + 2] + a2);
                res_buf[(rq << 2) + 3] = static_cast<act_t>(res_buf[(rq << 2) + 3] + a3);
            }
            sub = 4;
        } else if (sub == 4) {
        SAVE_GATE_BUF_4X:
            for (int i4 = 0; i4 < ((tok_batch * F) >> 2); ++i4) {
#pragma HLS LOOP_TRIPCOUNT min=640 max=7680 avg=1920
#pragma HLS PIPELINE II=1
                gate_buf[(i4 << 2) + 0] = gemv_out_buf[(i4 << 2) + 0];
                gate_buf[(i4 << 2) + 1] = gemv_out_buf[(i4 << 2) + 1];
                gate_buf[(i4 << 2) + 2] = gemv_out_buf[(i4 << 2) + 2];
                gate_buf[(i4 << 2) + 3] = gemv_out_buf[(i4 << 2) + 3];
            }
            sub = 5;
        } else if (sub == 5) {
            swiglu_gate_eval(gate_buf, gemv_out_buf, buf_a, tok_batch, F);
            sub = 6;
        } else if (sub == 6) {
#pragma HLS DEPENDENCE variable=res_buf inter false
        ADD_RES2_4X:
            for (int i4 = 0; i4 < ((tok_batch * H) >> 2); ++i4) {
#pragma HLS LOOP_TRIPCOUNT min=256 max=2048 avg=512
#pragma HLS PIPELINE II=1
                const int rq = i4 & 0x7FF;
                const act_t a0 = use_sandwich_norm ? q_norm_buf[(rq << 2) + 0] : gemv_out_buf[(rq << 2) + 0];
                const act_t a1 = use_sandwich_norm ? q_norm_buf[(rq << 2) + 1] : gemv_out_buf[(rq << 2) + 1];
                const act_t a2 = use_sandwich_norm ? q_norm_buf[(rq << 2) + 2] : gemv_out_buf[(rq << 2) + 2];
                const act_t a3 = use_sandwich_norm ? q_norm_buf[(rq << 2) + 3] : gemv_out_buf[(rq << 2) + 3];
                res_buf[(rq << 2) + 0] = static_cast<act_t>(res_buf[(rq << 2) + 0] + a0);
                res_buf[(rq << 2) + 1] = static_cast<act_t>(res_buf[(rq << 2) + 1] + a1);
                res_buf[(rq << 2) + 2] = static_cast<act_t>(res_buf[(rq << 2) + 2] + a2);
                res_buf[(rq << 2) + 3] = static_cast<act_t>(res_buf[(rq << 2) + 3] + a3);
            }
            if (cur_layer < end_layer) {
                cur_layer = cur_layer + 1;
                sub = ((g_prog_table[cur_layer].flags & DESC_FLAG_FFN_ONLY) != 0) ? 4 : 0;
            } else if (run_lm_after_layers) {
                sub = 7;
                v_blk = 0;
            } else {
                write_hidden_at_end = true;
                exec_done = true;
            }
        } else if (sub == 9) {
        WRITE_MATMUL_OUT:
            for (int i = 0; i < matmul_batch * pos_id; ++i) {
#pragma HLS LOOP_TRIPCOUNT min=1024 max=32768 avg=16384
#pragma HLS PIPELINE II=1
                out_ddr[i] = static_cast<float>(gemv_out_buf[i & 0x7FFF]);
            }
            return 0;
        } else {
            if (write_full_logits) {
                const int vocab_base = v_blk * lm_chunk_vocab;
                const int total_lm_elems = lm_batch * lm_chunk_vocab;
                const int total_vocab = num_chunks * lm_chunk_vocab;
                int sc_b = 0;
                int sc_i = 0;
            LM_WRITE_AND_ARGMAX:
                for (int idx = 0; idx < total_lm_elems; ++idx) {
#pragma HLS LOOP_TRIPCOUNT min=4096 max=10240 avg=4096
#pragma HLS PIPELINE II=1
                    const act_t lv = gemv_out_buf[idx & 0x7FFF];
                    out_ddr[sc_b * total_vocab + vocab_base + sc_i] = static_cast<float>(lv);
                    if ((v_blk == 0 && sc_i == 0) || (lv > best_logit_act[sc_b])) {
                        best_logit_act[sc_b] = lv;
                        best_token_id[sc_b] = vocab_base + sc_i;
                    }
                    if (sc_i + 1 < lm_chunk_vocab) {
                        sc_i = sc_i + 1;
                    } else {
                        sc_i = 0;
                        sc_b = sc_b + 1;
                    }
                }
            }
            if (v_blk + 1 < num_chunks) {
                v_blk = v_blk + 1;
            } else {
                exec_done = true;
            }
        }
    }

    if (write_hidden_at_end) {
    WRITE_HIDDEN_OUT:
        for (int i = 0; i < prefill_batch * out_hidden_dim; ++i) {
#pragma HLS LOOP_TRIPCOUNT min=1024 max=8192 avg=1024
#pragma HLS PIPELINE II=1
            out_ddr[i] = static_cast<float>(res_buf[i & 0x1FFF]);
        }
        return 0;
    }

    if (!write_full_logits) {
    WRITE_BEST_LOGITS_AND_SPEC_IDS:
        for (int b = 0; b < lm_batch; ++b) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=4 avg=1
#pragma HLS PIPELINE II=1
            out_ddr[b] = static_cast<float>(best_logit_act[b]);
            if (spec_verify) {
                out_ddr[MAX_PREFILL_BATCH + b] = static_cast<float>(best_token_id[b]);
            }
        }
    }

    return best_token_id[0];
}
