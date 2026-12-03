#include "short_conv_coprocessor.h"

// ============================================================================
// 100% On-Chip Persistent Pipelined UltraRAM (`latency=3`) State + 3-Tap Rollback Bank
// - Packs 6 causal history taps (`t0..t5`) + 3 speculative rollback taps (`rb0..rb2`)
//   (`9 x 16-bit = 144-bit`) across TWO `ap_uint<72>[16][2048]` URAM arrays (`8 + 8 = 16 URAMs`).
// - Frees `210 BRAM_18K` (eliminating the `RAMB36E2/ENARDEN` critical path) and
//   supports 0/1/2/3-step zero-cycle rollback for `Batch=2..4` speculative decoding!
// ============================================================================
static ap_uint<72> conv_uram_lo[lfm2_hw::MAX_SHORTCONV_SLOTS][lfm2_hw::MAX_HIDDEN_SIZE];
static ap_uint<72> conv_uram_hi[lfm2_hw::MAX_SHORTCONV_SLOTS][lfm2_hw::MAX_HIDDEN_SIZE];

namespace {

inline void unpack_conv_uram(
    const ap_uint<72>& lo,
    const ap_uint<72>& hi,
    conv_state_t& t0,
    conv_state_t& t1,
    conv_state_t& t2,
    conv_state_t& t3,
    conv_state_t& t4,
    conv_state_t& t5,
    conv_state_t& rb0,
    conv_state_t& rb1,
    conv_state_t& rb2
) {
#pragma HLS INLINE
    t0.range(15, 0)  = lo.range(15, 0);
    t1.range(15, 0)  = lo.range(31, 16);
    t2.range(15, 0)  = lo.range(47, 32);
    t3.range(15, 0)  = lo.range(63, 48);
    t4.range(15, 0)  = hi.range(15, 0);
    t5.range(15, 0)  = hi.range(31, 16);
    rb0.range(15, 0) = hi.range(47, 32);
    rb1.range(15, 0) = hi.range(63, 48);
    ap_uint<16> rb2_bits = 0;
    rb2_bits.range(7, 0)  = lo.range(71, 64);
    rb2_bits.range(15, 8) = hi.range(71, 64);
    rb2.range(15, 0) = rb2_bits;
}

inline void pack_conv_uram(
    const conv_state_t& t0,
    const conv_state_t& t1,
    const conv_state_t& t2,
    const conv_state_t& t3,
    const conv_state_t& t4,
    const conv_state_t& t5,
    const conv_state_t& rb0,
    const conv_state_t& rb1,
    const conv_state_t& rb2,
    ap_uint<72>& lo,
    ap_uint<72>& hi
) {
#pragma HLS INLINE
    const ap_uint<16> rb2_bits = rb2.range(15, 0);
    lo = 0;
    lo.range(15, 0)  = t0.range(15, 0);
    lo.range(31, 16) = t1.range(15, 0);
    lo.range(47, 32) = t2.range(15, 0);
    lo.range(63, 48) = t3.range(15, 0);
    lo.range(71, 64) = rb2_bits.range(7, 0);

    hi = 0;
    hi.range(15, 0)  = t4.range(15, 0);
    hi.range(31, 16) = t5.range(15, 0);
    hi.range(47, 32) = rb0.range(15, 0);
    hi.range(63, 48) = rb1.range(15, 0);
    hi.range(71, 64) = rb2_bits.range(15, 8);
}

}  // namespace

void short_conv_state_manage(
    int conv_slot,
    LayerOpMode mode,
    ap_uint<64>* state_io_ddr,
    int hidden_dim,
    int conv_kernel
) {
#pragma HLS INLINE off
    using namespace lfm2_hw;
#pragma HLS BIND_STORAGE variable=conv_uram_lo type=ram_2p impl=uram latency=3
#pragma HLS BIND_STORAGE variable=conv_uram_hi type=ram_2p impl=uram latency=3

    const int eff_hidden = (hidden_dim > MAX_HIDDEN_SIZE)
                               ? MAX_HIDDEN_SIZE
                               : ((hidden_dim > 0) ? hidden_dim : HIDDEN_SIZE);
    const bool is_k7 = (conv_kernel > 3);
    const int eff_slot = conv_slot & 0xF;

    if (mode == LAYER_OP_RESET && conv_slot < 0) {
    RESET_ALL_SC_SLOTS:
        for (int s = 0; s < MAX_SHORTCONV_SLOTS; ++s) {
            for (int d = 0; d < MAX_HIDDEN_SIZE; ++d) {
#pragma HLS PIPELINE II=1
                conv_uram_lo[s][d] = 0;
                conv_uram_hi[s][d] = 0;
            }
        }
        return;
    }

    for (int d = 0; d < eff_hidden; ++d) {
#pragma HLS LOOP_TRIPCOUNT min=1024 max=2048 avg=1024
#pragma HLS PIPELINE II=1
        if (mode == LAYER_OP_RESET) {
            conv_uram_lo[eff_slot][d] = 0;
            conv_uram_hi[eff_slot][d] = 0;
        } else if (mode == LAYER_OP_LOAD) {
            const conv_state_t z = static_cast<conv_state_t>(0);
            ap_uint<72> lo = 0, hi = 0;
            if (!is_k7) {
                const ap_uint<64> raw = state_io_ddr[d];
                conv_state_t t4, t5;
                t4.range(15, 0) = raw.range(15, 0);
                t5.range(15, 0) = raw.range(31, 16);
                pack_conv_uram(z, z, z, z, t4, t5, z, z, z, lo, hi);
            } else {
                const ap_uint<64> raw0 = state_io_ddr[2 * d + 0];
                const ap_uint<64> raw1 = state_io_ddr[2 * d + 1];
                conv_state_t t0, t1, t2, t3, t4, t5;
                t0.range(15, 0) = raw0.range(15, 0);
                t1.range(15, 0) = raw0.range(31, 16);
                t2.range(15, 0) = raw0.range(47, 32);
                t3.range(15, 0) = raw0.range(63, 48);
                t4.range(15, 0) = raw1.range(15, 0);
                t5.range(15, 0) = raw1.range(31, 16);
                pack_conv_uram(t0, t1, t2, t3, t4, t5, z, z, z, lo, hi);
            }
            conv_uram_lo[eff_slot][d] = lo;
            conv_uram_hi[eff_slot][d] = hi;
        } else if (mode == LAYER_OP_DUMP) {
            conv_state_t t0, t1, t2, t3, t4, t5, rb0, rb1, rb2;
            unpack_conv_uram(
                conv_uram_lo[eff_slot][d],
                conv_uram_hi[eff_slot][d],
                t0, t1, t2, t3, t4, t5, rb0, rb1, rb2
            );
            if (!is_k7) {
                ap_uint<64> raw = 0;
                raw.range(15, 0)  = t4.range(15, 0);
                raw.range(31, 16) = t5.range(15, 0);
                state_io_ddr[d] = raw;
            } else {
                ap_uint<64> raw0 = 0;
                ap_uint<64> raw1 = 0;
                raw0.range(15, 0)  = t0.range(15, 0);
                raw0.range(31, 16) = t1.range(15, 0);
                raw0.range(47, 32) = t2.range(15, 0);
                raw0.range(63, 48) = t3.range(15, 0);
                raw1.range(15, 0)  = t4.range(15, 0);
                raw1.range(31, 16) = t5.range(15, 0);
                state_io_ddr[2 * d + 0] = raw0;
                state_io_ddr[2 * d + 1] = raw1;
            }
        }
    }
}

void short_conv_eval_core(
    const act_t in_proj_buf[lfm2_hw::MAX_PREFILL_BATCH * lfm2_hw::MAX_INTERMEDIATE_SIZE],
    const w128_t* param_ddr,
    uint32_t conv_w_offset,
    act_t gated_out[lfm2_hw::MAX_PREFILL_BATCH * lfm2_hw::MAX_INTERMEDIATE_SIZE],
    int conv_slot,
    int batch_tokens,
    int hidden_dim,
    int conv_kernel,
    int rollback_steps
) {
#pragma HLS INLINE off
    using namespace lfm2_hw;
#pragma HLS BIND_STORAGE variable=conv_uram_lo type=ram_2p impl=uram latency=3
#pragma HLS BIND_STORAGE variable=conv_uram_hi type=ram_2p impl=uram latency=3

    act_t conv_w_even[MAX_HIDDEN_SIZE / 2][MAX_CONV_KERNEL_SIZE];
    act_t conv_w_odd[MAX_HIDDEN_SIZE / 2][MAX_CONV_KERNEL_SIZE];
#pragma HLS BIND_STORAGE variable=conv_w_even type=ram_2p impl=bram latency=2
#pragma HLS BIND_STORAGE variable=conv_w_odd  type=ram_2p impl=bram latency=2
#pragma HLS ARRAY_PARTITION variable=conv_w_even complete dim=2
#pragma HLS ARRAY_PARTITION variable=conv_w_odd  complete dim=2

    act_t b_local[MAX_HIDDEN_SIZE];
    act_t c_local[MAX_HIDDEN_SIZE];
#pragma HLS BIND_STORAGE variable=b_local type=ram_2p impl=bram latency=2
#pragma HLS BIND_STORAGE variable=c_local type=ram_2p impl=bram latency=2
#pragma HLS ARRAY_PARTITION variable=b_local cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=c_local cyclic factor=4 dim=1

    const int eff_b = (batch_tokens > MAX_PREFILL_BATCH)
                          ? MAX_PREFILL_BATCH
                          : ((batch_tokens > 0) ? batch_tokens : 1);
    const int eff_hidden = (hidden_dim > MAX_HIDDEN_SIZE)
                               ? MAX_HIDDEN_SIZE
                               : ((hidden_dim > 0) ? hidden_dim : HIDDEN_SIZE);
    const int eff_kernel = (conv_kernel > MAX_CONV_KERNEL_SIZE)
                               ? MAX_CONV_KERNEL_SIZE
                               : ((conv_kernel > 0) ? conv_kernel : CONV_KERNEL_SIZE);
    const int eff_slot = conv_slot & 0xF;
    const int pad_taps   = MAX_CONV_KERNEL_SIZE - eff_kernel;  // 4 for K=3, 0 for K=7
    const int in_proj_out_dim = 3 * eff_hidden;

    // Zero-initialize padded taps (`0..3` when K=3; skipped completely on LFM3 K=7!)
    if (pad_taps > 0) {
    INIT_CONV_W_PAD_2X:
        for (int dh = 0; dh < (eff_hidden >> 1); ++dh) {
#pragma HLS LOOP_TRIPCOUNT min=512 max=1024 avg=512
#pragma HLS PIPELINE II=1
            for (int k = 0; k < MAX_CONV_KERNEL_SIZE; ++k) {
#pragma HLS UNROLL
                conv_w_even[dh][k] = static_cast<act_t>(0);
                conv_w_odd[dh][k]  = static_cast<act_t>(0);
            }
        }
    }

    // 128-bit Burst-Buffered `II=1` Streaming Load of Depthwise Conv Weights (zero dynamic modulo/crossbar!)
    const uint32_t base_p128 = conv_w_offset >> 2;
    const int total_conv_elems = eff_hidden * eff_kernel;
    w128_t cw_word = 0;
    int cw_d = 0;
    int cw_k = 0;
LOAD_CONV_W_STREAM:
    for (int idx = 0; idx < total_conv_elems; ++idx) {
#pragma HLS LOOP_TRIPCOUNT min=3072 max=14336 avg=6144
#pragma HLS PIPELINE II=1
        if ((idx & 3) == 0) {
            cw_word = param_ddr[base_p128 + static_cast<uint32_t>(idx >> 2)];
        } else {
            cw_word = cw_word >> 32;
        }
        union {
            uint32_t u;
            float f;
        } cv;
        cv.u = static_cast<uint32_t>(cw_word.range(31, 0));
        const act_t wv = fp32_to_act_t(cv.f);
        const int dh = (cw_d >> 1) & 0x3FF;
        const int tap = pad_taps + cw_k;
        if ((cw_d & 1) == 0) {
            conv_w_even[dh][tap] = wv;
        } else {
            conv_w_odd[dh][tap]  = wv;
        }
        if (cw_k + 1 < eff_kernel) {
            cw_k = cw_k + 1;
        } else {
            cw_k = 0;
            cw_d = cw_d + 1;
        }
    }

    const int hidden_quads = eff_hidden >> 2;
SC_BATCH_TOK_LOOP:
    for (int b = 0; b < eff_b; ++b) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=4 avg=1
#pragma HLS PIPELINE off
        const int in_base = b * in_proj_out_dim;
        const int out_base = b * eff_hidden;
        const int in_b_q = in_base >> 2;
        const int in_c_q = (in_base + eff_hidden) >> 2;

    SPLIT_B_BUF_4X:
        for (int i4 = 0; i4 < hidden_quads; ++i4) {
#pragma HLS LOOP_TRIPCOUNT min=256 max=512 avg=256
#pragma HLS PIPELINE II=1
            const int src_q = (in_b_q + i4) & 0x1FFF;
            b_local[(i4 << 2) + 0] = in_proj_buf[(src_q << 2) + 0];
            b_local[(i4 << 2) + 1] = in_proj_buf[(src_q << 2) + 1];
            b_local[(i4 << 2) + 2] = in_proj_buf[(src_q << 2) + 2];
            b_local[(i4 << 2) + 3] = in_proj_buf[(src_q << 2) + 3];
        }

    SPLIT_C_BUF_4X:
        for (int i4 = 0; i4 < hidden_quads; ++i4) {
#pragma HLS LOOP_TRIPCOUNT min=256 max=512 avg=256
#pragma HLS PIPELINE II=1
            const int src_q = (in_c_q + i4) & 0x1FFF;
            c_local[(i4 << 2) + 0] = in_proj_buf[(src_q << 2) + 0];
            c_local[(i4 << 2) + 1] = in_proj_buf[(src_q << 2) + 1];
            c_local[(i4 << 2) + 2] = in_proj_buf[(src_q << 2) + 2];
            c_local[(i4 << 2) + 3] = in_proj_buf[(src_q << 2) + 3];
        }

        const int eff_rb = (b == 0) ? (rollback_steps & 0x3) : 0;

    FUSED_CONV_GATE_ALL:
        for (int d = 0; d < eff_hidden; ++d) {
#pragma HLS LOOP_TRIPCOUNT min=1024 max=2048 avg=1024
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=conv_uram_lo inter false
#pragma HLS DEPENDENCE variable=conv_uram_hi inter false
            const act_t b_val = b_local[d];
            const act_t c_val = c_local[d];
            const act_t x_in_d = in_proj_buf[(in_base + 2 * eff_hidden + d) & 0x7FFF];

            // 1. Pre-gate: Bx = B * x_in via native DSP48E2 fixed-point multiply
            const ap_int<24> b_raw = b_val.range(23, 0);
            const ap_int<24> x_raw = x_in_d.range(23, 0);
            const ap_int<48> bx_prod = b_raw * x_raw;
#pragma HLS BIND_OP variable=bx_prod op=mul impl=dsp
            ap_fixed<48, 16> bx_fx;
            bx_fx.range(47, 0) = bx_prod.range(47, 0);
            const conv_state_t bx_state = static_cast<conv_state_t>(bx_fx);

            // 2. Read 6-tap history + 3-tap rollback stack from pipelined URAM (`latency=3`)
            conv_state_t raw_t0, raw_t1, raw_t2, raw_t3, raw_t4, raw_t5;
            conv_state_t raw_rb0, raw_rb1, raw_rb2;
            unpack_conv_uram(
                conv_uram_lo[eff_slot][d],
                conv_uram_hi[eff_slot][d],
                raw_t0, raw_t1, raw_t2, raw_t3, raw_t4, raw_t5,
                raw_rb0, raw_rb1, raw_rb2
            );

            conv_state_t tap0 = raw_t0;
            conv_state_t tap1 = raw_t1;
            conv_state_t tap2 = raw_t2;
            conv_state_t tap3 = raw_t3;
            conv_state_t tap4 = raw_t4;
            conv_state_t tap5 = raw_t5;
            if (eff_rb == 1) {
                tap0 = raw_rb0;
                tap1 = raw_t0;
                tap2 = raw_t1;
                tap3 = raw_t2;
                tap4 = raw_t3;
                tap5 = raw_t4;
            } else if (eff_rb == 2) {
                tap0 = raw_rb1;
                tap1 = raw_rb0;
                tap2 = raw_t0;
                tap3 = raw_t1;
                tap4 = raw_t2;
                tap5 = raw_t3;
            } else if (eff_rb == 3) {
                tap0 = raw_rb2;
                tap1 = raw_rb1;
                tap2 = raw_rb0;
                tap3 = raw_t0;
                tap4 = raw_t1;
                tap5 = raw_t2;
            }

            // Push evicted `tap0` onto 3-deep rollback stack for draft positions `b >= 1`
            const bool is_draft_step = (b >= 1);
            const conv_state_t new_rb0 = is_draft_step ? tap0    : raw_rb0;
            const conv_state_t new_rb1 = is_draft_step ? raw_rb0 : raw_rb1;
            const conv_state_t new_rb2 = is_draft_step ? raw_rb1 : raw_rb2;

            ap_uint<72> new_lo = 0, new_hi = 0;
            pack_conv_uram(
                tap1, tap2, tap3, tap4, tap5, bx_state,
                new_rb0, new_rb1, new_rb2,
                new_lo, new_hi
            );
            conv_uram_lo[eff_slot][d] = new_lo;
            conv_uram_hi[eff_slot][d] = new_hi;

            // 3. Branchless 7-tap causal depthwise 1D convolution via 7x DSP48E2
            const ap_int<16> t0_raw = tap0.range(15, 0);
            const ap_int<16> t1_raw = tap1.range(15, 0);
            const ap_int<16> t2_raw = tap2.range(15, 0);
            const ap_int<16> t3_raw = tap3.range(15, 0);
            const ap_int<16> t4_raw = tap4.range(15, 0);
            const ap_int<16> t5_raw = tap5.range(15, 0);
            const ap_int<16> t6_raw = bx_state.range(15, 0);

            const int dh = d >> 1;
            const bool d_odd = ((d & 1) != 0);
            const act_t cw0 = d_odd ? conv_w_odd[dh][0] : conv_w_even[dh][0];
            const act_t cw1 = d_odd ? conv_w_odd[dh][1] : conv_w_even[dh][1];
            const act_t cw2 = d_odd ? conv_w_odd[dh][2] : conv_w_even[dh][2];
            const act_t cw3 = d_odd ? conv_w_odd[dh][3] : conv_w_even[dh][3];
            const act_t cw4 = d_odd ? conv_w_odd[dh][4] : conv_w_even[dh][4];
            const act_t cw5 = d_odd ? conv_w_odd[dh][5] : conv_w_even[dh][5];
            const act_t cw6 = d_odd ? conv_w_odd[dh][6] : conv_w_even[dh][6];

            const ap_int<24> w0_raw = cw0.range(23, 0);
            const ap_int<24> w1_raw = cw1.range(23, 0);
            const ap_int<24> w2_raw = cw2.range(23, 0);
            const ap_int<24> w3_raw = cw3.range(23, 0);
            const ap_int<24> w4_raw = cw4.range(23, 0);
            const ap_int<24> w5_raw = cw5.range(23, 0);
            const ap_int<24> w6_raw = cw6.range(23, 0);

            const ap_int<40> p0 = w0_raw * t0_raw;
            const ap_int<40> p1 = w1_raw * t1_raw;
            const ap_int<40> p2 = w2_raw * t2_raw;
            const ap_int<40> p3 = w3_raw * t3_raw;
            const ap_int<40> p4 = w4_raw * t4_raw;
            const ap_int<40> p5 = w5_raw * t5_raw;
            const ap_int<40> p6 = w6_raw * t6_raw;
#pragma HLS BIND_OP variable=p0 op=mul impl=dsp
#pragma HLS BIND_OP variable=p1 op=mul impl=dsp
#pragma HLS BIND_OP variable=p2 op=mul impl=dsp
#pragma HLS BIND_OP variable=p3 op=mul impl=dsp
#pragma HLS BIND_OP variable=p4 op=mul impl=dsp
#pragma HLS BIND_OP variable=p5 op=mul impl=dsp
#pragma HLS BIND_OP variable=p6 op=mul impl=dsp

            const ap_int<41> s01 = static_cast<ap_int<41>>(p0) + static_cast<ap_int<41>>(p1);
            const ap_int<41> s23 = static_cast<ap_int<41>>(p2) + static_cast<ap_int<41>>(p3);
            const ap_int<41> s45 = static_cast<ap_int<41>>(p4) + static_cast<ap_int<41>>(p5);
            const ap_int<42> s0123 = static_cast<ap_int<42>>(s01) + static_cast<ap_int<42>>(s23);
            const ap_int<42> s456  = static_cast<ap_int<42>>(s45) + static_cast<ap_int<42>>(p6);
            const ap_int<43> conv_sum = static_cast<ap_int<43>>(s0123) + static_cast<ap_int<43>>(s456);

            ap_fixed<43, 16> conv_fx;
            conv_fx.range(42, 0) = conv_sum.range(42, 0);
            const act_t conv_d = static_cast<act_t>(conv_fx);

            // 4. Post-gate: y = C * conv_out via DSP48E2 fixed-point multiply
            const ap_int<24> c_raw = c_val.range(23, 0);
            const ap_int<24> cv_raw = conv_d.range(23, 0);
            const ap_int<48> y_prod = c_raw * cv_raw;
#pragma HLS BIND_OP variable=y_prod op=mul impl=dsp
            ap_fixed<48, 16> y_fx;
            y_fx.range(47, 0) = y_prod.range(47, 0);
            gated_out[(out_base + d) & 0x1FFF] = static_cast<act_t>(y_fx);
        }
    }
}
