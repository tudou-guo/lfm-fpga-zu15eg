#include "gemv_engine.h"

namespace {

inline a8_t round_clip_int8(float val) {
#pragma HLS INLINE
    const float rounded = (val >= 0.0f) ? (val + 0.5f) : (val - 0.5f);
    int q = static_cast<int>(rounded);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return static_cast<a8_t>(q);
}

// Unpack 32 x 4-bit nibbles from a 256-bit word via 15-level symmetric INT8 LUT
inline w256_t unpack_w4_nibble(const w256_t& wp, bool high_nibble) {
#pragma HLS INLINE
    w256_t out_w = 0;
    for (int k = 0; k < 32; ++k) {
#pragma HLS UNROLL
        const ap_uint<4> nib = high_nibble
                                   ? static_cast<ap_uint<4>>(wp.range(k * 8 + 7, k * 8 + 4))
                                   : static_cast<ap_uint<4>>(wp.range(k * 8 + 3, k * 8));
        const w8_t val = W4_SYM15_LUT[nib];
        out_w.range(k * 8 + 7, k * 8) = static_cast<ap_uint<8>>(val);
    }
    return out_w;
}

// Xilinx WP486 Exact 27x18 Signed INT8 Dual-MAC over 32 DSP48E2 Multipliers:
// Simultaneously computes:
//   out0 = sum_{k=0..31} w_pack[k] * xp0[k]
//   out1 = sum_{k=0..31} w_pack[k] * xp1[k]
// using ONLY 32 DSP48E2 slices with shared 4-way pre-accumulation (`32 -> 16 -> 8`)
// before splitting the exact 18-bit signed low/high lanes (`100%` bit-exact!).
inline void dot32_dual_w8a8_dsp(
    const w256_t& w_pack,
    const w256_t& xp0,
    const w256_t& xp1,
    acc32_t& out0,
    acc32_t& out1
) {
#pragma HLS INLINE
    ap_int<35> p[32];
#pragma HLS ARRAY_PARTITION variable=p complete dim=1
    for (int k = 0; k < 32; ++k) {
#pragma HLS UNROLL
        const w8_t wv  = static_cast<w8_t>(w_pack.range(k * 8 + 7, k * 8));
        const a8_t x0v = static_cast<a8_t>(xp0.range(k * 8 + 7, k * 8));
        const a8_t x1v = static_cast<a8_t>(xp1.range(k * 8 + 7, k * 8));
        const ap_int<18> x0_sext = x0v;
        const ap_int<9> x1_adj = static_cast<ap_int<9>>(x1v) -
                                 static_cast<ap_int<9>>(static_cast<ap_uint<1>>(x0v[7]));
        ap_int<27> x_dual = 0;
        x_dual.range(17, 0)  = x0_sext.range(17, 0);
        x_dual.range(26, 18) = x1_adj.range(8, 0);
        const ap_int<35> prod = x_dual * static_cast<ap_int<8>>(wv);
#pragma HLS BIND_OP variable=prod op=mul impl=dsp
        p[k] = prod;
    }

    ap_int<36> s1[16];
    ap_int<18> lo8[8];
    ap_int<19> hi8[8];
#pragma HLS ARRAY_PARTITION variable=s1 complete dim=1
#pragma HLS ARRAY_PARTITION variable=lo8 complete dim=1
#pragma HLS ARRAY_PARTITION variable=hi8 complete dim=1

    for (int i = 0; i < 16; ++i) {
#pragma HLS UNROLL
        s1[i] = static_cast<ap_int<36>>(p[2 * i]) + static_cast<ap_int<36>>(p[2 * i + 1]);
    }
    for (int g = 0; g < 8; ++g) {
#pragma HLS UNROLL
        const ap_int<37> gv = static_cast<ap_int<37>>(s1[2 * g]) + static_cast<ap_int<37>>(s1[2 * g + 1]);
        ap_int<18> lv = 0;
        lv.range(17, 0) = gv.range(17, 0);
        lo8[g] = lv;
        hi8[g] = static_cast<ap_int<19>>(gv >> 18) +
                 static_cast<ap_int<19>>(static_cast<ap_uint<1>>(gv[17]));
    }

    ap_int<19> ls2[4];
    ap_int<20> ls3[2];
    ap_int<20> hs2[4];
    ap_int<21> hs3[2];
#pragma HLS ARRAY_PARTITION variable=ls2 complete dim=1
#pragma HLS ARRAY_PARTITION variable=ls3 complete dim=1
#pragma HLS ARRAY_PARTITION variable=hs2 complete dim=1
#pragma HLS ARRAY_PARTITION variable=hs3 complete dim=1

    for (int i = 0; i < 4; ++i) {
#pragma HLS UNROLL
        ls2[i] = static_cast<ap_int<19>>(lo8[2 * i]) + static_cast<ap_int<19>>(lo8[2 * i + 1]);
        hs2[i] = static_cast<ap_int<20>>(hi8[2 * i]) + static_cast<ap_int<20>>(hi8[2 * i + 1]);
    }
    for (int i = 0; i < 2; ++i) {
#pragma HLS UNROLL
        ls3[i] = static_cast<ap_int<20>>(ls2[2 * i]) + static_cast<ap_int<20>>(ls2[2 * i + 1]);
        hs3[i] = static_cast<ap_int<21>>(hs2[2 * i]) + static_cast<ap_int<21>>(hs2[2 * i + 1]);
    }
    out0 = static_cast<acc32_t>(ls3[0]) + static_cast<acc32_t>(ls3[1]);
    out1 = static_cast<acc32_t>(hs3[0]) + static_cast<acc32_t>(hs3[1]);
}

static void gemv_burst_load_ch(
    const w256_t* wq_ddr,
    uint32_t w_offset,
    hls::stream<w256_t>& w_fifo,
    int total_load_words
) {
#pragma HLS INLINE off
GEMV_BURST_UNIT_STRIDE:
    for (int i = 0; i < total_load_words; ++i) {
#pragma HLS LOOP_TRIPCOUNT min=2048 max=12288 avg=8192
#pragma HLS PIPELINE II=1
        w_fifo.write(wq_ddr[w_offset + static_cast<uint32_t>(i)]);
    }
}

// Column-Aligned 512-Bit Interleaved Super-Burst Reader for PL DDR4
static void gemv_burst_load_pl_3ch(
    const w512_t* w5_ddr,
    uint32_t w_offset,
    hls::stream<w256_t>& w_fifo5,
    hls::stream<w256_t>& w_fifo6,
    hls::stream<w256_t>& w_fifo7,
    int total_load_words
) {
#pragma HLS INLINE off
    const uint32_t base_off512 = (w_offset >> 1) * 3u;
    const int total_pl_beats = (total_load_words >> 1) * 3;
    ap_uint<2> phase = 0;
GEMV_BURST_INTERLEAVED_PL_3CH:
    for (int i = 0; i < total_pl_beats; ++i) {
#pragma HLS LOOP_TRIPCOUNT min=3072 max=18432 avg=12288
#pragma HLS PIPELINE II=1
        const w512_t bv = w5_ddr[base_off512 + static_cast<uint32_t>(i)];
        const w256_t lo = bv.range(255, 0);
        const w256_t hi = bv.range(511, 256);
        if (phase == 0) {
            w_fifo5.write(lo);
            w_fifo6.write(hi);
            phase = 1;
        } else if (phase == 1) {
            w_fifo7.write(lo);
            w_fifo5.write(hi);
            phase = 2;
        } else {
            w_fifo6.write(lo);
            w_fifo7.write(hi);
            phase = 0;
        }
    }
}

static void gemv_compute_ch(
    hls::stream<w256_t>& w_fifo,
    const w512_t x_pack_local[lfm2_hw::MAX_PAIR_PACKS],
    y_pair_t y_even_local[lfm2_hw::MAX_PAIR_OUT_CH],
    y_pair_t y_odd_local[lfm2_hw::MAX_PAIR_OUT_CH],
    const scale_t x_scale[lfm2_hw::MAX_MATMUL_BATCH],
    const scale_t wscale_local[lfm2_hw::MAX_OUT_PER_CH],
    int in_packs,
    int row_pairs,
    int num_pairs,
    int phases_per_rp,
    int total_compute_steps,
    bool is_w4
) {
#pragma HLS INLINE off
    using namespace lfm2_hw;
    w256_t row_even_buf[MAX_GEMV_IN_PACKS];
    w256_t row_odd_buf[MAX_GEMV_IN_PACKS];
#pragma HLS BIND_STORAGE variable=row_even_buf type=ram_2p impl=bram latency=2
#pragma HLS BIND_STORAGE variable=row_odd_buf type=ram_2p impl=bram latency=2
#pragma HLS DEPENDENCE variable=row_even_buf inter false
#pragma HLS DEPENDENCE variable=row_odd_buf inter false

    acc32_t acc_e0 = 0;
    acc32_t acc_e1 = 0;
    acc32_t acc_o0 = 0;
    acc32_t acc_o1 = 0;

    int pp = 0;
    int ph = 0;
    int rp = 0;

GEMV_STREAM_COMPUTE_CH:
    for (int step = 0; step < total_compute_steps; ++step) {
#pragma HLS LOOP_TRIPCOUNT min=1024 max=61440 avg=12288
#pragma HLS PIPELINE II=1
        const bool preload_only = (!is_w4) && (ph == 0);
        const int g = is_w4 ? ph : (ph - 1);
        const int g_safe = preload_only ? 0 : g;
        const bool read_fifo = preload_only || (g == 0);

        w256_t wp_fifo = 0;
        if (read_fifo) {
            wp_fifo = w_fifo.read();
        }

        w256_t w_even_raw = 0;
        w256_t w_odd_raw = 0;
        if (is_w4) {
            w256_t wp_w4 = 0;
            if (g == 0) {
                wp_w4 = wp_fifo;
                if (num_pairs > 1) {
                    row_even_buf[pp] = wp_w4;
                }
            } else {
                wp_w4 = row_even_buf[pp];
            }
            w_even_raw = unpack_w4_nibble(wp_w4, false);
            w_odd_raw  = unpack_w4_nibble(wp_w4, true);
        } else {
            if (preload_only) {
                row_even_buf[pp] = wp_fifo;
            } else {
                w_even_raw = row_even_buf[pp];
                if (g == 0) {
                    w_odd_raw = wp_fifo;
                    if (num_pairs > 1) {
                        row_odd_buf[pp] = wp_fifo;
                    }
                } else {
                    w_odd_raw = row_odd_buf[pp];
                }
            }
        }

        const w512_t xq = x_pack_local[g_safe * in_packs + pp];
        const w256_t xp0 = xq.range(255, 0);
        const w256_t xp1 = xq.range(511, 256);

        acc32_t prod_e0 = 0, prod_e1 = 0;
        acc32_t prod_o0 = 0, prod_o1 = 0;
        dot32_dual_w8a8_dsp(w_even_raw, xp0, xp1, prod_e0, prod_e1);
        dot32_dual_w8a8_dsp(w_odd_raw,  xp0, xp1, prod_o0, prod_o1);

        const acc32_t next_e0 = ((pp == 0) ? static_cast<acc32_t>(0) : acc_e0) + prod_e0;
        const acc32_t next_e1 = ((pp == 0) ? static_cast<acc32_t>(0) : acc_e1) + prod_e1;
        const acc32_t next_o0 = ((pp == 0) ? static_cast<acc32_t>(0) : acc_o0) + prod_o0;
        const acc32_t next_o1 = ((pp == 0) ? static_cast<acc32_t>(0) : acc_o1) + prod_o1;
        if (!preload_only) {
            acc_e0 = next_e0;
            acc_e1 = next_e1;
            acc_o0 = next_o0;
            acc_o1 = next_o1;
        }

        const int r_even = rp << 1;
        const scale_t ws_even = wscale_local[r_even];
        const scale_t ws_odd  = wscale_local[r_even | 1];

        const int b_base = g_safe << 1;
        const scale_t xs0 = x_scale[b_base + 0];
        const scale_t xs1 = x_scale[b_base + 1];

        const float comb_e0 = xs0 * ws_even;
        const float comb_e1 = xs1 * ws_even;
        const float comb_o0 = xs0 * ws_odd;
        const float comb_o1 = xs1 * ws_odd;
#pragma HLS BIND_OP variable=comb_e0 op=fmul impl=maxdsp
#pragma HLS BIND_OP variable=comb_e1 op=fmul impl=maxdsp
#pragma HLS BIND_OP variable=comb_o0 op=fmul impl=maxdsp
#pragma HLS BIND_OP variable=comb_o1 op=fmul impl=maxdsp
        const float deq_e0 = static_cast<float>(next_e0) * comb_e0;
        const float deq_e1 = static_cast<float>(next_e1) * comb_e1;
        const float deq_o0 = static_cast<float>(next_o0) * comb_o0;
        const float deq_o1 = static_cast<float>(next_o1) * comb_o1;
#pragma HLS BIND_OP variable=deq_e0 op=fmul impl=maxdsp
#pragma HLS BIND_OP variable=deq_e1 op=fmul impl=maxdsp
#pragma HLS BIND_OP variable=deq_o0 op=fmul impl=maxdsp
#pragma HLS BIND_OP variable=deq_o1 op=fmul impl=maxdsp

        if ((!preload_only) && (pp + 1 == in_packs)) {
            const act_t ye0 = fp32_to_act_t(deq_e0);
            const act_t ye1 = fp32_to_act_t(deq_e1);
            const act_t yo0 = fp32_to_act_t(deq_o0);
            const act_t yo1 = fp32_to_act_t(deq_o1);
            y_pair_t yp_even = 0;
            y_pair_t yp_odd  = 0;
            yp_even.range(23, 0)  = ye0.range(23, 0);
            yp_even.range(47, 24) = ye1.range(23, 0);
            yp_odd.range(23, 0)   = yo0.range(23, 0);
            yp_odd.range(47, 24)  = yo1.range(23, 0);
            const int out_idx = g_safe * row_pairs + rp;
            y_even_local[out_idx] = yp_even;
            y_odd_local[out_idx]  = yp_odd;
        }

        if (pp + 1 < in_packs) {
            pp = pp + 1;
        } else {
            pp = 0;
            if (ph + 1 < phases_per_rp) {
                ph = ph + 1;
            } else {
                ph = 0;
                rp = rp + 1;
            }
        }
    }
}

static void gemv_8ch_dataflow_core(
    const w256_t* w0_ddr,
    const w256_t* w1_ddr,
    const w256_t* w2_ddr,
    const w256_t* w3_ddr,
    const w256_t* w4_ddr,
    const w512_t* w5_ddr,
    uint32_t w_offset,
    const w512_t x_pack0[lfm2_hw::MAX_PAIR_PACKS],
    const w512_t x_pack1[lfm2_hw::MAX_PAIR_PACKS],
    const w512_t x_pack2[lfm2_hw::MAX_PAIR_PACKS],
    const w512_t x_pack3[lfm2_hw::MAX_PAIR_PACKS],
    const w512_t x_pack4[lfm2_hw::MAX_PAIR_PACKS],
    const w512_t x_pack5[lfm2_hw::MAX_PAIR_PACKS],
    const w512_t x_pack6[lfm2_hw::MAX_PAIR_PACKS],
    const w512_t x_pack7[lfm2_hw::MAX_PAIR_PACKS],
    y_pair_t y_even0[lfm2_hw::MAX_PAIR_OUT_CH],
    y_pair_t y_odd0[lfm2_hw::MAX_PAIR_OUT_CH],
    y_pair_t y_even1[lfm2_hw::MAX_PAIR_OUT_CH],
    y_pair_t y_odd1[lfm2_hw::MAX_PAIR_OUT_CH],
    y_pair_t y_even2[lfm2_hw::MAX_PAIR_OUT_CH],
    y_pair_t y_odd2[lfm2_hw::MAX_PAIR_OUT_CH],
    y_pair_t y_even3[lfm2_hw::MAX_PAIR_OUT_CH],
    y_pair_t y_odd3[lfm2_hw::MAX_PAIR_OUT_CH],
    y_pair_t y_even4[lfm2_hw::MAX_PAIR_OUT_CH],
    y_pair_t y_odd4[lfm2_hw::MAX_PAIR_OUT_CH],
    y_pair_t y_even5[lfm2_hw::MAX_PAIR_OUT_CH],
    y_pair_t y_odd5[lfm2_hw::MAX_PAIR_OUT_CH],
    y_pair_t y_even6[lfm2_hw::MAX_PAIR_OUT_CH],
    y_pair_t y_odd6[lfm2_hw::MAX_PAIR_OUT_CH],
    y_pair_t y_even7[lfm2_hw::MAX_PAIR_OUT_CH],
    y_pair_t y_odd7[lfm2_hw::MAX_PAIR_OUT_CH],
    const scale_t x_scale0[lfm2_hw::MAX_MATMUL_BATCH],
    const scale_t x_scale1[lfm2_hw::MAX_MATMUL_BATCH],
    const scale_t x_scale2[lfm2_hw::MAX_MATMUL_BATCH],
    const scale_t x_scale3[lfm2_hw::MAX_MATMUL_BATCH],
    const scale_t x_scale4[lfm2_hw::MAX_MATMUL_BATCH],
    const scale_t x_scale5[lfm2_hw::MAX_MATMUL_BATCH],
    const scale_t x_scale6[lfm2_hw::MAX_MATMUL_BATCH],
    const scale_t x_scale7[lfm2_hw::MAX_MATMUL_BATCH],
    const scale_t wscale0[lfm2_hw::MAX_OUT_PER_CH],
    const scale_t wscale1[lfm2_hw::MAX_OUT_PER_CH],
    const scale_t wscale2[lfm2_hw::MAX_OUT_PER_CH],
    const scale_t wscale3[lfm2_hw::MAX_OUT_PER_CH],
    const scale_t wscale4[lfm2_hw::MAX_OUT_PER_CH],
    const scale_t wscale5[lfm2_hw::MAX_OUT_PER_CH],
    const scale_t wscale6[lfm2_hw::MAX_OUT_PER_CH],
    const scale_t wscale7[lfm2_hw::MAX_OUT_PER_CH],
    int in_packs,
    int row_pairs,
    int num_pairs,
    int phases_per_rp,
    int total_load_words,
    int total_compute_steps,
    bool is_w4
) {
#pragma HLS INLINE off
#pragma HLS DATAFLOW
    hls::stream<w256_t> w_fifo0("gemv_w_fifo0");
    hls::stream<w256_t> w_fifo1("gemv_w_fifo1");
    hls::stream<w256_t> w_fifo2("gemv_w_fifo2");
    hls::stream<w256_t> w_fifo3("gemv_w_fifo3");
    hls::stream<w256_t> w_fifo4("gemv_w_fifo4");
    hls::stream<w256_t> w_fifo5("gemv_w_fifo5");
    hls::stream<w256_t> w_fifo6("gemv_w_fifo6");
    hls::stream<w256_t> w_fifo7("gemv_w_fifo7");
#pragma HLS STREAM variable=w_fifo0 depth=256
#pragma HLS STREAM variable=w_fifo1 depth=256
#pragma HLS STREAM variable=w_fifo2 depth=256
#pragma HLS STREAM variable=w_fifo3 depth=256
#pragma HLS STREAM variable=w_fifo4 depth=256
#pragma HLS STREAM variable=w_fifo5 depth=256
#pragma HLS STREAM variable=w_fifo6 depth=256
#pragma HLS STREAM variable=w_fifo7 depth=256
#pragma HLS BIND_STORAGE variable=w_fifo0 type=fifo impl=bram
#pragma HLS BIND_STORAGE variable=w_fifo1 type=fifo impl=bram
#pragma HLS BIND_STORAGE variable=w_fifo2 type=fifo impl=bram
#pragma HLS BIND_STORAGE variable=w_fifo3 type=fifo impl=bram
#pragma HLS BIND_STORAGE variable=w_fifo4 type=fifo impl=bram
#pragma HLS BIND_STORAGE variable=w_fifo5 type=fifo impl=bram
#pragma HLS BIND_STORAGE variable=w_fifo6 type=fifo impl=bram
#pragma HLS BIND_STORAGE variable=w_fifo7 type=fifo impl=bram

    gemv_burst_load_ch(w0_ddr, w_offset, w_fifo0, total_load_words);
    gemv_burst_load_ch(w1_ddr, w_offset, w_fifo1, total_load_words);
    gemv_burst_load_ch(w2_ddr, w_offset, w_fifo2, total_load_words);
    gemv_burst_load_ch(w3_ddr, w_offset, w_fifo3, total_load_words);
    gemv_burst_load_ch(w4_ddr, w_offset, w_fifo4, total_load_words);
    gemv_burst_load_pl_3ch(w5_ddr, w_offset, w_fifo5, w_fifo6, w_fifo7, total_load_words);

    gemv_compute_ch(w_fifo0, x_pack0, y_even0, y_odd0, x_scale0, wscale0, in_packs, row_pairs, num_pairs, phases_per_rp, total_compute_steps, is_w4);
    gemv_compute_ch(w_fifo1, x_pack1, y_even1, y_odd1, x_scale1, wscale1, in_packs, row_pairs, num_pairs, phases_per_rp, total_compute_steps, is_w4);
    gemv_compute_ch(w_fifo2, x_pack2, y_even2, y_odd2, x_scale2, wscale2, in_packs, row_pairs, num_pairs, phases_per_rp, total_compute_steps, is_w4);
    gemv_compute_ch(w_fifo3, x_pack3, y_even3, y_odd3, x_scale3, wscale3, in_packs, row_pairs, num_pairs, phases_per_rp, total_compute_steps, is_w4);
    gemv_compute_ch(w_fifo4, x_pack4, y_even4, y_odd4, x_scale4, wscale4, in_packs, row_pairs, num_pairs, phases_per_rp, total_compute_steps, is_w4);
    gemv_compute_ch(w_fifo5, x_pack5, y_even5, y_odd5, x_scale5, wscale5, in_packs, row_pairs, num_pairs, phases_per_rp, total_compute_steps, is_w4);
    gemv_compute_ch(w_fifo6, x_pack6, y_even6, y_odd6, x_scale6, wscale6, in_packs, row_pairs, num_pairs, phases_per_rp, total_compute_steps, is_w4);
    gemv_compute_ch(w_fifo7, x_pack7, y_even7, y_odd7, x_scale7, wscale7, in_packs, row_pairs, num_pairs, phases_per_rp, total_compute_steps, is_w4);
}

inline act_t unpack_ypair_lane(const y_pair_t& yp, int lane) {
#pragma HLS INLINE
    act_t v = 0;
    if (lane == 0) {
        v.range(23, 0) = yp.range(23, 0);
    } else {
        v.range(23, 0) = yp.range(47, 24);
    }
    return v;
}

}  // namespace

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
    int batch_tokens
) {
#pragma HLS INLINE off
    using namespace lfm2_hw;
    w256_t pair_stage0[MAX_GEMV_IN_PACKS];
#pragma HLS BIND_STORAGE variable=pair_stage0 type=ram_2p impl=bram

    const int eff_b = (batch_tokens > MAX_MATMUL_BATCH)
                          ? MAX_MATMUL_BATCH
                          : ((batch_tokens > 0) ? batch_tokens : 1);
    const int eff_in = (in_dim > MAX_GEMV_IN)
                           ? MAX_GEMV_IN
                           : ((in_dim > 0) ? in_dim : HIDDEN_SIZE);
    const int in_packs = eff_in >> 5;
    const int in_quads = eff_in >> 2;

QUANT_BATCH_LOOP:
    for (int b = 0; b < eff_b; ++b) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=32 avg=1
#pragma HLS PIPELINE off
        const int base_q = b * in_quads;
        const int g = b >> 1;
        const int lane = b & 1;
        const bool is_last_in_pair = (lane == 1) || (b + 1 == eff_b);

        ap_fixed<25, 9> abs_max_fx = 0;
    QUANT_SCAN_MAX_4X:
        for (int i4 = 0; i4 < in_quads; ++i4) {
#pragma HLS LOOP_TRIPCOUNT min=256 max=1920 avg=512
#pragma HLS PIPELINE II=1
            const int q = (base_q + i4) & 0x1FFF;
            const ap_fixed<25, 9> xv0 = x[(q << 2) + 0];
            const ap_fixed<25, 9> xv1 = x[(q << 2) + 1];
            const ap_fixed<25, 9> xv2 = x[(q << 2) + 2];
            const ap_fixed<25, 9> xv3 = x[(q << 2) + 3];
            const ap_fixed<25, 9> av0 = (xv0 >= 0) ? xv0 : static_cast<ap_fixed<25, 9>>(-xv0);
            const ap_fixed<25, 9> av1 = (xv1 >= 0) ? xv1 : static_cast<ap_fixed<25, 9>>(-xv1);
            const ap_fixed<25, 9> av2 = (xv2 >= 0) ? xv2 : static_cast<ap_fixed<25, 9>>(-xv2);
            const ap_fixed<25, 9> av3 = (xv3 >= 0) ? xv3 : static_cast<ap_fixed<25, 9>>(-xv3);
            const ap_fixed<25, 9> m01 = (av0 > av1) ? av0 : av1;
            const ap_fixed<25, 9> m23 = (av2 > av3) ? av2 : av3;
            const ap_fixed<25, 9> m0123 = (m01 > m23) ? m01 : m23;
            if (m0123 > abs_max_fx) {
                abs_max_fx = m0123;
            }
        }

        const float abs_max = static_cast<float>(abs_max_fx);
        const scale_t x_scale = (abs_max > 1e-12f) ? (abs_max / 127.0f) : 1.0f;
        const float inv_scale = (abs_max > 1e-12f) ? (127.0f / abs_max) : 0.0f;
        x_scale_out[b] = x_scale;

        w256_t shift_reg = 0;
    QUANT_PACK_8CH_4X:
        for (int i4 = 0; i4 < in_quads; ++i4) {
#pragma HLS LOOP_TRIPCOUNT min=256 max=1920 avg=512
#pragma HLS PIPELINE II=1
            const int q = (base_q + i4) & 0x1FFF;
            const float s0 = static_cast<float>(x[(q << 2) + 0]) * inv_scale;
            const float s1 = static_cast<float>(x[(q << 2) + 1]) * inv_scale;
            const float s2 = static_cast<float>(x[(q << 2) + 2]) * inv_scale;
            const float s3 = static_cast<float>(x[(q << 2) + 3]) * inv_scale;
#pragma HLS BIND_OP variable=s0 op=fmul impl=maxdsp
#pragma HLS BIND_OP variable=s1 op=fmul impl=maxdsp
#pragma HLS BIND_OP variable=s2 op=fmul impl=maxdsp
#pragma HLS BIND_OP variable=s3 op=fmul impl=maxdsp
            const ap_uint<8> q0 = static_cast<ap_uint<8>>(round_clip_int8(s0));
            const ap_uint<8> q1 = static_cast<ap_uint<8>>(round_clip_int8(s1));
            const ap_uint<8> q2 = static_cast<ap_uint<8>>(round_clip_int8(s2));
            const ap_uint<8> q3 = static_cast<ap_uint<8>>(round_clip_int8(s3));
            ap_uint<32> quad_word = 0;
            quad_word.range(7, 0)   = q0;
            quad_word.range(15, 8)  = q1;
            quad_word.range(23, 16) = q2;
            quad_word.range(31, 24) = q3;
            const w256_t next_reg = (shift_reg >> 32) | (static_cast<w256_t>(quad_word) << 224);
            shift_reg = next_reg;
            if ((i4 & 7) == 7) {
                const int pp = i4 >> 3;
                if (lane == 0) {
                    pair_stage0[pp] = next_reg;
                }
                if (is_last_in_pair) {
                    const w256_t p0 = (lane == 0) ? next_reg : pair_stage0[pp];
                    const w256_t p1 = (lane == 1) ? next_reg : w256_t(0);
                    w512_t ppack = 0;
                    ppack.range(255, 0)   = p0;
                    ppack.range(511, 256) = p1;
                    const int p_idx = (g * in_packs + pp) & 0x1FF;
                    x_pack0[p_idx] = ppack;
                    x_pack1[p_idx] = ppack;
                    x_pack2[p_idx] = ppack;
                    x_pack3[p_idx] = ppack;
                    x_pack4[p_idx] = ppack;
                    x_pack5[p_idx] = ppack;
                    x_pack6[p_idx] = ppack;
                    x_pack7[p_idx] = ppack;
                }
            }
        }
    }
}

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
) {
#pragma HLS INLINE off
    using namespace lfm2_hw;

    y_pair_t y_even0[MAX_PAIR_OUT_CH];
    y_pair_t y_odd0[MAX_PAIR_OUT_CH];
    y_pair_t y_even1[MAX_PAIR_OUT_CH];
    y_pair_t y_odd1[MAX_PAIR_OUT_CH];
    y_pair_t y_even2[MAX_PAIR_OUT_CH];
    y_pair_t y_odd2[MAX_PAIR_OUT_CH];
    y_pair_t y_even3[MAX_PAIR_OUT_CH];
    y_pair_t y_odd3[MAX_PAIR_OUT_CH];
    y_pair_t y_even4[MAX_PAIR_OUT_CH];
    y_pair_t y_odd4[MAX_PAIR_OUT_CH];
    y_pair_t y_even5[MAX_PAIR_OUT_CH];
    y_pair_t y_odd5[MAX_PAIR_OUT_CH];
    y_pair_t y_even6[MAX_PAIR_OUT_CH];
    y_pair_t y_odd6[MAX_PAIR_OUT_CH];
    y_pair_t y_even7[MAX_PAIR_OUT_CH];
    y_pair_t y_odd7[MAX_PAIR_OUT_CH];

#pragma HLS BIND_STORAGE variable=y_even0 type=ram_2p impl=uram latency=3
#pragma HLS BIND_STORAGE variable=y_odd0  type=ram_2p impl=uram latency=3
#pragma HLS BIND_STORAGE variable=y_even1 type=ram_2p impl=uram latency=3
#pragma HLS BIND_STORAGE variable=y_odd1  type=ram_2p impl=uram latency=3
#pragma HLS BIND_STORAGE variable=y_even2 type=ram_2p impl=uram latency=3
#pragma HLS BIND_STORAGE variable=y_odd2  type=ram_2p impl=uram latency=3
#pragma HLS BIND_STORAGE variable=y_even3 type=ram_2p impl=uram latency=3
#pragma HLS BIND_STORAGE variable=y_odd3  type=ram_2p impl=uram latency=3
#pragma HLS BIND_STORAGE variable=y_even4 type=ram_2p impl=uram latency=3
#pragma HLS BIND_STORAGE variable=y_odd4  type=ram_2p impl=uram latency=3
#pragma HLS BIND_STORAGE variable=y_even5 type=ram_2p impl=uram latency=3
#pragma HLS BIND_STORAGE variable=y_odd5  type=ram_2p impl=uram latency=3
#pragma HLS BIND_STORAGE variable=y_even6 type=ram_2p impl=uram latency=3
#pragma HLS BIND_STORAGE variable=y_odd6  type=ram_2p impl=uram latency=3
#pragma HLS BIND_STORAGE variable=y_even7 type=ram_2p impl=uram latency=3
#pragma HLS BIND_STORAGE variable=y_odd7  type=ram_2p impl=uram latency=3

    scale_t x_scale0[MAX_MATMUL_BATCH];
    scale_t x_scale1[MAX_MATMUL_BATCH];
    scale_t x_scale2[MAX_MATMUL_BATCH];
    scale_t x_scale3[MAX_MATMUL_BATCH];
    scale_t x_scale4[MAX_MATMUL_BATCH];
    scale_t x_scale5[MAX_MATMUL_BATCH];
    scale_t x_scale6[MAX_MATMUL_BATCH];
    scale_t x_scale7[MAX_MATMUL_BATCH];
#pragma HLS ARRAY_PARTITION variable=x_scale0 cyclic factor=2 dim=1
#pragma HLS ARRAY_PARTITION variable=x_scale1 cyclic factor=2 dim=1
#pragma HLS ARRAY_PARTITION variable=x_scale2 cyclic factor=2 dim=1
#pragma HLS ARRAY_PARTITION variable=x_scale3 cyclic factor=2 dim=1
#pragma HLS ARRAY_PARTITION variable=x_scale4 cyclic factor=2 dim=1
#pragma HLS ARRAY_PARTITION variable=x_scale5 cyclic factor=2 dim=1
#pragma HLS ARRAY_PARTITION variable=x_scale6 cyclic factor=2 dim=1
#pragma HLS ARRAY_PARTITION variable=x_scale7 cyclic factor=2 dim=1

    scale_t wscale0[MAX_OUT_PER_CH];
    scale_t wscale1[MAX_OUT_PER_CH];
    scale_t wscale2[MAX_OUT_PER_CH];
    scale_t wscale3[MAX_OUT_PER_CH];
    scale_t wscale4[MAX_OUT_PER_CH];
    scale_t wscale5[MAX_OUT_PER_CH];
    scale_t wscale6[MAX_OUT_PER_CH];
    scale_t wscale7[MAX_OUT_PER_CH];
#pragma HLS BIND_STORAGE variable=wscale0 type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=wscale1 type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=wscale2 type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=wscale3 type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=wscale4 type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=wscale5 type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=wscale6 type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=wscale7 type=ram_2p impl=bram
#pragma HLS ARRAY_PARTITION variable=wscale0 cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=wscale1 cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=wscale2 cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=wscale3 cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=wscale4 cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=wscale5 cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=wscale6 cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=wscale7 cyclic factor=4 dim=1

    const int eff_b = (batch_tokens > MAX_MATMUL_BATCH)
                          ? MAX_MATMUL_BATCH
                          : ((batch_tokens > 0) ? batch_tokens : 1);
    const int eff_in = (in_dim > MAX_GEMV_IN)
                           ? MAX_GEMV_IN
                           : ((in_dim > 0) ? in_dim : HIDDEN_SIZE);
    const int eff_out = (out_dim > MAX_GEMV_OUT)
                            ? MAX_GEMV_OUT
                            : ((out_dim > 0) ? out_dim : HIDDEN_SIZE);
    const int num_pairs = (eff_b + 1) >> 1;
    const int scale_init_len = num_pairs << 1;
GEMV_INIT_XSCALE_8CH:
    for (int b = 0; b < scale_init_len; ++b) {
#pragma HLS LOOP_TRIPCOUNT min=2 max=32 avg=2
#pragma HLS PIPELINE II=1
        const scale_t xs = (b < eff_b) ? x_scale[b] : 0.0f;
        x_scale0[b] = xs;
        x_scale1[b] = xs;
        x_scale2[b] = xs;
        x_scale3[b] = xs;
        x_scale4[b] = xs;
        x_scale5[b] = xs;
        x_scale6[b] = xs;
        x_scale7[b] = xs;
    }

    const int out_dim_ch = eff_out >> 3;
    const int row_pairs = out_dim_ch >> 1;
    const int in_packs = eff_in >> 5;
    const int rows_load_ch = is_w4 ? row_pairs : out_dim_ch;
    const int total_load_words = rows_load_ch * in_packs;
    const int phases_per_rp = is_w4 ? num_pairs : (num_pairs + 1);
    const int total_compute_steps = row_pairs * phases_per_rp * in_packs;

    // Pre-fetch per-row FP32 weight scales over 128-bit `S_AXI_HP2_FPD` (`4` floats/cycle!)
    // BEFORE launching the 8-channel weight burst so `HP2` stays 100% silent during DATAFLOW.
    const uint32_t base_p128 = p_offset >> 2;
    const int total_wscale_quads = eff_out >> 2;
    if ((out_dim_ch & 3) == 0) {
        const int quads_per_ch = out_dim_ch >> 2;
        int ws_c = 0;
        int ws_rq = 0;
    GEMV_LOAD_WSCALES_128:
        for (int q = 0; q < total_wscale_quads; ++q) {
#pragma HLS LOOP_TRIPCOUNT min=128 max=1920 avg=512
#pragma HLS PIPELINE II=1
            float s0, s1, s2, s3;
            unpack_w128_fp32(wscale_ddr[base_p128 + static_cast<uint32_t>(q)], s0, s1, s2, s3);
            const int r_base = (ws_rq & 0xFF) << 2;
            if (ws_c == 0) {
                wscale0[r_base + 0] = s0; wscale0[r_base + 1] = s1; wscale0[r_base + 2] = s2; wscale0[r_base + 3] = s3;
            } else if (ws_c == 1) {
                wscale1[r_base + 0] = s0; wscale1[r_base + 1] = s1; wscale1[r_base + 2] = s2; wscale1[r_base + 3] = s3;
            } else if (ws_c == 2) {
                wscale2[r_base + 0] = s0; wscale2[r_base + 1] = s1; wscale2[r_base + 2] = s2; wscale2[r_base + 3] = s3;
            } else if (ws_c == 3) {
                wscale3[r_base + 0] = s0; wscale3[r_base + 1] = s1; wscale3[r_base + 2] = s2; wscale3[r_base + 3] = s3;
            } else if (ws_c == 4) {
                wscale4[r_base + 0] = s0; wscale4[r_base + 1] = s1; wscale4[r_base + 2] = s2; wscale4[r_base + 3] = s3;
            } else if (ws_c == 5) {
                wscale5[r_base + 0] = s0; wscale5[r_base + 1] = s1; wscale5[r_base + 2] = s2; wscale5[r_base + 3] = s3;
            } else if (ws_c == 6) {
                wscale6[r_base + 0] = s0; wscale6[r_base + 1] = s1; wscale6[r_base + 2] = s2; wscale6[r_base + 3] = s3;
            } else {
                wscale7[r_base + 0] = s0; wscale7[r_base + 1] = s1; wscale7[r_base + 2] = s2; wscale7[r_base + 3] = s3;
            }
            if (ws_rq + 1 < quads_per_ch) {
                ws_rq = ws_rq + 1;
            } else {
                ws_rq = 0;
                ws_c = ws_c + 1;
            }
        }
    } else {
        // `gate_proj` (`out_dim == 16`, `out_dim_ch == 2`): 4 beats of 4 floats
    GEMV_LOAD_WSCALES_GATE16:
        for (int q = 0; q < 4; ++q) {
#pragma HLS PIPELINE II=1
            float s0, s1, s2, s3;
            unpack_w128_fp32(wscale_ddr[base_p128 + static_cast<uint32_t>(q)], s0, s1, s2, s3);
            if (q == 0) {
                wscale0[0] = s0; wscale0[1] = s1; wscale1[0] = s2; wscale1[1] = s3;
            } else if (q == 1) {
                wscale2[0] = s0; wscale2[1] = s1; wscale3[0] = s2; wscale3[1] = s3;
            } else if (q == 2) {
                wscale4[0] = s0; wscale4[1] = s1; wscale5[0] = s2; wscale5[1] = s3;
            } else {
                wscale6[0] = s0; wscale6[1] = s1; wscale7[0] = s2; wscale7[1] = s3;
            }
        }
    }

    (void)w6_ddr;
    (void)w7_ddr;
    gemv_8ch_dataflow_core(
        w0_ddr, w1_ddr, w2_ddr, w3_ddr, w4_ddr, w5_ddr, w_offset,
        x_pack0, x_pack1, x_pack2, x_pack3, x_pack4, x_pack5, x_pack6, x_pack7,
        y_even0, y_odd0, y_even1, y_odd1, y_even2, y_odd2, y_even3, y_odd3,
        y_even4, y_odd4, y_even5, y_odd5, y_even6, y_odd6, y_even7, y_odd7,
        x_scale0, x_scale1, x_scale2, x_scale3, x_scale4, x_scale5, x_scale6, x_scale7,
        wscale0, wscale1, wscale2, wscale3, wscale4, wscale5, wscale6, wscale7,
        in_packs, row_pairs, num_pairs, phases_per_rp, total_load_words, total_compute_steps,
        is_w4
    );

    if (argmax_only) {
        // In-place 16-Logit/Cycle `LM-Head` Argmax directly over `y_even0..7` & `y_odd0..7` URAMs!
        // Completely skips `GEMV_MERGE_OUT` and preserves 100% bit-exact tie-breaking.
        const int argmax_b = (eff_b > MAX_PREFILL_BATCH) ? MAX_PREFILL_BATCH : eff_b;
    GEMV_INPLACE_ARGMAX_BATCH:
        for (int b = 0; b < argmax_b; ++b) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=4 avg=1
            const int g = b >> 1;
            const int lane = b & 1;
            const int base_addr = g * row_pairs;

            act_t ch_best_val[8];
            int ch_best_id[8];
#pragma HLS ARRAY_PARTITION variable=ch_best_val complete dim=1
#pragma HLS ARRAY_PARTITION variable=ch_best_id complete dim=1
            for (int c = 0; c < 8; ++c) {
#pragma HLS UNROLL
                ch_best_val[c] = static_cast<act_t>(-128.0f);
                ch_best_id[c]  = vocab_chunk_base + c * out_dim_ch;
            }

        GEMV_INPLACE_ARGMAX_SCAN_16X:
            for (int rp = 0; rp < row_pairs; ++rp) {
#pragma HLS LOOP_TRIPCOUNT min=256 max=320 avg=320
#pragma HLS PIPELINE II=1
                y_pair_t pe[8];
                y_pair_t po[8];
#pragma HLS ARRAY_PARTITION variable=pe complete dim=1
#pragma HLS ARRAY_PARTITION variable=po complete dim=1
                const int addr = (base_addr + rp) & 0x7FF;
                pe[0] = y_even0[addr]; po[0] = y_odd0[addr];
                pe[1] = y_even1[addr]; po[1] = y_odd1[addr];
                pe[2] = y_even2[addr]; po[2] = y_odd2[addr];
                pe[3] = y_even3[addr]; po[3] = y_odd3[addr];
                pe[4] = y_even4[addr]; po[4] = y_odd4[addr];
                pe[5] = y_even5[addr]; po[5] = y_odd5[addr];
                pe[6] = y_even6[addr]; po[6] = y_odd6[addr];
                pe[7] = y_even7[addr]; po[7] = y_odd7[addr];

                for (int c = 0; c < 8; ++c) {
#pragma HLS UNROLL
                    const act_t ve = unpack_ypair_lane(pe[c], lane);
                    const act_t vo = unpack_ypair_lane(po[c], lane);
                    const int id_even = vocab_chunk_base + c * out_dim_ch + (rp << 1);
                    const bool odd_gt = (vo > ve);
                    const act_t pair_val = odd_gt ? vo : ve;
                    const int pair_id = odd_gt ? (id_even + 1) : id_even;
                    if (rp == 0 || pair_val > ch_best_val[c]) {
                        ch_best_val[c] = pair_val;
                        ch_best_id[c]  = pair_id;
                    }
                }
            }

            act_t chunk_val = ch_best_val[0];
            int chunk_id    = ch_best_id[0];
            for (int c = 1; c < 8; ++c) {
#pragma HLS UNROLL
                if (ch_best_val[c] > chunk_val) {
                    chunk_val = ch_best_val[c];
                    chunk_id  = ch_best_id[c];
                }
            }
            if (init_argmax || chunk_val > best_val_io[b]) {
                best_val_io[b] = chunk_val;
                best_id_io[b]  = chunk_id;
            }
        }
        return;
    }

    if ((out_dim_ch & 3) == 0) {
        // 4-Wide Statically Bank-Conflict-Free URAM Output Merge (`4` elements/cycle @ `II=1`)
        const int quads_per_ch = out_dim_ch >> 2;
        const int total_quad_merges = eff_b * 4 * row_pairs;
        int m_b = 0;
        int cp = 0;
        int rp = 0;
#pragma HLS DEPENDENCE variable=y inter false
    GEMV_MERGE_OUT_4X:
        for (int mq = 0; mq < total_quad_merges; ++mq) {
#pragma HLS LOOP_TRIPCOUNT min=128 max=8192 avg=512
#pragma HLS PIPELINE II=1
            const int g = m_b >> 1;
            const int lane = m_b & 1;
            const int addr_lo = (g * row_pairs + rp) & 0x7FF;
            const int addr_hi = (g * row_pairs + (rp ^ 1)) & 0x7FF;

            y_pair_t pe_lo = 0, po_lo = 0;
            y_pair_t pe_hi = 0, po_hi = 0;
            if (cp == 0) {
                pe_lo = y_even0[addr_lo]; po_lo = y_odd0[addr_lo];
                pe_hi = y_even1[addr_hi]; po_hi = y_odd1[addr_hi];
            } else if (cp == 1) {
                pe_lo = y_even2[addr_lo]; po_lo = y_odd2[addr_lo];
                pe_hi = y_even3[addr_hi]; po_hi = y_odd3[addr_hi];
            } else if (cp == 2) {
                pe_lo = y_even4[addr_lo]; po_lo = y_odd4[addr_lo];
                pe_hi = y_even5[addr_hi]; po_hi = y_odd5[addr_hi];
            } else {
                pe_lo = y_even6[addr_lo]; po_lo = y_odd6[addr_lo];
                pe_hi = y_even7[addr_hi]; po_hi = y_odd7[addr_hi];
            }

            const act_t ve_lo = unpack_ypair_lane(pe_lo, lane);
            const act_t vo_lo = unpack_ypair_lane(po_lo, lane);
            const act_t ve_hi = unpack_ypair_lane(pe_hi, lane);
            const act_t vo_hi = unpack_ypair_lane(po_hi, lane);

            const bool rp_odd = ((rp & 1) != 0);
            const int ch_01 = rp_odd ? (2 * cp + 1) : (2 * cp);
            const int ch_23 = rp_odd ? (2 * cp)     : (2 * cp + 1);
            const act_t v0 = rp_odd ? ve_hi : ve_lo;
            const act_t v1 = rp_odd ? vo_hi : vo_lo;
            const act_t v2 = rp_odd ? ve_lo : ve_hi;
            const act_t v3 = rp_odd ? vo_lo : vo_hi;

            const int q01 = ((m_b * 8 + ch_01) * quads_per_ch + (rp >> 1)) & 0x1FFF;
            const int q23 = ((m_b * 8 + ch_23) * quads_per_ch + (rp >> 1)) & 0x1FFF;
            y[(q01 << 2) + 0] = v0;
            y[(q01 << 2) + 1] = v1;
            y[(q23 << 2) + 2] = v2;
            y[(q23 << 2) + 3] = v3;

            if (rp + 1 < row_pairs) {
                rp = rp + 1;
            } else {
                rp = 0;
                if (cp + 1 < 4) {
                    cp = cp + 1;
                } else {
                    cp = 0;
                    m_b = m_b + 1;
                }
            }
        }
    } else {
        // Fallback for `gate_proj` (`out_dim == 16`, `out_dim_ch == 2`)
        const int total_out_elems = eff_b * eff_out;
        int m_b = 0;
        int m_c = 0;
        int m_r = 0;
#pragma HLS DEPENDENCE variable=y inter false
    GEMV_MERGE_OUT_SMALL:
        for (int idx = 0; idx < total_out_elems; ++idx) {
#pragma HLS LOOP_TRIPCOUNT min=16 max=64 avg=16
#pragma HLS PIPELINE II=1
            const int g = m_b >> 1;
            const int lane = m_b & 1;
            const int addr = (g * row_pairs + (m_r >> 1)) & 0x7FF;
            const bool is_odd_r = ((m_r & 1) != 0);
            y_pair_t yp = 0;
            if (m_c == 0) yp = is_odd_r ? y_odd0[addr] : y_even0[addr];
            else if (m_c == 1) yp = is_odd_r ? y_odd1[addr] : y_even1[addr];
            else if (m_c == 2) yp = is_odd_r ? y_odd2[addr] : y_even2[addr];
            else if (m_c == 3) yp = is_odd_r ? y_odd3[addr] : y_even3[addr];
            else if (m_c == 4) yp = is_odd_r ? y_odd4[addr] : y_even4[addr];
            else if (m_c == 5) yp = is_odd_r ? y_odd5[addr] : y_even5[addr];
            else if (m_c == 6) yp = is_odd_r ? y_odd6[addr] : y_even6[addr];
            else yp = is_odd_r ? y_odd7[addr] : y_even7[addr];

            y[idx & 0x7FFF] = unpack_ypair_lane(yp, lane);

            if (m_r + 1 < out_dim_ch) {
                m_r = m_r + 1;
            } else {
                m_r = 0;
                if (m_c + 1 < NUM_W_CHANNELS) {
                    m_c = m_c + 1;
                } else {
                    m_c = 0;
                    m_b = m_b + 1;
                }
            }
        }
    }
}
