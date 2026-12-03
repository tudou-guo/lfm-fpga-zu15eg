#include "gqa_attention.h"

namespace {

static const float EXP2_NEG_BASE_LUT[32] = {
    1.00000000e+00f, 9.78572062e-01f, 9.57603281e-01f, 9.37083817e-01f, 9.17004043e-01f, 8.97354538e-01f, 8.78126080e-01f, 8.59309649e-01f,
    8.40896415e-01f, 8.22877739e-01f, 8.05245166e-01f, 7.87990423e-01f, 7.71105413e-01f, 7.54582214e-01f, 7.38413073e-01f, 7.22590403e-01f,
    7.07106781e-01f, 6.91954941e-01f, 6.77127773e-01f, 6.62618322e-01f, 6.48419777e-01f, 6.34525479e-01f, 6.20928906e-01f, 6.07623680e-01f,
    5.94603558e-01f, 5.81862429e-01f, 5.69394317e-01f, 5.57193371e-01f, 5.45253866e-01f, 5.33570200e-01f, 5.22136891e-01f, 5.10948574e-01f
};

static const float EXP2_NEG_SLOPE_LUT[32] = {
    2.14279379e-02f, 2.09687814e-02f, 2.05194636e-02f, 2.00797739e-02f, 1.96495057e-02f, 1.92284573e-02f, 1.88164311e-02f, 1.84132338e-02f,
    1.80186762e-02f, 1.76325731e-02f, 1.72547434e-02f, 1.68850098e-02f, 1.65231989e-02f, 1.61691408e-02f, 1.58226695e-02f, 1.54836223e-02f,
    1.51518402e-02f, 1.48271675e-02f, 1.45094519e-02f, 1.41985443e-02f, 1.38942987e-02f, 1.35965726e-02f, 1.33052260e-02f, 1.30201225e-02f,
    1.27411281e-02f, 1.24681120e-02f, 1.22009461e-02f, 1.19395050e-02f, 1.16836660e-02f, 1.14333091e-02f, 1.11883169e-02f, 1.09485743e-02f
};

union fp32_bits_t {
    float f;
    uint32_t u;
};

typedef ap_fixed<24, 10, AP_RND, AP_SAT> score_fx_t;   // [-512, +512), 14 frac bits
typedef ap_ufixed<26, 2, AP_RND, AP_SAT> exp_fx_t;     // [0, 4), 24 frac bits
typedef ap_ufixed<34, 10> exp_sum_t;                   // [0, 1024), 24 frac bits (safe for <=64 block)
typedef ap_fixed<25, 4, AP_RND, AP_SAT> pv_fx_t;       // [-8, +8), 21 frac bits (25-bit DSP input)

inline ap_int<8> quant_int8_elem(float v) {
#pragma HLS INLINE
    const float r = (v >= 0.0f) ? (v + 0.5f) : (v - 0.5f);
    int q = static_cast<int>(r);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return static_cast<ap_int<8>>(q);
}

inline float pwl_exp_neg_fp_fast(score_fx_t x_neg) {
#pragma HLS INLINE
    const ap_ufixed<25, 11> neg_x = (x_neg <= score_fx_t(0))
                                        ? static_cast<ap_ufixed<25, 11>>(-ap_fixed<25, 11>(x_neg))
                                        : ap_ufixed<25, 11>(0);
    const ap_ufixed<18, 2> log2_e_fx = 1.4426950408889634;
    const ap_ufixed<32, 11> u_fx = neg_x * log2_e_fx;

    if (u_fx >= 24) {
        return 0.0f;
    }

    const ap_uint<5> k = u_fx.range(25, 21);
    const ap_uint<5> idx = u_fx.range(20, 16);
    const ap_uint<16> rem_bits = u_fx.range(15, 0);
    const float rem = static_cast<float>(rem_bits) * (1.0f / 65536.0f);

    const float slope_prod = EXP2_NEG_SLOPE_LUT[idx] * rem;
#pragma HLS BIND_OP variable=slope_prod op=fmul impl=maxdsp
    const float yf = EXP2_NEG_BASE_LUT[idx] - slope_prod;

    fp32_bits_t bits;
    bits.f = yf;
    bits.u -= (static_cast<uint32_t>(k) << 23);
    return bits.f;
}

// Balanced 64-way (64-dim sub-block, 2 x 256-bit words) parallel DSP dot-product
inline ap_int<38> dot64_q24_k8_dsp(
    const act_t q_vec[lfm2_hw::HEAD_DIM],
    const w256_t& k_lo,
    const w256_t& k_hi
) {
#pragma HLS INLINE
    ap_int<32> p[64];
#pragma HLS ARRAY_PARTITION variable=p complete dim=1
    for (int j = 0; j < 32; ++j) {
#pragma HLS UNROLL
        const ap_int<8> kq0 = static_cast<ap_int<8>>(k_lo.range(j * 8 + 7, j * 8));
        const ap_int<8> kq1 = static_cast<ap_int<8>>(k_hi.range(j * 8 + 7, j * 8));
        const ap_int<24> qr0 = q_vec[j].range(23, 0);
        const ap_int<24> qr1 = q_vec[j + 32].range(23, 0);
        const ap_int<32> pr0 = qr0 * kq0;
        const ap_int<32> pr1 = qr1 * kq1;
#pragma HLS BIND_OP variable=pr0 op=mul impl=dsp
#pragma HLS BIND_OP variable=pr1 op=mul impl=dsp
        p[j] = pr0;
        p[j + 32] = pr1;
    }

    ap_int<33> s1[32];
    ap_int<34> s2[16];
    ap_int<35> s3[8];
    ap_int<36> s4[4];
    ap_int<37> s5[2];
#pragma HLS ARRAY_PARTITION variable=s1 complete dim=1
#pragma HLS ARRAY_PARTITION variable=s2 complete dim=1
#pragma HLS ARRAY_PARTITION variable=s3 complete dim=1
#pragma HLS ARRAY_PARTITION variable=s4 complete dim=1
#pragma HLS ARRAY_PARTITION variable=s5 complete dim=1

    for (int i = 0; i < 32; ++i) {
#pragma HLS UNROLL
        s1[i] = static_cast<ap_int<33>>(p[2 * i]) + static_cast<ap_int<33>>(p[2 * i + 1]);
    }
    for (int i = 0; i < 16; ++i) {
#pragma HLS UNROLL
        s2[i] = static_cast<ap_int<34>>(s1[2 * i]) + static_cast<ap_int<34>>(s1[2 * i + 1]);
    }
    for (int i = 0; i < 8; ++i) {
#pragma HLS UNROLL
        s3[i] = static_cast<ap_int<35>>(s2[2 * i]) + static_cast<ap_int<35>>(s2[2 * i + 1]);
    }
    for (int i = 0; i < 4; ++i) {
#pragma HLS UNROLL
        s4[i] = static_cast<ap_int<36>>(s3[2 * i]) + static_cast<ap_int<36>>(s3[2 * i + 1]);
    }
    for (int i = 0; i < 2; ++i) {
#pragma HLS UNROLL
        s5[i] = static_cast<ap_int<37>>(s4[2 * i]) + static_cast<ap_int<37>>(s4[2 * i + 1]);
    }
    return static_cast<ap_int<38>>(s5[0]) + static_cast<ap_int<38>>(s5[1]);
}

static void quantize_head_to_w256_pair(
    const act_t head_vec[lfm2_hw::HEAD_DIM],
    w256_t& out_lo,
    w256_t& out_hi,
    float& scale_out
) {
#pragma HLS INLINE off
    ap_fixed<25, 9> amax_fx = 0;
    float head_fp[lfm2_hw::HEAD_DIM];
    for (int d = 0; d < lfm2_hw::HEAD_DIM; ++d) {
#pragma HLS PIPELINE II=1
        const ap_fixed<25, 9> xv = head_vec[d];
        head_fp[d] = static_cast<float>(xv);
        const ap_fixed<25, 9> av = (xv >= 0) ? xv : static_cast<ap_fixed<25, 9>>(-xv);
        if (av > amax_fx) amax_fx = av;
    }

    const float amax = static_cast<float>(amax_fx);
    const float scale = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    const float inv_scale = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    scale_out = scale;

    w256_t shift_reg = 0;
    w256_t lo_word = 0;
    w256_t hi_word = 0;
    for (int d = 0; d < lfm2_hw::HEAD_DIM; ++d) {
#pragma HLS PIPELINE II=1
        const float scaled_v = head_fp[d] * inv_scale;
#pragma HLS BIND_OP variable=scaled_v op=fmul impl=maxdsp
        const ap_uint<8> qb = static_cast<ap_uint<8>>(quant_int8_elem(scaled_v));
        const w256_t next_reg = (shift_reg >> 8) | (static_cast<w256_t>(qb) << 248);
        shift_reg = next_reg;
        if (d == 31) {
            lo_word = next_reg;
        } else if (d == 63) {
            hi_word = next_reg;
        }
    }
    out_lo = lo_word;
    out_hi = hi_word;
}

}  // namespace

float pwl_exp_neg_lut(float x) {
#pragma HLS INLINE
    return pwl_exp_neg_fp_fast(static_cast<score_fx_t>(x));
}

void gqa_kv_cache_manage(
    int attn_slot,
    LayerOpMode mode,
    int seq_len,
    int kv_seq_cap,
    w256_t* k_cache_ddr,
    w256_t* v_cache_ddr,
    float* kv_scale_ddr,
    ap_uint<64>* state_io_ddr
) {
#pragma HLS INLINE off
    using namespace lfm2_hw;
    if (mode == LAYER_OP_RESET) {
        return;
    }

    const int bound_len = (seq_len > kv_seq_cap) ? kv_seq_cap : seq_len;
    constexpr int WORDS_PER_VEC = 9;  // 8 x uint64 INT8 payload + 1 x uint64 FP32 scale
    const size_t slot_base = static_cast<size_t>(attn_slot) * static_cast<size_t>(kv_seq_cap) * 16u;

    if (mode == LAYER_OP_LOAD) {
    KV_LOAD_HEAD_LOOP:
        for (int kh = 0; kh < NUM_KV_HEADS; ++kh) {
#pragma HLS PIPELINE off
        KV_LOAD_TOK_LOOP:
            for (int t = 0; t < bound_len; ++t) {
#pragma HLS PIPELINE off
#pragma HLS LOOP_TRIPCOUNT min=4 max=300 avg=8
                const size_t k_io_base = (static_cast<size_t>(0 * NUM_KV_HEADS + kh) * bound_len + t) * WORDS_PER_VEC;
                const size_t v_io_base = (static_cast<size_t>(1 * NUM_KV_HEADS + kh) * bound_len + t) * WORDS_PER_VEC;
                const size_t kv_ddr_idx = slot_base + static_cast<size_t>(t) * 16u;

                ap_uint<64> kp_arr[8];
                ap_uint<64> vp_arr[8];
            KV_LOAD_WORDS:
                for (int w = 0; w < 8; ++w) {
#pragma HLS PIPELINE II=1
                    kp_arr[w] = state_io_ddr[k_io_base + w];
                    vp_arr[w] = state_io_ddr[v_io_base + w];
                }
                w256_t kw0 = (
                    static_cast<w256_t>(kp_arr[0]) |
                    (static_cast<w256_t>(kp_arr[1]) << 64) |
                    (static_cast<w256_t>(kp_arr[2]) << 128) |
                    (static_cast<w256_t>(kp_arr[3]) << 192)
                );
                w256_t kw1 = (
                    static_cast<w256_t>(kp_arr[4]) |
                    (static_cast<w256_t>(kp_arr[5]) << 64) |
                    (static_cast<w256_t>(kp_arr[6]) << 128) |
                    (static_cast<w256_t>(kp_arr[7]) << 192)
                );
                w256_t vw0 = (
                    static_cast<w256_t>(vp_arr[0]) |
                    (static_cast<w256_t>(vp_arr[1]) << 64) |
                    (static_cast<w256_t>(vp_arr[2]) << 128) |
                    (static_cast<w256_t>(vp_arr[3]) << 192)
                );
                w256_t vw1 = (
                    static_cast<w256_t>(vp_arr[4]) |
                    (static_cast<w256_t>(vp_arr[5]) << 64) |
                    (static_cast<w256_t>(vp_arr[6]) << 128) |
                    (static_cast<w256_t>(vp_arr[7]) << 192)
                );
                fp32_bits_t ks, vs;
                ks.u = static_cast<uint32_t>(state_io_ddr[k_io_base + 8].range(31, 0));
                vs.u = static_cast<uint32_t>(state_io_ddr[v_io_base + 8].range(31, 0));

                k_cache_ddr[kv_ddr_idx + kh * 2 + 0] = kw0;
                k_cache_ddr[kv_ddr_idx + kh * 2 + 1] = kw1;
                v_cache_ddr[kv_ddr_idx + kh * 2 + 0] = vw0;
                v_cache_ddr[kv_ddr_idx + kh * 2 + 1] = vw1;
                kv_scale_ddr[kv_ddr_idx + kh] = ks.f;
                kv_scale_ddr[kv_ddr_idx + NUM_KV_HEADS + kh] = vs.f;
            }
        }
    } else if (mode == LAYER_OP_DUMP) {
    KV_DUMP_HEAD_LOOP:
        for (int kh = 0; kh < NUM_KV_HEADS; ++kh) {
#pragma HLS PIPELINE off
        KV_DUMP_TOK_LOOP:
            for (int t = 0; t < bound_len; ++t) {
#pragma HLS PIPELINE off
#pragma HLS LOOP_TRIPCOUNT min=4 max=300 avg=8
                const size_t k_io_base = (static_cast<size_t>(0 * NUM_KV_HEADS + kh) * bound_len + t) * WORDS_PER_VEC;
                const size_t v_io_base = (static_cast<size_t>(1 * NUM_KV_HEADS + kh) * bound_len + t) * WORDS_PER_VEC;
                const size_t kv_ddr_idx = slot_base + static_cast<size_t>(t) * 16u;

                const w256_t kw0 = k_cache_ddr[kv_ddr_idx + kh * 2 + 0];
                const w256_t kw1 = k_cache_ddr[kv_ddr_idx + kh * 2 + 1];
                const w256_t vw0 = v_cache_ddr[kv_ddr_idx + kh * 2 + 0];
                const w256_t vw1 = v_cache_ddr[kv_ddr_idx + kh * 2 + 1];
                fp32_bits_t ks, vs;
                ks.f = kv_scale_ddr[kv_ddr_idx + kh];
                vs.f = kv_scale_ddr[kv_ddr_idx + NUM_KV_HEADS + kh];

                ap_uint<64> kp_arr[8];
                ap_uint<64> vp_arr[8];
                kp_arr[0] = kw0.range(63, 0);
                kp_arr[1] = kw0.range(127, 64);
                kp_arr[2] = kw0.range(191, 128);
                kp_arr[3] = kw0.range(255, 192);
                kp_arr[4] = kw1.range(63, 0);
                kp_arr[5] = kw1.range(127, 64);
                kp_arr[6] = kw1.range(191, 128);
                kp_arr[7] = kw1.range(255, 192);

                vp_arr[0] = vw0.range(63, 0);
                vp_arr[1] = vw0.range(127, 64);
                vp_arr[2] = vw0.range(191, 128);
                vp_arr[3] = vw0.range(255, 192);
                vp_arr[4] = vw1.range(63, 0);
                vp_arr[5] = vw1.range(127, 64);
                vp_arr[6] = vw1.range(191, 128);
                vp_arr[7] = vw1.range(255, 192);

            KV_DUMP_WORDS:
                for (int w = 0; w < 8; ++w) {
#pragma HLS PIPELINE II=1
                    state_io_ddr[k_io_base + w] = kp_arr[w];
                    state_io_ddr[v_io_base + w] = vp_arr[w];
                }
                ap_uint<64> ksw = 0, vsw = 0;
                ksw.range(31, 0) = ks.u;
                vsw.range(31, 0) = vs.u;
                state_io_ddr[k_io_base + 8] = ksw;
                state_io_ddr[v_io_base + 8] = vsw;
            }
        }
    }
}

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
) {
#pragma HLS INLINE off
    using namespace lfm2_hw;
    const int eff_batch = (batch_tokens > MAX_PREFILL_BATCH)
                              ? MAX_PREFILL_BATCH
                              : ((batch_tokens > 0) ? batch_tokens : 1);
    const bool is_d128 = (head_dim == 128);
    const int num_q_slices = is_d128 ? 32 : 16;
    const int out_h_dim = num_q_slices * HEAD_DIM;

    // 1. Quantize batch tokens' K and V (`b = 0 .. eff_batch - 1`) and write to DDR
    w256_t cur_k_w256[MAX_PREFILL_BATCH][KV_W256_PER_TOKEN];
    w256_t cur_v_w256[MAX_PREFILL_BATCH][KV_W256_PER_TOKEN];
    float cur_scales[MAX_PREFILL_BATCH][KV_SCALES_PER_TOKEN];
#pragma HLS BIND_STORAGE variable=cur_k_w256 type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=cur_v_w256 type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=cur_scales type=ram_2p impl=bram

    // Hoisted Query Slices for up to 4 Q tokens in batch: [4][32][64]
    act_t q_all_local[MAX_PREFILL_BATCH][32][HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable=q_all_local complete dim=3
#pragma HLS BIND_STORAGE variable=q_all_local type=ram_2p impl=bram

    const size_t slot_base = static_cast<size_t>(attn_slot) * static_cast<size_t>(kv_seq_cap) * 16u;

QUANT_AND_WRITE_BATCH_KV:
    for (int b = 0; b < eff_batch; ++b) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=4 avg=1
#pragma HLS PIPELINE off
        const int kv_base = b * KV_DIM;
        const int q_base  = b * out_h_dim;

    QUANT_CUR_KV_HEADS:
        for (int kh = 0; kh < NUM_KV_HEADS; ++kh) {
            act_t head_buf[HEAD_DIM];
            w256_t lo_w = 0, hi_w = 0;
            float sc = 1.0f;

            for (int d = 0; d < HEAD_DIM; ++d) {
#pragma HLS PIPELINE II=1
                head_buf[d] = k_rope_batch[(kv_base + kh * HEAD_DIM + d) & 0x7FF];
            }
            quantize_head_to_w256_pair(head_buf, lo_w, hi_w, sc);
            cur_k_w256[b][kh * 2 + 0] = lo_w;
            cur_k_w256[b][kh * 2 + 1] = hi_w;
            cur_scales[b][kh] = sc;

            for (int d = 0; d < HEAD_DIM; ++d) {
#pragma HLS PIPELINE II=1
                head_buf[d] = v_proj_batch[(kv_base + kh * HEAD_DIM + d) & 0x7FF];
            }
            quantize_head_to_w256_pair(head_buf, lo_w, hi_w, sc);
            cur_v_w256[b][kh * 2 + 0] = lo_w;
            cur_v_w256[b][kh * 2 + 1] = hi_w;
            cur_scales[b][NUM_KV_HEADS + kh] = sc;
        }

        const size_t cur_tok_ddr = slot_base + static_cast<size_t>(pos_id + b) * 16u;
    WRITE_CUR_KV_AND_SCALES_DDR:
        for (int i = 0; i < 16; ++i) {
#pragma HLS PIPELINE II=1
            k_cache_ddr[cur_tok_ddr + i] = cur_k_w256[b][i];
            v_cache_ddr[cur_tok_ddr + i] = cur_v_w256[b][i];
            kv_scale_ddr[cur_tok_ddr + i] = cur_scales[b][i];
        }

    PRELOAD_Q_ALL_SLICES_4X:
        for (int s = 0; s < num_q_slices; ++s) {
#pragma HLS LOOP_TRIPCOUNT min=16 max=32 avg=16
            const int src_q_base = (q_base + s * HEAD_DIM) >> 2;
            for (int d4 = 0; d4 < (HEAD_DIM >> 2); ++d4) {
#pragma HLS PIPELINE II=1
                const int sq = (src_q_base + d4) & 0x7FF;
                q_all_local[b][s][(d4 << 2) + 0] = q_rope_batch[(sq << 2) + 0];
                q_all_local[b][s][(d4 << 2) + 1] = q_rope_batch[(sq << 2) + 1];
                q_all_local[b][s][(d4 << 2) + 2] = q_rope_batch[(sq << 2) + 2];
                q_all_local[b][s][(d4 << 2) + 3] = q_rope_batch[(sq << 2) + 3];
            }
        }
    }

    // 2. URAM-Bound Block-64 Tile Buffers (Loaded ONCE per 64-token block and shared across all 1..4 Q tokens!)
    w256_t k_blk[NUM_KV_HEADS][ATTN_BLOCK_TOKENS][2];
    w256_t v_blk[NUM_KV_HEADS][ATTN_BLOCK_TOKENS][2];
    float ks_blk[NUM_KV_HEADS][ATTN_BLOCK_TOKENS];
    float vs_blk[NUM_KV_HEADS][ATTN_BLOCK_TOKENS];
#pragma HLS BIND_STORAGE variable=k_blk type=ram_2p impl=uram latency=3
#pragma HLS BIND_STORAGE variable=v_blk type=ram_2p impl=uram latency=3
#pragma HLS BIND_STORAGE variable=ks_blk type=ram_2p impl=bram latency=2
#pragma HLS BIND_STORAGE variable=vs_blk type=ram_2p impl=bram latency=2
#pragma HLS ARRAY_PARTITION variable=k_blk complete dim=3
#pragma HLS ARRAY_PARTITION variable=v_blk complete dim=3

    score_fx_t m_run_fx[MAX_PREFILL_BATCH][NUM_Q_HEADS];
    float l_run_fp[MAX_PREFILL_BATCH][NUM_Q_HEADS];
    float o_run0_fp[MAX_PREFILL_BATCH][16][HEAD_DIM];
    float o_run1_fp[MAX_PREFILL_BATCH][16][HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable=m_run_fx complete dim=2
#pragma HLS ARRAY_PARTITION variable=l_run_fp complete dim=2
#pragma HLS ARRAY_PARTITION variable=o_run0_fp cyclic factor=2 dim=3
#pragma HLS ARRAY_PARTITION variable=o_run1_fp cyclic factor=2 dim=3
#pragma HLS BIND_STORAGE variable=o_run0_fp type=ram_2p impl=uram latency=3
#pragma HLS BIND_STORAGE variable=o_run1_fp type=ram_2p impl=uram latency=3
#pragma HLS DEPENDENCE variable=o_run0_fp inter false
#pragma HLS DEPENDENCE variable=o_run1_fp inter false

    const int num_pair_slices = is_d128 ? 16 : 8;
INIT_ONLINE_STATE_BATCH:
    for (int b = 0; b < eff_batch; ++b) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=4 avg=1
        for (int qh = 0; qh < NUM_Q_HEADS; ++qh) {
#pragma HLS UNROLL
            m_run_fx[b][qh] = score_fx_t(-500);
            l_run_fp[b][qh] = 0.0f;
        }
        for (int s = 0; s < num_pair_slices; ++s) {
#pragma HLS LOOP_TRIPCOUNT min=8 max=16 avg=8
            for (int d = 0; d < HEAD_DIM; ++d) {
#pragma HLS PIPELINE II=1
                o_run0_fp[b][s][d] = 0.0f;
                o_run1_fp[b][s][d] = 0.0f;
            }
        }
    }

    const int total_seq_len = pos_id + eff_batch;
    const int start_valid_0 = (sliding_window > 0 && (pos_id + 1) > sliding_window)
                                  ? ((pos_id + 1) - sliding_window)
                                  : 0;
    const int first_t_base = start_valid_0 & ~(ATTN_BLOCK_TOKENS - 1);

    // 3. Q-Block Fused Block-64 Tiled Exact Online Softmax Loop (`t_base = first_t_base, ..., pos_id + batch_tokens - 1`)
ATTN_ONLINE_BLK_LOOP:
    for (int t_base = first_t_base; t_base < total_seq_len; t_base += ATTN_BLOCK_TOKENS) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=256 avg=8
        const int rem = total_seq_len - t_base;
        const int cur_blk = (rem > ATTN_BLOCK_TOKENS) ? ATTN_BLOCK_TOKENS : rem;
        const int ddr_toks = (t_base >= pos_id)
                                 ? 0
                                 : (((t_base + cur_blk) > pos_id) ? (pos_id - t_base) : cur_blk);

        if (ddr_toks > 0) {
            const size_t blk_ddr_base = slot_base + static_cast<size_t>(t_base) * 16u;
            const int total_kv_words = ddr_toks * 16;

            // Optimization 1: 3-Port Concurrent Burst on `gmem_kv_k` + `gmem_kv_v` + `gmem_act` (ONCE per 4-token Q-block!)
        BURST_LOAD_KV_AND_SCALE_BLK:
            for (int idx = 0; idx < total_kv_words; ++idx) {
#pragma HLS LOOP_TRIPCOUNT min=16 max=1024 avg=512
#pragma HLS PIPELINE II=1
                const int tb = idx >> 4;
                const int kh = (idx >> 1) & 7;
                const int w = idx & 1;
                const int lane = idx & 15;
                k_blk[kh][tb][w] = k_cache_ddr[blk_ddr_base + idx];
                v_blk[kh][tb][w] = v_cache_ddr[blk_ddr_base + idx];
                const float sv = kv_scale_ddr[blk_ddr_base + idx];
                if (lane < NUM_KV_HEADS) {
                    ks_blk[lane][tb] = sv;
                } else {
                    vs_blk[lane - NUM_KV_HEADS][tb] = sv;
                }
            }
        }

        // Overlay any newly quantized tokens from the current batch (`t >= pos_id`) directly on-chip
        if (ddr_toks < cur_blk) {
        APPEND_BATCH_CUR_TOKS_TO_BLK:
            for (int tb = ddr_toks; tb < cur_blk; ++tb) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=4 avg=1
                const int b_src = ((t_base + tb) - pos_id) & 0x3;
                for (int kh = 0; kh < NUM_KV_HEADS; ++kh) {
#pragma HLS PIPELINE II=1
                    k_blk[kh][tb][0] = cur_k_w256[b_src][kh * 2 + 0];
                    k_blk[kh][tb][1] = cur_k_w256[b_src][kh * 2 + 1];
                    v_blk[kh][tb][0] = cur_v_w256[b_src][kh * 2 + 0];
                    v_blk[kh][tb][1] = cur_v_w256[b_src][kh * 2 + 1];
                    ks_blk[kh][tb] = cur_scales[b_src][kh];
                    vs_blk[kh][tb] = cur_scales[b_src][NUM_KV_HEADS + kh];
                }
            }
        }

        // Reuse the on-chip `k_blk` & `v_blk` across all 1..4 Q tokens in the batch!
    GQA_Q_BATCH_LOOP:
        for (int b = 0; b < eff_batch; ++b) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=4 avg=1
            const int tok_pos = pos_id + b;
            if (tok_pos < t_base) {
                continue;
            }
            const int rem_b = (tok_pos + 1) - t_base;
            const int cur_blk_b = (rem_b > ATTN_BLOCK_TOKENS) ? ATTN_BLOCK_TOKENS : rem_b;
            const int start_valid_b = (sliding_window > 0 && (tok_pos + 1) > sliding_window)
                                          ? ((tok_pos + 1) - sliding_window)
                                          : 0;
            if (t_base + cur_blk_b <= start_valid_b) {
                continue;
            }
            const int first_t_base_b = start_valid_b & ~(ATTN_BLOCK_TOKENS - 1);
            const bool first_blk = (t_base == first_t_base_b);

            // Process all 8 Q-head pairs (`pair_idx = 0..7` -> 16 Q heads) at II=1
        GQA_BLK_PAIR_LOOP:
            for (int pair_idx = 0; pair_idx < 8; ++pair_idx) {
                const int q0 = pair_idx * 2 + 0;
                const int q1 = pair_idx * 2 + 1;

                const int sub_lo = is_d128 ? (pair_idx & ~1) : pair_idx;
                const int sub_hi = is_d128 ? (pair_idx | 1)  : pair_idx;
                const int q0_lo_slice = is_d128 ? (2 * q0 + 0) : q0;
                const int q1_lo_slice = is_d128 ? (2 * q1 + 0) : q1;
                const int q0_hi_slice = is_d128 ? (2 * q0 + 1) : q0;
                const int q1_hi_slice = is_d128 ? (2 * q1 + 1) : q1;

                act_t q0_local[HEAD_DIM];
                act_t q1_local[HEAD_DIM];
                ap_int<40> blk_ctx0_acc[HEAD_DIM];
                ap_int<40> blk_ctx1_acc[HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable=q0_local complete dim=1
#pragma HLS ARRAY_PARTITION variable=q1_local complete dim=1
#pragma HLS ARRAY_PARTITION variable=blk_ctx0_acc complete dim=1
#pragma HLS ARRAY_PARTITION variable=blk_ctx1_acc complete dim=1

                score_fx_t scores0_fx[ATTN_BLOCK_TOKENS];
                score_fx_t scores1_fx[ATTN_BLOCK_TOKENS];
                float score_lo0_fp[ATTN_BLOCK_TOKENS];
                float score_lo1_fp[ATTN_BLOCK_TOKENS];
                float probs0_fp[ATTN_BLOCK_TOKENS];
                float probs1_fp[ATTN_BLOCK_TOKENS];

                score_fx_t blk_max0_fx = score_fx_t(-500);
                score_fx_t blk_max1_fx = score_fx_t(-500);
                const float inv_q16_attn = is_d128
                                               ? (ATTN_SCALE_128 / 65536.0f)
                                               : (ATTN_SCALE / 65536.0f);
                const int num_halves = is_d128 ? 2 : 1;

            GQA_HALF_SCORE_LOOP:
                for (int half = 0; half < num_halves; ++half) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=2 avg=1
                    const int cur_sub_kh = (half == 0) ? sub_lo : sub_hi;
                    const int cur_q0_slice = (half == 0) ? q0_lo_slice : q0_hi_slice;
                    const int cur_q1_slice = (half == 0) ? q1_lo_slice : q1_hi_slice;
                    const bool is_final_half = (!is_d128) || (half == 1);

                    for (int d = 0; d < HEAD_DIM; ++d) {
#pragma HLS UNROLL
                        q0_local[d] = q_all_local[b][cur_q0_slice][d];
                        q1_local[d] = q_all_local[b][cur_q1_slice][d];
                    }

                BLK_SCORE_UNIFIED_LOOP:
                    for (int tb = 0; tb < cur_blk_b; ++tb) {
#pragma HLS LOOP_TRIPCOUNT min=5 max=64 avg=64
#pragma HLS PIPELINE II=1
                        const w256_t klo = k_blk[cur_sub_kh][tb][0];
                        const w256_t khi = k_blk[cur_sub_kh][tb][1];
                        const ap_int<38> dot0 = dot64_q24_k8_dsp(q0_local, klo, khi);
                        const ap_int<38> dot1 = dot64_q24_k8_dsp(q1_local, klo, khi);

                        const float scale_comb = ks_blk[cur_sub_kh][tb] * inv_q16_attn;
#pragma HLS BIND_OP variable=scale_comb op=fmul impl=maxdsp
                        const float sc0_part = static_cast<float>(dot0) * scale_comb;
                        const float sc1_part = static_cast<float>(dot1) * scale_comb;
#pragma HLS BIND_OP variable=sc0_part op=fmul impl=maxdsp
#pragma HLS BIND_OP variable=sc1_part op=fmul impl=maxdsp

                        const float prev0 = (half == 0) ? 0.0f : score_lo0_fp[tb];
                        const float prev1 = (half == 0) ? 0.0f : score_lo1_fp[tb];
                        const float sc0_tot = prev0 + sc0_part;
                        const float sc1_tot = prev1 + sc1_part;

                        if (is_final_half) {
                            const bool valid_tok = (t_base + tb >= start_valid_b);
                            const score_fx_t sc0_fx = valid_tok ? static_cast<score_fx_t>(sc0_tot) : score_fx_t(-500);
                            const score_fx_t sc1_fx = valid_tok ? static_cast<score_fx_t>(sc1_tot) : score_fx_t(-500);
                            scores0_fx[tb] = sc0_fx;
                            scores1_fx[tb] = sc1_fx;
                            if (valid_tok && sc0_fx > blk_max0_fx) blk_max0_fx = sc0_fx;
                            if (valid_tok && sc1_fx > blk_max1_fx) blk_max1_fx = sc1_fx;
                        } else {
                            score_lo0_fp[tb] = sc0_part;
                            score_lo1_fp[tb] = sc1_part;
                        }
                    }
                }

                const score_fx_t prev_m0 = m_run_fx[b][q0];
                const score_fx_t prev_m1 = m_run_fx[b][q1];
                const score_fx_t new_m0 = (first_blk || blk_max0_fx > prev_m0) ? blk_max0_fx : prev_m0;
                const score_fx_t new_m1 = (first_blk || blk_max1_fx > prev_m1) ? blk_max1_fx : prev_m1;
                const float alpha0 = first_blk ? 0.0f : pwl_exp_neg_fp_fast(static_cast<score_fx_t>(prev_m0 - new_m0));
                const float alpha1 = first_blk ? 0.0f : pwl_exp_neg_fp_fast(static_cast<score_fx_t>(prev_m1 - new_m1));
                m_run_fx[b][q0] = new_m0;
                m_run_fx[b][q1] = new_m1;

                exp_sum_t blk_sum0_fx = 0;
                exp_sum_t blk_sum1_fx = 0;

                // Optimization 3: Fused `EXP + PV_SCALE + VALUE_ACC` Single-Pass Pipeline!
            GQA_HALF_VACC_LOOP:
                for (int half = 0; half < num_halves; ++half) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=2 avg=1
                    const int cur_sub_kh = (half == 0) ? sub_lo : sub_hi;
                    const int pair_slice = is_d128 ? (2 * pair_idx + half) : pair_idx;

                    for (int d = 0; d < HEAD_DIM; ++d) {
#pragma HLS UNROLL
                        blk_ctx0_acc[d] = 0;
                        blk_ctx1_acc[d] = 0;
                    }

                FUSED_EXP_PV_VACC_LOOP:
                    for (int tb = 0; tb < cur_blk_b; ++tb) {
#pragma HLS LOOP_TRIPCOUNT min=5 max=64 avg=64
#pragma HLS PIPELINE II=1
                        float e0_fp = 0.0f;
                        float e1_fp = 0.0f;
                        if (half == 0) {
                            const bool valid_tok = (t_base + tb >= start_valid_b);
                            if (valid_tok) {
                                e0_fp = pwl_exp_neg_fp_fast(static_cast<score_fx_t>(scores0_fx[tb] - new_m0));
                                e1_fp = pwl_exp_neg_fp_fast(static_cast<score_fx_t>(scores1_fx[tb] - new_m1));
                            }
                            probs0_fp[tb] = e0_fp;
                            probs1_fp[tb] = e1_fp;
                            blk_sum0_fx += static_cast<exp_sum_t>(static_cast<exp_fx_t>(e0_fp));
                            blk_sum1_fx += static_cast<exp_sum_t>(static_cast<exp_fx_t>(e1_fp));
                        } else {
                            e0_fp = probs0_fp[tb];
                            e1_fp = probs1_fp[tb];
                        }

                        const float vs = vs_blk[cur_sub_kh][tb];
                        const float pv0 = e0_fp * vs;
                        const float pv1 = e1_fp * vs;
#pragma HLS BIND_OP variable=pv0 op=fmul impl=maxdsp
#pragma HLS BIND_OP variable=pv1 op=fmul impl=maxdsp
                        const pv_fx_t pv0_fx = static_cast<pv_fx_t>(pv0);
                        const pv_fx_t pv1_fx = static_cast<pv_fx_t>(pv1);
                        const ap_int<25> p0_raw = pv0_fx.range(24, 0);
                        const ap_int<25> p1_raw = pv1_fx.range(24, 0);
                        const w256_t vlo = v_blk[cur_sub_kh][tb][0];
                        const w256_t vhi = v_blk[cur_sub_kh][tb][1];

                        for (int j = 0; j < 32; ++j) {
#pragma HLS UNROLL
                            const ap_int<8> vq0 = static_cast<ap_int<8>>(vlo.range(j * 8 + 7, j * 8));
                            const ap_int<8> vq1 = static_cast<ap_int<8>>(vhi.range(j * 8 + 7, j * 8));
                            const ap_int<33> pr0_lo = p0_raw * vq0;
                            const ap_int<33> pr1_lo = p1_raw * vq0;
                            const ap_int<33> pr0_hi = p0_raw * vq1;
                            const ap_int<33> pr1_hi = p1_raw * vq1;
#pragma HLS BIND_OP variable=pr0_lo op=mul impl=dsp
#pragma HLS BIND_OP variable=pr1_lo op=mul impl=dsp
#pragma HLS BIND_OP variable=pr0_hi op=mul impl=dsp
#pragma HLS BIND_OP variable=pr1_hi op=mul impl=dsp
                            blk_ctx0_acc[j] += static_cast<ap_int<40>>(pr0_lo);
                            blk_ctx1_acc[j] += static_cast<ap_int<40>>(pr1_lo);
                            blk_ctx0_acc[j + 32] += static_cast<ap_int<40>>(pr0_hi);
                            blk_ctx1_acc[j + 32] += static_cast<ap_int<40>>(pr1_hi);
                        }
                    }

                    constexpr float INV_PV_SCALE = 1.0f / 2097152.0f;  // 2^-21
                ONLINE_UPDATE_O_RUN_2X:
                    for (int d2 = 0; d2 < (HEAD_DIM >> 1); ++d2) {
#pragma HLS PIPELINE II=1
                        const int d_lo = d2 << 1;
                        const int d_hi = d_lo + 1;
                        const ap_int<40> acc0_0 = blk_ctx0_acc[0];
                        const ap_int<40> acc0_1 = blk_ctx0_acc[1];
                        const ap_int<40> acc1_0 = blk_ctx1_acc[0];
                        const ap_int<40> acc1_1 = blk_ctx1_acc[1];
                        for (int s = 0; s < HEAD_DIM - 2; ++s) {
#pragma HLS UNROLL
                            blk_ctx0_acc[s] = blk_ctx0_acc[s + 2];
                            blk_ctx1_acc[s] = blk_ctx1_acc[s + 2];
                        }
                        blk_ctx0_acc[HEAD_DIM - 2] = 0;
                        blk_ctx0_acc[HEAD_DIM - 1] = 0;
                        blk_ctx1_acc[HEAD_DIM - 2] = 0;
                        blk_ctx1_acc[HEAD_DIM - 1] = 0;

                        const float delta0_0 = static_cast<float>(acc0_0) * INV_PV_SCALE;
                        const float delta0_1 = static_cast<float>(acc0_1) * INV_PV_SCALE;
                        const float delta1_0 = static_cast<float>(acc1_0) * INV_PV_SCALE;
                        const float delta1_1 = static_cast<float>(acc1_1) * INV_PV_SCALE;
                        o_run0_fp[b][pair_slice][d_lo] = o_run0_fp[b][pair_slice][d_lo] * alpha0 + delta0_0;
                        o_run0_fp[b][pair_slice][d_hi] = o_run0_fp[b][pair_slice][d_hi] * alpha0 + delta0_1;
                        o_run1_fp[b][pair_slice][d_lo] = o_run1_fp[b][pair_slice][d_lo] * alpha1 + delta1_0;
                        o_run1_fp[b][pair_slice][d_hi] = o_run1_fp[b][pair_slice][d_hi] * alpha1 + delta1_1;
                    }
                }

                l_run_fp[b][q0] = l_run_fp[b][q0] * alpha0 + static_cast<float>(blk_sum0_fx);
                l_run_fp[b][q1] = l_run_fp[b][q1] * alpha1 + static_cast<float>(blk_sum1_fx);
            }
        }
    }

    // 4. Final Online Softmax Division + Optional Per-Head Output Gate (`gate_v / l_run_fp[b][qh]`)
FINAL_ATTN_NORM_BATCH:
    for (int b = 0; b < eff_batch; ++b) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=4 avg=1
        const int b_out_base = b * out_h_dim;
    FINAL_ATTN_NORM_HEADS:
        for (int qh = 0; qh < NUM_Q_HEADS; ++qh) {
            const float gate_v = use_attn_gate ? head_gate[b][qh] : 1.0f;
            const float denom = (l_run_fp[b][qh] > 1e-20f) ? l_run_fp[b][qh] : 1.0f;
            const float inv_l = gate_v / denom;
            const int pair_idx = qh >> 1;
            const bool is_odd_qh = ((qh & 1) != 0);
            const int num_halves = is_d128 ? 2 : 1;
            for (int half = 0; half < num_halves; ++half) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=2 avg=1
                const int o_slice = is_d128 ? (2 * qh + half) : qh;
                const int pair_slice = is_d128 ? (2 * pair_idx + half) : pair_idx;
                const int out_base = b_out_base + o_slice * HEAD_DIM;
            FINAL_ATTN_NORM_DIM:
                for (int d = 0; d < HEAD_DIM; ++d) {
#pragma HLS PIPELINE II=1
                    const float ov = is_odd_qh ? o_run1_fp[b][pair_slice][d] : o_run0_fp[b][pair_slice][d];
                    const float prod = ov * inv_l;
#pragma HLS BIND_OP variable=prod op=fmul impl=maxdsp
                    attn_ctx_out_batch[(out_base + d) & 0x1FFF] = static_cast<act_t>(prod);
                }
            }
        }
    }
}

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
) {
#pragma HLS INLINE
    float gate_batch[lfm2_hw::MAX_PREFILL_BATCH][lfm2_hw::NUM_Q_HEADS];
#pragma HLS ARRAY_PARTITION variable=gate_batch complete dim=2
    for (int qh = 0; qh < lfm2_hw::NUM_Q_HEADS; ++qh) {
#pragma HLS UNROLL
        gate_batch[0][qh] = head_gate[qh];
    }
    gqa_kv_online_attention_batch_core(
        q_rope, k_rope, v_proj,
        k_cache_ddr, v_cache_ddr, kv_scale_ddr,
        attn_ctx_out, attn_slot, pos_id, 1, kv_seq_cap,
        head_dim, sliding_window, gate_batch, use_attn_gate
    );
}
