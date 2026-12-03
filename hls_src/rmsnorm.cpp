#include "rmsnorm.h"

namespace {

static const float RSQRT_BASE_LUT[64] = {
    1.00000000f, 0.98473193f, 0.97014250f, 0.95618289f, 0.94280904f, 0.92998111f, 0.91766294f, 0.90582163f,
    0.89442719f, 0.88345221f, 0.87287156f, 0.86266219f, 0.85280287f, 0.84327404f, 0.83405766f, 0.82513700f,
    0.81649658f, 0.80812204f, 0.80000000f, 0.79211803f, 0.78446454f, 0.77702869f, 0.76980036f, 0.76277007f,
    0.75592895f, 0.74926865f, 0.74278135f, 0.73645979f, 0.73029674f, 0.72428597f, 0.71842121f, 0.71269665f,
    0.70710678f, 0.69631062f, 0.68599434f, 0.67612340f, 0.66666667f, 0.65759595f, 0.64888568f, 0.64051262f,
    0.63245553f, 0.62469505f, 0.61721340f, 0.60999428f, 0.60302269f, 0.59628479f, 0.58976782f, 0.58345997f,
    0.57735027f, 0.57142857f, 0.56568542f, 0.56011203f, 0.55470020f, 0.54944226f, 0.54433105f, 0.53935989f,
    0.53452248f, 0.52981294f, 0.52522573f, 0.52075564f, 0.51639778f, 0.51214752f, 0.50800051f, 0.50395263f
};

static const float RSQRT_SLOPE_LUT[64] = {
    0.01526807f, 0.01458943f, 0.01395961f, 0.01337385f, 0.01282793f, 0.01231817f, 0.01184131f, 0.01139444f,
    0.01097498f, 0.01058065f, 0.01020938f, 0.00985932f, 0.00952882f, 0.00921638f, 0.00892066f, 0.00864042f,
    0.00837455f, 0.00812204f, 0.00788197f, 0.00765349f, 0.00743585f, 0.00722833f, 0.00703029f, 0.00684113f,
    0.00666030f, 0.00648730f, 0.00632156f, 0.00616305f, 0.00601078f, 0.00586476f, 0.00572456f, 0.00558986f,
    0.01079616f, 0.01031628f, 0.00987094f, 0.00945674f, 0.00907072f, 0.00871026f, 0.00837307f, 0.00805708f,
    0.00776048f, 0.00748165f, 0.00721912f, 0.00697159f, 0.00673790f, 0.00651697f, 0.00630786f, 0.00610970f,
    0.00592170f, 0.00574315f, 0.00557339f, 0.00541184f, 0.00525794f, 0.00511120f, 0.00497116f, 0.00483741f,
    0.00470954f, 0.00458721f, 0.00447009f, 0.00435786f, 0.00425026f, 0.00414701f, 0.00404788f, 0.00395263f
};

union fp32_bits_t {
    float f;
    uint32_t u;
};

static inline ap_int<27> fp32_pos_to_q17(float v) {
#pragma HLS INLINE
    fp32_bits_t ib;
    ib.f = v;
    const uint32_t exp = (ib.u >> 23) & 0xFFu;
    const ap_uint<24> man = (static_cast<ap_uint<24>>(1u) << 23) | static_cast<ap_uint<24>>(ib.u & 0x7FFFFFu);
    ap_uint<26> u26 = 0;
    if ((ib.u >> 31) != 0u || exp < 109u) {
        u26 = 0;
    } else if (exp >= 136u) {
        u26 = 0x3FFFFFFu;
    } else if (exp >= 133u) {
        u26 = static_cast<ap_uint<26>>(man) << (exp - 133u);
    } else {
        const ap_uint<5> rshift = static_cast<ap_uint<5>>(133u - exp);
        u26 = static_cast<ap_uint<26>>((((static_cast<ap_uint<26>>(man) << 1) >> rshift) + 1u) >> 1);
    }
    return static_cast<ap_int<27>>(u26);
}

static inline act_t rms_scale_elem_dsp(act_t xv, ap_int<27> inv_q17, act_t wv) {
#pragma HLS INLINE
    const ap_int<24> xr = xv.range(23, 0);
    const ap_int<51> p_xs = xr * inv_q17;
#pragma HLS BIND_OP variable=p_xs op=mul impl=dsp
    // By Cauchy-Schwarz, |x_i / rms(x)| < sqrt(2048) = 45.26 < 64.0 -> fits in signed 26-bit Q7.19!
    const ap_int<26> xs_q19 = static_cast<ap_int<26>>((p_xs + 8192) >> 14);
    const ap_int<24> wr = wv.range(23, 0);
    const ap_int<50> p_nv = xs_q19 * wr;
#pragma HLS BIND_OP variable=p_nv op=mul impl=dsp
    const ap_int<31> nv_rnd = static_cast<ap_int<31>>((p_nv + 262144) >> 19);
    ap_int<24> raw = 0;
    if (nv_rnd > 8388607) {
        raw = 8388607;
    } else if (nv_rnd < -8388608) {
        raw = -8388608;
    } else {
        raw = static_cast<ap_int<24>>(nv_rnd);
    }
    act_t res = 0;
    res.range(23, 0) = raw.range(23, 0);
    return res;
}

}  // namespace

float pwl_rsqrt_lut(float v) {
#pragma HLS INLINE
    fp32_bits_t in_bits;
    in_bits.f = v;

    const int exp_unbiased = static_cast<int>((in_bits.u >> 23) & 0xFFu) - 127;
    const int odd = exp_unbiased & 1;
    const int k = exp_unbiased >> 1;

    const uint32_t man23 = in_bits.u & 0x7FFFFFu;
    const uint32_t sub_idx = (man23 >> 18) & 0x1Fu;
    const uint32_t lut_idx = (static_cast<uint32_t>(odd) << 5) | sub_idx;
    const float frac = static_cast<float>(man23 & 0x3FFFFu) * (1.0f / 262144.0f);

    const float prod_slope = RSQRT_SLOPE_LUT[lut_idx] * frac;
#pragma HLS BIND_OP variable=prod_slope op=fmul impl=maxdsp
    const float ym = RSQRT_BASE_LUT[lut_idx] - prod_slope;

    fp32_bits_t out_bits;
    out_bits.f = ym;
    out_bits.u = static_cast<uint32_t>(static_cast<int32_t>(out_bits.u) - (static_cast<int32_t>(k) << 23));
    return out_bits.f;
}

void rmsnorm(
    const act_t* x,
    const act_t* weight,
    act_t* out,
    int num_vecs,
    int dim,
    float eps,
    int out_offset
) {
#pragma HLS INLINE off
    act_t x_buf[lfm2_hw::MAX_HIDDEN_SIZE];
#pragma HLS BIND_STORAGE variable=x_buf type=ram_2p impl=bram latency=2
#pragma HLS ARRAY_PARTITION variable=x_buf cyclic factor=4 dim=1

    float inv_dim = 1.0f / 1024.0f;
    if (dim == 64) {
        inv_dim = 1.0f / 64.0f;
    } else if (dim == 128) {
        inv_dim = 1.0f / 128.0f;
    } else if (dim == 2048) {
        inv_dim = 1.0f / 2048.0f;
    } else if (dim != 1024 && dim > 0) {
        inv_dim = 1.0f / static_cast<float>(dim);
    }

    const int clamped_dim = (dim > lfm2_hw::MAX_HIDDEN_SIZE)
                                ? lfm2_hw::MAX_HIDDEN_SIZE
                                : ((dim > 0) ? dim : lfm2_hw::HIDDEN_SIZE);
    const int dim_quads = clamped_dim >> 2;
    constexpr int MAX_NORM_QUAD_MASK =
        ((lfm2_hw::MAX_PREFILL_BATCH * lfm2_hw::MAX_HIDDEN_SIZE) >> 2) - 1;  // 0x7FF (2048 quads = 8192 elems)

RMS_VEC_LOOP:
    for (int v = 0; v < num_vecs; ++v) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=64 avg=4
        const int base_q = v * dim_quads;

        // 4-Wide Exact 48-bit DSP integer square + 50-bit fixed-point accumulator (II = 1)
        ap_uint<50> sum_sq_acc = 0;
    RMS_ACC_LOOP_4X:
        for (int i4 = 0; i4 < dim_quads; ++i4) {
#pragma HLS LOOP_TRIPCOUNT min=16 max=512 avg=256
#pragma HLS PIPELINE II=1
            const int q = (base_q + i4) & MAX_NORM_QUAD_MASK;
            const int wq = i4 & 0x1FF;
            const act_t xv0 = x[(q << 2) + 0];
            const act_t xv1 = x[(q << 2) + 1];
            const act_t xv2 = x[(q << 2) + 2];
            const act_t xv3 = x[(q << 2) + 3];
            x_buf[(wq << 2) + 0] = xv0;
            x_buf[(wq << 2) + 1] = xv1;
            x_buf[(wq << 2) + 2] = xv2;
            x_buf[(wq << 2) + 3] = xv3;

            const ap_int<24> r0 = xv0.range(23, 0);
            const ap_int<24> r1 = xv1.range(23, 0);
            const ap_int<24> r2 = xv2.range(23, 0);
            const ap_int<24> r3 = xv3.range(23, 0);
            const ap_int<48> sq0 = r0 * r0;
            const ap_int<48> sq1 = r1 * r1;
            const ap_int<48> sq2 = r2 * r2;
            const ap_int<48> sq3 = r3 * r3;
#pragma HLS BIND_OP variable=sq0 op=mul impl=dsp
#pragma HLS BIND_OP variable=sq1 op=mul impl=dsp
#pragma HLS BIND_OP variable=sq2 op=mul impl=dsp
#pragma HLS BIND_OP variable=sq3 op=mul impl=dsp
            const ap_uint<41> u0 = static_cast<ap_uint<41>>(static_cast<ap_uint<48>>(sq0) >> 8);
            const ap_uint<41> u1 = static_cast<ap_uint<41>>(static_cast<ap_uint<48>>(sq1) >> 8);
            const ap_uint<41> u2 = static_cast<ap_uint<41>>(static_cast<ap_uint<48>>(sq2) >> 8);
            const ap_uint<41> u3 = static_cast<ap_uint<41>>(static_cast<ap_uint<48>>(sq3) >> 8);
            const ap_uint<42> s01 = static_cast<ap_uint<42>>(u0) + static_cast<ap_uint<42>>(u1);
            const ap_uint<42> s23 = static_cast<ap_uint<42>>(u2) + static_cast<ap_uint<42>>(u3);
            sum_sq_acc += static_cast<ap_uint<50>>(s01) + static_cast<ap_uint<50>>(s23);
        }

        // sq_raw >> 8 has scale 2^-24 (1 / 16777216.0f)
        const float sum_sq = static_cast<float>(sum_sq_acc) * (1.0f / 16777216.0f);
        const float variance = sum_sq * inv_dim;
        const float inv_rms = pwl_rsqrt_lut(variance + eps);
        const ap_int<27> inv_q17 = fp32_pos_to_q17(inv_rms);

    RMS_SCALE_LOOP_4X:
        for (int i4 = 0; i4 < dim_quads; ++i4) {
#pragma HLS LOOP_TRIPCOUNT min=16 max=512 avg=256
#pragma HLS PIPELINE II=1
            const int q = (base_q + i4) & MAX_NORM_QUAD_MASK;
            const int out_q = (out_offset != 0) ? (2048 + (q & 0x1FF)) : q;
            const int wq = i4 & 0x1FF;
            out[(out_q << 2) + 0] = rms_scale_elem_dsp(x_buf[(wq << 2) + 0], inv_q17, weight[(wq << 2) + 0]);
            out[(out_q << 2) + 1] = rms_scale_elem_dsp(x_buf[(wq << 2) + 1], inv_q17, weight[(wq << 2) + 1]);
            out[(out_q << 2) + 2] = rms_scale_elem_dsp(x_buf[(wq << 2) + 2], inv_q17, weight[(wq << 2) + 2]);
            out[(out_q << 2) + 3] = rms_scale_elem_dsp(x_buf[(wq << 2) + 3], inv_q17, weight[(wq << 2) + 3]);
        }
    }
}

void rmsnorm_multi_granularity(
    const act_t* x,
    const act_t* weight,
    act_t* out,
    RmsNormMode mode,
    int num_heads,
    float eps
) {
#pragma HLS INLINE
    if (mode == RMSNORM_HEAD_64) {
        rmsnorm(x, weight, out, num_heads, lfm2_hw::HEAD_DIM, eps);
    } else {
        rmsnorm(x, weight, out, 1, lfm2_hw::HIDDEN_SIZE, eps);
    }
}
