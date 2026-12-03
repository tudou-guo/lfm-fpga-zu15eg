#include "swiglu_ffn.h"

namespace {

static const float SIGMOID_BASE_LUT[64] = {
    0.50000000f, 0.53120937f, 0.56217650f, 0.59266660f, 0.62245933f, 0.65135486f, 0.67917870f, 0.70578503f,
    0.73105858f, 0.75491499f, 0.77729986f, 0.79818678f, 0.81757448f, 0.83548354f, 0.85195280f, 0.86703576f,
    0.88079708f, 0.89330941f, 0.90465054f, 0.91490095f, 0.92414182f, 0.93245331f, 0.93991335f, 0.94659667f,
    0.95257413f, 0.95791225f, 0.96267311f, 0.96691402f, 0.97068777f, 0.97404265f, 0.97702263f, 0.97966771f,
    0.98201379f, 0.98409358f, 0.98593637f, 0.98756834f, 0.98901306f, 0.99029150f, 0.99142251f, 0.99242275f,
    0.99330715f, 0.99408895f, 0.99477987f, 0.99539040f, 0.99592986f, 0.99640645f, 0.99682732f, 0.99719901f,
    0.99752738f, 0.99781725f, 0.99807327f, 0.99829924f, 0.99849882f, 0.99867505f, 0.99883044f, 0.99896777f,
    0.99908895f, 0.99919593f, 0.99929035f, 0.99937373f, 0.99944722f, 0.99951214f, 0.99956942f, 0.99961996f
};

static const float SIGMOID_SLOPE_LUT[64] = {
    0.03120937f, 0.03096713f, 0.03049010f, 0.02979273f, 0.02889553f, 0.02782384f, 0.02660633f, 0.02527355f,
    0.02385641f, 0.02238487f, 0.02088692f, 0.01938770f, 0.01790906f, 0.01646926f, 0.01508296f, 0.01376132f,
    0.01251233f, 0.01134113f, 0.01025041f, 0.00924087f, 0.00831149f, 0.00746004f, 0.00668332f, 0.00597746f,
    0.00533812f, 0.00476086f, 0.00424091f, 0.00377375f, 0.00335488f, 0.00297998f, 0.00264508f, 0.00234608f,
    0.00207979f, 0.00184279f, 0.00163197f, 0.00144472f, 0.00127844f, 0.00113101f, 0.00100024f, 0.00088440f,
    0.00078180f, 0.00069092f, 0.00061053f, 0.00053946f, 0.00047659f, 0.00042087f, 0.00037169f, 0.00032837f,
    0.00028987f, 0.00025602f, 0.00022597f, 0.00019958f, 0.00017623f, 0.00015539f, 0.00013733f, 0.00012118f,
    0.00010698f, 0.00009442f, 0.00008338f, 0.00007349f, 0.00006492f, 0.00005728f, 0.00005054f, 0.00004469f
};

// Q1.17 fixed-point Sigmoid LUTs (`round(v * 131072)`) for zero-float DSP48E2 4x SwiGLU
static const ap_uint<18> SIGMOID_BASE_Q17[64] = {
     65536u,  69627u,  73686u,  77682u,  81587u,  85374u,  89021u,  92509u,
     95821u,  98948u, 101882u, 104620u, 107161u, 109508u, 111667u, 113644u,
    115448u, 117088u, 118574u, 119918u, 121129u, 122219u, 123196u, 124072u,
    124856u, 125555u, 126179u, 126735u, 127230u, 127670u, 128060u, 128407u,
    128715u, 128987u, 129229u, 129443u, 129632u, 129799u, 129948u, 130079u,
    130195u, 130297u, 130388u, 130468u, 130539u, 130601u, 130656u, 130705u,
    130748u, 130786u, 130819u, 130849u, 130875u, 130898u, 130919u, 130937u,
    130953u, 130967u, 130979u, 130990u, 131000u, 131008u, 131016u, 131022u
};

static const ap_uint<13> SIGMOID_SLOPE_Q17[64] = {
    4091u, 4059u, 3996u, 3905u, 3787u, 3647u, 3487u, 3313u,
    3127u, 2934u, 2738u, 2541u, 2347u, 2159u, 1977u, 1804u,
    1640u, 1487u, 1344u, 1211u, 1089u,  978u,  876u,  783u,
     700u,  624u,  556u,  495u,  440u,  391u,  347u,  308u,
     273u,  242u,  214u,  189u,  168u,  148u,  131u,  116u,
     102u,   91u,   80u,   71u,   62u,   55u,   49u,   43u,
      38u,   34u,   30u,   26u,   23u,   20u,   18u,   16u,
      14u,   12u,   11u,   10u,    9u,    8u,    7u,    6u
};

static inline act_t swiglu_elem_dsp(act_t gate_v, act_t up_v) {
#pragma HLS INLINE
    const ap_int<24> g_raw = gate_v.range(23, 0);
    const ap_int<25> g_ext = g_raw;
    const ap_uint<24> ag_raw = (g_ext >= 0) ? static_cast<ap_uint<24>>(g_ext)
                                            : static_cast<ap_uint<24>>(-g_ext);
    const ap_uint<6> idx = ag_raw.range(18, 13);
    const ap_uint<13> rem = ag_raw.range(12, 0);
    const ap_uint<26> slope_prod = rem * SIGMOID_SLOPE_Q17[idx];
#pragma HLS BIND_OP variable=slope_prod op=mul impl=dsp
    const ap_uint<18> sig_lut_q17 =
        SIGMOID_BASE_Q17[idx] + static_cast<ap_uint<18>>((slope_prod + 4096u) >> 13);
    const ap_int<18> sig_s18 = static_cast<ap_int<18>>(
        (g_ext >= 0) ? sig_lut_q17 : static_cast<ap_uint<18>>(131072u - sig_lut_q17)
    );
    const ap_int<42> p_silu = g_raw * sig_s18;
#pragma HLS BIND_OP variable=p_silu op=mul impl=dsp
    ap_int<24> silu_raw = 0;
    if (ag_raw >= 524288u) {
        silu_raw = (g_ext >= 0) ? g_raw : static_cast<ap_int<24>>(0);
    } else {
        silu_raw = static_cast<ap_int<24>>((p_silu + 65536) >> 17);
    }

    const ap_int<24> up_raw = up_v.range(23, 0);
    const ap_int<48> p_out = silu_raw * up_raw;
#pragma HLS BIND_OP variable=p_out op=mul impl=dsp
    const ap_int<32> out_rnd = static_cast<ap_int<32>>((p_out + 32768) >> 16);
    ap_int<24> raw = 0;
    if (out_rnd > 8388607) {
        raw = 8388607;
    } else if (out_rnd < -8388608) {
        raw = -8388608;
    } else {
        raw = static_cast<ap_int<24>>(out_rnd);
    }
    act_t res = 0;
    res.range(23, 0) = raw.range(23, 0);
    return res;
}

}  // namespace

float pwl_sigmoid_fp(act_t x) {
#pragma HLS INLINE
    const ap_fixed<25, 9> x_ext = x;
    const ap_fixed<25, 9> ax_fx = (x_ext >= 0) ? x_ext : static_cast<ap_fixed<25, 9>>(-x_ext);

    float sig_abs = 1.0f;
    if (ax_fx < 8) {
        const ap_uint<6> idx = ax_fx.range(18, 13);
        const ap_uint<13> rem_bits = ax_fx.range(12, 0);
        const float frac = static_cast<float>(rem_bits) * (1.0f / 8192.0f);
        const float slope_term = SIGMOID_SLOPE_LUT[idx] * frac;
#pragma HLS BIND_OP variable=slope_term op=fmul impl=maxdsp
        sig_abs = SIGMOID_BASE_LUT[idx] + slope_term;
    }

    return (x_ext >= 0) ? sig_abs : (1.0f - sig_abs);
}

act_t pwl_silu_lut(act_t x) {
#pragma HLS INLINE
    const float xf = static_cast<float>(x);
    const float sig = pwl_sigmoid_fp(x);
    const float out_fp = xf * sig;
#pragma HLS BIND_OP variable=out_fp op=fmul impl=maxdsp
    return static_cast<act_t>(out_fp);
}

void swiglu_gate_eval(
    const act_t gate_buf[lfm2_hw::MAX_PREFILL_BATCH * lfm2_hw::MAX_INTERMEDIATE_SIZE],
    const act_t up_buf[lfm2_hw::MAX_PREFILL_BATCH * lfm2_hw::MAX_INTERMEDIATE_SIZE],
    act_t out_buf[lfm2_hw::MAX_PREFILL_BATCH * lfm2_hw::MAX_INTERMEDIATE_SIZE],
    int batch_tokens,
    int ffn_dim
) {
#pragma HLS INLINE off
    using namespace lfm2_hw;
    const int eff_b = (batch_tokens > MAX_PREFILL_BATCH)
                          ? MAX_PREFILL_BATCH
                          : ((batch_tokens > 0) ? batch_tokens : 1);
    const int eff_ffn = (ffn_dim > MAX_INTERMEDIATE_SIZE)
                            ? MAX_INTERMEDIATE_SIZE
                            : ((ffn_dim > 0) ? ffn_dim : INTERMEDIATE_SIZE);
    const int total_quads = (eff_b * eff_ffn) >> 2;
SWIGLU_EVAL_LOOP_4X:
    for (int i4 = 0; i4 < total_quads; ++i4) {
#pragma HLS LOOP_TRIPCOUNT min=640 max=7680 avg=1920
#pragma HLS PIPELINE II=1
        out_buf[(i4 << 2) + 0] = swiglu_elem_dsp(gate_buf[(i4 << 2) + 0], up_buf[(i4 << 2) + 0]);
        out_buf[(i4 << 2) + 1] = swiglu_elem_dsp(gate_buf[(i4 << 2) + 1], up_buf[(i4 << 2) + 1]);
        out_buf[(i4 << 2) + 2] = swiglu_elem_dsp(gate_buf[(i4 << 2) + 2], up_buf[(i4 << 2) + 2]);
        out_buf[(i4 << 2) + 3] = swiglu_elem_dsp(gate_buf[(i4 << 2) + 3], up_buf[(i4 << 2) + 3]);
    }
}

void swiglu_gate_inplace(
    act_t gate_act_buf[lfm2_hw::MAX_INTERMEDIATE_SIZE],
    const act_t up_buf[lfm2_hw::MAX_INTERMEDIATE_SIZE],
    int ffn_dim
) {
#pragma HLS INLINE off
    using namespace lfm2_hw;
    const int eff_ffn = (ffn_dim > 0) ? ffn_dim : INTERMEDIATE_SIZE;
SWIGLU_GATE_LOOP:
    for (int i = 0; i < eff_ffn; ++i) {
#pragma HLS LOOP_TRIPCOUNT min=2560 max=7680 avg=4608
#pragma HLS PIPELINE II=1
        const act_t silu_v = pwl_silu_lut(gate_act_buf[i]);
        const float prod = static_cast<float>(silu_v) * static_cast<float>(up_buf[i]);
#pragma HLS BIND_OP variable=prod op=fmul impl=maxdsp
        gate_act_buf[i] = static_cast<act_t>(prod);
    }
}
