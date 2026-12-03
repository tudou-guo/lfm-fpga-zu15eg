#include "rope.h"

namespace {

// Mode 0 (LFM2-350M): 32 inverse frequencies: inv_freq[i] = 1 / (1e6 ^ (2*i / 64)), i = 0..31
static const float ROPE_INV_FREQ_LFM2_64[64] = {
    1.00000000e+00f, 6.49381632e-01f, 4.21696503e-01f, 2.73841963e-01f,
    1.77827941e-01f, 1.15478198e-01f, 7.49894209e-02f, 4.86967525e-02f,
    3.16227766e-02f, 2.05352503e-02f, 1.33352143e-02f, 8.65964323e-03f,
    5.62341325e-03f, 3.65174127e-03f, 2.37137371e-03f, 1.53992653e-03f,
    1.00000000e-03f, 6.49381632e-04f, 4.21696503e-04f, 2.73841963e-04f,
    1.77827941e-04f, 1.15478198e-04f, 7.49894209e-05f, 4.86967525e-05f,
    3.16227766e-05f, 2.05352503e-05f, 1.33352143e-05f, 8.65964323e-06f,
    5.62341325e-06f, 3.65174127e-06f, 2.37137371e-06f, 1.53992653e-06f,
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
};

// Mode 1 (LFM3 Full Attention): head_dim=128, theta=1e6, partial_rotary_factor=0.5
// inv_freq[0..31] = 1 / (1e6 ^ (2*i / 128)), inv_freq[32..63] = 0.0 (identity rotation!)
static const float ROPE_INV_FREQ_LFM3_FULL_128[64] = {
    1.00000000e+00f, 8.06542188e-01f, 6.49381632e-01f, 5.23753661e-01f,
    4.21696503e-01f, 3.40115998e-01f, 2.73841963e-01f, 2.20865109e-01f,
    1.77827941e-01f, 1.43425735e-01f, 1.15478198e-01f, 9.31380388e-02f,
    7.49894209e-02f, 6.04821329e-02f, 4.86967525e-02f, 3.92760372e-02f,
    3.16227766e-02f, 2.55051011e-02f, 2.05352503e-02f, 1.65625444e-02f,
    1.33352143e-02f, 1.07554129e-02f, 8.65964323e-03f, 6.98436765e-03f,
    5.62341325e-03f, 4.53552081e-03f, 3.65174127e-03f, 2.94528319e-03f,
    2.37137371e-03f, 1.91261321e-03f, 1.53992653e-03f, 1.24201557e-03f,
    0.00000000e+00f, 0.00000000e+00f, 0.00000000e+00f, 0.00000000e+00f,
    0.00000000e+00f, 0.00000000e+00f, 0.00000000e+00f, 0.00000000e+00f,
    0.00000000e+00f, 0.00000000e+00f, 0.00000000e+00f, 0.00000000e+00f,
    0.00000000e+00f, 0.00000000e+00f, 0.00000000e+00f, 0.00000000e+00f,
    0.00000000e+00f, 0.00000000e+00f, 0.00000000e+00f, 0.00000000e+00f,
    0.00000000e+00f, 0.00000000e+00f, 0.00000000e+00f, 0.00000000e+00f,
    0.00000000e+00f, 0.00000000e+00f, 0.00000000e+00f, 0.00000000e+00f,
    0.00000000e+00f, 0.00000000e+00f, 0.00000000e+00f, 0.00000000e+00f
};

// Mode 2 (LFM3 Sliding Window Attention): head_dim=128, theta=1e4, partial_rotary_factor=1.0
// inv_freq[0..63] = 1 / (1e4 ^ (2*i / 128)) = 10 ^ (-i / 16)
static const float ROPE_INV_FREQ_LFM3_SWA_128[64] = {
    1.00000000e+00f, 8.65964323e-01f, 7.49894209e-01f, 6.49381632e-01f,
    5.62341325e-01f, 4.86967525e-01f, 4.21696503e-01f, 3.65174127e-01f,
    3.16227766e-01f, 2.73841963e-01f, 2.37137371e-01f, 2.05352503e-01f,
    1.77827941e-01f, 1.53992653e-01f, 1.33352143e-01f, 1.15478198e-01f,
    1.00000000e-01f, 8.65964323e-02f, 7.49894209e-02f, 6.49381632e-02f,
    5.62341325e-02f, 4.86967525e-02f, 4.21696503e-02f, 3.65174127e-02f,
    3.16227766e-02f, 2.73841963e-02f, 2.37137371e-02f, 2.05352503e-02f,
    1.77827941e-02f, 1.53992653e-02f, 1.33352143e-02f, 1.15478198e-02f,
    1.00000000e-02f, 8.65964323e-03f, 7.49894209e-03f, 6.49381632e-03f,
    5.62341325e-03f, 4.86967525e-03f, 4.21696503e-03f, 3.65174127e-03f,
    3.16227766e-03f, 2.73841963e-03f, 2.37137371e-03f, 2.05352503e-03f,
    1.77827941e-03f, 1.53992653e-03f, 1.33352143e-03f, 1.15478198e-03f,
    1.00000000e-03f, 8.65964323e-04f, 7.49894209e-04f, 6.49381632e-04f,
    5.62341325e-04f, 4.86967525e-04f, 4.21696503e-04f, 3.65174127e-04f,
    3.16227766e-04f, 2.73841963e-04f, 2.37137371e-04f, 2.05352503e-04f,
    1.77827941e-04f, 1.53992653e-04f, 1.33352143e-04f, 1.15478198e-04f
};

// Quarter-wave 64-segment uniform PWL LUT for sin(a) on [0, pi/2], max err ~7.5e-5
static const float SIN_Q1_BASE_LUT[64] = {
    0.00000000e+00f, 2.45412285e-02f, 4.90676743e-02f, 7.35645636e-02f, 9.80171403e-02f, 1.22410675e-01f, 1.46730474e-01f, 1.70961889e-01f,
    1.95090322e-01f, 2.19101240e-01f, 2.42980180e-01f, 2.66712757e-01f, 2.90284677e-01f, 3.13681740e-01f, 3.36889853e-01f, 3.59895037e-01f,
    3.82683432e-01f, 4.05241314e-01f, 4.27555093e-01f, 4.49611330e-01f, 4.71396737e-01f, 4.92898192e-01f, 5.14102744e-01f, 5.34997620e-01f,
    5.55570233e-01f, 5.75808191e-01f, 5.95699304e-01f, 6.15231591e-01f, 6.34393284e-01f, 6.53172843e-01f, 6.71558955e-01f, 6.89540545e-01f,
    7.07106781e-01f, 7.24247083e-01f, 7.40951125e-01f, 7.57208847e-01f, 7.73010453e-01f, 7.88346428e-01f, 8.03207531e-01f, 8.17584813e-01f,
    8.31469612e-01f, 8.44853565e-01f, 8.57728610e-01f, 8.70086991e-01f, 8.81921264e-01f, 8.93224301e-01f, 9.03989293e-01f, 9.14209756e-01f,
    9.23879533e-01f, 9.32992799e-01f, 9.41544065e-01f, 9.49528181e-01f, 9.56940336e-01f, 9.63776066e-01f, 9.70031253e-01f, 9.75702130e-01f,
    9.80785280e-01f, 9.85277642e-01f, 9.89176510e-01f, 9.92479535e-01f, 9.95184727e-01f, 9.97290457e-01f, 9.98795456e-01f, 9.99698819e-01f
};

static const float SIN_Q1_SLOPE_LUT[64] = {
    2.45412285e-02f, 2.45264458e-02f, 2.44968893e-02f, 2.44525767e-02f, 2.43935349e-02f, 2.43197993e-02f, 2.42314143e-02f, 2.41284333e-02f,
    2.40109181e-02f, 2.38789397e-02f, 2.37325776e-02f, 2.35719198e-02f, 2.33970631e-02f, 2.32081130e-02f, 2.30051831e-02f, 2.27883958e-02f,
    2.25578816e-02f, 2.23137794e-02f, 2.20562362e-02f, 2.17854072e-02f, 2.15014554e-02f, 2.12045520e-02f, 2.08948757e-02f, 2.05726131e-02f,
    2.02379584e-02f, 1.98911131e-02f, 1.95322861e-02f, 1.91616936e-02f, 1.87795588e-02f, 1.83861119e-02f, 1.79815899e-02f, 1.75662364e-02f,
    1.71403018e-02f, 1.67040424e-02f, 1.62577212e-02f, 1.58016069e-02f, 1.53359743e-02f, 1.48611039e-02f, 1.43772817e-02f, 1.38847992e-02f,
    1.33839529e-02f, 1.28750448e-02f, 1.23583811e-02f, 1.18342732e-02f, 1.13030368e-02f, 1.07649919e-02f, 1.02204626e-02f, 9.66977681e-03f,
    9.11326632e-03f, 8.55126635e-03f, 7.98411541e-03f, 7.41215514e-03f, 6.83573006e-03f, 6.25518740e-03f, 5.67087684e-03f, 5.08315036e-03f,
    4.49236199e-03f, 3.89886758e-03f, 3.30302463e-03f, 2.70519207e-03f, 2.10573001e-03f, 1.50499953e-03f, 9.03362491e-04f, 3.01181304e-04f
};

inline float pwl_sin_q1(float a) {
#pragma HLS INLINE
    constexpr float INV_STEP = 40.74366543f;  // 64 / (pi / 2)
    float u = a * INV_STEP;
    if (u < 0.0f) u = 0.0f;
    int idx = static_cast<int>(u);
    if (idx > 63) {
        idx = 63;
        return 1.0f;
    }
    const float frac = u - static_cast<float>(idx);
    const float delta = SIN_Q1_SLOPE_LUT[idx] * frac;
#pragma HLS BIND_OP variable=delta op=fmul impl=maxdsp
    return SIN_Q1_BASE_LUT[idx] + delta;
}

inline void pwl_sincos(float angle, float& cos_out, float& sin_out) {
#pragma HLS INLINE
    constexpr float TWO_PI = 6.283185307179586f;
    constexpr float INV_TWO_PI = 0.15915494309189535f;
    constexpr float HALF_PI = 1.5707963267948966f;
    constexpr float INV_HALF_PI = 0.6366197723675814f;

    const int turns = static_cast<int>(angle * INV_TWO_PI);
    float r = angle - static_cast<float>(turns) * TWO_PI;
    if (r < 0.0f) r += TWO_PI;
    if (r >= TWO_PI) r -= TWO_PI;

    int quad = static_cast<int>(r * INV_HALF_PI);
    if (quad > 3) quad = 3;
    const float off = r - static_cast<float>(quad) * HALF_PI;
    const float s_off = pwl_sin_q1(off);
    const float c_off = pwl_sin_q1(HALF_PI - off);

    if (quad == 0) {
        sin_out = s_off;
        cos_out = c_off;
    } else if (quad == 1) {
        sin_out = c_off;
        cos_out = -s_off;
    } else if (quad == 2) {
        sin_out = -s_off;
        cos_out = -c_off;
    } else {
        sin_out = -c_off;
        cos_out = s_off;
    }
}

inline float lookup_inv_freq(int rope_mode, int i) {
#pragma HLS INLINE
    if (rope_mode == lfm2_hw::ROPE_MODE_LFM3_FULL_128) {
        return ROPE_INV_FREQ_LFM3_FULL_128[i];
    } else if (rope_mode == lfm2_hw::ROPE_MODE_LFM3_SWA_128) {
        return ROPE_INV_FREQ_LFM3_SWA_128[i];
    } else {
        return ROPE_INV_FREQ_LFM2_64[i];
    }
}

}  // namespace

void rope_compute_cos_sin(
    int pos_id,
    float cos_vec[lfm2_hw::MAX_HEAD_DIM],
    float sin_vec[lfm2_hw::MAX_HEAD_DIM],
    int rope_mode
) {
    using namespace lfm2_hw;
    const float pos_fp = static_cast<float>(pos_id);
    const bool is_d128 = (rope_mode != ROPE_MODE_LFM2_64);
    const int half_dim = is_d128 ? 64 : 32;

ROPE_FREQ_LOOP:
    for (int i = 0; i < half_dim; ++i) {
#pragma HLS LOOP_TRIPCOUNT min=32 max=64 avg=32
#pragma HLS PIPELINE II=1
        const float freq = lookup_inv_freq(rope_mode, i);
        const float angle = pos_fp * freq;
#pragma HLS BIND_OP variable=angle op=fmul impl=maxdsp
        float c = 1.0f;
        float s = 0.0f;
        pwl_sincos(angle, c, s);
        cos_vec[i] = c;
        cos_vec[i + half_dim] = c;
        sin_vec[i] = s;
        sin_vec[i + half_dim] = s;
    }
}

void rope_apply_heads(
    const act_t* in_heads,
    const float cos_vec[lfm2_hw::MAX_HEAD_DIM],
    const float sin_vec[lfm2_hw::MAX_HEAD_DIM],
    act_t* out_heads,
    int num_heads,
    int head_dim
) {
    using namespace lfm2_hw;
    const bool is_d128 = (head_dim == 128);
    const int eff_dim = is_d128 ? 128 : 64;
    const int half_dim = is_d128 ? 64 : 32;
    const int total_elems = num_heads * eff_dim;

    for (int hd = 0; hd < total_elems; ++hd) {
#pragma HLS LOOP_TRIPCOUNT min=512 max=2048 avg=1024
#pragma HLS PIPELINE II=1
        const int h = is_d128 ? (hd >> 7) : (hd >> 6);
        const int d = is_d128 ? (hd & 127) : (hd & 63);
        const int i = is_d128 ? (d & 63) : (d & 31);
        const bool second_half = (d >= half_dim);
        const int base = h * eff_dim;

        const float x1 = static_cast<float>(in_heads[base + i]);
        const float x2 = static_cast<float>(in_heads[base + half_dim + i]);
        const float a1 = second_half ? x2 : x1;
        const float a2 = second_half ? x1 : (-x2);
        const float p1 = a1 * cos_vec[i];
        const float p2 = a2 * sin_vec[i];
#pragma HLS BIND_OP variable=p1 op=fmul impl=maxdsp
#pragma HLS BIND_OP variable=p2 op=fmul impl=maxdsp
        out_heads[base + d] = static_cast<act_t>(p1 + p2);
    }
}

void rope_apply_qk(
    const act_t* q_in,
    const act_t* k_in,
    act_t q_out[lfm2_hw::MAX_HIDDEN_SIZE],
    act_t k_out[lfm2_hw::MAX_HIDDEN_SIZE],
    int pos_id,
    int rope_mode,
    int q_offset,
    int k_offset
) {
#pragma HLS INLINE off
    using namespace lfm2_hw;
    float cos_half[MAX_HALF_HEAD_DIM];
    float sin_half[MAX_HALF_HEAD_DIM];
    const float pos_fp = static_cast<float>(pos_id);

    const bool is_d128 = (rope_mode != ROPE_MODE_LFM2_64);
    const int head_dim = is_d128 ? 128 : 64;
    const int half_dim = is_d128 ? 64 : 32;
    const int num_q_heads = 16;
    const int num_kv_heads = is_d128 ? 4 : 8;
    const int total_qk_elems = (num_q_heads + num_kv_heads) * head_dim;  // 1536 (d=64) or 2560 (d=128)

ROPE_INIT_SIN_COS:
    for (int i = 0; i < half_dim; ++i) {
#pragma HLS LOOP_TRIPCOUNT min=32 max=64 avg=32
#pragma HLS PIPELINE II=1
        const float freq = lookup_inv_freq(rope_mode, i);
        const float angle = pos_fp * freq;
#pragma HLS BIND_OP variable=angle op=fmul impl=maxdsp
        float c = 1.0f;
        float s = 0.0f;
        pwl_sincos(angle, c, s);
        cos_half[i] = c;
        sin_half[i] = s;
    }

    // Unified single-pipeline II=1 loop across all Q and K heads
ROPE_QK_UNIFIED_LOOP:
    for (int hd = 0; hd < total_qk_elems; ++hd) {
#pragma HLS LOOP_TRIPCOUNT min=1536 max=2560 avg=1536
#pragma HLS PIPELINE II=1
        const int h = is_d128 ? (hd >> 7) : (hd >> 6);
        const int d = is_d128 ? (hd & 127) : (hd & 63);
        const int i = is_d128 ? (d & 63) : (d & 31);
        const bool second_half = (d >= half_dim);
        const bool is_q = (h < num_q_heads);
        const int local_h = is_q ? h : (h - num_q_heads);
        const int out_base = local_h * head_dim;
        const int in_base = (is_q ? q_offset : k_offset) + out_base;

        const act_t raw1 = is_q ? q_in[in_base + i] : k_in[in_base + i];
        const act_t raw2 = is_q ? q_in[in_base + half_dim + i] : k_in[in_base + half_dim + i];

        const float x1 = static_cast<float>(raw1);
        const float x2 = static_cast<float>(raw2);
        const float a1 = second_half ? x2 : x1;
        const float a2 = second_half ? x1 : (-x2);

        const float p1 = a1 * cos_half[i];
        const float p2 = a2 * sin_half[i];
#pragma HLS BIND_OP variable=p1 op=fmul impl=maxdsp
#pragma HLS BIND_OP variable=p2 op=fmul impl=maxdsp
        const act_t rot_v = static_cast<act_t>(p1 + p2);

        if (is_q) {
            q_out[out_base + d] = rot_v;
        } else {
            k_out[out_base + d] = rot_v;
        }
    }
}
