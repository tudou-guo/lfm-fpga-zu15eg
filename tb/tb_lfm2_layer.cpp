#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "hls_src/gemv_engine.h"
#include "hls_src/gqa_attention.h"
#include "hls_src/lfm2_layer_top.h"
#include "hls_src/rmsnorm.h"
#include "hls_src/rope.h"
#include "hls_src/short_conv_coprocessor.h"
#include "hls_src/swiglu_ffn.h"

namespace {

union fp32_u32_t {
    float f;
    uint32_t u;
};

bool file_exists(const std::string& path) {
    std::ifstream ifs(path.c_str(), std::ios::binary);
    return ifs.good();
}

std::string resolve_golden_dir(int argc, char** argv) {
    if (argc > 1 && file_exists(std::string(argv[1]) + "/layer0_input.bin")) {
        return std::string(argv[1]);
    }
    const char* candidates[] = {
        "02_golden_vectors",
        "../02_golden_vectors",
        "../../../../02_golden_vectors",
    };
    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
        if (file_exists(std::string(candidates[i]) + "/layer0_input.bin")) {
            return std::string(candidates[i]);
        }
    }
    throw std::runtime_error("Cannot locate 02_golden_vectors directory!");
}

template <typename T>
std::vector<T> load_bin(const std::string& path, size_t expected_elems) {
    std::ifstream ifs(path.c_str(), std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Failed to open golden file: " + path);
    }
    const std::streamsize bytes = ifs.tellg();
    if (static_cast<size_t>(bytes) != expected_elems * sizeof(T)) {
        std::ostringstream oss;
        oss << "Byte size mismatch on " << path << ": got " << bytes
            << ", expected " << (expected_elems * sizeof(T));
        throw std::runtime_error(oss.str());
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<T> data(expected_elems);
    ifs.read(reinterpret_cast<char*>(data.data()), bytes);
    return data;
}

template <typename HwT>
std::vector<float> from_hw_vec(const HwT* src, size_t n) {
    std::vector<float> dst(n);
    for (size_t i = 0; i < n; ++i) {
        dst[i] = static_cast<float>(src[i]);
    }
    return dst;
}

// Per-row symmetric INT8 quantization (used for W8 matrices: in_proj, out_proj, q/k/v/o_proj)
void quantize_weight_w8_per_channel(
    const std::vector<float>& w_fp32,
    int out_dim,
    int in_dim,
    std::vector<w8_t>& w_q,
    std::vector<scale_t>& w_scale
) {
    w_q.resize(static_cast<size_t>(out_dim) * in_dim);
    w_scale.resize(out_dim);

    for (int o = 0; o < out_dim; ++o) {
        const float* row = w_fp32.data() + static_cast<size_t>(o) * in_dim;
        float amax = 0.0f;
        for (int i = 0; i < in_dim; ++i) {
            const float av = std::fabs(row[i]);
            if (av > amax) amax = av;
        }
        const float s = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        const float inv_s = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        w_scale[o] = s;

        w8_t* q_row = w_q.data() + static_cast<size_t>(o) * in_dim;
        for (int i = 0; i < in_dim; ++i) {
            int q = static_cast<int>(std::round(row[i] * inv_s));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            q_row[i] = static_cast<w8_t>(q);
        }
    }
}

// Fast nearest-neighbor mapper into 15-level symmetric LUT `W4_SYM15_LUT`
// Decision thresholds are exact midpoints between [-127,-92,-65,-45,-29,-17,-7,0,7,17,29,45,65,92,127]
inline uint8_t map_int8_to_sym15_idx(float scaled_v) {
    static const float THR[14] = {
        -109.5f, -78.5f, -55.0f, -37.0f, -23.0f, -12.0f, -3.5f,
           3.5f,  12.0f,  23.0f,  37.0f,  55.0f,  78.5f, 109.5f
    };
    uint8_t idx = 0;
    for (int t = 0; t < 14; ++t) {
        if (scaled_v > THR[t]) {
            idx = static_cast<uint8_t>(t + 1);
        }
    }
    return idx;
}

// Per-row optimal-clipping W4 quantization into 4-bit `W4_SYM15_LUT` indices (0..14)
void quantize_weight_w4_sym15(
    const std::vector<float>& w_fp32,
    int out_dim,
    int in_dim,
    std::vector<uint8_t>& w_idx4,
    std::vector<scale_t>& w_scale
) {
    static const float ALPHAS[6] = {0.78f, 0.82f, 0.86f, 0.90f, 0.95f, 1.00f};
    w_idx4.resize(static_cast<size_t>(out_dim) * in_dim);
    w_scale.resize(out_dim);

    for (int o = 0; o < out_dim; ++o) {
        const float* row = w_fp32.data() + static_cast<size_t>(o) * in_dim;
        float amax = 0.0f;
        for (int i = 0; i < in_dim; ++i) {
            const float av = std::fabs(row[i]);
            if (av > amax) amax = av;
        }
        if (amax <= 1e-12f) {
            w_scale[o] = 1.0f;
            std::memset(w_idx4.data() + static_cast<size_t>(o) * in_dim, 7, in_dim);
            continue;
        }

        float best_s = amax / 127.0f;
        double best_err = 1e30;
        for (int a = 0; a < 6; ++a) {
            const float s = (amax * ALPHAS[a]) / 127.0f;
            const float inv_s = 1.0f / s;
            double err_sum = 0.0;
            for (int i = 0; i < in_dim; ++i) {
                const uint8_t idx = map_int8_to_sym15_idx(row[i] * inv_s);
                const float deq = static_cast<float>(W4_SYM15_LUT[idx]) * s;
                const double diff = static_cast<double>(row[i]) - deq;
                err_sum += diff * diff;
            }
            if (err_sum < best_err) {
                best_err = err_sum;
                best_s = s;
            }
        }

        w_scale[o] = best_s;
        const float best_inv_s = 1.0f / best_s;
        uint8_t* idx_row = w_idx4.data() + static_cast<size_t>(o) * in_dim;
        for (int i = 0; i < in_dim; ++i) {
            idx_row[i] = map_int8_to_sym15_idx(row[i] * best_inv_s);
        }
    }
}

// Split row-major [out_dim, in_dim] W8 matrix into 8 per-channel [out_dim/8, in_dim/32] w256_t arrays
void split_pack_w8_8ch(
    const std::vector<w8_t>& w_q,
    int out_dim,
    int in_dim,
    std::vector<w256_t> ch_out[8]
) {
    using namespace lfm2_hw;
    const int out_ch = out_dim / NUM_W_CHANNELS;
    const int in_packs = in_dim / GEMV_TILE_IN;
    for (int c = 0; c < NUM_W_CHANNELS; ++c) {
        ch_out[c].assign(static_cast<size_t>(out_ch) * in_packs, w256_t(0));
        for (int r = 0; r < out_ch; ++r) {
            const int global_row = c * out_ch + r;
            for (int p = 0; p < in_packs; ++p) {
                w256_t word = 0;
                const size_t base = static_cast<size_t>(global_row) * in_dim + static_cast<size_t>(p) * GEMV_TILE_IN;
                for (int k = 0; k < GEMV_TILE_IN; ++k) {
                    word.range(k * 8 + 7, k * 8) = static_cast<ap_uint<8>>(w_q[base + k]);
                }
                ch_out[c][static_cast<size_t>(r) * in_packs + p] = word;
            }
        }
    }
}

// Split row-major [out_dim, in_dim] W4 index matrix into 8 per-channel [(out_dim/8)/2, in_dim/32] w256_t arrays
// Row-Pair Nibble Packing: low nibble = even row `2*rp`, high nibble = odd row `2*rp + 1`
void split_pack_w4_8ch(
    const std::vector<uint8_t>& w_idx4,
    int out_dim,
    int in_dim,
    std::vector<w256_t> ch_out[8]
) {
    using namespace lfm2_hw;
    const int out_ch = out_dim / NUM_W_CHANNELS;
    const int row_pairs_ch = out_ch / 2;
    const int in_packs = in_dim / GEMV_TILE_IN;
    for (int c = 0; c < NUM_W_CHANNELS; ++c) {
        ch_out[c].assign(static_cast<size_t>(row_pairs_ch) * in_packs, w256_t(0));
        for (int rp = 0; rp < row_pairs_ch; ++rp) {
            const int global_r_even = c * out_ch + (2 * rp);
            const int global_r_odd  = c * out_ch + (2 * rp + 1);
            for (int p = 0; p < in_packs; ++p) {
                w256_t word = 0;
                const size_t base_even = static_cast<size_t>(global_r_even) * in_dim + static_cast<size_t>(p) * GEMV_TILE_IN;
                const size_t base_odd  = static_cast<size_t>(global_r_odd) * in_dim + static_cast<size_t>(p) * GEMV_TILE_IN;
                for (int k = 0; k < GEMV_TILE_IN; ++k) {
                    const uint8_t lo_nib = w_idx4[base_even + k] & 0x0Fu;
                    const uint8_t hi_nib = w_idx4[base_odd + k] & 0x0Fu;
                    const uint8_t packed_byte = lo_nib | static_cast<uint8_t>(hi_nib << 4);
                    word.range(k * 8 + 7, k * 8) = static_cast<ap_uint<8>>(packed_byte);
                }
                ch_out[c][static_cast<size_t>(rp) * in_packs + p] = word;
            }
        }
    }
}

void append_w256_8ch(
    std::vector<w256_t> dst[8],
    uint32_t word_off,
    const std::vector<w256_t> src[8]
) {
    for (int c = 0; c < 8; ++c) {
        if (dst[c].size() < word_off + src[c].size()) {
            dst[c].resize(word_off + src[c].size(), w256_t(0));
        }
        std::copy(src[c].begin(), src[c].end(), dst[c].begin() + word_off);
    }
}

std::vector<w512_t> pack_pl_w512(const std::vector<w256_t> w_ddr[8], size_t min_w512 = 245760) {
    const size_t n_pairs = w_ddr[5].size() / 2;
    std::vector<w512_t> out(std::max(min_w512, n_pairs * 3), w512_t(0));
    for (size_t k = 0; k < n_pairs; ++k) {
        w512_t b0 = 0, b1 = 0, b2 = 0;
        b0.range(255, 0)   = w_ddr[5][2 * k + 0];
        b0.range(511, 256) = w_ddr[6][2 * k + 0];
        b1.range(255, 0)   = w_ddr[7][2 * k + 0];
        b1.range(511, 256) = w_ddr[5][2 * k + 1];
        b2.range(255, 0)   = w_ddr[6][2 * k + 1];
        b2.range(511, 256) = w_ddr[7][2 * k + 1];
        out[3 * k + 0] = b0;
        out[3 * k + 1] = b1;
        out[3 * k + 2] = b2;
    }
    return out;
}

void append_floats(std::vector<float>& dst, uint32_t off, const std::vector<float>& src) {
    if (dst.size() < off + src.size()) {
        dst.resize(off + src.size(), 0.0f);
    }
    std::copy(src.begin(), src.end(), dst.begin() + off);
}

std::vector<w128_t> floats_to_w128(const std::vector<float>& src) {
    const size_t n_quads = (src.size() + 3) / 4;
    std::vector<w128_t> out(n_quads, w128_t(0));
    for (size_t q = 0; q < n_quads; ++q) {
        const float f0 = (4 * q + 0 < src.size()) ? src[4 * q + 0] : 0.0f;
        const float f1 = (4 * q + 1 < src.size()) ? src[4 * q + 1] : 0.0f;
        const float f2 = (4 * q + 2 < src.size()) ? src[4 * q + 2] : 0.0f;
        const float f3 = (4 * q + 3 < src.size()) ? src[4 * q + 3] : 0.0f;
        out[q] = pack_w128_fp32(f0, f1, f2, f3);
    }
    return out;
}

void pack_conv_state_to_ddr(const std::vector<float>& state_fp32, std::vector<ap_uint<64>>& ddr_buf) {
    using namespace lfm2_hw;
    for (int d = 0; d < HIDDEN_SIZE; ++d) {
        const conv_state_t t0 = static_cast<conv_state_t>(state_fp32[0 * HIDDEN_SIZE + d]);
        const conv_state_t t1 = static_cast<conv_state_t>(state_fp32[1 * HIDDEN_SIZE + d]);
        ap_uint<64> raw = 0;
        raw.range(15, 0) = t0.range(15, 0);
        raw.range(31, 16) = t1.range(15, 0);
        ddr_buf[d] = raw;
    }
}

std::vector<float> unpack_conv_state_from_ddr(const std::vector<ap_uint<64>>& ddr_buf) {
    using namespace lfm2_hw;
    std::vector<float> out(CONV_HISTORY_TAPS * HIDDEN_SIZE, 0.0f);
    for (int d = 0; d < HIDDEN_SIZE; ++d) {
        conv_state_t t0, t1;
        t0.range(15, 0) = ddr_buf[d].range(15, 0);
        t1.range(15, 0) = ddr_buf[d].range(31, 16);
        out[0 * HIDDEN_SIZE + d] = static_cast<float>(t0);
        out[1 * HIDDEN_SIZE + d] = static_cast<float>(t1);
    }
    return out;
}

void pack_kv_cache_to_ddr(
    const std::vector<float>& k_fp32,
    const std::vector<float>& v_fp32,
    int seq_len,
    std::vector<ap_uint<64>>& ddr_buf
) {
    using namespace lfm2_hw;
    constexpr int WORDS_PER_VEC = 9;
    const std::vector<float>* src_arr[2] = {&k_fp32, &v_fp32};

    for (int kv = 0; kv < 2; ++kv) {
        const std::vector<float>& src = *src_arr[kv];
        for (int kh = 0; kh < NUM_KV_HEADS; ++kh) {
            for (int t = 0; t < seq_len; ++t) {
                const size_t vec_base = (static_cast<size_t>(kh) * seq_len + t) * HEAD_DIM;
                float amax = 0.0f;
                for (int d = 0; d < HEAD_DIM; ++d) {
                    const float av = std::fabs(src[vec_base + d]);
                    if (av > amax) amax = av;
                }
                const float scale = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
                const float inv_scale = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;

                const size_t ddr_base = (static_cast<size_t>(kv * NUM_KV_HEADS + kh) * seq_len + t) * WORDS_PER_VEC;
                for (int w = 0; w < 8; ++w) {
                    ap_uint<64> word = 0;
                    for (int j = 0; j < 8; ++j) {
                        const float v = src[vec_base + w * 8 + j] * inv_scale;
                        const float r = (v >= 0.0f) ? (v + 0.5f) : (v - 0.5f);
                        int q = static_cast<int>(r);
                        if (q > 127) q = 127;
                        if (q < -127) q = -127;
                        word.range(j * 8 + 7, j * 8) = static_cast<ap_uint<8>>(static_cast<ap_int<8>>(q));
                    }
                    ddr_buf[ddr_base + w] = word;
                }
                fp32_u32_t sb;
                sb.f = scale;
                ap_uint<64> s_word = 0;
                s_word.range(31, 0) = sb.u;
                ddr_buf[ddr_base + 8] = s_word;
            }
        }
    }
}

void unpack_kv_cache_from_ddr(
    const std::vector<ap_uint<64>>& ddr_buf,
    int seq_len,
    std::vector<float>& k_out,
    std::vector<float>& v_out
) {
    using namespace lfm2_hw;
    constexpr int WORDS_PER_VEC = 9;
    k_out.assign(static_cast<size_t>(NUM_KV_HEADS) * seq_len * HEAD_DIM, 0.0f);
    v_out.assign(static_cast<size_t>(NUM_KV_HEADS) * seq_len * HEAD_DIM, 0.0f);
    std::vector<float>* dst_arr[2] = {&k_out, &v_out};

    for (int kv = 0; kv < 2; ++kv) {
        std::vector<float>& dst = *dst_arr[kv];
        for (int kh = 0; kh < NUM_KV_HEADS; ++kh) {
            for (int t = 0; t < seq_len; ++t) {
                const size_t ddr_base = (static_cast<size_t>(kv * NUM_KV_HEADS + kh) * seq_len + t) * WORDS_PER_VEC;
                fp32_u32_t sb;
                sb.u = static_cast<uint32_t>(ddr_buf[ddr_base + 8].range(31, 0));
                const float scale = sb.f;

                const size_t vec_base = (static_cast<size_t>(kh) * seq_len + t) * HEAD_DIM;
                for (int w = 0; w < 8; ++w) {
                    const ap_uint<64> word = ddr_buf[ddr_base + w];
                    for (int j = 0; j < 8; ++j) {
                        const ap_int<8> q = static_cast<ap_int<8>>(word.range(j * 8 + 7, j * 8));
                        dst[vec_base + w * 8 + j] = static_cast<float>(q) * scale;
                    }
                }
            }
        }
    }
}

struct AccuracyMetrics {
    std::string name;
    size_t elems;
    double max_abs_err;
    double mae;
    double mse;
    double cosine_sim;
    bool pass;
};

AccuracyMetrics evaluate_accuracy(
    const std::string& name,
    const std::vector<float>& actual,
    const std::vector<float>& golden,
    double min_cos = 0.99,
    double max_mse = 2e-3
) {
    if (actual.size() != golden.size()) {
        throw std::runtime_error("Size mismatch in evaluate_accuracy: " + name);
    }
    double max_abs = 0.0;
    double sum_abs = 0.0;
    double sum_sq = 0.0;
    double dot = 0.0;
    double na = 0.0;
    double ng = 0.0;

    for (size_t i = 0; i < actual.size(); ++i) {
        const double a = actual[i];
        const double g = golden[i];
        const double err = std::fabs(a - g);
        if (err > max_abs) max_abs = err;
        sum_abs += err;
        sum_sq += err * err;
        dot += a * g;
        na += a * a;
        ng += g * g;
    }

    const double n = static_cast<double>(actual.size());
    const double mse = sum_sq / n;
    const double cos_sim = (na > 0.0 && ng > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(ng))) : 1.0;
    const bool ok = (cos_sim > min_cos) && (mse < max_mse);

    return AccuracyMetrics{name, actual.size(), max_abs, sum_abs / n, mse, cos_sim, ok};
}

void print_section_header(const std::string& title) {
    std::cout << "\n===========================================================================================================\n";
    std::cout << " " << title << "\n";
    std::cout << "===========================================================================================================\n";
    std::cout << std::left << std::setw(38) << "HLS Module / Verification Target"
              << std::right << std::setw(8) << "Elems"
              << std::setw(13) << "MaxAbsErr"
              << std::setw(13) << "MAE"
              << std::setw(13) << "MSE"
              << std::setw(13) << "CosineSim"
              << std::setw(9) << "Status" << "\n";
    std::cout << "-----------------------------------------------------------------------------------------------------------\n";
}

void print_row(const AccuracyMetrics& m) {
    std::cout << std::left << std::setw(38) << m.name
              << std::right << std::setw(8) << m.elems
              << std::scientific << std::setprecision(3)
              << std::setw(13) << m.max_abs_err
              << std::setw(13) << m.mae
              << std::setw(13) << m.mse
              << std::fixed << std::setprecision(7)
              << std::setw(13) << m.cosine_sim
              << std::setw(9) << (m.pass ? "[PASS]" : "[FAIL]") << "\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        using namespace lfm2_hw;
        const std::string gdir = resolve_golden_dir(argc, argv);
        auto gpath = [&](const std::string& fname) { return gdir + "/" + fname; };

        const auto meta = load_bin<int32_t>(gpath("decode_meta_int32.bin"), 2);
        const int past_seq_len = meta[0];
        const int decode_pos = meta[1];
        const int total_seq_len = past_seq_len + 1;

        constexpr int TB_KV_CAP = 256;
        constexpr size_t KV_BUF_WORDS = NUM_GQA_LAYERS * TB_KV_CAP * 16;  // 24,576
        std::vector<w256_t> k_cache_ddr(KV_BUF_WORDS, w256_t(0));
        std::vector<w256_t> v_cache_ddr(KV_BUF_WORDS, w256_t(0));
        std::vector<float> kv_scale_ddr(KV_BUF_WORDS, 1.0f);
        std::vector<ap_uint<64>> state_io_ddr(65536, ap_uint<64>(0));

        // --------------------------------------------------------------------
        // Build Layer 0 (ShortConv) V3 8-Channel Mixed W4/W8 Packed Buffers
        //   - in_proj, out_proj -> W8
        //   - w1, w3, w2 -> W4 Row-Pair Nibble (`W4_SYM15_LUT`)
        // --------------------------------------------------------------------
        const auto l0_x_fp32 = load_bin<float>(gpath("layer0_input.bin"), HIDDEN_SIZE);
        const auto l0_state_in_fp32 = load_bin<float>(gpath("layer0_conv_state_2tap_in.bin"), CONV_HISTORY_TAPS * HIDDEN_SIZE);
        const auto l0_op_norm_w = load_bin<float>(gpath("layer0_operator_norm_weight.bin"), HIDDEN_SIZE);
        const auto l0_ffn_norm_w = load_bin<float>(gpath("layer0_ffn_norm_weight.bin"), HIDDEN_SIZE);
        const auto l0_conv_w_fp32 = load_bin<float>(gpath("layer0_conv_conv_weight.bin"), HIDDEN_SIZE * CONV_KERNEL_SIZE);

        std::vector<w8_t> l0_in_wq, l0_out_wq;
        std::vector<uint8_t> l0_w1_idx4, l0_w3_idx4, l0_w2_idx4;
        std::vector<scale_t> l0_in_ws, l0_out_ws, l0_w1_ws, l0_w3_ws, l0_w2_ws;
        quantize_weight_w8_per_channel(load_bin<float>(gpath("layer0_conv_in_proj_weight.bin"), IN_PROJ_OUT_SIZE * HIDDEN_SIZE), IN_PROJ_OUT_SIZE, HIDDEN_SIZE, l0_in_wq, l0_in_ws);
        quantize_weight_w8_per_channel(load_bin<float>(gpath("layer0_conv_out_proj_weight.bin"), HIDDEN_SIZE * HIDDEN_SIZE), HIDDEN_SIZE, HIDDEN_SIZE, l0_out_wq, l0_out_ws);
        quantize_weight_w4_sym15(load_bin<float>(gpath("layer0_feed_forward_w1_weight.bin"), INTERMEDIATE_SIZE * HIDDEN_SIZE), INTERMEDIATE_SIZE, HIDDEN_SIZE, l0_w1_idx4, l0_w1_ws);
        quantize_weight_w4_sym15(load_bin<float>(gpath("layer0_feed_forward_w3_weight.bin"), INTERMEDIATE_SIZE * HIDDEN_SIZE), INTERMEDIATE_SIZE, HIDDEN_SIZE, l0_w3_idx4, l0_w3_ws);
        quantize_weight_w4_sym15(load_bin<float>(gpath("layer0_feed_forward_w2_weight.bin"), HIDDEN_SIZE * INTERMEDIATE_SIZE), HIDDEN_SIZE, INTERMEDIATE_SIZE, l0_w2_idx4, l0_w2_ws);

        std::vector<w256_t> l0_in_8ch[8], l0_out_8ch[8], l0_w1_8ch[8], l0_w3_8ch[8], l0_w2_8ch[8];
        split_pack_w8_8ch(l0_in_wq, IN_PROJ_OUT_SIZE, HIDDEN_SIZE, l0_in_8ch);
        split_pack_w8_8ch(l0_out_wq, HIDDEN_SIZE, HIDDEN_SIZE, l0_out_8ch);
        split_pack_w4_8ch(l0_w1_idx4, INTERMEDIATE_SIZE, HIDDEN_SIZE, l0_w1_8ch);
        split_pack_w4_8ch(l0_w3_idx4, INTERMEDIATE_SIZE, HIDDEN_SIZE, l0_w3_8ch);
        split_pack_w4_8ch(l0_w2_idx4, HIDDEN_SIZE, INTERMEDIATE_SIZE, l0_w2_8ch);

        std::vector<w256_t> l0_w_ddr[8];
        for (int c = 0; c < 8; ++c) l0_w_ddr[c].assign(81920, w256_t(0));
        append_w256_8ch(l0_w_ddr, SC_WOFF_IN_PROJ, l0_in_8ch);
        append_w256_8ch(l0_w_ddr, SC_WOFF_OUT_PROJ, l0_out_8ch);
        append_w256_8ch(l0_w_ddr, SC_WOFF_W1, l0_w1_8ch);
        append_w256_8ch(l0_w_ddr, SC_WOFF_W3, l0_w3_8ch);
        append_w256_8ch(l0_w_ddr, SC_WOFF_W2, l0_w2_8ch);

        std::vector<float> l0_param_ddr(81920, 0.0f);
        append_floats(l0_param_ddr, SC_POFF_OP_NORM, l0_op_norm_w);
        append_floats(l0_param_ddr, SC_POFF_FFN_NORM, l0_ffn_norm_w);
        append_floats(l0_param_ddr, SC_POFF_IN_PROJ_WS, l0_in_ws);
        append_floats(l0_param_ddr, SC_POFF_CONV_W, l0_conv_w_fp32);
        append_floats(l0_param_ddr, SC_POFF_OUT_PROJ_WS, l0_out_ws);
        append_floats(l0_param_ddr, SC_POFF_W1_WS, l0_w1_ws);
        append_floats(l0_param_ddr, SC_POFF_W3_WS, l0_w3_ws);
        append_floats(l0_param_ddr, SC_POFF_W2_WS, l0_w2_ws);
        const std::vector<w128_t> l0_param_w128 = floats_to_w128(l0_param_ddr);

        // --------------------------------------------------------------------
        // Build Layer 2 (GQA Attention) V3 8-Channel Mixed W4/W8 Packed Buffers
        //   - q_proj, k_proj, v_proj, out_proj -> W8
        //   - w1, w3, w2 -> W4 Row-Pair Nibble (`W4_SYM15_LUT`)
        // --------------------------------------------------------------------
        const auto l2_x_fp32 = load_bin<float>(gpath("layer2_input.bin"), HIDDEN_SIZE);
        const auto l2_k_in_fp32 = load_bin<float>(gpath("layer2_k_cache_in.bin"), NUM_KV_HEADS * past_seq_len * HEAD_DIM);
        const auto l2_v_in_fp32 = load_bin<float>(gpath("layer2_v_cache_in.bin"), NUM_KV_HEADS * past_seq_len * HEAD_DIM);
        const auto l2_op_norm_w = load_bin<float>(gpath("layer2_operator_norm_weight.bin"), HIDDEN_SIZE);
        const auto l2_q_norm_w = load_bin<float>(gpath("layer2_self_attn_q_layernorm_weight.bin"), HEAD_DIM);
        const auto l2_k_norm_w = load_bin<float>(gpath("layer2_self_attn_k_layernorm_weight.bin"), HEAD_DIM);
        const auto l2_ffn_norm_w = load_bin<float>(gpath("layer2_ffn_norm_weight.bin"), HIDDEN_SIZE);

        std::vector<w8_t> l2_q_wq, l2_k_wq, l2_v_wq, l2_out_wq;
        std::vector<uint8_t> l2_w1_idx4, l2_w3_idx4, l2_w2_idx4;
        std::vector<scale_t> l2_q_ws, l2_k_ws, l2_v_ws, l2_out_ws, l2_w1_ws, l2_w3_ws, l2_w2_ws;
        quantize_weight_w8_per_channel(load_bin<float>(gpath("layer2_self_attn_q_proj_weight.bin"), HIDDEN_SIZE * HIDDEN_SIZE), HIDDEN_SIZE, HIDDEN_SIZE, l2_q_wq, l2_q_ws);
        quantize_weight_w8_per_channel(load_bin<float>(gpath("layer2_self_attn_k_proj_weight.bin"), KV_DIM * HIDDEN_SIZE), KV_DIM, HIDDEN_SIZE, l2_k_wq, l2_k_ws);
        quantize_weight_w8_per_channel(load_bin<float>(gpath("layer2_self_attn_v_proj_weight.bin"), KV_DIM * HIDDEN_SIZE), KV_DIM, HIDDEN_SIZE, l2_v_wq, l2_v_ws);
        quantize_weight_w8_per_channel(load_bin<float>(gpath("layer2_self_attn_out_proj_weight.bin"), HIDDEN_SIZE * HIDDEN_SIZE), HIDDEN_SIZE, HIDDEN_SIZE, l2_out_wq, l2_out_ws);
        quantize_weight_w4_sym15(load_bin<float>(gpath("layer2_feed_forward_w1_weight.bin"), INTERMEDIATE_SIZE * HIDDEN_SIZE), INTERMEDIATE_SIZE, HIDDEN_SIZE, l2_w1_idx4, l2_w1_ws);
        quantize_weight_w4_sym15(load_bin<float>(gpath("layer2_feed_forward_w3_weight.bin"), INTERMEDIATE_SIZE * HIDDEN_SIZE), INTERMEDIATE_SIZE, HIDDEN_SIZE, l2_w3_idx4, l2_w3_ws);
        quantize_weight_w4_sym15(load_bin<float>(gpath("layer2_feed_forward_w2_weight.bin"), HIDDEN_SIZE * INTERMEDIATE_SIZE), HIDDEN_SIZE, INTERMEDIATE_SIZE, l2_w2_idx4, l2_w2_ws);

        std::vector<w256_t> l2_q_8ch[8], l2_k_8ch[8], l2_v_8ch[8], l2_out_8ch[8], l2_w1_8ch[8], l2_w3_8ch[8], l2_w2_8ch[8];
        split_pack_w8_8ch(l2_q_wq, HIDDEN_SIZE, HIDDEN_SIZE, l2_q_8ch);
        split_pack_w8_8ch(l2_k_wq, KV_DIM, HIDDEN_SIZE, l2_k_8ch);
        split_pack_w8_8ch(l2_v_wq, KV_DIM, HIDDEN_SIZE, l2_v_8ch);
        split_pack_w8_8ch(l2_out_wq, HIDDEN_SIZE, HIDDEN_SIZE, l2_out_8ch);
        split_pack_w4_8ch(l2_w1_idx4, INTERMEDIATE_SIZE, HIDDEN_SIZE, l2_w1_8ch);
        split_pack_w4_8ch(l2_w3_idx4, INTERMEDIATE_SIZE, HIDDEN_SIZE, l2_w3_8ch);
        split_pack_w4_8ch(l2_w2_idx4, HIDDEN_SIZE, INTERMEDIATE_SIZE, l2_w2_8ch);

        std::vector<w256_t> l2_w_ddr[8];
        for (int c = 0; c < 8; ++c) l2_w_ddr[c].assign(81920, w256_t(0));
        append_w256_8ch(l2_w_ddr, GQA_WOFF_Q_PROJ, l2_q_8ch);
        append_w256_8ch(l2_w_ddr, GQA_WOFF_K_PROJ, l2_k_8ch);
        append_w256_8ch(l2_w_ddr, GQA_WOFF_V_PROJ, l2_v_8ch);
        append_w256_8ch(l2_w_ddr, GQA_WOFF_OUT_PROJ, l2_out_8ch);
        append_w256_8ch(l2_w_ddr, GQA_WOFF_W1, l2_w1_8ch);
        append_w256_8ch(l2_w_ddr, GQA_WOFF_W3, l2_w3_8ch);
        append_w256_8ch(l2_w_ddr, GQA_WOFF_W2, l2_w2_8ch);
        std::vector<w512_t> l2_pl_w5 = pack_pl_w512(l2_w_ddr);

        std::vector<float> l2_param_ddr(81920, 0.0f);
        append_floats(l2_param_ddr, GQA_POFF_OP_NORM, l2_op_norm_w);
        append_floats(l2_param_ddr, GQA_POFF_FFN_NORM, l2_ffn_norm_w);
        append_floats(l2_param_ddr, GQA_POFF_Q_NORM, l2_q_norm_w);
        append_floats(l2_param_ddr, GQA_POFF_K_NORM, l2_k_norm_w);
        append_floats(l2_param_ddr, GQA_POFF_Q_PROJ_WS, l2_q_ws);
        append_floats(l2_param_ddr, GQA_POFF_K_PROJ_WS, l2_k_ws);
        append_floats(l2_param_ddr, GQA_POFF_V_PROJ_WS, l2_v_ws);
        append_floats(l2_param_ddr, GQA_POFF_OUT_PROJ_WS, l2_out_ws);
        append_floats(l2_param_ddr, GQA_POFF_W1_WS, l2_w1_ws);
        append_floats(l2_param_ddr, GQA_POFF_W3_WS, l2_w3_ws);
        append_floats(l2_param_ddr, GQA_POFF_W2_WS, l2_w2_ws);
        const std::vector<w128_t> l2_param_w128 = floats_to_w128(l2_param_ddr);

        bool cosim_min_mode = false;
        for (int a = 1; a < argc; ++a) {
            if (std::string(argv[a]) == "--cosim-min") {
                cosim_min_mode = true;
            }
        }

        if (cosim_min_mode) {
            std::cout << "\n[COSIM-MIN] Running V3 8-Channel W4/W8 + PL DDR4 DMA + Multi-Block Online Softmax + LM-Head RTL Co-Sim...\n";
            std::vector<float> out_buf(VOCAB_SIZE, 0.0f);

            // Transaction 0: Test `LAYER_OP_INIT_PL_DDR = 6` interleaving w5..w7 (staged in w0..w2) -> pl_w5
            std::vector<w512_t> pl_w5(245760, w512_t(0)), pl_w6(81920, w512_t(0)), pl_w7(81920, w512_t(0));
            lfm2_layer_top(
                l0_x_fp32.data(), out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
                l0_w_ddr[5].data(), l0_w_ddr[6].data(), l0_w_ddr[7].data(), l0_w_ddr[3].data(), l0_w_ddr[4].data(),
                pl_w5.data(), pl_w6.data(), pl_w7.data(),
                l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
                0, static_cast<int>(SC_LAYER_W_STRIDE), TB_KV_CAP, LAYER_OP_INIT_PL_DDR, 1
            );

            // Transaction 1: Layer 0 (ShortConv + W4 SwiGLU) using PL DDR4 interleaved buffer `pl_w5`
            lfm2_layer_top(
                l0_x_fp32.data(), out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
                l0_w_ddr[0].data(), l0_w_ddr[1].data(), l0_w_ddr[2].data(), l0_w_ddr[3].data(), l0_w_ddr[4].data(),
                pl_w5.data(), pl_w6.data(), pl_w7.data(),
                l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
                0, 0, TB_KV_CAP, LAYER_OP_DECODE, FLAG_SINGLE_ZERO_BASE
            );
            const auto m_cosim_l0 = evaluate_accuracy(
                "COSIM.Layer0", std::vector<float>(out_buf.begin(), out_buf.begin() + HIDDEN_SIZE),
                load_bin<float>(gpath("layer0_output.bin"), HIDDEN_SIZE), 0.90, 1.0
            );

            // Transaction 2: Layer 2 (GQA + W4 SwiGLU) at `pos_id = 70` (> 64 tokens -> 2 Online Softmax blocks!)
            std::fill(out_buf.begin(), out_buf.begin() + HIDDEN_SIZE, 0.0f);
            lfm2_layer_top(
                l2_x_fp32.data(), out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
                l2_w_ddr[0].data(), l2_w_ddr[1].data(), l2_w_ddr[2].data(), l2_w_ddr[3].data(), l2_w_ddr[4].data(),
                l2_pl_w5.data(), pl_w6.data(), pl_w7.data(),
                l2_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
                2, 70, TB_KV_CAP, LAYER_OP_DECODE, FLAG_SINGLE_ZERO_BASE
            );

            double l2_norm = 0.0;
            for (int i = 0; i < HIDDEN_SIZE; ++i) {
                if (!std::isfinite(out_buf[i])) {
                    std::cerr << "[COSIM-MIN FAIL] Non-finite L2 output at " << i << "\n";
                    return 1;
                }
                l2_norm += static_cast<double>(out_buf[i]) * out_buf[i];
            }

            // Transaction 3: 1-Chunk (4096 vocab) W4 Hardware `LAYER_OP_LM_HEAD` + `ap_return` Argmax
            const int best_tok = lfm2_layer_top(
                l2_x_fp32.data(), out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
                l0_w_ddr[0].data(), l0_w_ddr[1].data(), l0_w_ddr[2].data(), l0_w_ddr[3].data(), l0_w_ddr[4].data(),
                pl_w5.data(), pl_w6.data(), pl_w7.data(),
                l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
                0, 1, TB_KV_CAP, LAYER_OP_LM_HEAD, FLAG_SINGLE_ZERO_BASE
            );

            if (!m_cosim_l0.pass || l2_norm <= 0.0 || best_tok < 0 || best_tok >= LM_HEAD_CHUNK_VOCAB) {
                std::cerr << "[COSIM-MIN FAIL] Invalid L0/L2 or best_tok=" << best_tok << "\n";
                return 1;
            }
            std::cout << "[COSIM-MIN PASS] L0_CosSim=" << m_cosim_l0.cosine_sim
                      << " | L2(pos=70)_Norm=" << std::sqrt(l2_norm)
                      << " | LM_Head_Argmax_Tok=" << best_tok
                      << " (max_logit=" << out_buf[0] << ")\n";
            return 0;
        }

        std::cout << "===========================================================================================================\n";
        std::cout << " Vitis HLS V3 Verification (`lfm2_layer_top`): 8-Ch PS+PL + W4/W8 SYM15 + Batched Prefill + LM-Head\n";
        std::cout << "===========================================================================================================\n";

        std::vector<AccuracyMetrics> all_metrics;
        std::vector<float> out_buf(VOCAB_SIZE, 0.0f);

        // ====================================================================
        // TEST 1: `LAYER_OP_INIT_PL_DDR = 6` + Layer 0 (`!is_attn`, W8 + W4)
        // ====================================================================
        print_section_header("Branch 1: PL DDR4 Burst DMA (`LAYER_OP_INIT_PL_DDR`) + Layer 0 (ShortConv + W4 SwiGLU)");

        std::vector<w512_t> l0_pl_w5(245760, w512_t(0)), l0_pl_w6(81920, w512_t(0)), l0_pl_w7(81920, w512_t(0));
        const int dma_copied = lfm2_layer_top(
            l0_x_fp32.data(), out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
            l0_w_ddr[5].data(), l0_w_ddr[6].data(), l0_w_ddr[7].data(), l0_w_ddr[3].data(), l0_w_ddr[4].data(),
            l0_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
            l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
            0, static_cast<int>(SC_LAYER_W_STRIDE), TB_KV_CAP, LAYER_OP_INIT_PL_DDR, 1
        );
        if (dma_copied != static_cast<int>(SC_LAYER_W_STRIDE)) {
            throw std::runtime_error("LAYER_OP_INIT_PL_DDR word count mismatch!");
        }

        pack_conv_state_to_ddr(l0_state_in_fp32, state_io_ddr);
        lfm2_layer_top(
            l0_x_fp32.data(), out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
            l0_w_ddr[0].data(), l0_w_ddr[1].data(), l0_w_ddr[2].data(), l0_w_ddr[3].data(), l0_w_ddr[4].data(),
            l0_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
            l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
            0, decode_pos, TB_KV_CAP, LAYER_OP_LOAD, FLAG_SINGLE_ZERO_BASE
        );
        lfm2_layer_top(
            l0_x_fp32.data(), out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
            l0_w_ddr[0].data(), l0_w_ddr[1].data(), l0_w_ddr[2].data(), l0_w_ddr[3].data(), l0_w_ddr[4].data(),
            l0_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
            l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
            0, decode_pos, TB_KV_CAP, LAYER_OP_DECODE, FLAG_SINGLE_ZERO_BASE
        );
        const std::vector<float> l0_out_fp32(out_buf.begin(), out_buf.begin() + HIDDEN_SIZE);

        std::fill(state_io_ddr.begin(), state_io_ddr.begin() + HIDDEN_SIZE, ap_uint<64>(0));
        lfm2_layer_top(
            l0_x_fp32.data(), out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
            l0_w_ddr[0].data(), l0_w_ddr[1].data(), l0_w_ddr[2].data(), l0_w_ddr[3].data(), l0_w_ddr[4].data(),
            l0_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
            l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
            0, decode_pos, TB_KV_CAP, LAYER_OP_DUMP, FLAG_SINGLE_ZERO_BASE
        );

        const auto m_l0_state = evaluate_accuracy(
            "L0.BRAM_conv_state_out [2,1024]",
            unpack_conv_state_from_ddr(state_io_ddr),
            load_bin<float>(gpath("layer0_conv_state_2tap_out.bin"), CONV_HISTORY_TAPS * HIDDEN_SIZE)
        );
        const auto m_l0_out = evaluate_accuracy(
            "L0.lfm2_layer_top 8Ch W4/W8 (!attn)",
            l0_out_fp32,
            load_bin<float>(gpath("layer0_output.bin"), HIDDEN_SIZE)
        );
        print_row(m_l0_state);
        print_row(m_l0_out);
        all_metrics.push_back(m_l0_state);
        all_metrics.push_back(m_l0_out);

        // ====================================================================
        // TEST 2: Layer 2 (`is_attn = true`, GQA W8 + SwiGLU W4) Golden Check
        // ====================================================================
        print_section_header("Branch 2: Layer 2 (Off-Chip KV-Cache + Online Softmax GQA + W4 SwiGLU)");

        pack_kv_cache_to_ddr(l2_k_in_fp32, l2_v_in_fp32, past_seq_len, state_io_ddr);
        lfm2_layer_top(
            l2_x_fp32.data(), out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
            l2_w_ddr[0].data(), l2_w_ddr[1].data(), l2_w_ddr[2].data(), l2_w_ddr[3].data(), l2_w_ddr[4].data(),
            l2_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
            l2_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
            2, past_seq_len, TB_KV_CAP, LAYER_OP_LOAD, FLAG_SINGLE_ZERO_BASE
        );
        lfm2_layer_top(
            l2_x_fp32.data(), out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
            l2_w_ddr[0].data(), l2_w_ddr[1].data(), l2_w_ddr[2].data(), l2_w_ddr[3].data(), l2_w_ddr[4].data(),
            l2_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
            l2_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
            2, decode_pos, TB_KV_CAP, LAYER_OP_DECODE, FLAG_SINGLE_ZERO_BASE
        );
        const std::vector<float> l2_out_fp32(out_buf.begin(), out_buf.begin() + HIDDEN_SIZE);

        std::fill(state_io_ddr.begin(), state_io_ddr.end(), ap_uint<64>(0));
        lfm2_layer_top(
            l2_x_fp32.data(), out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
            l2_w_ddr[0].data(), l2_w_ddr[1].data(), l2_w_ddr[2].data(), l2_w_ddr[3].data(), l2_w_ddr[4].data(),
            l2_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
            l2_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
            2, total_seq_len, TB_KV_CAP, LAYER_OP_DUMP, FLAG_SINGLE_ZERO_BASE
        );
        std::vector<float> l2_k_out_fp32, l2_v_out_fp32;
        unpack_kv_cache_from_ddr(state_io_ddr, total_seq_len, l2_k_out_fp32, l2_v_out_fp32);

        const auto m_l2_k = evaluate_accuracy("L2.DDR_k_cache_out [8,5,64]", l2_k_out_fp32, load_bin<float>(gpath("layer2_k_cache_out.bin"), l2_k_out_fp32.size()), 0.99, 1e-2);
        const auto m_l2_v = evaluate_accuracy("L2.DDR_v_cache_out [8,5,64]", l2_v_out_fp32, load_bin<float>(gpath("layer2_v_cache_out.bin"), l2_v_out_fp32.size()));
        const auto m_l2_out = evaluate_accuracy("L2.lfm2_layer_top 8Ch W4/W8 (attn)", l2_out_fp32, load_bin<float>(gpath("layer2_output.bin"), HIDDEN_SIZE));
        print_row(m_l2_k);
        print_row(m_l2_v);
        print_row(m_l2_out);
        all_metrics.push_back(m_l2_k);
        all_metrics.push_back(m_l2_v);
        all_metrics.push_back(m_l2_out);

        // ====================================================================
        // TEST 3: Multi-Token Batched Prefill (`batch_tokens = 4`) Exact Equivalence
        // ====================================================================
        print_section_header("Branch 3: Multi-Token Batched Prefill (`batch_tokens = 4`) vs 4x Sequential Decode");

        std::vector<float> batch4_x_fp32(4 * HIDDEN_SIZE);
        for (int b = 0; b < 4; ++b) {
            for (int i = 0; i < HIDDEN_SIZE; ++i) {
                batch4_x_fp32[b * HIDDEN_SIZE + i] = l0_x_fp32[i] * (0.85f + 0.10f * static_cast<float>(b))
                                                     + 0.05f * l2_x_fp32[(i + b * 17) & (HIDDEN_SIZE - 1)];
            }
        }

        // 3A. Run 4 sequential 1-token calls on Layer 0 & Layer 2
        lfm2_layer_top(
            batch4_x_fp32.data(), out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
            l0_w_ddr[0].data(), l0_w_ddr[1].data(), l0_w_ddr[2].data(), l0_w_ddr[3].data(), l0_w_ddr[4].data(),
            l0_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
            l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
            -1, 0, TB_KV_CAP, LAYER_OP_RESET, 0
        );
        std::vector<float> seq4_l0_out(4 * HIDDEN_SIZE, 0.0f);
        std::vector<float> seq4_l2_out(4 * HIDDEN_SIZE, 0.0f);
        for (int b = 0; b < 4; ++b) {
            lfm2_layer_top(
                batch4_x_fp32.data() + b * HIDDEN_SIZE, out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
                l0_w_ddr[0].data(), l0_w_ddr[1].data(), l0_w_ddr[2].data(), l0_w_ddr[3].data(), l0_w_ddr[4].data(),
                l0_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
                l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
                0, b, TB_KV_CAP, LAYER_OP_DECODE, FLAG_SINGLE_ZERO_BASE
            );
            std::copy(out_buf.begin(), out_buf.begin() + HIDDEN_SIZE, seq4_l0_out.begin() + b * HIDDEN_SIZE);

            lfm2_layer_top(
                batch4_x_fp32.data() + b * HIDDEN_SIZE, out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
                l2_w_ddr[0].data(), l2_w_ddr[1].data(), l2_w_ddr[2].data(), l2_w_ddr[3].data(), l2_w_ddr[4].data(),
                l2_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
                l2_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
                2, b, TB_KV_CAP, LAYER_OP_DECODE, FLAG_SINGLE_ZERO_BASE
            );
            std::copy(out_buf.begin(), out_buf.begin() + HIDDEN_SIZE, seq4_l2_out.begin() + b * HIDDEN_SIZE);
        }

        // 3B. Run 1 single Batched Prefill (`batch_tokens = 4`) call on Layer 0 & Layer 2
        lfm2_layer_top(
            batch4_x_fp32.data(), out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
            l0_w_ddr[0].data(), l0_w_ddr[1].data(), l0_w_ddr[2].data(), l0_w_ddr[3].data(), l0_w_ddr[4].data(),
            l0_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
            l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
            -1, 0, TB_KV_CAP, LAYER_OP_RESET, 0
        );
        constexpr int FLAGS_BATCH4 = FLAG_SINGLE_ZERO_BASE | (3 << FLAG_BATCH_SHIFT);
        std::fill(out_buf.begin(), out_buf.begin() + 4 * HIDDEN_SIZE, 0.0f);
        lfm2_layer_top(
            batch4_x_fp32.data(), out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
            l0_w_ddr[0].data(), l0_w_ddr[1].data(), l0_w_ddr[2].data(), l0_w_ddr[3].data(), l0_w_ddr[4].data(),
            l0_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
            l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
            0, 0, TB_KV_CAP, LAYER_OP_DECODE, FLAGS_BATCH4
        );
        const std::vector<float> bat4_l0_out(out_buf.begin(), out_buf.begin() + 4 * HIDDEN_SIZE);

        std::fill(out_buf.begin(), out_buf.begin() + 4 * HIDDEN_SIZE, 0.0f);
        lfm2_layer_top(
            batch4_x_fp32.data(), out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
            l2_w_ddr[0].data(), l2_w_ddr[1].data(), l2_w_ddr[2].data(), l2_w_ddr[3].data(), l2_w_ddr[4].data(),
            l2_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
            l2_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
            2, 0, TB_KV_CAP, LAYER_OP_DECODE, FLAGS_BATCH4
        );
        const std::vector<float> bat4_l2_out(out_buf.begin(), out_buf.begin() + 4 * HIDDEN_SIZE);

        const auto m_bat4_l0 = evaluate_accuracy("BatchPrefill4.Layer0 (ShortConv)", bat4_l0_out, seq4_l0_out, 0.999999, 1e-8);
        const auto m_bat4_l2 = evaluate_accuracy("BatchPrefill4.Layer2 (GQA Attn)", bat4_l2_out, seq4_l2_out, 0.999999, 1e-8);
        print_row(m_bat4_l0);
        print_row(m_bat4_l2);
        all_metrics.push_back(m_bat4_l0);
        all_metrics.push_back(m_bat4_l2);

        // 3C. Verify Batch=2 Speculative Draft Rejection + Zero-Cycle ShortConv State Rollback (`FLAG_SPEC_ROLLBACK_1`)
        //   - Reference: Reset -> Token 0 (Batch=1) -> Token 2 (Batch=1)
        //   - Speculative: Reset -> [Token 0, Rejected Draft Token 1] (Batch=2) -> Token 2 (Batch=1 + FLAG_SPEC_ROLLBACK_1)
        lfm2_layer_top(
            batch4_x_fp32.data(), out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
            l0_w_ddr[0].data(), l0_w_ddr[1].data(), l0_w_ddr[2].data(), l0_w_ddr[3].data(), l0_w_ddr[4].data(),
            l0_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
            l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
            -1, 0, TB_KV_CAP, LAYER_OP_RESET, 0
        );
        lfm2_layer_top(
            batch4_x_fp32.data(), out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
            l0_w_ddr[0].data(), l0_w_ddr[1].data(), l0_w_ddr[2].data(), l0_w_ddr[3].data(), l0_w_ddr[4].data(),
            l0_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
            l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
            0, 0, TB_KV_CAP, LAYER_OP_DECODE, FLAG_SINGLE_ZERO_BASE
        );
        std::fill(out_buf.begin(), out_buf.begin() + HIDDEN_SIZE, 0.0f);
        lfm2_layer_top(
            batch4_x_fp32.data() + 2 * HIDDEN_SIZE, out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
            l0_w_ddr[0].data(), l0_w_ddr[1].data(), l0_w_ddr[2].data(), l0_w_ddr[3].data(), l0_w_ddr[4].data(),
            l0_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
            l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
            0, 1, TB_KV_CAP, LAYER_OP_DECODE, FLAG_SINGLE_ZERO_BASE
        );
        const std::vector<float> ref_rb_l0_out(out_buf.begin(), out_buf.begin() + HIDDEN_SIZE);

        lfm2_layer_top(
            batch4_x_fp32.data(), out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
            l0_w_ddr[0].data(), l0_w_ddr[1].data(), l0_w_ddr[2].data(), l0_w_ddr[3].data(), l0_w_ddr[4].data(),
            l0_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
            l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
            -1, 0, TB_KV_CAP, LAYER_OP_RESET, 0
        );
        constexpr int FLAGS_SPEC_BATCH2 = FLAG_SINGLE_ZERO_BASE | (1 << FLAG_BATCH_SHIFT);
        lfm2_layer_top(
            batch4_x_fp32.data(), out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
            l0_w_ddr[0].data(), l0_w_ddr[1].data(), l0_w_ddr[2].data(), l0_w_ddr[3].data(), l0_w_ddr[4].data(),
            l0_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
            l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
            0, 0, TB_KV_CAP, LAYER_OP_DECODE, FLAGS_SPEC_BATCH2
        );
        std::fill(out_buf.begin(), out_buf.begin() + HIDDEN_SIZE, 0.0f);
        lfm2_layer_top(
            batch4_x_fp32.data() + 2 * HIDDEN_SIZE, out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
            l0_w_ddr[0].data(), l0_w_ddr[1].data(), l0_w_ddr[2].data(), l0_w_ddr[3].data(), l0_w_ddr[4].data(),
            l0_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
            l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
            0, 1, TB_KV_CAP, LAYER_OP_DECODE, FLAG_SINGLE_ZERO_BASE | FLAG_SPEC_ROLLBACK_1
        );
        const std::vector<float> actual_rb_l0_out(out_buf.begin(), out_buf.begin() + HIDDEN_SIZE);
        const auto m_rb_l0 = evaluate_accuracy("SpecBatch2.Rollback_L0 (ShortConv)", actual_rb_l0_out, ref_rb_l0_out, 0.999999, 1e-8);
        print_row(m_rb_l0);
        all_metrics.push_back(m_rb_l0);

        // ====================================================================
        // TEST 4: Long-Context Online Softmax (`pos_id = 145`) & 8-Ch W4 LM-Head
        // ====================================================================
        print_section_header("Branch 4: Long-Context Online Softmax (`pos_id = 145`) & 8-Ch W4 Hardware LM-Head");

        constexpr int LONG_POS = 145;
        constexpr int LONG_LEN = LONG_POS + 1;
        std::vector<float> syn_k_fp32(NUM_KV_HEADS * LONG_POS * HEAD_DIM);
        std::vector<float> syn_v_fp32(NUM_KV_HEADS * LONG_POS * HEAD_DIM);
        for (size_t i = 0; i < syn_k_fp32.size(); ++i) {
            syn_k_fp32[i] = 1.8f * std::sin(0.017f * static_cast<float>(i) + 0.3f);
            syn_v_fp32[i] = 1.5f * std::cos(0.013f * static_cast<float>(i) - 0.2f);
        }
        pack_kv_cache_to_ddr(syn_k_fp32, syn_v_fp32, LONG_POS, state_io_ddr);
        gqa_kv_cache_manage(1, LAYER_OP_LOAD, LONG_POS, TB_KV_CAP, k_cache_ddr.data(), v_cache_ddr.data(), kv_scale_ddr.data(), state_io_ddr.data());

        std::vector<act_t> syn_q_hw(HIDDEN_SIZE), syn_k_cur_hw(HIDDEN_SIZE, act_t(0)), syn_v_cur_hw(HIDDEN_SIZE, act_t(0));
        for (int i = 0; i < HIDDEN_SIZE; ++i) {
            syn_q_hw[i] = static_cast<act_t>(1.4f * std::cos(0.023f * static_cast<float>(i)));
        }
        for (int i = 0; i < KV_DIM; ++i) {
            syn_k_cur_hw[i] = static_cast<act_t>(1.6f * std::sin(0.031f * static_cast<float>(i)));
            syn_v_cur_hw[i] = static_cast<act_t>(1.2f * std::cos(0.029f * static_cast<float>(i)));
        }

        std::vector<act_t> long_attn_hw(HIDDEN_SIZE, act_t(0));
        gqa_kv_online_attention(
            syn_q_hw.data(), syn_k_cur_hw.data(), syn_v_cur_hw.data(),
            k_cache_ddr.data(), v_cache_ddr.data(), kv_scale_ddr.data(),
            long_attn_hw.data(), 1, LONG_POS, TB_KV_CAP
        );

        std::vector<ap_uint<64>> dump_long(2 * NUM_KV_HEADS * LONG_LEN * 9, ap_uint<64>(0));
        gqa_kv_cache_manage(1, LAYER_OP_DUMP, LONG_LEN, TB_KV_CAP, k_cache_ddr.data(), v_cache_ddr.data(), kv_scale_ddr.data(), dump_long.data());
        std::vector<float> deq_k_long, deq_v_long;
        unpack_kv_cache_from_ddr(dump_long, LONG_LEN, deq_k_long, deq_v_long);

        std::vector<float> ref_long_attn(HIDDEN_SIZE, 0.0f);
        for (int qh = 0; qh < NUM_Q_HEADS; ++qh) {
            const int kh = qh / 2;
            std::vector<double> scores(LONG_LEN, 0.0);
            double m_val = -1e30;
            for (int t = 0; t < LONG_LEN; ++t) {
                double dot = 0.0;
                for (int d = 0; d < HEAD_DIM; ++d) {
                    dot += static_cast<double>(syn_q_hw[qh * HEAD_DIM + d]) *
                           static_cast<double>(deq_k_long[(kh * LONG_LEN + t) * HEAD_DIM + d]);
                }
                scores[t] = dot * 0.125;
                if (scores[t] > m_val) m_val = scores[t];
            }
            double sum_e = 0.0;
            std::vector<double> probs(LONG_LEN, 0.0);
            for (int t = 0; t < LONG_LEN; ++t) {
                probs[t] = std::exp(scores[t] - m_val);
                sum_e += probs[t];
            }
            for (int d = 0; d < HEAD_DIM; ++d) {
                double acc = 0.0;
                for (int t = 0; t < LONG_LEN; ++t) {
                    acc += (probs[t] / sum_e) * static_cast<double>(deq_v_long[(kh * LONG_LEN + t) * HEAD_DIM + d]);
                }
                ref_long_attn[qh * HEAD_DIM + d] = static_cast<float>(acc);
            }
        }
        const auto m_long_attn = evaluate_accuracy(
            "OnlineSoftmax_3Blk [pos=145, 16x64]",
            from_hw_vec(long_attn_hw.data(), HIDDEN_SIZE),
            ref_long_attn
        );
        print_row(m_long_attn);
        all_metrics.push_back(m_long_attn);

        // Hardware `LAYER_OP_LM_HEAD` (2 Chunks = 8192 Vocab in W4 + Argmax)
        constexpr int TEST_LM_CHUNKS = 2;
        constexpr int TEST_VOCAB = TEST_LM_CHUNKS * LM_HEAD_CHUNK_VOCAB;  // 8,192
        std::vector<float> lm_w_fp32(static_cast<size_t>(TEST_VOCAB) * HIDDEN_SIZE);
        uint32_t rng = 0x9E3779B9u;
        for (size_t i = 0; i < lm_w_fp32.size(); ++i) {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            lm_w_fp32[i] = (static_cast<float>(static_cast<int32_t>(rng)) * (1.0f / 2147483648.0f)) * 0.08f;
        }
        std::vector<uint8_t> lm_idx4;
        std::vector<scale_t> lm_ws;
        quantize_weight_w4_sym15(lm_w_fp32, TEST_VOCAB, HIDDEN_SIZE, lm_idx4, lm_ws);

        std::vector<w256_t> lm_w_ddr[8];
        for (int c = 0; c < 8; ++c) lm_w_ddr[c].assign(81920, w256_t(0));
        std::vector<float> lm_param_ddr(81920, 0.0f);
        append_floats(lm_param_ddr, 0, l2_op_norm_w);  // final_norm_w at offset 0

        for (int blk = 0; blk < TEST_LM_CHUNKS; ++blk) {
            std::vector<uint8_t> blk_idx4(
                lm_idx4.begin() + static_cast<size_t>(blk) * LM_HEAD_CHUNK_VOCAB * HIDDEN_SIZE,
                lm_idx4.begin() + static_cast<size_t>(blk + 1) * LM_HEAD_CHUNK_VOCAB * HIDDEN_SIZE
            );
            std::vector<w256_t> blk_8ch[8];
            split_pack_w4_8ch(blk_idx4, LM_HEAD_CHUNK_VOCAB, HIDDEN_SIZE, blk_8ch);
            append_w256_8ch(lm_w_ddr, static_cast<uint32_t>(blk) * LM_HEAD_CHUNK_W_CH, blk_8ch);
        }
        std::vector<w512_t> lm_pl_w5 = pack_pl_w512(lm_w_ddr);
        append_floats(lm_param_ddr, HIDDEN_SIZE, lm_ws);
        const std::vector<w128_t> lm_param_w128 = floats_to_w128(lm_param_ddr);

        std::fill(out_buf.begin(), out_buf.begin() + TEST_VOCAB, 0.0f);
        const int hw_argmax_full = lfm2_layer_top(
            l2_out_fp32.data(), out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
            lm_w_ddr[0].data(), lm_w_ddr[1].data(), lm_w_ddr[2].data(), lm_w_ddr[3].data(), lm_w_ddr[4].data(),
            lm_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
            lm_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
            0, TEST_LM_CHUNKS, TB_KV_CAP, LAYER_OP_LM_HEAD,
            FLAG_SINGLE_ZERO_BASE | FLAG_RETURN_FULL_LOGITS
        );

        std::vector<float> greedy_out_buf(VOCAB_SIZE, 0.0f);
        const int hw_argmax_greedy = lfm2_layer_top(
            l2_out_fp32.data(), greedy_out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
            lm_w_ddr[0].data(), lm_w_ddr[1].data(), lm_w_ddr[2].data(), lm_w_ddr[3].data(), lm_w_ddr[4].data(),
            lm_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
            lm_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
            0, TEST_LM_CHUNKS, TB_KV_CAP, LAYER_OP_LM_HEAD,
            FLAG_SINGLE_ZERO_BASE
        );

        // Compute FP32 reference Final RMSNorm + LM-Head
        double sq_sum = 0.0;
        for (int i = 0; i < HIDDEN_SIZE; ++i) sq_sum += static_cast<double>(l2_out_fp32[i]) * l2_out_fp32[i];
        const float inv_rms = static_cast<float>(1.0 / std::sqrt(sq_sum / HIDDEN_SIZE + DEFAULT_NORM_EPS));
        std::vector<float> h_norm(HIDDEN_SIZE);
        for (int i = 0; i < HIDDEN_SIZE; ++i) h_norm[i] = l2_out_fp32[i] * inv_rms * l2_op_norm_w[i];

        std::vector<float> ref_logits(TEST_VOCAB, 0.0f);
        int ref_argmax = 0;
        for (int v = 0; v < TEST_VOCAB; ++v) {
            double dot = 0.0;
            const float* row = lm_w_fp32.data() + static_cast<size_t>(v) * HIDDEN_SIZE;
            for (int i = 0; i < HIDDEN_SIZE; ++i) dot += static_cast<double>(row[i]) * h_norm[i];
            ref_logits[v] = static_cast<float>(dot);
            if (v == 0 || ref_logits[v] > ref_logits[ref_argmax]) ref_argmax = v;
        }

        const auto m_lm_head = evaluate_accuracy(
            "HW_LM_Head_8Ch_W4 [8192x1024]",
            std::vector<float>(out_buf.begin(), out_buf.begin() + TEST_VOCAB),
            ref_logits
        );
        print_row(m_lm_head);
        all_metrics.push_back(m_lm_head);

        std::cout << "  -> Hardware Argmax Token ID: greedy=" << hw_argmax_greedy
                  << ", full=" << hw_argmax_full << ", FP32_ref=" << ref_argmax << "\n";
        if (hw_argmax_greedy != hw_argmax_full || hw_argmax_greedy != ref_argmax) {
            std::cerr << "[CSIM FAIL] Hardware Argmax mismatch!\n";
            return 1;
        }

        // Verify `FLAG_SPEC_VERIFY` Batch=2 Dual-Token LM-Head + Argmax (`[l2_out_fp32, l0_out_fp32]`)
        const int hw_argmax_tok1_ref = lfm2_layer_top(
            l0_out_fp32.data(), greedy_out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
            lm_w_ddr[0].data(), lm_w_ddr[1].data(), lm_w_ddr[2].data(), lm_w_ddr[3].data(), lm_w_ddr[4].data(),
            lm_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
            lm_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
            0, TEST_LM_CHUNKS, TB_KV_CAP, LAYER_OP_LM_HEAD,
            FLAG_SINGLE_ZERO_BASE
        );
        std::vector<float> spec2_lm_in(2 * HIDDEN_SIZE);
        std::copy(l2_out_fp32.begin(), l2_out_fp32.end(), spec2_lm_in.begin());
        std::copy(l0_out_fp32.begin(), l0_out_fp32.end(), spec2_lm_in.begin() + HIDDEN_SIZE);
        std::fill(greedy_out_buf.begin(), greedy_out_buf.begin() + 16, 0.0f);
        const int hw_spec2_ret = lfm2_layer_top(
            spec2_lm_in.data(), greedy_out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
            lm_w_ddr[0].data(), lm_w_ddr[1].data(), lm_w_ddr[2].data(), lm_w_ddr[3].data(), lm_w_ddr[4].data(),
            lm_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
            lm_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
            0, TEST_LM_CHUNKS, TB_KV_CAP, LAYER_OP_LM_HEAD,
            FLAG_SINGLE_ZERO_BASE | FLAG_SPEC_VERIFY | (1 << FLAG_BATCH_SHIFT)
        );
        const int hw_spec2_id0 = static_cast<int>(greedy_out_buf[MAX_PREFILL_BATCH + 0]);
        const int hw_spec2_id1 = static_cast<int>(greedy_out_buf[MAX_PREFILL_BATCH + 1]);
        std::cout << "  -> SpecBatch2 Dual Argmax IDs: [" << hw_spec2_id0 << ", " << hw_spec2_id1
                  << "] vs Sequential Ref [" << hw_argmax_greedy << ", " << hw_argmax_tok1_ref << "]\n";
        if (hw_spec2_ret != hw_argmax_greedy || hw_spec2_id0 != hw_argmax_greedy || hw_spec2_id1 != hw_argmax_tok1_ref) {
            std::cerr << "[CSIM FAIL] SpecBatch2 Dual Argmax mismatch!\n";
            return 1;
        }

        // Verify `FLAG_SPEC_VERIFY` Batch=4 Quad-Token In-Place 16-Logit/Cycle Argmax!
        const int hw_argmax_tok2_ref = lfm2_layer_top(
            batch4_x_fp32.data(), greedy_out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
            lm_w_ddr[0].data(), lm_w_ddr[1].data(), lm_w_ddr[2].data(), lm_w_ddr[3].data(), lm_w_ddr[4].data(),
            lm_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
            lm_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
            0, TEST_LM_CHUNKS, TB_KV_CAP, LAYER_OP_LM_HEAD,
            FLAG_SINGLE_ZERO_BASE
        );
        const int hw_argmax_tok3_ref = lfm2_layer_top(
            batch4_x_fp32.data() + HIDDEN_SIZE, greedy_out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
            lm_w_ddr[0].data(), lm_w_ddr[1].data(), lm_w_ddr[2].data(), lm_w_ddr[3].data(), lm_w_ddr[4].data(),
            lm_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
            lm_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
            0, TEST_LM_CHUNKS, TB_KV_CAP, LAYER_OP_LM_HEAD,
            FLAG_SINGLE_ZERO_BASE
        );
        std::vector<float> spec4_lm_in(4 * HIDDEN_SIZE);
        std::copy(l2_out_fp32.begin(), l2_out_fp32.end(), spec4_lm_in.begin());
        std::copy(l0_out_fp32.begin(), l0_out_fp32.end(), spec4_lm_in.begin() + HIDDEN_SIZE);
        std::copy(batch4_x_fp32.begin(), batch4_x_fp32.begin() + 2 * HIDDEN_SIZE, spec4_lm_in.begin() + 2 * HIDDEN_SIZE);
        std::fill(greedy_out_buf.begin(), greedy_out_buf.begin() + 16, 0.0f);
        const int hw_spec4_ret = lfm2_layer_top(
            spec4_lm_in.data(), greedy_out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
            lm_w_ddr[0].data(), lm_w_ddr[1].data(), lm_w_ddr[2].data(), lm_w_ddr[3].data(), lm_w_ddr[4].data(),
            lm_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
            lm_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
            0, TEST_LM_CHUNKS, TB_KV_CAP, LAYER_OP_LM_HEAD,
            FLAG_SINGLE_ZERO_BASE | FLAG_SPEC_VERIFY | (3 << FLAG_BATCH_SHIFT)
        );
        const int hw_spec4_id0 = static_cast<int>(greedy_out_buf[MAX_PREFILL_BATCH + 0]);
        const int hw_spec4_id1 = static_cast<int>(greedy_out_buf[MAX_PREFILL_BATCH + 1]);
        const int hw_spec4_id2 = static_cast<int>(greedy_out_buf[MAX_PREFILL_BATCH + 2]);
        const int hw_spec4_id3 = static_cast<int>(greedy_out_buf[MAX_PREFILL_BATCH + 3]);
        std::cout << "  -> SpecBatch4 Quad Argmax IDs: [" << hw_spec4_id0 << ", " << hw_spec4_id1
                  << ", " << hw_spec4_id2 << ", " << hw_spec4_id3 << "] vs Sequential Ref ["
                  << hw_argmax_greedy << ", " << hw_argmax_tok1_ref << ", "
                  << hw_argmax_tok2_ref << ", " << hw_argmax_tok3_ref << "]\n";
        if (hw_spec4_ret != hw_argmax_greedy || hw_spec4_id0 != hw_argmax_greedy ||
            hw_spec4_id1 != hw_argmax_tok1_ref || hw_spec4_id2 != hw_argmax_tok2_ref ||
            hw_spec4_id3 != hw_argmax_tok3_ref) {
            std::cerr << "[CSIM FAIL] SpecBatch4 Quad Argmax mismatch!\n";
            return 1;
        }

        // ====================================================================
        // TEST 5: Universal LFM-NPU `LAYER_OP_LOAD_PROG` + LFM3-VL-2B Verification
        //   - Layer 0: D=2048, FFN=7680, K=7 ShortConv + Sandwich RMSNorm
        //   - Layer 2: D=2048, FFN=7680, 16Q/4KV d=128 Full GQA + Partial RoPE 0.5
        //              + Per-Head Sigmoid Gate (`gate_proj`) + Sandwich RMSNorm
        //   - Layer 4: D=2048, FFN=7680, 16Q/4KV d=128 Sliding Window Attention
        //              (W=256 at pos_id=299, Full RoPE 1.0 @ theta=1e4)
        // ====================================================================
        const std::string lfm3_dir = gdir + "/lfm3_vl_2b";
        if (file_exists(lfm3_dir + "/layer0_input.bin")) {
            print_section_header("Branch 5: Universal LFM-NPU (`LAYER_OP_LOAD_PROG`) -> LFM3-VL-2B (K=7 Conv, d=128 GQA, SWA W=256)");
            auto g3path = [&](const std::string& fname) { return lfm3_dir + "/" + fname; };

            constexpr int H3 = 2048;
            constexpr int F3 = 7680;
            constexpr int K3 = 7;
            constexpr int TAPS3 = 6;
            constexpr int D3 = 128;
            constexpr int KVH3 = 4;
            constexpr int SWA_WIN3 = 256;
            constexpr int LFM3_KV_CAP = 512;

            // Load programmable micro-instruction table for LFM3-VL-2B via `LAYER_OP_LOAD_PROG = 7`
            NpuProgHeader hdr3 = {
                5,          // num_layers (test layers 0..4)
                25,         // lm_head_num_chunks (25 * 5120 = 128,000)
                5120,       // lm_head_chunk_vocab = 5120
                SWA_WIN3,   // sliding_window = 256
                H3,         // model_hidden_dim = 2048
                0u,
                0u
            };
            NpuLayerDesc desc3[5];
            const uint8_t sc_flags3  = DESC_FLAG_W4_FFN | DESC_FLAG_SANDWICH_NORM;
            const uint8_t gqa_flags3 = DESC_FLAG_W4_FFN | DESC_FLAG_SANDWICH_NORM | DESC_FLAG_ATTN_GATE;
            desc3[0] = {NPU_LAYER_SHORT_CONV, ROPE_MODE_LFM2_64,       sc_flags3,  0, K3, 8,    H3, F3, 0u, 0u};
            desc3[1] = {NPU_LAYER_SHORT_CONV, ROPE_MODE_LFM2_64,       sc_flags3,  1, K3, 8,    H3, F3, 0u, 0u};
            desc3[2] = {NPU_LAYER_FULL_GQA,   ROPE_MODE_LFM3_FULL_128, gqa_flags3, 0, K3, KVH3, H3, F3, 0u, 0u};
            desc3[3] = {NPU_LAYER_SHORT_CONV, ROPE_MODE_LFM2_64,       sc_flags3,  2, K3, 8,    H3, F3, 0u, 0u};
            desc3[4] = {NPU_LAYER_SWA_GQA,    ROPE_MODE_LFM3_SWA_128,  gqa_flags3, 1, K3, KVH3, H3, F3, 0u, 0u};

            std::fill(state_io_ddr.begin(), state_io_ddr.begin() + 32, ap_uint<64>(0));
            pack_prog_header(hdr3, state_io_ddr[0], state_io_ddr[1]);
            for (int i = 0; i < 5; ++i) {
                pack_layer_desc(desc3[i], state_io_ddr[2 + 2 * i + 0], state_io_ddr[2 + 2 * i + 1]);
            }
            const int loaded_layers = lfm2_layer_top(
                l0_x_fp32.data(), out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
                l0_w_ddr[0].data(), l0_w_ddr[1].data(), l0_w_ddr[2].data(), l0_w_ddr[3].data(), l0_w_ddr[4].data(),
                l0_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
                l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
                0, 0, LFM3_KV_CAP, LAYER_OP_LOAD_PROG, 0
            );
            if (loaded_layers != 5) {
                throw std::runtime_error("LAYER_OP_LOAD_PROG failed to load 5 LFM3 descriptors!");
            }

            // ----------------------------------------------------------------
            // 5A. LFM3-VL-2B Layer 0 (ShortConv K=7, D=2048, FFN=7680, Sandwich Norm)
            // ----------------------------------------------------------------
            const auto l3_l0_x = load_bin<float>(g3path("layer0_input.bin"), H3);
            const auto l3_l0_st_in = load_bin<float>(g3path("layer0_conv_state_6tap_in.bin"), TAPS3 * H3);
            const auto l3_l0_st_ref = load_bin<float>(g3path("layer0_conv_state_6tap_out.bin"), TAPS3 * H3);
            const auto l3_l0_out_ref = load_bin<float>(g3path("layer0_output.bin"), H3);

            std::vector<w8_t> l3_in_wq, l3_out_wq;
            std::vector<uint8_t> l3_w1_idx4, l3_w3_idx4, l3_w2_idx4;
            std::vector<scale_t> l3_in_ws, l3_out_ws, l3_w1_ws, l3_w3_ws, l3_w2_ws;
            quantize_weight_w8_per_channel(load_bin<float>(g3path("layer0_conv_in_proj_weight.bin"), (3 * H3) * H3), 3 * H3, H3, l3_in_wq, l3_in_ws);
            quantize_weight_w8_per_channel(load_bin<float>(g3path("layer0_conv_out_proj_weight.bin"), H3 * H3), H3, H3, l3_out_wq, l3_out_ws);
            quantize_weight_w4_sym15(load_bin<float>(g3path("layer0_feed_forward_w1_weight.bin"), F3 * H3), F3, H3, l3_w1_idx4, l3_w1_ws);
            quantize_weight_w4_sym15(load_bin<float>(g3path("layer0_feed_forward_w3_weight.bin"), F3 * H3), F3, H3, l3_w3_idx4, l3_w3_ws);
            quantize_weight_w4_sym15(load_bin<float>(g3path("layer0_feed_forward_w2_weight.bin"), H3 * F3), H3, F3, l3_w2_idx4, l3_w2_ws);

            std::vector<w256_t> l3_in_8ch[8], l3_out_8ch[8], l3_w1_8ch[8], l3_w3_8ch[8], l3_w2_8ch[8];
            split_pack_w8_8ch(l3_in_wq, 3 * H3, H3, l3_in_8ch);
            split_pack_w8_8ch(l3_out_wq, H3, H3, l3_out_8ch);
            split_pack_w4_8ch(l3_w1_idx4, F3, H3, l3_w1_8ch);
            split_pack_w4_8ch(l3_w3_idx4, F3, H3, l3_w3_8ch);
            split_pack_w4_8ch(l3_w2_idx4, H3, F3, l3_w2_8ch);

            std::vector<w256_t> l3_l0_w_ddr[8];
            for (int c = 0; c < 8; ++c) l3_l0_w_ddr[c].assign(163840, w256_t(0));
            append_w256_8ch(l3_l0_w_ddr, 0u, l3_in_8ch);
            append_w256_8ch(l3_l0_w_ddr, 49152u, l3_out_8ch);
            append_w256_8ch(l3_l0_w_ddr, 65536u, l3_w1_8ch);
            append_w256_8ch(l3_l0_w_ddr, 96256u, l3_w3_8ch);
            append_w256_8ch(l3_l0_w_ddr, 126976u, l3_w2_8ch);
            std::vector<w512_t> l3_l0_pl_w5 = pack_pl_w512(l3_l0_w_ddr);

            std::vector<float> l3_l0_param(65536, 0.0f);
            append_floats(l3_l0_param, 0u,     load_bin<float>(g3path("layer0_operator_norm_weight.bin"), H3));
            append_floats(l3_l0_param, 2048u,  load_bin<float>(g3path("layer0_ffn_norm_weight.bin"), H3));
            append_floats(l3_l0_param, 4096u,  l3_in_ws);
            append_floats(l3_l0_param, 10240u, load_bin<float>(g3path("layer0_conv_conv_weight.bin"), H3 * K3));
            append_floats(l3_l0_param, 24576u, l3_out_ws);
            append_floats(l3_l0_param, 26624u, l3_w1_ws);
            append_floats(l3_l0_param, 34304u, l3_w3_ws);
            append_floats(l3_l0_param, 41984u, l3_w2_ws);
            append_floats(l3_l0_param, 44032u, load_bin<float>(g3path("layer0_post_operator_norm_weight.bin"), H3));
            append_floats(l3_l0_param, 46080u, load_bin<float>(g3path("layer0_post_ffn_norm_weight.bin"), H3));
            const std::vector<w128_t> l3_l0_param_w128 = floats_to_w128(l3_l0_param);

            // Pack 6-tap state [6, 2048] into `state_io_ddr[0..4095]`
            for (int d = 0; d < H3; ++d) {
                ap_uint<64> r0 = 0, r1 = 0;
                for (int t = 0; t < 4; ++t) {
                    const conv_state_t cv = static_cast<conv_state_t>(l3_l0_st_in[t * H3 + d]);
                    r0.range(t * 16 + 15, t * 16) = cv.range(15, 0);
                }
                for (int t = 0; t < 2; ++t) {
                    const conv_state_t cv = static_cast<conv_state_t>(l3_l0_st_in[(4 + t) * H3 + d]);
                    r1.range(t * 16 + 15, t * 16) = cv.range(15, 0);
                }
                state_io_ddr[2 * d + 0] = r0;
                state_io_ddr[2 * d + 1] = r1;
            }
            lfm2_layer_top(
                l3_l0_x.data(), out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
                l3_l0_w_ddr[0].data(), l3_l0_w_ddr[1].data(), l3_l0_w_ddr[2].data(), l3_l0_w_ddr[3].data(), l3_l0_w_ddr[4].data(),
                l3_l0_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
                l3_l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
                0, 6, LFM3_KV_CAP, LAYER_OP_LOAD, FLAG_SINGLE_ZERO_BASE
            );
            std::fill(out_buf.begin(), out_buf.begin() + H3, 0.0f);
            lfm2_layer_top(
                l3_l0_x.data(), out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
                l3_l0_w_ddr[0].data(), l3_l0_w_ddr[1].data(), l3_l0_w_ddr[2].data(), l3_l0_w_ddr[3].data(), l3_l0_w_ddr[4].data(),
                l3_l0_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
                l3_l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
                0, 6, LFM3_KV_CAP, LAYER_OP_DECODE, FLAG_SINGLE_ZERO_BASE
            );
            const std::vector<float> l3_l0_out_actual(out_buf.begin(), out_buf.begin() + H3);

            std::fill(state_io_ddr.begin(), state_io_ddr.begin() + 2 * H3, ap_uint<64>(0));
            lfm2_layer_top(
                l3_l0_x.data(), out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
                l3_l0_w_ddr[0].data(), l3_l0_w_ddr[1].data(), l3_l0_w_ddr[2].data(), l3_l0_w_ddr[3].data(), l3_l0_w_ddr[4].data(),
                l3_l0_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
                l3_l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
                0, 6, LFM3_KV_CAP, LAYER_OP_DUMP, FLAG_SINGLE_ZERO_BASE
            );
            std::vector<float> l3_l0_st_out(TAPS3 * H3, 0.0f);
            for (int d = 0; d < H3; ++d) {
                const ap_uint<64> r0 = state_io_ddr[2 * d + 0];
                const ap_uint<64> r1 = state_io_ddr[2 * d + 1];
                for (int t = 0; t < 4; ++t) {
                    conv_state_t cv;
                    cv.range(15, 0) = r0.range(t * 16 + 15, t * 16);
                    l3_l0_st_out[t * H3 + d] = static_cast<float>(cv);
                }
                for (int t = 0; t < 2; ++t) {
                    conv_state_t cv;
                    cv.range(15, 0) = r1.range(t * 16 + 15, t * 16);
                    l3_l0_st_out[(4 + t) * H3 + d] = static_cast<float>(cv);
                }
            }
            const auto m_l3_l0_st  = evaluate_accuracy("LFM3.L0_State_6Tap [6,2048]", l3_l0_st_out, l3_l0_st_ref, 0.99, 5e-3);
            const auto m_l3_l0_out = evaluate_accuracy("LFM3.L0_ShortConv_K7 [2048]", l3_l0_out_actual, l3_l0_out_ref, 0.99, 5e-3);
            print_row(m_l3_l0_st);
            print_row(m_l3_l0_out);
            all_metrics.push_back(m_l3_l0_st);
            all_metrics.push_back(m_l3_l0_out);

            // 5A-2. Bit-Exact Verification of LFM3 K=7 3-Tap URAM Rollback (`Batch=4` -> `ROLLBACK_3` and `ROLLBACK_2`)!
            {
                std::vector<float> l3_spec_x(5 * H3);
                for (int t = 0; t < 5; ++t) {
                    for (int i = 0; i < H3; ++i) {
                        l3_spec_x[t * H3 + i] = l3_l0_x[(i + t * 23) & (H3 - 1)] * (0.80f + 0.08f * static_cast<float>(t));
                    }
                }
                auto reset_and_preload_l3 = [&]() {
                    for (int d = 0; d < H3; ++d) {
                        ap_uint<64> r0 = 0, r1 = 0;
                        for (int t = 0; t < 4; ++t) {
                            const conv_state_t cv = static_cast<conv_state_t>(l3_l0_st_in[t * H3 + d]);
                            r0.range(t * 16 + 15, t * 16) = cv.range(15, 0);
                        }
                        for (int t = 0; t < 2; ++t) {
                            const conv_state_t cv = static_cast<conv_state_t>(l3_l0_st_in[(4 + t) * H3 + d]);
                            r1.range(t * 16 + 15, t * 16) = cv.range(15, 0);
                        }
                        state_io_ddr[2 * d + 0] = r0;
                        state_io_ddr[2 * d + 1] = r1;
                    }
                    lfm2_layer_top(
                        l3_spec_x.data(), out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
                        l3_l0_w_ddr[0].data(), l3_l0_w_ddr[1].data(), l3_l0_w_ddr[2].data(), l3_l0_w_ddr[3].data(), l3_l0_w_ddr[4].data(),
                        l3_l0_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
                        l3_l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
                        0, 6, LFM3_KV_CAP, LAYER_OP_LOAD, FLAG_SINGLE_ZERO_BASE
                    );
                };

                // Case 1: All 3 drafts rejected (`FLAG_SPEC_ROLLBACK_3`) vs [Tok0 -> Tok4] sequential Batch=1
                reset_and_preload_l3();
                lfm2_layer_top(
                    l3_spec_x.data(), out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
                    l3_l0_w_ddr[0].data(), l3_l0_w_ddr[1].data(), l3_l0_w_ddr[2].data(), l3_l0_w_ddr[3].data(), l3_l0_w_ddr[4].data(),
                    l3_l0_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
                    l3_l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
                    0, 6, LFM3_KV_CAP, LAYER_OP_DECODE, FLAG_SINGLE_ZERO_BASE
                );
                std::fill(out_buf.begin(), out_buf.begin() + H3, 0.0f);
                lfm2_layer_top(
                    l3_spec_x.data() + 4 * H3, out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
                    l3_l0_w_ddr[0].data(), l3_l0_w_ddr[1].data(), l3_l0_w_ddr[2].data(), l3_l0_w_ddr[3].data(), l3_l0_w_ddr[4].data(),
                    l3_l0_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
                    l3_l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
                    0, 7, LFM3_KV_CAP, LAYER_OP_DECODE, FLAG_SINGLE_ZERO_BASE
                );
                const std::vector<float> ref_rb3(out_buf.begin(), out_buf.begin() + H3);

                reset_and_preload_l3();
                lfm2_layer_top(
                    l3_spec_x.data(), out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
                    l3_l0_w_ddr[0].data(), l3_l0_w_ddr[1].data(), l3_l0_w_ddr[2].data(), l3_l0_w_ddr[3].data(), l3_l0_w_ddr[4].data(),
                    l3_l0_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
                    l3_l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
                    0, 6, LFM3_KV_CAP, LAYER_OP_DECODE, FLAG_SINGLE_ZERO_BASE | (3 << FLAG_BATCH_SHIFT)
                );
                std::fill(out_buf.begin(), out_buf.begin() + H3, 0.0f);
                lfm2_layer_top(
                    l3_spec_x.data() + 4 * H3, out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
                    l3_l0_w_ddr[0].data(), l3_l0_w_ddr[1].data(), l3_l0_w_ddr[2].data(), l3_l0_w_ddr[3].data(), l3_l0_w_ddr[4].data(),
                    l3_l0_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
                    l3_l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
                    0, 7, LFM3_KV_CAP, LAYER_OP_DECODE, FLAG_SINGLE_ZERO_BASE | FLAG_SPEC_ROLLBACK_3
                );
                const std::vector<float> act_rb3(out_buf.begin(), out_buf.begin() + H3);
                const auto m_rb3 = evaluate_accuracy("LFM3.SpecBatch4_Rollback3_K7", act_rb3, ref_rb3, 0.999999, 1e-8);
                print_row(m_rb3);
                all_metrics.push_back(m_rb3);

                // Case 2: Draft 1 accepted, Drafts 2 & 3 rejected (`FLAG_SPEC_ROLLBACK_2`) vs [Tok0 -> Tok1 -> Tok4]
                reset_and_preload_l3();
                lfm2_layer_top(
                    l3_spec_x.data(), out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
                    l3_l0_w_ddr[0].data(), l3_l0_w_ddr[1].data(), l3_l0_w_ddr[2].data(), l3_l0_w_ddr[3].data(), l3_l0_w_ddr[4].data(),
                    l3_l0_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
                    l3_l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
                    0, 6, LFM3_KV_CAP, LAYER_OP_DECODE, FLAG_SINGLE_ZERO_BASE
                );
                lfm2_layer_top(
                    l3_spec_x.data() + H3, out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
                    l3_l0_w_ddr[0].data(), l3_l0_w_ddr[1].data(), l3_l0_w_ddr[2].data(), l3_l0_w_ddr[3].data(), l3_l0_w_ddr[4].data(),
                    l3_l0_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
                    l3_l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
                    0, 7, LFM3_KV_CAP, LAYER_OP_DECODE, FLAG_SINGLE_ZERO_BASE
                );
                std::fill(out_buf.begin(), out_buf.begin() + H3, 0.0f);
                lfm2_layer_top(
                    l3_spec_x.data() + 4 * H3, out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
                    l3_l0_w_ddr[0].data(), l3_l0_w_ddr[1].data(), l3_l0_w_ddr[2].data(), l3_l0_w_ddr[3].data(), l3_l0_w_ddr[4].data(),
                    l3_l0_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
                    l3_l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
                    0, 8, LFM3_KV_CAP, LAYER_OP_DECODE, FLAG_SINGLE_ZERO_BASE
                );
                const std::vector<float> ref_rb2(out_buf.begin(), out_buf.begin() + H3);

                reset_and_preload_l3();
                lfm2_layer_top(
                    l3_spec_x.data(), out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
                    l3_l0_w_ddr[0].data(), l3_l0_w_ddr[1].data(), l3_l0_w_ddr[2].data(), l3_l0_w_ddr[3].data(), l3_l0_w_ddr[4].data(),
                    l3_l0_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
                    l3_l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
                    0, 6, LFM3_KV_CAP, LAYER_OP_DECODE, FLAG_SINGLE_ZERO_BASE | (3 << FLAG_BATCH_SHIFT)
                );
                std::fill(out_buf.begin(), out_buf.begin() + H3, 0.0f);
                lfm2_layer_top(
                    l3_spec_x.data() + 4 * H3, out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
                    l3_l0_w_ddr[0].data(), l3_l0_w_ddr[1].data(), l3_l0_w_ddr[2].data(), l3_l0_w_ddr[3].data(), l3_l0_w_ddr[4].data(),
                    l3_l0_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
                    l3_l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
                    0, 8, LFM3_KV_CAP, LAYER_OP_DECODE, FLAG_SINGLE_ZERO_BASE | FLAG_SPEC_ROLLBACK_2
                );
                const std::vector<float> act_rb2(out_buf.begin(), out_buf.begin() + H3);
                const auto m_rb2 = evaluate_accuracy("LFM3.SpecBatch4_Hit1_Rollback2_K7", act_rb2, ref_rb2, 0.999999, 1e-8);
                print_row(m_rb2);
                all_metrics.push_back(m_rb2);
            }

            // Helper lambda to pack an LFM3 Attention layer (Layer 2 or Layer 4)
            auto build_lfm3_attn_layer = [&](const std::string& prefix, std::vector<w256_t> w_ddr_out[8], std::vector<float>& p_ddr_out) {
                std::vector<w8_t> q_wq, k_wq, v_wq, o_wq, gt_wq;
                std::vector<uint8_t> w1_i4, w3_i4, w2_i4;
                std::vector<scale_t> q_ws, k_ws, v_ws, o_ws, gt_ws, w1_ws, w3_ws, w2_ws;
                quantize_weight_w8_per_channel(load_bin<float>(g3path(prefix + "_self_attn_q_proj_weight.bin"), H3 * H3), H3, H3, q_wq, q_ws);
                quantize_weight_w8_per_channel(load_bin<float>(g3path(prefix + "_self_attn_k_proj_weight.bin"), KV_DIM * H3), KV_DIM, H3, k_wq, k_ws);
                quantize_weight_w8_per_channel(load_bin<float>(g3path(prefix + "_self_attn_v_proj_weight.bin"), KV_DIM * H3), KV_DIM, H3, v_wq, v_ws);
                quantize_weight_w8_per_channel(load_bin<float>(g3path(prefix + "_self_attn_o_proj_weight.bin"), H3 * H3), H3, H3, o_wq, o_ws);
                quantize_weight_w8_per_channel(load_bin<float>(g3path(prefix + "_self_attn_gate_proj_weight.bin"), NUM_Q_HEADS * H3), NUM_Q_HEADS, H3, gt_wq, gt_ws);
                quantize_weight_w4_sym15(load_bin<float>(g3path(prefix + "_feed_forward_w1_weight.bin"), F3 * H3), F3, H3, w1_i4, w1_ws);
                quantize_weight_w4_sym15(load_bin<float>(g3path(prefix + "_feed_forward_w3_weight.bin"), F3 * H3), F3, H3, w3_i4, w3_ws);
                quantize_weight_w4_sym15(load_bin<float>(g3path(prefix + "_feed_forward_w2_weight.bin"), H3 * F3), H3, F3, w2_i4, w2_ws);

                std::vector<w256_t> q_8c[8], k_8c[8], v_8c[8], o_8c[8], gt_8c[8], w1_8c[8], w3_8c[8], w2_8c[8];
                split_pack_w8_8ch(q_wq, H3, H3, q_8c);
                split_pack_w8_8ch(k_wq, KV_DIM, H3, k_8c);
                split_pack_w8_8ch(v_wq, KV_DIM, H3, v_8c);
                split_pack_w8_8ch(o_wq, H3, H3, o_8c);
                split_pack_w8_8ch(gt_wq, NUM_Q_HEADS, H3, gt_8c);
                split_pack_w4_8ch(w1_i4, F3, H3, w1_8c);
                split_pack_w4_8ch(w3_i4, F3, H3, w3_8c);
                split_pack_w4_8ch(w2_i4, H3, F3, w2_8c);

                for (int c = 0; c < 8; ++c) w_ddr_out[c].assign(163840, w256_t(0));
                append_w256_8ch(w_ddr_out, 0u,      q_8c);
                append_w256_8ch(w_ddr_out, 16384u,  k_8c);
                append_w256_8ch(w_ddr_out, 20480u,  v_8c);
                append_w256_8ch(w_ddr_out, 24576u,  o_8c);
                append_w256_8ch(w_ddr_out, 40960u,  w1_8c);
                append_w256_8ch(w_ddr_out, 71680u,  w3_8c);
                append_w256_8ch(w_ddr_out, 102400u, w2_8c);
                append_w256_8ch(w_ddr_out, 133120u, gt_8c);

                p_ddr_out.assign(65536, 0.0f);
                append_floats(p_ddr_out, 0u,     load_bin<float>(g3path(prefix + "_operator_norm_weight.bin"), H3));
                append_floats(p_ddr_out, 2048u,  load_bin<float>(g3path(prefix + "_ffn_norm_weight.bin"), H3));
                append_floats(p_ddr_out, 4096u,  load_bin<float>(g3path(prefix + "_self_attn_q_norm_weight.bin"), D3));
                append_floats(p_ddr_out, 4224u,  load_bin<float>(g3path(prefix + "_self_attn_k_norm_weight.bin"), D3));
                append_floats(p_ddr_out, 4352u,  q_ws);
                append_floats(p_ddr_out, 6400u,  k_ws);
                append_floats(p_ddr_out, 6912u,  v_ws);
                append_floats(p_ddr_out, 7424u,  o_ws);
                append_floats(p_ddr_out, 9472u,  w1_ws);
                append_floats(p_ddr_out, 17152u, w3_ws);
                append_floats(p_ddr_out, 24832u, w2_ws);
                append_floats(p_ddr_out, 26880u, load_bin<float>(g3path(prefix + "_post_operator_norm_weight.bin"), H3));
                append_floats(p_ddr_out, 28928u, load_bin<float>(g3path(prefix + "_post_ffn_norm_weight.bin"), H3));
                append_floats(p_ddr_out, 30976u, gt_ws);
            };

            // Helper lambda to pack [4, seq_len, 128] KV cache into [8, seq_len, 64] sub-blocks
            auto pack_kv_d128 = [&](const std::vector<float>& k_128, const std::vector<float>& v_128, int slen) {
                std::vector<float> k_sub64(8 * slen * 64), v_sub64(8 * slen * 64);
                for (int kh4 = 0; kh4 < 4; ++kh4) {
                    for (int half = 0; half < 2; ++half) {
                        const int sub_kh = 2 * kh4 + half;
                        for (int t = 0; t < slen; ++t) {
                            for (int d = 0; d < 64; ++d) {
                                k_sub64[(sub_kh * slen + t) * 64 + d] = k_128[(kh4 * slen + t) * 128 + half * 64 + d];
                                v_sub64[(sub_kh * slen + t) * 64 + d] = v_128[(kh4 * slen + t) * 128 + half * 64 + d];
                            }
                        }
                    }
                }
                pack_kv_cache_to_ddr(k_sub64, v_sub64, slen, state_io_ddr);
            };

            std::vector<w256_t> l3_k_cache(2 * LFM3_KV_CAP * 16, w256_t(0));
            std::vector<w256_t> l3_v_cache(2 * LFM3_KV_CAP * 16, w256_t(0));
            std::vector<float>  l3_kv_scale(2 * LFM3_KV_CAP * 16, 1.0f);

            // ----------------------------------------------------------------
            // 5B. LFM3-VL-2B Layer 2 (Full GQA 16Q/4KV d=128, Partial RoPE, Head Gate)
            // ----------------------------------------------------------------
            std::vector<w256_t> l3_l2_w_ddr[8];
            std::vector<float> l3_l2_param;
            build_lfm3_attn_layer("layer2", l3_l2_w_ddr, l3_l2_param);
            const std::vector<w128_t> l3_l2_param_w128 = floats_to_w128(l3_l2_param);
            std::vector<w512_t> l3_l2_pl_w5 = pack_pl_w512(l3_l2_w_ddr);

            const auto l3_l2_x = load_bin<float>(g3path("layer2_input.bin"), H3);
            const auto l3_l2_k_in = load_bin<float>(g3path("layer2_k_cache_in.bin"), KVH3 * 6 * D3);
            const auto l3_l2_v_in = load_bin<float>(g3path("layer2_v_cache_in.bin"), KVH3 * 6 * D3);
            const auto l3_l2_out_ref = load_bin<float>(g3path("layer2_output.bin"), H3);

            pack_kv_d128(l3_l2_k_in, l3_l2_v_in, 6);
            lfm2_layer_top(
                l3_l2_x.data(), out_buf.data(), state_io_ddr.data(), l3_kv_scale.data(),
                l3_l2_w_ddr[0].data(), l3_l2_w_ddr[1].data(), l3_l2_w_ddr[2].data(), l3_l2_w_ddr[3].data(), l3_l2_w_ddr[4].data(),
                l3_l2_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
                l3_l2_param_w128.data(), l3_k_cache.data(), l3_v_cache.data(),
                2, 6, LFM3_KV_CAP, LAYER_OP_LOAD, FLAG_SINGLE_ZERO_BASE
            );
            std::fill(out_buf.begin(), out_buf.begin() + H3, 0.0f);
            lfm2_layer_top(
                l3_l2_x.data(), out_buf.data(), state_io_ddr.data(), l3_kv_scale.data(),
                l3_l2_w_ddr[0].data(), l3_l2_w_ddr[1].data(), l3_l2_w_ddr[2].data(), l3_l2_w_ddr[3].data(), l3_l2_w_ddr[4].data(),
                l3_l2_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
                l3_l2_param_w128.data(), l3_k_cache.data(), l3_v_cache.data(),
                2, 6, LFM3_KV_CAP, LAYER_OP_DECODE, FLAG_SINGLE_ZERO_BASE
            );
            const std::vector<float> l3_l2_out_actual(out_buf.begin(), out_buf.begin() + H3);
            const auto m_l3_l2_out = evaluate_accuracy("LFM3.L2_FullGQA_d128_Gate [2048]", l3_l2_out_actual, l3_l2_out_ref, 0.99, 5e-3);
            print_row(m_l3_l2_out);
            all_metrics.push_back(m_l3_l2_out);

            // ----------------------------------------------------------------
            // 5C. LFM3-VL-2B Layer 4 (Sliding Window W=256 at pos_id=299, d=128)
            // ----------------------------------------------------------------
            std::vector<w256_t> l3_l4_w_ddr[8];
            std::vector<float> l3_l4_param;
            build_lfm3_attn_layer("layer4", l3_l4_w_ddr, l3_l4_param);
            const std::vector<w128_t> l3_l4_param_w128 = floats_to_w128(l3_l4_param);
            std::vector<w512_t> l3_l4_pl_w5 = pack_pl_w512(l3_l4_w_ddr);

            const auto l3_l4_x = load_bin<float>(g3path("layer4_input.bin"), H3);
            const auto l3_l4_k_in = load_bin<float>(g3path("layer4_k_cache_in.bin"), KVH3 * 299 * D3);
            const auto l3_l4_v_in = load_bin<float>(g3path("layer4_v_cache_in.bin"), KVH3 * 299 * D3);
            const auto l3_l4_out_ref = load_bin<float>(g3path("layer4_output.bin"), H3);

            pack_kv_d128(l3_l4_k_in, l3_l4_v_in, 299);
            lfm2_layer_top(
                l3_l4_x.data(), out_buf.data(), state_io_ddr.data(), l3_kv_scale.data(),
                l3_l4_w_ddr[0].data(), l3_l4_w_ddr[1].data(), l3_l4_w_ddr[2].data(), l3_l4_w_ddr[3].data(), l3_l4_w_ddr[4].data(),
                l3_l4_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
                l3_l4_param_w128.data(), l3_k_cache.data(), l3_v_cache.data(),
                4, 299, LFM3_KV_CAP, LAYER_OP_LOAD, FLAG_SINGLE_ZERO_BASE
            );
            std::fill(out_buf.begin(), out_buf.begin() + H3, 0.0f);
            lfm2_layer_top(
                l3_l4_x.data(), out_buf.data(), state_io_ddr.data(), l3_kv_scale.data(),
                l3_l4_w_ddr[0].data(), l3_l4_w_ddr[1].data(), l3_l4_w_ddr[2].data(), l3_l4_w_ddr[3].data(), l3_l4_w_ddr[4].data(),
                l3_l4_pl_w5.data(), l0_pl_w6.data(), l0_pl_w7.data(),
                l3_l4_param_w128.data(), l3_k_cache.data(), l3_v_cache.data(),
                4, 299, LFM3_KV_CAP, LAYER_OP_DECODE, FLAG_SINGLE_ZERO_BASE
            );
            const std::vector<float> l3_l4_out_actual(out_buf.begin(), out_buf.begin() + H3);
            const auto m_l3_l4_out = evaluate_accuracy("LFM3.L4_SWA256_pos299 [2048]", l3_l4_out_actual, l3_l4_out_ref, 0.99, 5e-3);
            print_row(m_l3_l4_out);
            all_metrics.push_back(m_l3_l4_out);
        }

        // ====================================================================
        // TEST 6: Vision Encoder Hardware `LAYER_OP_MATMUL = 8` (`batch=8, 768->3072`)
        //         + 3-Channel PL DDR4 Burst DMA (`flags = 1`, `w0..w2 -> w5..w7`)
        // ====================================================================
        {
            print_section_header("Branch 6: Vision Encoder Hardware `LAYER_OP_MATMUL = 8` (`batch_tokens = 8, 768 -> 3072` W8 + 3Ch PL DMA)");
            constexpr int V_IN = 768;
            constexpr int V_OUT = 3072;
            constexpr int V_BATCH = 8;

            std::vector<float> v_x(V_BATCH * V_IN);
            for (int i = 0; i < V_BATCH * V_IN; ++i) {
                v_x[i] = 0.75f * std::sin(0.019f * static_cast<float>(i) + 0.1f);
            }
            std::vector<float> v_w(V_OUT * V_IN);
            for (int i = 0; i < V_OUT * V_IN; ++i) {
                v_w[i] = 0.08f * std::cos(0.011f * static_cast<float>(i) - 0.2f);
            }
            std::vector<w8_t> v_wq;
            std::vector<scale_t> v_ws;
            quantize_weight_w8_per_channel(v_w, V_OUT, V_IN, v_wq, v_ws);
            std::vector<w256_t> v_w8ch[8];
            split_pack_w8_8ch(v_wq, V_OUT, V_IN, v_w8ch);

            std::vector<w256_t> v_w_ddr[8];
            for (int c = 0; c < 8; ++c) v_w_ddr[c].assign(32768, w256_t(0));
            append_w256_8ch(v_w_ddr, 0u, v_w8ch);

            std::vector<w512_t> v_pl_w5(245760, w512_t(0)), v_pl_w6(81920, w512_t(0)), v_pl_w7(81920, w512_t(0));
            const int v_words_ch = (V_OUT / 8) * (V_IN / 32);
            lfm2_layer_top(
                v_x.data(), out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
                v_w8ch[5].data(), v_w8ch[6].data(), v_w8ch[7].data(), v_w8ch[3].data(), v_w8ch[4].data(),
                v_pl_w5.data(), v_pl_w6.data(), v_pl_w7.data(),
                l0_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
                0, v_words_ch, TB_KV_CAP, LAYER_OP_INIT_PL_DDR, 1
            );

            std::vector<float> v_param_ddr(8192, 0.0f);
            append_floats(v_param_ddr, 0u, v_ws);
            const std::vector<w128_t> v_param_w128 = floats_to_w128(v_param_ddr);

            std::vector<float> v_out_buf(V_BATCH * V_OUT, 0.0f);
            constexpr int V_FLAGS = FLAG_SINGLE_ZERO_BASE | FLAG_FORCE_W8_ALL | ((V_BATCH - 1) << FLAG_BATCH_SHIFT);
            lfm2_layer_top(
                v_x.data(), v_out_buf.data(), state_io_ddr.data(), kv_scale_ddr.data(),
                v_w_ddr[0].data(), v_w_ddr[1].data(), v_w_ddr[2].data(), v_w_ddr[3].data(), v_w_ddr[4].data(),
                v_pl_w5.data(), v_pl_w6.data(), v_pl_w7.data(),
                v_param_w128.data(), k_cache_ddr.data(), v_cache_ddr.data(),
                V_IN, V_OUT, TB_KV_CAP, LAYER_OP_MATMUL, V_FLAGS
            );

            std::vector<float> v_out_ref(V_BATCH * V_OUT, 0.0f);
            for (int b = 0; b < V_BATCH; ++b) {
                for (int o = 0; o < V_OUT; ++o) {
                    double acc = 0.0;
                    for (int i = 0; i < V_IN; ++i) {
                        acc += static_cast<double>(v_x[b * V_IN + i]) * static_cast<double>(v_w[o * V_IN + i]);
                    }
                    v_out_ref[b * V_OUT + o] = static_cast<float>(acc);
                }
            }
            const auto m_v_matmul = evaluate_accuracy("Vision.LAYER_OP_MATMUL [24x768->3072]", v_out_buf, v_out_ref, 0.999, 5e-3);
            print_row(m_v_matmul);
            all_metrics.push_back(m_v_matmul);
        }

        int fail_cnt = 0;
        for (size_t i = 0; i < all_metrics.size(); ++i) {
            if (!all_metrics[i].pass) ++fail_cnt;
        }

        std::cout << "\n===========================================================================================================\n";
        if (fail_cnt > 0) {
            std::cerr << "[CSIM FAIL] " << fail_cnt << " check(s) failed target criteria.\n";
            return 1;
        }
        std::cout << "[CSIM PASS] All " << all_metrics.size()
                  << " V3 checks (8-Ch W4/W8 GEMV, PL DDR4 DMA, Batched Prefill, Online Softmax, W4 LM-Head) passed!\n";
        std::cout << "===========================================================================================================\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[CSIM EXCEPTION] " << ex.what() << "\n";
        return 2;
    }
}
