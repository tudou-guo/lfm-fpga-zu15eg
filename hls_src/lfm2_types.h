#ifndef LFM2_TYPES_H
#define LFM2_TYPES_H

#include <ap_fixed.h>
#include <ap_int.h>
#include <hls_stream.h>
#include <stdint.h>

// ============================================================================
// Universal Instruction-Driven LFM-NPU Hardware Constants & Data Types
// Target Device: Xilinx Zynq UltraScale+ XCZU15EG (xczu15eg-ffvb1156-2-i)
// Single Bitstream Supports Without Re-Synthesis:
//   - LiquidAI/LFM2-350M    (16L: D=1024, FFN=4608, K=3, 16Q/8KV d=64, Vocab=65536)
//   - LiquidAI/LFM3-VL-2B   (24L Language: D=2048, FFN=7680, K=7, 16Q/4KV d=128,
//                            Full + SWA W=256, Sandwich Norm, Head Gate, Vocab=128000;
//                            14L Vision: D=1024, FFN=2560, 16Q/8KV d=64)
//   - LiquidAI/LFM3-Omni-2B (24L Backbone: identical 2048/7680 LFM3 architecture)
// ============================================================================

#ifndef MAX_SEQ_LEN
#define MAX_SEQ_LEN 32768
#endif

namespace lfm2_hw {

// Default model dimensions (LiquidAI/LFM2-350M baseline)
constexpr int NUM_LAYERS = 16;
constexpr int HIDDEN_SIZE = 1024;
constexpr int INTERMEDIATE_SIZE = 4608;
constexpr int VOCAB_SIZE = 65536;

// ShortConv branch baseline dimensions (10 layers in LFM2-350M: [0,1,3,4,6,7,9,11,13,15])
constexpr int IN_PROJ_OUT_SIZE = 3072;  // 3 * HIDDEN_SIZE: [B(1024), C(1024), x_in(1024)]
constexpr int CONV_KERNEL_SIZE = 3;
constexpr int CONV_HISTORY_TAPS = 2;    // L_cache - 1 = 2 past tokens in BRAM
constexpr int NUM_SHORTCONV_LAYERS = 10;

// GQA Attention branch baseline dimensions (6 layers in LFM2-350M: [2,5,8,10,12,14])
constexpr int NUM_GQA_LAYERS = 6;
constexpr int NUM_Q_HEADS = 16;
constexpr int NUM_KV_HEADS = 8;
constexpr int HEAD_DIM = 64;
constexpr int HALF_HEAD_DIM = 32;
constexpr int KV_DIM = NUM_KV_HEADS * HEAD_DIM;       // 512 (both 8x64 and 4x128 equal 512!)
constexpr int KV_GROUPS = NUM_Q_HEADS / NUM_KV_HEADS;  // 2 Q heads per 64-dim KV sub-block

// ============================================================================
// Universal LFM-NPU Upper-Bound Hardware Synthesis Constants
// ============================================================================
constexpr int MAX_PROG_LAYERS = 32;                    // Up to 32 programmable decoder layers
constexpr int MAX_HIDDEN_SIZE = 2048;                  // Supports 1024 (LFM2/Vision) and 2048 (LFM3-2B)
constexpr int MAX_INTERMEDIATE_SIZE = 7680;            // Supports 2560, 4608, 6656, 7680
constexpr int MAX_IN_PROJ_OUT_SIZE = 3 * MAX_HIDDEN_SIZE;  // 6144
constexpr int MAX_CONV_KERNEL_SIZE = 7;                // Supports K=3 (LFM2) and K=7 (LFM3)
constexpr int MAX_CONV_HISTORY_TAPS = 6;               // K_max - 1 = 6 past tokens per channel
constexpr int MAX_SHORTCONV_SLOTS = 16;                // Up to 16 ShortConv layers (10 in LFM2, 13 in LFM3)
constexpr int MAX_GQA_SLOTS = 12;                      // Up to 12 Attention layers (6 in LFM2, 11 in LFM3)
constexpr int MAX_HEAD_DIM = 128;                      // Supports d=64 (LFM2) and d=128 (LFM3)
constexpr int MAX_HALF_HEAD_DIM = 64;                  // MAX_HEAD_DIM / 2

// Off-chip KV-Cache & Block-64 Online Softmax constants
constexpr int ATTN_BLOCK_TOKENS = 64;                  // Fixed 64-token on-chip tile
constexpr int KV_W256_PER_HEAD = HEAD_DIM / 32;        // 2 x 256-bit words per 64-dim INT8 sub-block
constexpr int KV_W256_PER_TOKEN = NUM_KV_HEADS * KV_W256_PER_HEAD;  // 16 x w256_t (512B) per token
constexpr int KV_SCALES_PER_TOKEN = 2 * NUM_KV_HEADS;  // 8 K scales + 8 V scales = 16 floats (64B)

// 8-Channel Parallel Streaming GEMV & Batched Prefill / MatMul constants
constexpr int NUM_W_CHANNELS = 8;                      // 5x PS DDR4 (w0..w4) + 3x PL DDR4 (w5..w7 512b Super-Burst)
constexpr int MAX_PREFILL_BATCH = 4;                   // Up to 4 tokens per weight stream in 24L full-step prefill
constexpr int MAX_MATMUL_BATCH = 32;                   // Up to 32 tokens per weight stream in LAYER_OP_MATMUL (Vision)
constexpr int MAX_BATCH_PAIRS = MAX_MATMUL_BATCH / 2;  // 16 pairs of 2 tokens
constexpr int MAX_ACT_ELEMS = 32768;                   // Supports 4*7680 (LLM Prefill), 32*1024, 12*2560, 8*4096 (Vision)
constexpr int GEMV_TILE_OUT = 16;
constexpr int GEMV_TILE_IN = 32;                       // 32 x int8 (or 64 x int4) per 256-bit AXI beat
constexpr int MAX_GEMV_IN = 7680;                      // Max input dim (LFM3 w2: 7680->2048)
constexpr int MAX_GEMV_OUT = 7680;                     // Max output dim (LFM3 w1/w3: 2048->7680)
constexpr int MAX_OUT_PER_CH = MAX_GEMV_OUT / NUM_W_CHANNELS;  // 960 rows per channel
constexpr int MAX_GEMV_IN_PACKS = MAX_GEMV_IN / GEMV_TILE_IN;  // 240 x 256-bit words
constexpr int MAX_PAIR_PACKS = 512;                    // 512 x 512-bit pair-packs per channel (1024 w256_t words = 15 BRAM_18K/ch!)
constexpr int MAX_PAIR_OUT_CH = MAX_ACT_ELEMS / (NUM_W_CHANNELS * 2);  // 2048 x 48-bit pair-outputs per channel (1 URAM/ch!)
constexpr int MAX_QUAD_PACKS = MAX_PAIR_PACKS;
constexpr int MAX_QUAD_OUT_CH = MAX_PAIR_OUT_CH;

// LM-Head hardware tiling constants
//   - LFM2-350M:  65536 = 16 chunks x 4096 rows
//   - LFM3-VL-2B: 128000 = 25 chunks x 5120 rows
constexpr int LM_HEAD_CHUNK_VOCAB = 4096;
constexpr int LM_HEAD_NUM_CHUNKS = VOCAB_SIZE / LM_HEAD_CHUNK_VOCAB;  // 16
constexpr int MAX_LM_HEAD_CHUNK_VOCAB = 5120;
constexpr int MAX_LM_HEAD_NUM_CHUNKS = 32;

// Numerical constants
constexpr float DEFAULT_NORM_EPS = 1e-5f;
constexpr float ATTN_SCALE = 0.125f;                   // 1 / sqrt(64)
constexpr float ATTN_SCALE_128 = 0.0883883476f;        // 1 / sqrt(128)

// ============================================================================
// Deterministic LFM2-350M Default Per-Channel Weight (`w256_t`) & Param (`float`) Map
// ============================================================================
constexpr uint32_t SC_IN_PROJ_W_CH  = (IN_PROJ_OUT_SIZE / 8) * (HIDDEN_SIZE / 32);         // 12,288 (W8)
constexpr uint32_t SC_OUT_PROJ_W_CH = (HIDDEN_SIZE / 8) * (HIDDEN_SIZE / 32);              //  4,096 (W8)
constexpr uint32_t FFN_W1_W_CH      = (INTERMEDIATE_SIZE / 8 / 2) * (HIDDEN_SIZE / 32);    //  9,216 (W4)
constexpr uint32_t FFN_W3_W_CH      = (INTERMEDIATE_SIZE / 8 / 2) * (HIDDEN_SIZE / 32);    //  9,216 (W4)
constexpr uint32_t FFN_W2_W_CH      = (HIDDEN_SIZE / 8 / 2) * (INTERMEDIATE_SIZE / 32);    //  9,216 (W4)
constexpr uint32_t SC_LAYER_W_STRIDE =
    SC_IN_PROJ_W_CH + SC_OUT_PROJ_W_CH + FFN_W1_W_CH + FFN_W3_W_CH + FFN_W2_W_CH;          // 44,032

constexpr uint32_t GQA_Q_PROJ_W_CH  = (HIDDEN_SIZE / 8) * (HIDDEN_SIZE / 32);              //  4,096 (W8)
constexpr uint32_t GQA_K_PROJ_W_CH  = (KV_DIM / 8) * (HIDDEN_SIZE / 32);                   //  2,048 (W8)
constexpr uint32_t GQA_V_PROJ_W_CH  = (KV_DIM / 8) * (HIDDEN_SIZE / 32);                   //  2,048 (W8)
constexpr uint32_t GQA_O_PROJ_W_CH  = (HIDDEN_SIZE / 8) * (HIDDEN_SIZE / 32);              //  4,096 (W8)
constexpr uint32_t GQA_LAYER_W_STRIDE =
    GQA_Q_PROJ_W_CH + GQA_K_PROJ_W_CH + GQA_V_PROJ_W_CH + GQA_O_PROJ_W_CH +
    FFN_W1_W_CH + FFN_W3_W_CH + FFN_W2_W_CH;                                               // 39,936

constexpr uint32_t LM_HEAD_CHUNK_W_CH = (LM_HEAD_CHUNK_VOCAB / 8 / 2) * (HIDDEN_SIZE / 32);//  8,192 (W4)
constexpr uint32_t LM_HEAD_W_BASE     = 10u * SC_LAYER_W_STRIDE + 6u * GQA_LAYER_W_STRIDE; // 679,936
constexpr uint32_t TOTAL_W_WORDS_CH   = LM_HEAD_W_BASE + LM_HEAD_NUM_CHUNKS * LM_HEAD_CHUNK_W_CH; // 811,008

// ShortConv relative `w256_t` offsets within LFM2-350M layer
constexpr uint32_t SC_WOFF_IN_PROJ  = 0u;
constexpr uint32_t SC_WOFF_OUT_PROJ = SC_WOFF_IN_PROJ + SC_IN_PROJ_W_CH;                   // 12,288
constexpr uint32_t SC_WOFF_W1       = SC_WOFF_OUT_PROJ + SC_OUT_PROJ_W_CH;                 // 16,384
constexpr uint32_t SC_WOFF_W3       = SC_WOFF_W1 + FFN_W1_W_CH;                            // 25,600
constexpr uint32_t SC_WOFF_W2       = SC_WOFF_W3 + FFN_W3_W_CH;                            // 34,816

// GQA Attention relative `w256_t` offsets within LFM2-350M layer
constexpr uint32_t GQA_WOFF_Q_PROJ   = 0u;
constexpr uint32_t GQA_WOFF_K_PROJ   = GQA_WOFF_Q_PROJ + GQA_Q_PROJ_W_CH;                  //  4,096
constexpr uint32_t GQA_WOFF_V_PROJ   = GQA_WOFF_K_PROJ + GQA_K_PROJ_W_CH;                  //  6,144
constexpr uint32_t GQA_WOFF_OUT_PROJ = GQA_WOFF_V_PROJ + GQA_V_PROJ_W_CH;                  //  8,192
constexpr uint32_t GQA_WOFF_W1       = GQA_WOFF_OUT_PROJ + GQA_O_PROJ_W_CH;                // 12,288
constexpr uint32_t GQA_WOFF_W3       = GQA_WOFF_W1 + FFN_W1_W_CH;                          // 21,504
constexpr uint32_t GQA_WOFF_W2       = GQA_WOFF_W3 + FFN_W3_W_CH;                          // 30,720

// Parameter (`float`) relative offsets within LFM2-350M ShortConv layer (stride = 19,456 floats)
constexpr uint32_t SC_POFF_OP_NORM      = 0u;
constexpr uint32_t SC_POFF_FFN_NORM     = 1024u;
constexpr uint32_t SC_POFF_IN_PROJ_WS   = 2048u;
constexpr uint32_t SC_POFF_CONV_W       = 5120u;
constexpr uint32_t SC_POFF_OUT_PROJ_WS  = 8192u;
constexpr uint32_t SC_POFF_W1_WS        = 9216u;
constexpr uint32_t SC_POFF_W3_WS        = 13824u;
constexpr uint32_t SC_POFF_W2_WS        = 18432u;
constexpr uint32_t SC_LAYER_P_STRIDE    = 19456u;

// Parameter (`float`) relative offsets within LFM2-350M GQA layer (stride = 15,488 floats)
constexpr uint32_t GQA_POFF_OP_NORM     = 0u;
constexpr uint32_t GQA_POFF_FFN_NORM    = 1024u;
constexpr uint32_t GQA_POFF_Q_NORM      = 2048u;
constexpr uint32_t GQA_POFF_K_NORM      = 2112u;
constexpr uint32_t GQA_POFF_Q_PROJ_WS   = 2176u;
constexpr uint32_t GQA_POFF_K_PROJ_WS   = 3200u;
constexpr uint32_t GQA_POFF_V_PROJ_WS   = 3712u;
constexpr uint32_t GQA_POFF_OUT_PROJ_WS = 4224u;
constexpr uint32_t GQA_POFF_W1_WS       = 5248u;
constexpr uint32_t GQA_POFF_W3_WS       = 9856u;
constexpr uint32_t GQA_POFF_W2_WS       = 14464u;
constexpr uint32_t GQA_LAYER_P_STRIDE   = 15488u;

constexpr uint32_t FINAL_NORM_P_BASE    = 10u * SC_LAYER_P_STRIDE + 6u * GQA_LAYER_P_STRIDE; // 287,488
constexpr uint32_t LM_HEAD_WS_P_BASE    = FINAL_NORM_P_BASE + HIDDEN_SIZE;                   // 288,512
constexpr uint32_t TOTAL_PARAM_FLOATS   = LM_HEAD_WS_P_BASE + VOCAB_SIZE;                    // 354,048

// Execution flags bitmask (`flags` register)
constexpr int FLAG_SKIP_LM_HEAD       = (1 << 0);  // Stop after last layer in `LAYER_OP_FULL_STEP`
constexpr int FLAG_RETURN_FULL_LOGITS = (1 << 1);  // Write all vocab FP32 logits to `out_ddr`
constexpr int FLAG_SINGLE_ZERO_BASE   = (1 << 2);  // Use offset 0 in `LAYER_OP_DECODE` (standalone TB)
constexpr int FLAG_FORCE_W8_ALL       = (1 << 3);  // Force W8 on all matrices (optional standalone mode)
constexpr int FLAG_BATCH_SHIFT        = 4;         // Bits [9:4] = (batch_tokens - 1) in {0 .. 63}
constexpr int FLAG_BATCH_MASK         = 0x3F;
constexpr int FLAG_SPEC_VERIFY         = (1 << 10); // Run LM-Head + Argmax on all `batch_tokens` in parallel
constexpr int FLAG_SPEC_ROLLBACK_1     = (1 << 11); // Roll back 1 rejected draft token in ShortConv URAM state
constexpr int FLAG_SPEC_ROLLBACK_2     = (2 << 11); // Roll back 2 rejected draft tokens in ShortConv URAM state
constexpr int FLAG_SPEC_ROLLBACK_3     = (3 << 11); // Roll back 3 rejected draft tokens in ShortConv URAM state
constexpr int FLAG_SPEC_ROLLBACK_SHIFT = 11;        // Bits [12:11] = rollback_steps in {0, 1, 2, 3}
constexpr int FLAG_SPEC_ROLLBACK_MASK  = 0x3;

// ============================================================================
// Universal LFM-NPU Micro-Instruction Descriptor (`NpuLayerDesc`) & Header
// ============================================================================
enum NpuLayerType {
    NPU_LAYER_SHORT_CONV = 0,
    NPU_LAYER_FULL_GQA   = 1,
    NPU_LAYER_SWA_GQA    = 2
};

enum RopeMode {
    ROPE_MODE_LFM2_64       = 0,  // head_dim=64,  theta=1e6, partial_rotary_factor=1.0 (32 rotary pairs)
    ROPE_MODE_LFM3_FULL_128 = 1,  // head_dim=128, theta=1e6, partial_rotary_factor=0.5 (32 rotary + 32 id)
    ROPE_MODE_LFM3_SWA_128  = 2   // head_dim=128, theta=1e4, partial_rotary_factor=1.0 (64 rotary pairs)
};

constexpr uint8_t DESC_FLAG_W4_OP         = (1u << 0);  // Operator GEMVs (`in/out` or `q/k/v/o`) use W4
constexpr uint8_t DESC_FLAG_W4_FFN        = (1u << 1);  // FFN GEMVs (`w1/w3/w2`) use W4
constexpr uint8_t DESC_FLAG_SANDWICH_NORM = (1u << 2);  // LFM3 `post_operator_norm` + `post_ffn_norm`
constexpr uint8_t DESC_FLAG_ATTN_GATE     = (1u << 3);  // LFM3 `gate_proj` [16, H] + sigmoid head gate
constexpr uint8_t DESC_FLAG_FFN_ONLY      = (1u << 4);  // Start layer at `sub == 4` (Vision / standalone FFN)

struct NpuProgHeader {
    uint8_t  num_layers;          // Active layer count (e.g. 16 for LFM2-350M, 24 for LFM3-2B)
    uint8_t  lm_head_num_chunks;  // Number of LM-head chunks (16 for 65536/4096, 25 for 128000/5120)
    uint16_t lm_head_chunk_vocab; // Vocab rows per chunk (4096 for LFM2, 5120 for LFM3)
    uint16_t sliding_window;      // Sliding window size for SWA layers (0 or 256)
    uint16_t model_hidden_dim;    // Global hidden_dim for I/O & final_norm (1024 or 2048)
    uint32_t lm_head_w_base;      // Starting `w256_t` offset of LM-Head in `w0..w7_ddr`
    uint32_t final_norm_p_base;   // Starting `float` offset of `final_norm` in `param_ddr`
};

struct NpuLayerDesc {
    uint8_t  layer_type;          // NpuLayerType: 0=SHORT_CONV, 1=FULL_GQA, 2=SWA_GQA
    uint8_t  rope_mode;           // RopeMode: 0=LFM2_64, 1=LFM3_FULL_128, 2=LFM3_SWA_128
    uint8_t  flags;               // DESC_FLAG_* bitmask
    uint8_t  slot;                // On-chip ShortConv slot (0..15) or off-chip KV-Cache slot (0..11)
    uint8_t  conv_kernel;         // Causal 1D conv kernel size (3 or 7)
    uint8_t  num_kv_heads;        // KV head count (8 for d=64, 4 for d=128)
    uint16_t hidden_dim;          // Layer hidden dimension (1024 or 2048)
    uint16_t ffn_dim;             // Layer SwiGLU intermediate dimension (2560, 4608, 7680)
    uint32_t w_base;              // Layer starting `w256_t` offset in `w0..w7_ddr`
    uint32_t p_base;              // Layer starting `float` offset in `param_ddr`
};

// Helper: pack/unpack `NpuProgHeader` <-> 2 x `ap_uint<64>` (`state_io_ddr[0..1]`)
inline void pack_prog_header(const NpuProgHeader& h, ap_uint<64>& w0, ap_uint<64>& w1) {
    w0 = 0;
    w0.range(7, 0)   = h.num_layers;
    w0.range(15, 8)  = h.lm_head_num_chunks;
    w0.range(31, 16) = h.lm_head_chunk_vocab;
    w0.range(47, 32) = h.sliding_window;
    w0.range(63, 48) = h.model_hidden_dim;
    w1 = 0;
    w1.range(31, 0)  = h.lm_head_w_base;
    w1.range(63, 32) = h.final_norm_p_base;
}

inline NpuProgHeader unpack_prog_header(const ap_uint<64>& w0, const ap_uint<64>& w1) {
    NpuProgHeader h;
    h.num_layers          = static_cast<uint8_t>(w0.range(7, 0));
    h.lm_head_num_chunks  = static_cast<uint8_t>(w0.range(15, 8));
    h.lm_head_chunk_vocab = static_cast<uint16_t>(w0.range(31, 16));
    h.sliding_window      = static_cast<uint16_t>(w0.range(47, 32));
    h.model_hidden_dim    = static_cast<uint16_t>(w0.range(63, 48));
    h.lm_head_w_base      = static_cast<uint32_t>(w1.range(31, 0));
    h.final_norm_p_base   = static_cast<uint32_t>(w1.range(63, 32));
    return h;
}

// Helper: pack/unpack `NpuLayerDesc` <-> 2 x `ap_uint<64>` (`state_io_ddr[2 + 2*i .. 2 + 2*i + 1]`)
inline void pack_layer_desc(const NpuLayerDesc& d, ap_uint<64>& lo, ap_uint<64>& hi) {
    lo = 0;
    lo.range(3, 0)   = d.layer_type;
    lo.range(7, 4)   = d.rope_mode;
    lo.range(15, 8)  = d.flags;
    lo.range(23, 16) = d.slot;
    lo.range(27, 24) = d.conv_kernel;
    lo.range(31, 28) = d.num_kv_heads;
    lo.range(47, 32) = d.hidden_dim;
    lo.range(63, 48) = d.ffn_dim;
    hi = 0;
    hi.range(31, 0)  = d.w_base;
    hi.range(63, 32) = d.p_base;
}

inline NpuLayerDesc unpack_layer_desc(const ap_uint<64>& lo, const ap_uint<64>& hi) {
    NpuLayerDesc d;
    d.layer_type   = static_cast<uint8_t>(lo.range(3, 0));
    d.rope_mode    = static_cast<uint8_t>(lo.range(7, 4));
    d.flags        = static_cast<uint8_t>(lo.range(15, 8));
    d.slot         = static_cast<uint8_t>(lo.range(23, 16));
    d.conv_kernel  = static_cast<uint8_t>(lo.range(27, 24));
    d.num_kv_heads = static_cast<uint8_t>(lo.range(31, 28));
    d.hidden_dim   = static_cast<uint16_t>(lo.range(47, 32));
    d.ffn_dim      = static_cast<uint16_t>(lo.range(63, 48));
    d.w_base       = static_cast<uint32_t>(hi.range(31, 0));
    d.p_base       = static_cast<uint32_t>(hi.range(63, 32));
    return d;
}

}  // namespace lfm2_hw

// Top-level execution / state management mode
enum LayerOpMode {
    LAYER_OP_DECODE      = 0,  // Single-layer Decode (`layer_idx` 0..N-1 or standalone zero-base)
    LAYER_OP_RESET       = 1,  // Reset on-chip ShortConv BRAM states (`layer_idx < 0` resets all!)
    LAYER_OP_LOAD        = 2,  // Preload ShortConv BRAM state (`!is_attn`) or KV-Cache (`is_attn`)
    LAYER_OP_DUMP        = 3,  // Readback ShortConv BRAM state (`!is_attn`) or KV-Cache (`is_attn`)
    LAYER_OP_LM_HEAD     = 4,  // Standalone Final RMSNorm + 8-Ch LM-Head + Argmax/Logits
    LAYER_OP_FULL_STEP   = 5,  // Fused All-Layer + Final RMSNorm + 8-Ch LM-Head + Argmax in 1 call!
    LAYER_OP_INIT_PL_DDR = 6,  // Hardware Burst DMA: copy `pos_id` w256_t words from `w0..w2` -> `w5..w7`
    LAYER_OP_LOAD_PROG   = 7,  // Load `NpuProgHeader` + `NpuLayerDesc[0..N-1]` from `state_io_ddr`
    LAYER_OP_MATMUL      = 8   // General 8-Ch Hardware Batch-GEMM (`layer_idx`=in_dim, `pos_id`=out_dim)
};

// Quantized GEMV datatypes (W8A8 / W4A8 -> INT32 accumulate) & 256-bit packed AXI4 Master word
typedef ap_int<8> w8_t;
typedef ap_int<8> a8_t;
typedef ap_int<32> acc32_t;
typedef ap_uint<128> w128_t;    // Packs 4 x FP32 scales/weights per 128-bit S_AXI_HP2_FPD beat
typedef ap_uint<256> w256_t;    // Packs 32 x int8 (or 64 x int4 row-pair nibbles) per 256-bit AXI4 beat
typedef ap_uint<512> w512_t;    // Packs 2 x w256_t (64B) per 512-bit PL DDR4 Super-Burst beat or 2-lane activation pair-pack
typedef ap_uint<1024> w1024_t;  // Legacy 4-token 1024-bit typedef
typedef ap_uint<48> y_pair_t;   // Packs 2 x 24-bit `act_t` outputs per URAM word for 1-cycle 2-lane write
typedef ap_uint<96> y_quad_t;   // Legacy 4-token 96-bit typedef

inline void unpack_w128_fp32(const w128_t& w, float& f0, float& f1, float& f2, float& f3) {
#pragma HLS INLINE
    union {
        uint32_t u;
        float f;
    } c0, c1, c2, c3;
    c0.u = static_cast<uint32_t>(w.range(31, 0));
    c1.u = static_cast<uint32_t>(w.range(63, 32));
    c2.u = static_cast<uint32_t>(w.range(95, 64));
    c3.u = static_cast<uint32_t>(w.range(127, 96));
    f0 = c0.f;
    f1 = c1.f;
    f2 = c2.f;
    f3 = c3.f;
}

inline w128_t pack_w128_fp32(float f0, float f1, float f2, float f3) {
#pragma HLS INLINE
    union {
        uint32_t u;
        float f;
    } c0, c1, c2, c3;
    c0.f = f0;
    c1.f = f1;
    c2.f = f2;
    c3.f = f3;
    w128_t w = 0;
    w.range(31, 0)   = c0.u;
    w.range(63, 32)  = c1.u;
    w.range(95, 64)  = c2.u;
    w.range(127, 96) = c3.u;
    return w;
}

// 15-Level Zero-Bias Symmetric Non-Uniform INT8 Lookup Table for W4 Row-Pair Nibble Mode
static const w8_t W4_SYM15_LUT[16] = {
    -127, -92, -65, -45, -29, -17, -7, 0,
       7,  17,  29,  45,  65,  92, 127, 127
};

// On-chip computation activation datatype: 24-bit signed fixed-point [-128, +128)
typedef ap_fixed<24, 8, AP_RND, AP_SAT> act_t;

// Compact 32-bit IEEE-754 float -> `act_t` (`ap_fixed<24, 8, AP_RND, AP_SAT>`) bit-exact converter.
// Avoids HLS's default `fpext_32ns_64_2` + 54-bit double-precision barrel shifter (~1,500 LUTs -> ~95 LUTs).
inline act_t fp32_to_act_t(float f) {
#pragma HLS INLINE
    union {
        float f;
        uint32_t u;
    } conv;
    conv.f = f;
    const bool sign = ((conv.u >> 31) != 0u);
    const ap_uint<8> exp = static_cast<ap_uint<8>>((conv.u >> 23) & 0xFFu);
    const ap_uint<24> man = (static_cast<ap_uint<24>>(1u) << 23) | static_cast<ap_uint<24>>(conv.u & 0x7FFFFFu);

    ap_int<24> raw = 0;
    if (exp >= 134u) {
        raw = sign ? static_cast<ap_int<24>>(-8388608) : static_cast<ap_int<24>>(8388607);
    } else if (exp >= 110u) {
        const ap_uint<5> rshift = static_cast<ap_uint<5>>(134u - static_cast<uint32_t>(exp));
        const ap_int<26> sman = sign ? static_cast<ap_int<26>>(-static_cast<ap_int<26>>(man))
                                     : static_cast<ap_int<26>>(man);
        const ap_int<26> shifted2 = (sman << 1) >> rshift;
        const ap_int<26> rounded = (shifted2 + 1) >> 1;
        if (rounded > 8388607) {
            raw = 8388607;
        } else if (rounded < -8388608) {
            raw = -8388608;
        } else {
            raw = static_cast<ap_int<24>>(rounded);
        }
    }
    act_t res = 0;
    res.range(23, 0) = raw.range(23, 0);
    return res;
}

// Compact 16-bit ShortConv BRAM state datatype: [-16, +16) with 11 fractional bits.
// [16][6][2048] x 16-bit = 384 KB in On-Chip BRAM for up to 16 K=7 D=2048 ShortConv layers!
typedef ap_fixed<16, 5, AP_RND, AP_SAT> conv_state_t;

// Per-channel / per-token quantization scale factor
typedef float scale_t;

#endif  // LFM2_TYPES_H
