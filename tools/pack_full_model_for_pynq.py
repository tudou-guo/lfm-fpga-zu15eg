#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Full 16-Layer + 65536-Vocab LM-Head Packer for LFM2-350M PYNQ V3 Hardware
Target Model : LiquidAI/LFM2-350M (10 ShortConv + 6 GQA Attention layers)
Target HW    : `lfm2_layer_top` V3 (8-Channel Dual PS+PL DDR4 + Mixed W4/W8 SYM15_LUT
               + Multi-Token Batched Prefill + 32K KV-Cache)

Supports two modes:
  1. `python pack_full_model_for_pynq.py --convert-existing`
     Converts existing `pynq_deploy/weights/` V1 or V2 blobs into the deterministic
     V3 8-channel Mixed W4/W8 layout (`gmem_w0_v3.bin .. gmem_w7_v3.bin`,
     `gmem_param_v3.bin`, `weight_offsets_v3.json`).
     (Note: `LFM2PynqEngine.__init__` in `lfm2_pynq_infer.py` ALSO performs this
     exact conversion automatically on-board if V3 files are not yet present!)
  2. `python pack_full_model_for_pynq.py`
     Loads `LiquidAI/LFM2-350M` directly via `transformers` and exports both the
     PS-side `.npy` / tokenizer assets and the V3 8-channel hardware binaries.
"""

import argparse
import json
import os
from typing import Dict, List, Tuple

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# ==============================================================================
# Exact V3 Hardware Constants (`hls_src/lfm2_types.h`)
# ==============================================================================
HIDDEN_SIZE = 1024
INTERMEDIATE_SIZE = 4608
VOCAB_SIZE = 65536
IN_PROJ_OUT_SIZE = 3072
CONV_KERNEL_SIZE = 3
NUM_LAYERS = 16
NUM_Q_HEADS = 16
NUM_KV_HEADS = 8
HEAD_DIM = 64
KV_DIM = NUM_KV_HEADS * HEAD_DIM  # 512
NUM_W_CHANNELS = 8
MAX_PREFILL_BATCH = 4
GEMV_TILE_OUT = 16
GEMV_TILE_IN = 32
LM_HEAD_CHUNK_VOCAB = 4096
LM_HEAD_NUM_CHUNKS = VOCAB_SIZE // LM_HEAD_CHUNK_VOCAB  # 16
DEFAULT_MAX_SEQ_LEN = 32768
FULL_ATTN_IDXS = [2, 5, 8, 10, 12, 14]
FULL_ATTN_SET = set(FULL_ATTN_IDXS)

# 15-Level Zero-Bias Symmetric Non-Uniform INT8 Lookup Table (`W4_SYM15_LUT`)
W4_SYM15_LUT = np.array(
    [-127, -92, -65, -45, -29, -17, -7, 0, 7, 17, 29, 45, 65, 92, 127, 127],
    dtype=np.int8,
)
W4_SYM15_MIDPOINTS = np.array(
    [-109.5, -78.5, -55.0, -37.0, -23.0, -12.0, -3.5, 3.5, 12.0, 23.0, 37.0, 55.0, 78.5, 109.5],
    dtype=np.float32,
)
# Fast 256-entry table mapping rounded integer `q in [-127..127]` (`q + 128`) -> 4-bit index `0..14`
_Q_GRID = np.arange(-128, 128, dtype=np.float32)
LUT_INT8_TO_SYM15_IDX = np.searchsorted(W4_SYM15_MIDPOINTS, _Q_GRID).astype(np.uint8)

# Per-channel `w256_t` (32-byte) word counts (`hls_src/lfm2_types.h`)
SC_IN_PROJ_W_CH  = (IN_PROJ_OUT_SIZE // 8) * (HIDDEN_SIZE // 32)          # 12,288 (W8)
SC_OUT_PROJ_W_CH = (HIDDEN_SIZE // 8) * (HIDDEN_SIZE // 32)               #  4,096 (W8)
FFN_W1_W_CH      = (INTERMEDIATE_SIZE // 8 // 2) * (HIDDEN_SIZE // 32)    #  9,216 (W4)
FFN_W3_W_CH      = (INTERMEDIATE_SIZE // 8 // 2) * (HIDDEN_SIZE // 32)    #  9,216 (W4)
FFN_W2_W_CH      = (HIDDEN_SIZE // 8 // 2) * (INTERMEDIATE_SIZE // 32)    #  9,216 (W4)
SC_LAYER_W_STRIDE = SC_IN_PROJ_W_CH + SC_OUT_PROJ_W_CH + FFN_W1_W_CH + FFN_W3_W_CH + FFN_W2_W_CH  # 44,032

GQA_Q_PROJ_W_CH  = (HIDDEN_SIZE // 8) * (HIDDEN_SIZE // 32)               #  4,096 (W8)
GQA_K_PROJ_W_CH  = (KV_DIM // 8) * (HIDDEN_SIZE // 32)                    #  2,048 (W8)
GQA_V_PROJ_W_CH  = (KV_DIM // 8) * (HIDDEN_SIZE // 32)                    #  2,048 (W8)
GQA_O_PROJ_W_CH  = (HIDDEN_SIZE // 8) * (HIDDEN_SIZE // 32)               #  4,096 (W8)
GQA_LAYER_W_STRIDE = (
    GQA_Q_PROJ_W_CH + GQA_K_PROJ_W_CH + GQA_V_PROJ_W_CH + GQA_O_PROJ_W_CH
    + FFN_W1_W_CH + FFN_W3_W_CH + FFN_W2_W_CH
)  # 39,936

LM_HEAD_CHUNK_W_CH = (LM_HEAD_CHUNK_VOCAB // 8 // 2) * (HIDDEN_SIZE // 32)  #  8,192 (W4)
LM_HEAD_W_BASE     = 10 * SC_LAYER_W_STRIDE + 6 * GQA_LAYER_W_STRIDE        # 679,936
TOTAL_W_WORDS_CH   = LM_HEAD_W_BASE + LM_HEAD_NUM_CHUNKS * LM_HEAD_CHUNK_W_CH  # 811,008
TOTAL_W_BYTES_CH   = TOTAL_W_WORDS_CH * 32  # 25,952,256 B (24.75 MiB per channel)

SC_WOFF_IN_PROJ  = 0
SC_WOFF_OUT_PROJ = 12288
SC_WOFF_W1       = 16384
SC_WOFF_W3       = 25600
SC_WOFF_W2       = 34816

GQA_WOFF_Q_PROJ   = 0
GQA_WOFF_K_PROJ   = 4096
GQA_WOFF_V_PROJ   = 6144
GQA_WOFF_OUT_PROJ = 8192
GQA_WOFF_W1       = 12288
GQA_WOFF_W3       = 21504
GQA_WOFF_W2       = 30720

SC_POFF_OP_NORM      = 0
SC_POFF_FFN_NORM     = 1024
SC_POFF_IN_PROJ_WS   = 2048
SC_POFF_CONV_W       = 5120
SC_POFF_OUT_PROJ_WS  = 8192
SC_POFF_W1_WS        = 9216
SC_POFF_W3_WS        = 13824
SC_POFF_W2_WS        = 18432
SC_LAYER_P_STRIDE    = 19456

GQA_POFF_OP_NORM     = 0
GQA_POFF_FFN_NORM    = 1024
GQA_POFF_Q_NORM      = 2048
GQA_POFF_K_NORM      = 2112
GQA_POFF_Q_PROJ_WS   = 2176
GQA_POFF_K_PROJ_WS   = 3200
GQA_POFF_V_PROJ_WS   = 3712
GQA_POFF_OUT_PROJ_WS = 4224
GQA_POFF_W1_WS       = 5248
GQA_POFF_W3_WS       = 9856
GQA_POFF_W2_WS       = 14464
GQA_LAYER_P_STRIDE   = 15488

FINAL_NORM_P_BASE  = 10 * SC_LAYER_P_STRIDE + 6 * GQA_LAYER_P_STRIDE  # 287,488
LM_HEAD_WS_P_BASE  = FINAL_NORM_P_BASE + HIDDEN_SIZE                  # 288,512
TOTAL_PARAM_FLOATS = LM_HEAD_WS_P_BASE + VOCAB_SIZE                   # 354,048
TOTAL_PARAM_BYTES  = TOTAL_PARAM_FLOATS * 4                           # 1,416,192 B (1.35 MiB)


# ==============================================================================
# Universal LFM-NPU Micro-Instruction Table (`NpuProgHeader` + `NpuLayerDesc`)
# Matches `hls_src/lfm2_types.h` bit-for-bit (`LAYER_OP_LOAD_PROG = 7`)
# ==============================================================================
NPU_LAYER_SHORT_CONV = 0
NPU_LAYER_FULL_GQA   = 1
NPU_LAYER_SWA_GQA    = 2

ROPE_MODE_LFM2_64       = 0
ROPE_MODE_LFM3_FULL_128 = 1
ROPE_MODE_LFM3_SWA_128  = 2

DESC_FLAG_W4_OP         = (1 << 0)
DESC_FLAG_W4_FFN        = (1 << 1)
DESC_FLAG_SANDWICH_NORM = (1 << 2)
DESC_FLAG_ATTN_GATE     = (1 << 3)


def pack_prog_header_u64(
    num_layers: int,
    lm_head_num_chunks: int,
    lm_head_chunk_vocab: int,
    sliding_window: int,
    model_hidden_dim: int,
    lm_head_w_base: int,
    final_norm_p_base: int,
) -> Tuple[int, int]:
    w0 = (
        (int(num_layers) & 0xFF)
        | ((int(lm_head_num_chunks) & 0xFF) << 8)
        | ((int(lm_head_chunk_vocab) & 0xFFFF) << 16)
        | ((int(sliding_window) & 0xFFFF) << 32)
        | ((int(model_hidden_dim) & 0xFFFF) << 48)
    )
    w1 = (int(lm_head_w_base) & 0xFFFFFFFF) | ((int(final_norm_p_base) & 0xFFFFFFFF) << 32)
    return w0, w1


def pack_layer_desc_u64(
    layer_type: int,
    rope_mode: int,
    flags: int,
    slot: int,
    conv_kernel: int,
    num_kv_heads: int,
    hidden_dim: int,
    ffn_dim: int,
    w_base: int,
    p_base: int,
) -> Tuple[int, int]:
    lo = (
        (int(layer_type) & 0xF)
        | ((int(rope_mode) & 0xF) << 4)
        | ((int(flags) & 0xFF) << 8)
        | ((int(slot) & 0xFF) << 16)
        | ((int(conv_kernel) & 0xF) << 24)
        | ((int(num_kv_heads) & 0xF) << 28)
        | ((int(hidden_dim) & 0xFFFF) << 32)
        | ((int(ffn_dim) & 0xFFFF) << 48)
    )
    hi = (int(w_base) & 0xFFFFFFFF) | ((int(p_base) & 0xFFFFFFFF) << 32)
    return lo, hi


def build_lfm2_prog_table_u64() -> np.ndarray:
    """Builds the 34 x uint64 (`288 B`) micro-instruction table for LFM2-350M."""
    w_bases, p_bases = compute_layer_bases()
    words: List[int] = list(
        pack_prog_header_u64(
            num_layers=NUM_LAYERS,
            lm_head_num_chunks=LM_HEAD_NUM_CHUNKS,
            lm_head_chunk_vocab=LM_HEAD_CHUNK_VOCAB,
            sliding_window=0,
            model_hidden_dim=HIDDEN_SIZE,
            lm_head_w_base=LM_HEAD_W_BASE,
            final_norm_p_base=FINAL_NORM_P_BASE,
        )
    )
    sc_slot = 0
    gqa_slot = 0
    for l in range(NUM_LAYERS):
        is_attn = l in FULL_ATTN_SET
        if is_attn:
            lo, hi = pack_layer_desc_u64(
                layer_type=NPU_LAYER_FULL_GQA,
                rope_mode=ROPE_MODE_LFM2_64,
                flags=DESC_FLAG_W4_FFN,
                slot=gqa_slot,
                conv_kernel=3,
                num_kv_heads=8,
                hidden_dim=HIDDEN_SIZE,
                ffn_dim=INTERMEDIATE_SIZE,
                w_base=w_bases[l],
                p_base=p_bases[l],
            )
            gqa_slot += 1
        else:
            lo, hi = pack_layer_desc_u64(
                layer_type=NPU_LAYER_SHORT_CONV,
                rope_mode=ROPE_MODE_LFM2_64,
                flags=DESC_FLAG_W4_FFN,
                slot=sc_slot,
                conv_kernel=3,
                num_kv_heads=8,
                hidden_dim=HIDDEN_SIZE,
                ffn_dim=INTERMEDIATE_SIZE,
                w_base=w_bases[l],
                p_base=p_bases[l],
            )
            sc_slot += 1
        words.extend([lo, hi])
    return np.array(words, dtype=np.uint64)


LFM3_LAYER_TYPES = [
    "conv", "conv", "full_attention", "conv", "sliding_attention", "conv",
    "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv",
    "sliding_attention", "conv", "full_attention", "conv", "sliding_attention", "conv",
    "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv",
]


def build_lfm3_prog_table_u64(
    num_layers: int = 24,
    w4_op: bool = True,
    lm_head_num_chunks: int = 25,
    lm_head_chunk_vocab: int = 5120,
) -> Tuple[np.ndarray, List[int], List[int], int, int]:
    """
    Builds the micro-instruction table (`NpuProgHeader` + `NpuLayerDesc[num_layers]`)
    and deterministic per-layer `(w_bases, p_bases, lm_head_w_base, final_norm_p_base)`
    for `LFM3-VL-2B` / `LFM3-Omni-2B` (`H=2048, F=7680, K=7, D=128, W=256`).
    """
    H = 2048
    F = 7680
    K = 7
    D = 128
    KV_DIM_3 = 512

    def w_words(out_d: int, in_d: int, is_w4: bool) -> int:
        w8 = (out_d // 8) * (in_d // 32)
        return (w8 // 2) if is_w4 else w8

    sc_w_stride = (
        w_words(3 * H, H, w4_op)
        + w_words(H, H, w4_op)
        + w_words(F, H, True)
        + w_words(F, H, True)
        + w_words(H, F, True)
    )
    gqa_w_stride = (
        w_words(H, H, w4_op)
        + w_words(KV_DIM_3, H, w4_op)
        + w_words(KV_DIM_3, H, w4_op)
        + w_words(H, H, w4_op)
        + w_words(F, H, True)
        + w_words(F, H, True)
        + w_words(H, F, True)
        + w_words(16, H, False)  # gate_proj [16, 2048] is always W8 (128 words/ch)
    )
    # Exact algebraic `param_ddr` float strides (`lfm2_layer_top.cpp`):
    # ShortConv: op_norm(H) + ffn_norm(H) + in_ws(3H) + conv_w(H*K) + out_ws(H) + w1_ws(F) + w3_ws(F) + w2_ws(H) + post_op(H) + post_fn(H)
    sc_p_stride = (9 + K) * H + 2 * F  # 48,128 floats
    # GQA/SWA: op_norm(H) + ffn_norm(H) + q_norm(D) + k_norm(D) + q_ws(H) + k_ws(512) + v_ws(512) + o_ws(H) + w1_ws(F) + w3_ws(F) + w2_ws(H) + post_op(H) + post_fn(H) + gate_ws(16)
    gqa_p_stride = 7 * H + 2 * D + 2 * KV_DIM_3 + 2 * F + 16  # 30,992 floats

    w_bases: List[int] = []
    p_bases: List[int] = []
    cur_w = 0
    cur_p = 0
    sc_slot = 0
    gqa_slot = 0
    desc_words: List[int] = []

    op_flag = DESC_FLAG_W4_OP if w4_op else 0
    sc_flags = op_flag | DESC_FLAG_W4_FFN | DESC_FLAG_SANDWICH_NORM
    gqa_flags = op_flag | DESC_FLAG_W4_FFN | DESC_FLAG_SANDWICH_NORM | DESC_FLAG_ATTN_GATE

    for l in range(num_layers):
        ltype_str = LFM3_LAYER_TYPES[l]
        w_bases.append(cur_w)
        p_bases.append(cur_p)
        if ltype_str == "conv":
            lo, hi = pack_layer_desc_u64(
                layer_type=NPU_LAYER_SHORT_CONV,
                rope_mode=ROPE_MODE_LFM2_64,
                flags=sc_flags,
                slot=sc_slot,
                conv_kernel=K,
                num_kv_heads=8,
                hidden_dim=H,
                ffn_dim=F,
                w_base=cur_w,
                p_base=cur_p,
            )
            sc_slot += 1
            cur_w += sc_w_stride
            cur_p += sc_p_stride
        else:
            is_swa = ltype_str == "sliding_attention"
            lo, hi = pack_layer_desc_u64(
                layer_type=NPU_LAYER_SWA_GQA if is_swa else NPU_LAYER_FULL_GQA,
                rope_mode=ROPE_MODE_LFM3_SWA_128 if is_swa else ROPE_MODE_LFM3_FULL_128,
                flags=gqa_flags,
                slot=gqa_slot,
                conv_kernel=K,
                num_kv_heads=4,
                hidden_dim=H,
                ffn_dim=F,
                w_base=cur_w,
                p_base=cur_p,
            )
            gqa_slot += 1
            cur_w += gqa_w_stride
            cur_p += gqa_p_stride
        desc_words.extend([lo, hi])

    hdr_words = list(
        pack_prog_header_u64(
            num_layers=num_layers,
            lm_head_num_chunks=lm_head_num_chunks,
            lm_head_chunk_vocab=lm_head_chunk_vocab,
            sliding_window=256,
            model_hidden_dim=H,
            lm_head_w_base=cur_w,
            final_norm_p_base=cur_p,
        )
    )
    prog_u64 = np.array(hdr_words + desc_words, dtype=np.uint64)
    return prog_u64, w_bases, p_bases, cur_w, cur_p


def compute_layer_bases() -> Tuple[List[int], List[int]]:
    w_bases: List[int] = []
    p_bases: List[int] = []
    n_sc = 0
    n_gqa = 0
    for l in range(NUM_LAYERS):
        w_bases.append(n_sc * SC_LAYER_W_STRIDE + n_gqa * GQA_LAYER_W_STRIDE)
        p_bases.append(n_sc * SC_LAYER_P_STRIDE + n_gqa * GQA_LAYER_P_STRIDE)
        if l in FULL_ATTN_SET:
            n_gqa += 1
        else:
            n_sc += 1
    return w_bases, p_bases


def quantize_weight_w8(w_fp32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric per-output-channel INT8 [-127, 127]."""
    w = np.ascontiguousarray(w_fp32, dtype=np.float32)
    amax = np.max(np.abs(w), axis=1)
    safe = amax > 1e-12
    w_scale = np.where(safe, amax / 127.0, 1.0).astype(np.float32)
    inv_s = np.where(safe, 127.0 / np.maximum(amax, 1e-12), 0.0).astype(np.float32)

    scaled = w * inv_s[:, None]
    rounded = np.where(scaled >= 0.0, np.floor(scaled + 0.5), np.ceil(scaled - 0.5))
    w_q = np.clip(rounded, -127, 127).astype(np.int8)
    return np.ascontiguousarray(w_q), np.ascontiguousarray(w_scale)


def quantize_weight_w4_sym15(
    w_fp32: np.ndarray, alphas: Tuple[float, ...] = (0.78, 0.82, 0.86, 0.90, 0.95, 1.00)
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-row optimal-clipping W4 quantization into 4-bit `W4_SYM15_LUT` indices (0..14)."""
    w = np.ascontiguousarray(w_fp32, dtype=np.float32)
    out_dim, in_dim = w.shape
    amax = np.max(np.abs(w), axis=1)
    safe = amax > 1e-12
    base_s = np.where(safe, amax / 127.0, 1.0).astype(np.float32)

    best_idx = np.full((out_dim, in_dim), 7, dtype=np.uint8)
    best_s = base_s.copy()
    best_err = np.full(out_dim, np.inf, dtype=np.float32)
    lut_f32 = W4_SYM15_LUT.astype(np.float32)

    for alpha in alphas:
        cand_s = (base_s * np.float32(alpha)).astype(np.float32)
        inv_s = np.where(safe, 1.0 / cand_s, 0.0).astype(np.float32)
        q_int = np.clip(np.rint(w * inv_s[:, None]), -127, 127).astype(np.int16) + 128
        idx = LUT_INT8_TO_SYM15_IDX[q_int]
        deq = lut_f32[idx] * cand_s[:, None]
        err = np.sum((w - deq) ** 2, axis=1)
        better = err < best_err
        if np.any(better):
            best_err[better] = err[better]
            best_s[better] = cand_s[better]
            best_idx[better] = idx[better]

    return np.ascontiguousarray(best_idx), np.ascontiguousarray(best_s)


def deinterleave_v1_in_proj(
    stream_wq: np.ndarray, stream_ws: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    num_groups = HIDDEN_SIZE // GEMV_TILE_OUT  # 64
    raw_wq = (
        stream_wq.reshape(num_groups, 3, GEMV_TILE_OUT, HIDDEN_SIZE)
        .transpose(1, 0, 2, 3)
        .reshape(IN_PROJ_OUT_SIZE, HIDDEN_SIZE)
    )
    raw_ws = (
        stream_ws.reshape(num_groups, 3, GEMV_TILE_OUT)
        .transpose(1, 0, 2)
        .reshape(IN_PROJ_OUT_SIZE)
    )
    return np.ascontiguousarray(raw_wq), np.ascontiguousarray(raw_ws)


def write_8ch_w8_matrix(w_ch_bufs: List[np.ndarray], word_off: int, w_q: np.ndarray) -> None:
    """Splits `w_q` `[out_dim, in_dim]` into 8 row slices and writes at `word_off * 32` bytes."""
    out_dim, in_dim = w_q.shape
    assert out_dim % 8 == 0 and in_dim % 32 == 0
    ch_rows = out_dim // 8
    ch_bytes = ch_rows * in_dim
    byte_off = word_off * 32
    slices = np.ascontiguousarray(w_q, dtype=np.int8).reshape(8, ch_rows, in_dim)
    for ch in range(8):
        w_ch_bufs[ch][byte_off : byte_off + ch_bytes] = slices[ch].view(np.uint8).reshape(-1)


def write_8ch_w4_matrix(w_ch_bufs: List[np.ndarray], word_off: int, w_idx4: np.ndarray) -> None:
    """Splits `w_idx4` `[out_dim, in_dim]` into 8 channels and packs row-pairs `(2*p, 2*p+1)` into nibbles."""
    out_dim, in_dim = w_idx4.shape
    assert out_dim % 16 == 0 and in_dim % 32 == 0
    ch_rows = out_dim // 8
    row_pairs = ch_rows // 2
    ch_bytes = row_pairs * in_dim
    byte_off = word_off * 32
    slices = np.ascontiguousarray(w_idx4, dtype=np.uint8).reshape(8, row_pairs, 2, in_dim)
    for ch in range(8):
        even_rows = slices[ch, :, 0, :] & 0x0F
        odd_rows = (slices[ch, :, 1, :] & 0x0F) << 4
        packed = (even_rows | odd_rows).reshape(-1)
        w_ch_bufs[ch][byte_off : byte_off + ch_bytes] = packed


def convert_existing_to_v3(deploy_dir: str) -> None:
    weights_dir = os.path.join(deploy_dir, "weights")
    v1_manifest_path = os.path.join(weights_dir, "weight_offsets.json")
    if not os.path.exists(v1_manifest_path):
        raise FileNotFoundError(f"V1 manifest not found: {v1_manifest_path}")

    with open(v1_manifest_path, "r", encoding="utf-8") as f:
        v1_manifest = json.load(f)

    print(
        f"[1/3] Allocating V3 8-channel Mixed W4/W8 buffers "
        f"(8 x {TOTAL_W_BYTES_CH / 1024**2:.2f} MiB = {8 * TOTAL_W_BYTES_CH / 1024**2:.2f} MiB)..."
    )
    w_ch_bufs = [np.zeros(TOTAL_W_BYTES_CH, dtype=np.uint8) for _ in range(8)]
    param_buf = np.zeros(TOTAL_PARAM_FLOATS, dtype=np.float32)

    w0_v1_path = os.path.join(deploy_dir, v1_manifest["axi_bundles"]["gmem_w0"]["file"])
    w1_v1_path = os.path.join(deploy_dir, v1_manifest["axi_bundles"]["gmem_w1"]["file"])
    p_v1_path = os.path.join(deploy_dir, v1_manifest["axi_bundles"]["gmem_param"]["file"])

    w0_v1 = np.memmap(w0_v1_path, dtype=np.int8, mode="r")
    w1_v1 = np.memmap(w1_v1_path, dtype=np.int8, mode="r")
    p_v1_u8 = np.memmap(p_v1_path, dtype=np.uint8, mode="r")

    def read_v1_wq(reg_info: Dict[str, object]) -> np.ndarray:
        src = w0_v1 if reg_info["bundle"] == "gmem_w0" else w1_v1
        off = int(reg_info["offset"])
        nbytes = int(reg_info["nbytes"])
        shape = tuple(int(x) for x in reg_info["shape"])
        return np.array(src[off : off + nbytes], dtype=np.int8).reshape(shape)

    def read_v1_f32(reg_info: Dict[str, object]) -> np.ndarray:
        off = int(reg_info["offset"])
        nbytes = int(reg_info["nbytes"])
        return np.frombuffer(p_v1_u8[off : off + nbytes], dtype=np.float32).copy()

    w_bases, p_bases = compute_layer_bases()

    print("[2/3] Converting 16 layers (W8 Conv/Attn + W4 SYM15 FFN) + W4 65536x1024 LM-Head...")
    for l_meta in v1_manifest["layers"]:
        l = int(l_meta["layer_idx"])
        regs = l_meta["registers"]
        wb = w_bases[l]
        pb = p_bases[l]
        is_attn = l in FULL_ATTN_SET

        param_buf[pb + 0 : pb + 1024] = read_v1_f32(regs["op_norm_w_ddr"])
        param_buf[pb + 1024 : pb + 2048] = read_v1_f32(regs["ffn_norm_w_ddr"])

        w1_fp32 = read_v1_wq(regs["w1_wq_ddr"]).astype(np.float32) * read_v1_f32(regs["w1_wscale_ddr"])[:, None]
        w3_fp32 = read_v1_wq(regs["w3_wq_ddr"]).astype(np.float32) * read_v1_f32(regs["w3_wscale_ddr"])[:, None]
        w2_fp32 = read_v1_wq(regs["w2_wq_ddr"]).astype(np.float32) * read_v1_f32(regs["w2_wscale_ddr"])[:, None]

        w1_idx4, w1_ws = quantize_weight_w4_sym15(w1_fp32)
        w3_idx4, w3_ws = quantize_weight_w4_sym15(w3_fp32)
        w2_idx4, w2_ws = quantize_weight_w4_sym15(w2_fp32)

        if not is_attn:
            in_wq_raw, in_ws_raw = deinterleave_v1_in_proj(
                read_v1_wq(regs["in_proj_wq_ddr"]),
                read_v1_f32(regs["in_proj_wscale_ddr"]),
            )
            write_8ch_w8_matrix(w_ch_bufs, wb + SC_WOFF_IN_PROJ, in_wq_raw)
            write_8ch_w8_matrix(w_ch_bufs, wb + SC_WOFF_OUT_PROJ, read_v1_wq(regs["out_proj_wq_ddr"]))
            write_8ch_w4_matrix(w_ch_bufs, wb + SC_WOFF_W1, w1_idx4)
            write_8ch_w4_matrix(w_ch_bufs, wb + SC_WOFF_W3, w3_idx4)
            write_8ch_w4_matrix(w_ch_bufs, wb + SC_WOFF_W2, w2_idx4)

            param_buf[pb + SC_POFF_IN_PROJ_WS : pb + SC_POFF_IN_PROJ_WS + 3072] = in_ws_raw
            param_buf[pb + SC_POFF_CONV_W : pb + SC_POFF_CONV_W + 3072] = read_v1_f32(regs["conv_w_ddr"])
            param_buf[pb + SC_POFF_OUT_PROJ_WS : pb + SC_POFF_OUT_PROJ_WS + 1024] = read_v1_f32(regs["out_proj_wscale_ddr"])
            param_buf[pb + SC_POFF_W1_WS : pb + SC_POFF_W1_WS + 4608] = w1_ws
            param_buf[pb + SC_POFF_W3_WS : pb + SC_POFF_W3_WS + 4608] = w3_ws
            param_buf[pb + SC_POFF_W2_WS : pb + SC_POFF_W2_WS + 1024] = w2_ws
        else:
            write_8ch_w8_matrix(w_ch_bufs, wb + GQA_WOFF_Q_PROJ, read_v1_wq(regs["q_proj_wq_ddr"]))
            write_8ch_w8_matrix(w_ch_bufs, wb + GQA_WOFF_K_PROJ, read_v1_wq(regs["k_proj_wq_ddr"]))
            write_8ch_w8_matrix(w_ch_bufs, wb + GQA_WOFF_V_PROJ, read_v1_wq(regs["v_proj_wq_ddr"]))
            write_8ch_w8_matrix(w_ch_bufs, wb + GQA_WOFF_OUT_PROJ, read_v1_wq(regs["out_proj_wq_ddr"]))
            write_8ch_w4_matrix(w_ch_bufs, wb + GQA_WOFF_W1, w1_idx4)
            write_8ch_w4_matrix(w_ch_bufs, wb + GQA_WOFF_W3, w3_idx4)
            write_8ch_w4_matrix(w_ch_bufs, wb + GQA_WOFF_W2, w2_idx4)

            param_buf[pb + GQA_POFF_Q_NORM : pb + GQA_POFF_Q_NORM + 64] = read_v1_f32(regs["q_norm_w_ddr"])
            param_buf[pb + GQA_POFF_K_NORM : pb + GQA_POFF_K_NORM + 64] = read_v1_f32(regs["k_norm_w_ddr"])
            param_buf[pb + GQA_POFF_Q_PROJ_WS : pb + GQA_POFF_Q_PROJ_WS + 1024] = read_v1_f32(regs["q_proj_wscale_ddr"])
            param_buf[pb + GQA_POFF_K_PROJ_WS : pb + GQA_POFF_K_PROJ_WS + 512] = read_v1_f32(regs["k_proj_wscale_ddr"])
            param_buf[pb + GQA_POFF_V_PROJ_WS : pb + GQA_POFF_V_PROJ_WS + 512] = read_v1_f32(regs["v_proj_wscale_ddr"])
            param_buf[pb + GQA_POFF_OUT_PROJ_WS : pb + GQA_POFF_OUT_PROJ_WS + 1024] = read_v1_f32(regs["out_proj_wscale_ddr"])
            param_buf[pb + GQA_POFF_W1_WS : pb + GQA_POFF_W1_WS + 4608] = w1_ws
            param_buf[pb + GQA_POFF_W3_WS : pb + GQA_POFF_W3_WS + 4608] = w3_ws
            param_buf[pb + GQA_POFF_W2_WS : pb + GQA_POFF_W2_WS + 1024] = w2_ws

    # Final RMSNorm + 16 x 4096-row LM-Head chunks in W4
    fnorm_path = os.path.join(deploy_dir, v1_manifest["ps_weights"]["final_norm"]["file"])
    param_buf[FINAL_NORM_P_BASE : FINAL_NORM_P_BASE + HIDDEN_SIZE] = np.load(fnorm_path).astype(np.float32)

    if v1_manifest["ps_weights"].get("tie_word_embeddings", True):
        lm_path = os.path.join(deploy_dir, v1_manifest["ps_weights"]["embed_tokens"]["file"])
    else:
        lm_path = os.path.join(deploy_dir, v1_manifest["ps_weights"]["lm_head"]["file"])
    lm_fp16 = np.load(lm_path, mmap_mode="r")

    for blk in range(LM_HEAD_NUM_CHUNKS):
        r0 = blk * LM_HEAD_CHUNK_VOCAB
        r1 = r0 + LM_HEAD_CHUNK_VOCAB
        chunk_idx4, chunk_ws = quantize_weight_w4_sym15(lm_fp16[r0:r1].astype(np.float32))
        write_8ch_w4_matrix(w_ch_bufs, LM_HEAD_W_BASE + blk * LM_HEAD_CHUNK_W_CH, chunk_idx4)
        param_buf[LM_HEAD_WS_P_BASE + r0 : LM_HEAD_WS_P_BASE + r1] = chunk_ws

    print("[3/3] Writing V3 8-channel binaries & weight_offsets_v3.json...")
    for ch in range(8):
        out_w = os.path.join(weights_dir, f"gmem_w{ch}_v3.bin")
        with open(out_w, "wb") as fw:
            fw.write(memoryview(w_ch_bufs[ch]))
    out_p = os.path.join(weights_dir, "gmem_param_v3.bin")
    with open(out_p, "wb") as fp:
        fp.write(memoryview(param_buf))

    # Write programmable micro-instruction tables (`prog_inst.bin`) for LFM2-350M & LFM3-VL-2B
    prog_lfm2 = build_lfm2_prog_table_u64()
    prog_lfm3, _, _, _, _ = build_lfm3_prog_table_u64(num_layers=24, w4_op=True)
    prog_path = os.path.join(weights_dir, "prog_inst.bin")
    prog_lfm2_path = os.path.join(weights_dir, "prog_inst_lfm2_350m.bin")
    prog_lfm3_path = os.path.join(weights_dir, "prog_inst_lfm3_vl_2b.bin")
    for pth, arr in ((prog_path, prog_lfm2), (prog_lfm2_path, prog_lfm2), (prog_lfm3_path, prog_lfm3)):
        with open(pth, "wb") as fprog:
            fprog.write(memoryview(arr))

    v3_manifest = {
        "format_version": 3,
        "model_id": v1_manifest["model_id"],
        "architecture": {
            **v1_manifest["architecture"],
            "max_seq_len": DEFAULT_MAX_SEQ_LEN,
            "num_w_channels": NUM_W_CHANNELS,
            "ps_w_channels": 5,
            "pl_w_channels": 3,
            "ps_axi_ports": ["S_AXI_HP0_FPD", "S_AXI_HP1_FPD", "S_AXI_HP2_FPD", "S_AXI_HP3_FPD", "S_AXI_HPC0_FPD"],
            "mixed_precision": "W4_SYM15_FFN_LMHEAD_W8_ATTN_CONV",
            "max_prefill_batch": MAX_PREFILL_BATCH,
            "lm_head_offloaded": True,
            "universal_npu_prog_table": True,
        },
        "v3_prog_inst": {
            "file": "weights/prog_inst.bin",
            "lfm2_350m_file": "weights/prog_inst_lfm2_350m.bin",
            "lfm3_vl_2b_file": "weights/prog_inst_lfm3_vl_2b.bin",
            "total_u64_words": int(prog_lfm2.size),
            "total_bytes": int(prog_lfm2.nbytes),
            "op_mode": 7,
        },
        "v3_bundles": {
            f"gmem_w{ch}": {
                "file": f"weights/gmem_w{ch}_v3.bin",
                "total_bytes": TOTAL_W_BYTES_CH,
                "total_w256_words": TOTAL_W_WORDS_CH,
                "memory_domain": "PS_DDR4" if ch < 5 else "PL_DDR4",
            }
            for ch in range(8)
        },
        "v3_param": {
            "file": "weights/gmem_param_v3.bin",
            "total_bytes": TOTAL_PARAM_BYTES,
            "total_floats": TOTAL_PARAM_FLOATS,
            "memory_domain": "PS_DDR4",
        },
        "ps_weights": v1_manifest["ps_weights"],
    }
    v3_json_path = os.path.join(weights_dir, "weight_offsets_v3.json")
    with open(v3_json_path, "w", encoding="utf-8") as jf:
        json.dump(v3_manifest, jf, indent=2, ensure_ascii=False)

    print("==========================================================================")
    print("[SUCCESS] V3 Universal LFM-NPU 8-Channel Mixed W4/W8 Package Ready!")
    for ch in range(8):
        dom = "PS DDR4" if ch < 5 else "PL DDR4"
        print(f"  gmem_w{ch}_v3.bin ({dom}) : {TOTAL_W_BYTES_CH:,} B ({TOTAL_W_BYTES_CH / 1024**2:.2f} MiB)")
    print(f"  gmem_param_v3.bin         : {TOTAL_PARAM_BYTES:,} B ({TOTAL_PARAM_BYTES / 1024**2:.2f} MiB)")
    print(f"  prog_inst_lfm2_350m.bin   : {prog_lfm2.nbytes:,} B ({prog_lfm2.size} x uint64)")
    print(f"  prog_inst_lfm3_vl_2b.bin  : {prog_lfm3.nbytes:,} B ({prog_lfm3.size} x uint64)")
    print(f"  weight_offsets_v3         : {v3_json_path}")
    print("==========================================================================")


def pack_lfm3_vl_2b_for_pynq(
    model_dir: str,
    out_dir: str,
    num_layers: int = 24,
    w4_op: bool = True,
) -> None:
    """
    Packs `LiquidAI/LFM3-VL-2B` (`model.safetensors`) into the Universal LFM-NPU
    8-channel DDR layout (`gmem_w0_lfm3.bin .. gmem_w7_lfm3.bin`, `gmem_param_lfm3.bin`,
    `prog_inst_lfm3.bin`, `embed_tokens_fp16.npy`, `tokenizer/tokenizer.json`,
    `weight_offsets_lfm3.json`).
    Uses PyTorch CUDA if available for ~50x faster optimal-clipping W4 quantization.
    """
    import shutil
    import time
    from safetensors import safe_open
    import torch

    t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    st_path = os.path.join(model_dir, "model.safetensors")
    if not os.path.exists(st_path):
        raise FileNotFoundError(f"LFM3 model.safetensors not found: {st_path}")

    H = 2048
    F = 7680
    K = 7
    D = 128
    KV_DIM_3 = 512
    LM_CHUNKS = 25
    LM_CHUNK_VOCAB = 5120
    EFF_VOCAB = LM_CHUNKS * LM_CHUNK_VOCAB  # 128,000 (full LFM3 / Omni vocabulary!)

    prog_u64, w_bases, p_bases, lm_w_base, fn_p_base = build_lfm3_prog_table_u64(
        num_layers=num_layers,
        w4_op=w4_op,
        lm_head_num_chunks=LM_CHUNKS,
        lm_head_chunk_vocab=LM_CHUNK_VOCAB,
    )
    lm_chunk_w_ch = (LM_CHUNK_VOCAB // 16) * (H // 32)  # 20,480 words/ch
    total_w_words_ch = lm_w_base + LM_CHUNKS * lm_chunk_w_ch
    total_w_bytes_ch = total_w_words_ch * 32
    total_p_floats = fn_p_base + H + EFF_VOCAB

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lut_t = torch.tensor(W4_SYM15_LUT.astype(np.float32), dtype=torch.float32, device=dev)
    q2idx_t = torch.tensor(LUT_INT8_TO_SYM15_IDX.astype(np.int64), dtype=torch.long, device=dev)
    alphas_t = (0.78, 0.82, 0.86, 0.90, 0.95, 1.00)

    print(
        f"[LFM3/Omni Packer] Device={dev} | Layers={num_layers} (w4_op={w4_op}) | Vocab={EFF_VOCAB:,} ({LM_CHUNKS}x{LM_CHUNK_VOCAB})\n"
        f"  Per-channel weight: {total_w_bytes_ch:,} B ({total_w_bytes_ch / 1024**2:.2f} MiB/ch x 8 = {8 * total_w_bytes_ch / 1024**2:.2f} MiB)\n"
        f"  Parameter buffer  : {total_p_floats * 4:,} B ({total_p_floats * 4 / 1024**2:.2f} MiB)"
    )
    w_ch_bufs = [np.zeros(total_w_bytes_ch, dtype=np.uint8) for _ in range(8)]
    param_buf = np.zeros(total_p_floats, dtype=np.float32)

    def w_words(out_d: int, in_d: int, is_w4: bool) -> int:
        w8 = (out_d // 8) * (in_d // 32)
        return (w8 // 2) if is_w4 else w8

    @torch.no_grad()
    def quant_w4_fast(t_cpu: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        w = t_cpu.to(device=dev, dtype=torch.float32)
        out_dim, in_dim = w.shape
        amax = torch.amax(torch.abs(w), dim=1)
        safe = amax > 1e-12
        base_s = torch.where(safe, amax / 127.0, torch.ones_like(amax))
        best_idx = torch.full((out_dim, in_dim), 7, dtype=torch.uint8, device=dev)
        best_s = base_s.clone()
        best_err = torch.full((out_dim,), float("inf"), dtype=torch.float32, device=dev)
        for alpha in alphas_t:
            cand_s = base_s * float(alpha)
            inv_s = torch.where(safe, 1.0 / cand_s, torch.zeros_like(cand_s))
            q_int = torch.clamp(torch.round(w * inv_s.unsqueeze(1)), -127.0, 127.0).to(torch.long) + 128
            idx = q2idx_t[q_int]
            deq = lut_t[idx] * cand_s.unsqueeze(1)
            err = torch.sum((w - deq) ** 2, dim=1)
            better = err < best_err
            if torch.any(better):
                best_err = torch.where(better, err, best_err)
                best_s = torch.where(better, cand_s, best_s)
                best_idx = torch.where(better.unsqueeze(1), idx.to(torch.uint8), best_idx)
        return best_idx.cpu().numpy(), best_s.cpu().numpy()

    @torch.no_grad()
    def quant_w8_fast(t_cpu: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        w = t_cpu.to(device=dev, dtype=torch.float32)
        amax = torch.amax(torch.abs(w), dim=1)
        safe = amax > 1e-12
        w_scale = torch.where(safe, amax / 127.0, torch.ones_like(amax))
        inv_s = torch.where(safe, 127.0 / torch.clamp(amax, min=1e-12), torch.zeros_like(amax))
        scaled = w * inv_s.unsqueeze(1)
        rounded = torch.where(scaled >= 0.0, torch.floor(scaled + 0.5), torch.ceil(scaled - 0.5))
        w_q = torch.clamp(rounded, -127.0, 127.0).to(torch.int8)
        return w_q.cpu().numpy(), w_scale.cpu().numpy()

    def pack_mat_t(t_raw: torch.Tensor, woff: int, is_w4: bool) -> np.ndarray:
        if is_w4:
            idx4, ws = quant_w4_fast(t_raw)
            write_8ch_w4_matrix(w_ch_bufs, woff, idx4)
            return ws
        wq, ws = quant_w8_fast(t_raw)
        write_8ch_w8_matrix(w_ch_bufs, woff, wq)
        return ws

    with safe_open(st_path, framework="pt", device="cpu") as f:
        def get_f32(key: str) -> np.ndarray:
            return f.get_tensor(key).to(torch.float32).numpy()

        for l in range(num_layers):
            pfx = f"model.language_model.layers.{l}"
            ltype = LFM3_LAYER_TYPES[l]
            wb = w_bases[l]
            pb = p_bases[l]
            print(f"  -> Layer {l:02d}/{num_layers - 1:02d} ({ltype})...", flush=True)

            param_buf[pb + 0 : pb + H] = get_f32(f"{pfx}.operator_norm.weight")
            param_buf[pb + H : pb + 2 * H] = get_f32(f"{pfx}.ffn_norm.weight")

            w1_woff = wb + (
                w_words(3 * H, H, w4_op) + w_words(H, H, w4_op)
                if ltype == "conv"
                else w_words(H, H, w4_op) + 2 * w_words(KV_DIM_3, H, w4_op) + w_words(H, H, w4_op)
            )
            w1_ws = pack_mat_t(f.get_tensor(f"{pfx}.feed_forward.w1.weight"), w1_woff, True)
            w3_woff = w1_woff + w_words(F, H, True)
            w3_ws = pack_mat_t(f.get_tensor(f"{pfx}.feed_forward.w3.weight"), w3_woff, True)
            w2_woff = w3_woff + w_words(F, H, True)
            w2_ws = pack_mat_t(f.get_tensor(f"{pfx}.feed_forward.w2.weight"), w2_woff, True)

            if ltype == "conv":
                in_ws = pack_mat_t(f.get_tensor(f"{pfx}.conv.in_proj.weight"), wb, w4_op)
                out_ws = pack_mat_t(f.get_tensor(f"{pfx}.conv.out_proj.weight"), wb + w_words(3 * H, H, w4_op), w4_op)
                conv_w = get_f32(f"{pfx}.conv.conv.weight").reshape(-1)  # [2048 * 7]

                p_in_ws   = 2 * H
                p_conv_w  = 5 * H
                p_out_ws  = (5 + K) * H
                p_w1_ws   = (6 + K) * H
                p_w3_ws   = p_w1_ws + F
                p_w2_ws   = p_w3_ws + F
                p_post_op = p_w2_ws + H
                p_post_fn = p_post_op + H

                param_buf[pb + p_in_ws : pb + p_in_ws + 3 * H] = in_ws
                param_buf[pb + p_conv_w : pb + p_conv_w + H * K] = conv_w
                param_buf[pb + p_out_ws : pb + p_out_ws + H] = out_ws
                param_buf[pb + p_w1_ws : pb + p_w1_ws + F] = w1_ws
                param_buf[pb + p_w3_ws : pb + p_w3_ws + F] = w3_ws
                param_buf[pb + p_w2_ws : pb + p_w2_ws + H] = w2_ws
                param_buf[pb + p_post_op : pb + p_post_op + H] = get_f32(f"{pfx}.post_operator_norm.weight")
                param_buf[pb + p_post_fn : pb + p_post_fn + H] = get_f32(f"{pfx}.post_ffn_norm.weight")
            else:
                q_ws = pack_mat_t(f.get_tensor(f"{pfx}.self_attn.q_proj.weight"), wb, w4_op)
                k_woff = wb + w_words(H, H, w4_op)
                k_ws = pack_mat_t(f.get_tensor(f"{pfx}.self_attn.k_proj.weight"), k_woff, w4_op)
                v_woff = k_woff + w_words(KV_DIM_3, H, w4_op)
                v_ws = pack_mat_t(f.get_tensor(f"{pfx}.self_attn.v_proj.weight"), v_woff, w4_op)
                o_woff = v_woff + w_words(KV_DIM_3, H, w4_op)
                o_ws = pack_mat_t(f.get_tensor(f"{pfx}.self_attn.o_proj.weight"), o_woff, w4_op)
                gt_woff = w2_woff + w_words(H, F, True)
                gt_ws = pack_mat_t(f.get_tensor(f"{pfx}.self_attn.gate_proj.weight"), gt_woff, False)

                p_qn      = 2 * H
                p_kn      = p_qn + D
                p_q_ws    = p_kn + D
                p_k_ws    = p_q_ws + H
                p_v_ws    = p_k_ws + KV_DIM_3
                p_o_ws    = p_v_ws + KV_DIM_3
                p_w1_ws   = p_o_ws + H
                p_w3_ws   = p_w1_ws + F
                p_w2_ws   = p_w3_ws + F
                p_post_op = p_w2_ws + H
                p_post_fn = p_post_op + H
                p_gt_ws   = p_post_fn + H

                param_buf[pb + p_qn : pb + p_qn + D] = get_f32(f"{pfx}.self_attn.q_norm.weight")
                param_buf[pb + p_kn : pb + p_kn + D] = get_f32(f"{pfx}.self_attn.k_norm.weight")
                param_buf[pb + p_q_ws : pb + p_q_ws + H] = q_ws
                param_buf[pb + p_k_ws : pb + p_k_ws + KV_DIM_3] = k_ws
                param_buf[pb + p_v_ws : pb + p_v_ws + KV_DIM_3] = v_ws
                param_buf[pb + p_o_ws : pb + p_o_ws + H] = o_ws
                param_buf[pb + p_w1_ws : pb + p_w1_ws + F] = w1_ws
                param_buf[pb + p_w3_ws : pb + p_w3_ws + F] = w3_ws
                param_buf[pb + p_w2_ws : pb + p_w2_ws + H] = w2_ws
                param_buf[pb + p_post_op : pb + p_post_op + H] = get_f32(f"{pfx}.post_operator_norm.weight")
                param_buf[pb + p_post_fn : pb + p_post_fn + H] = get_f32(f"{pfx}.post_ffn_norm.weight")
                param_buf[pb + p_gt_ws : pb + p_gt_ws + 16] = gt_ws

        print(f"  -> Packing Final Norm & 25x5120 ({EFF_VOCAB:,}x{H}) W4 LM-Head + FP16 Embed Tokens...", flush=True)
        param_buf[fn_p_base : fn_p_base + H] = get_f32("model.language_model.embedding_norm.weight")
        embed_t = f.get_tensor("model.language_model.embed_tokens.weight")
        embed_fp16_np = embed_t[:EFF_VOCAB].to(torch.float16).numpy()
        np.save(os.path.join(out_dir, "embed_tokens_fp16.npy"), embed_fp16_np)
        np.save(os.path.join(out_dir, "final_norm_fp32.npy"), param_buf[fn_p_base : fn_p_base + H])

        for blk in range(LM_CHUNKS):
            r0 = blk * LM_CHUNK_VOCAB
            r1 = r0 + LM_CHUNK_VOCAB
            chunk_idx4, chunk_ws = quant_w4_fast(embed_t[r0:r1])
            write_8ch_w4_matrix(w_ch_bufs, lm_w_base + blk * lm_chunk_w_ch, chunk_idx4)
            param_buf[fn_p_base + H + r0 : fn_p_base + H + r1] = chunk_ws

    print("  -> Writing 8-channel weight binaries, param binary, prog_inst_lfm3.bin & tokenizer...", flush=True)
    for ch in range(8):
        with open(os.path.join(out_dir, f"gmem_w{ch}_lfm3.bin"), "wb") as fw:
            fw.write(memoryview(w_ch_bufs[ch]))
    with open(os.path.join(out_dir, "gmem_param_lfm3.bin"), "wb") as fp:
        fp.write(memoryview(param_buf))
    with open(os.path.join(out_dir, "prog_inst_lfm3.bin"), "wb") as fprog:
        fprog.write(memoryview(prog_u64))

    # Also keep `pynq_deploy/weights/prog_inst_lfm3_vl_2b.bin` synced if `weights/` exists
    sib_weights_dir = os.path.join(os.path.dirname(os.path.abspath(out_dir)), "weights")
    if os.path.exists(sib_weights_dir):
        with open(os.path.join(sib_weights_dir, "prog_inst_lfm3_vl_2b.bin"), "wb") as fprog2:
            fprog2.write(memoryview(prog_u64))

    tok_out_dir = os.path.join(out_dir, "tokenizer")
    os.makedirs(tok_out_dir, exist_ok=True)
    for tok_fname in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        src_tok = os.path.join(model_dir, tok_fname)
        if os.path.exists(src_tok):
            shutil.copy2(src_tok, os.path.join(tok_out_dir, tok_fname))

    lfm3_manifest = {
        "format_version": 3,
        "model_id": "LiquidAI/LFM3-Omni-2B (LFM3-VL-2B Backbone)",
        "architecture": {
            "model_type": "lfm3",
            "num_layers": num_layers,
            "num_shortconv_layers": sum(1 for x in LFM3_LAYER_TYPES[:num_layers] if x == "conv"),
            "num_gqa_layers": sum(1 for x in LFM3_LAYER_TYPES[:num_layers] if x != "conv"),
            "hidden_size": H,
            "intermediate_size": F,
            "conv_kernel": K,
            "head_dim": D,
            "num_q_heads": 16,
            "num_kv_heads": 4,
            "sliding_window": 256,
            "vocab_size": EFF_VOCAB,
            "lm_head_num_chunks": LM_CHUNKS,
            "lm_head_chunk_vocab": LM_CHUNK_VOCAB,
            "layer_types": LFM3_LAYER_TYPES[:num_layers],
            "w4_op": w4_op,
            "num_w_channels": 8,
            "ps_w_channels": 5,
            "pl_w_channels": 3,
        },
        "v3_prog_inst": {
            "file": "weights_lfm3/prog_inst_lfm3.bin",
            "total_u64_words": int(prog_u64.size),
            "total_bytes": int(prog_u64.nbytes),
            "op_mode": 7,
        },
        "v3_bundles": {
            f"gmem_w{ch}": {
                "file": f"weights_lfm3/gmem_w{ch}_lfm3.bin",
                "total_bytes": total_w_bytes_ch,
                "total_w256_words": total_w_words_ch,
                "memory_domain": "PS_DDR4" if ch < 5 else "PL_DDR4",
            }
            for ch in range(8)
        },
        "v3_param": {
            "file": "weights_lfm3/gmem_param_lfm3.bin",
            "total_bytes": total_p_floats * 4,
            "total_floats": total_p_floats,
            "memory_domain": "PS_DDR4",
        },
        "ps_weights": {
            "tie_word_embeddings": True,
            "embed_tokens": {
                "file": "weights_lfm3/embed_tokens_fp16.npy",
                "shape": [EFF_VOCAB, H],
                "dtype": "float16",
            },
            "final_norm": {
                "file": "weights_lfm3/final_norm_fp32.npy",
                "shape": [H],
                "dtype": "float32",
            },
        },
    }
    manifest_path = os.path.join(out_dir, "weight_offsets_lfm3.json")
    with open(manifest_path, "w", encoding="utf-8") as jf:
        json.dump(lfm3_manifest, jf, indent=2, ensure_ascii=False)

    export_lfm3_vision_encoder(model_dir, out_dir)

    dt = time.perf_counter() - t0
    print("=" * 74)
    print(f"[SUCCESS] Packed LFM3-Omni-2B / LFM3-VL-2B ({num_layers} layers + Vision Encoder) in {dt:.1f}s!")
    print(f"  Output dir        : {out_dir}")
    print(f"  gmem_w0..w7_lfm3  : 8 x {total_w_bytes_ch:,} B ({total_w_bytes_ch / 1024**2:.2f} MiB/ch)")
    print(f"  gmem_param_lfm3   : {total_p_floats * 4:,} B ({total_p_floats * 4 / 1024**2:.2f} MiB)")
    print(f"  prog_inst_lfm3    : {prog_u64.nbytes} B ({prog_u64.size} x uint64)")
    print(f"  embed_tokens_fp16 : {embed_fp16_np.nbytes / 1024**2:.2f} MiB ({EFF_VOCAB}x{H})")
    print("=" * 74)


def export_lfm3_vision_encoder(model_dir: str, out_dir: str) -> None:
    """
    Exports `model.vision_tower.*` (14 layers: 8 Gated 2D Conv + 6 Bidirectional GQA)
    and `model.multi_modal_projector.*` into a flat memory-mappable binary
    `vision_encoder_fp16.bin` + `vision_encoder_meta.json` in `out_dir`.
    Requires 0 PyTorch/Transformers dependencies on the PYNQ board!
    """
    from safetensors import safe_open
    import torch

    st_path = os.path.join(model_dir, "model.safetensors")
    bin_path = os.path.join(out_dir, "vision_encoder_fp16.bin")
    meta_path = os.path.join(out_dir, "vision_encoder_meta.json")
    print("  -> Exporting 14-Layer LFM3 Vision Encoder + Multimodal Projector (`vision_encoder_fp16.bin`)...", flush=True)

    tensors_meta: Dict[str, Dict[str, object]] = {}
    byte_offset = 0
    with safe_open(st_path, framework="pt", device="cpu") as f, open(bin_path, "wb") as fb:
        vis_keys = sorted(k for k in f.keys() if not k.startswith("model.language_model."))
        for k in vis_keys:
            t = f.get_tensor(k)
            # Keep 1D norms/biases/3x3 convs in float32 for precision; 2D linear matrices in float16
            if t.ndim <= 1 or "spatial_conv" in k:
                arr = np.ascontiguousarray(t.to(torch.float32).numpy())
                dtype_str = "float32"
            else:
                arr = np.ascontiguousarray(t.to(torch.float16).numpy())
                dtype_str = "float16"
            raw = memoryview(arr).cast("B")
            fb.write(raw)
            tensors_meta[k] = {
                "offset": byte_offset,
                "nbytes": len(raw),
                "shape": list(arr.shape),
                "dtype": dtype_str,
            }
            byte_offset += len(raw)

    meta = {
        "model_type": "lfm3_vl_vision",
        "total_bytes": byte_offset,
        "image_token_id": 125030,
        "vision_start_token_id": 125009,
        "vision_end_token_id": 125010,
        "patch_size": 16,
        "merge_size": 2,
        "temporal_patch_size": 2,
        "downsample_factor": 2,
        "hidden_size": 1024,
        "intermediate_size": 2560,
        "num_hidden_layers": 14,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "layer_types": [
            "conv", "conv", "full_attention", "conv", "full_attention", "conv",
            "full_attention", "conv", "full_attention", "conv", "full_attention",
            "conv", "full_attention", "conv",
        ],
        "tensors": tensors_meta,
    }
    with open(meta_path, "w", encoding="utf-8") as fm:
        json.dump(meta, fm, indent=2)
    print(f"  -> Vision Encoder exported: {byte_offset / 1024**2:.2f} MiB ({len(tensors_meta)} tensors)")


def main():
    parser = argparse.ArgumentParser(description="Universal LFM-NPU 8-Channel Mixed W4/W8 Weight & Micro-Instruction Packer")
    parser.add_argument("--deploy-dir", type=str, default="pynq_deploy", help="Target pynq_deploy directory")
    parser.add_argument(
        "--convert-existing",
        action="store_true",
        help="Convert existing V1/V2 pynq_deploy/weights/ blobs to V3 8-channel W4/W8 format + prog_inst.bin",
    )
    parser.add_argument(
        "--pack-lfm3",
        action="store_true",
        help="Pack LiquidAI/LFM3-VL-2B from models/LFM3-VL-2B into 8-channel binaries + prog_inst_lfm3.bin",
    )
    parser.add_argument("--lfm3-model-dir", type=str, default="models/LFM3-VL-2B")
    parser.add_argument("--lfm3-out-dir", type=str, default="pynq_deploy/weights_lfm3")
    parser.add_argument("--lfm3-layers", type=int, default=24)
    args = parser.parse_args()
    if args.pack_lfm3:
        pack_lfm3_vl_2b_for_pynq(args.lfm3_model_dir, args.lfm3_out_dir, num_layers=args.lfm3_layers)
    else:
        convert_existing_to_v3(args.deploy_dir)


if __name__ == "__main__":
    main()
