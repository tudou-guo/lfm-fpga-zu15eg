#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 1: LFM3-VL-2B / LFM3-Omni-2B Architecture Verifier & C-Sim Golden Vector Generator
- Inspects `e:\LFM\models\LFM3-VL-2B\model.safetensors` tensor shapes & dtypes
- Verifies exact LFM3 operators in FP32:
    1. Layer 0 (`conv`: D=2048, FFN=7680, K=7 causal depthwise conv, Sandwich RMSNorm)
    2. Layer 2 (`full_attention`: D=2048, FFN=7680, 16Q/4KV, head_dim=128, Partial RoPE 0.5 @ theta=1e6,
       Per-Head Sigmoid Output Gate `gate_proj`, Sandwich RMSNorm)
    3. Layer 4 (`sliding_attention`: D=2048, FFN=7680, 16Q/4KV, head_dim=128, Full RoPE 1.0 @ theta=1e4,
       Sliding Window W=256, Per-Head Sigmoid Output Gate `gate_proj`, Sandwich RMSNorm)
- Exports C-Sim golden test vectors to `e:\LFM\02_golden_vectors\lfm3_vl_2b\`
"""

import json
import math
import os
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open


MODEL_DIR = r"e:\LFM\models\LFM3-VL-2B"
OUT_DIR = r"e:\LFM\02_golden_vectors\lfm3_vl_2b"


def dump_bin(tensor_or_arr, filename: str, desc: str, manifest: dict, out_dir: str = OUT_DIR) -> None:
    if isinstance(tensor_or_arr, torch.Tensor):
        arr = tensor_or_arr.detach().cpu().to(torch.float32 if tensor_or_arr.is_floating_point() else tensor_or_arr.dtype).contiguous().numpy()
    else:
        arr = np.ascontiguousarray(tensor_or_arr)
    path = os.path.join(out_dir, filename)
    arr.tofile(path)
    manifest[filename] = {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "num_elements": int(arr.size),
        "num_bytes": int(arr.nbytes),
        "description": desc,
    }


class ExactLfm3RMSNorm(nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float = 1e-5):
        super().__init__()
        self.weight = weight.float()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        var = x_f32.pow(2).mean(-1, keepdim=True)
        return self.weight * (x_f32 * torch.rsqrt(var + self.eps))


def compute_lfm3_rope_cos_sin(
    pos_ids: torch.Tensor,
    head_dim: int = 128,
    rope_theta: float = 1000000.0,
    partial_rotary_factor: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Lfm3RotaryEmbedding.compute_default_rope_parameters + forward (`modeling_lfm3.py` lines 94-125)."""
    rope_angles = int(partial_rotary_factor * head_dim) // 2
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.float32) / head_dim))
    inv_freq = torch.cat((inv_freq, torch.zeros(head_dim // 2 - rope_angles, dtype=torch.float32)))
    freqs = pos_ids.float().unsqueeze(-1) * inv_freq.unsqueeze(0)  # [seq_len, head_dim // 2]
    emb = torch.cat((freqs, freqs), dim=-1)                        # [seq_len, head_dim]
    return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    # q: [1, H_Q, T, D_h], k: [1, H_KV, T, D_h], cos/sin: [T, D_h]
    cos_u = cos.unsqueeze(0).unsqueeze(0).float()
    sin_u = sin.unsqueeze(0).unsqueeze(0).float()
    q_embed = (q.float() * cos_u) + (rotate_half(q.float()) * sin_u)
    k_embed = (k.float() * cos_u) + (rotate_half(k.float()) * sin_u)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


def run_shortconv_layer_seq(
    x_seq: torch.Tensor,  # [1, T, 2048]
    weights: Dict[str, torch.Tensor],
    eps: float = 1e-5,
):
    """Exact sequential reference of `Lfm3DecoderLayer` (ShortConv, K=7, Sandwich Norm)."""
    op_norm = ExactLfm3RMSNorm(weights["operator_norm.weight"], eps)
    post_op_norm = ExactLfm3RMSNorm(weights["post_operator_norm.weight"], eps)
    ffn_norm = ExactLfm3RMSNorm(weights["ffn_norm.weight"], eps)
    post_ffn_norm = ExactLfm3RMSNorm(weights["post_ffn_norm.weight"], eps)

    in_proj_w = weights["conv.in_proj.weight"].float()    # [6144, 2048]
    conv_w = weights["conv.conv.weight"].float()          # [2048, 1, 7]
    out_proj_w = weights["conv.out_proj.weight"].float()  # [2048, 2048]
    w1_w = weights["feed_forward.w1.weight"].float()      # [7680, 2048]
    w3_w = weights["feed_forward.w3.weight"].float()      # [7680, 2048]
    w2_w = weights["feed_forward.w2.weight"].float()      # [2048, 7680]

    D = x_seq.shape[-1]
    K = conv_w.shape[-1]  # 7

    residual = x_seq.float()
    normed = op_norm(residual)
    bcx = F.linear(normed, in_proj_w).transpose(-1, -2)   # [1, 6144, T]
    B, C, x = bcx.chunk(3, dim=-2)                        # each [1, 2048, T]
    bx = B * x                                            # [1, 2048, T]

    # Pre-decode 6-tap history state is the 6 positions prior to the last token (t = T-1)
    T = x_seq.shape[1]
    padded_bx = F.pad(bx, (K - 1, 0))                     # [1, 2048, T + 6]
    # Before last token (t = T-1), history taps [t-6 .. t-1] -> shape [6, 2048]
    state_6tap_in = padded_bx[0, :, T - 1 : T - 1 + 6].transpose(0, 1).contiguous()
    # After last token (t = T-1), updated history taps [t-5 .. t] -> shape [6, 2048]
    state_6tap_out = padded_bx[0, :, T : T + 6].transpose(0, 1).contiguous()

    conv_out = F.conv1d(padded_bx, conv_w, bias=None, padding=0, groups=D)  # [1, 2048, T]
    y_gated = (C * conv_out).transpose(-1, -2).contiguous()                 # [1, T, 2048]
    sc_out = F.linear(y_gated, out_proj_w)                                  # [1, T, 2048]
    sc_post_norm = post_op_norm(sc_out)
    res1 = residual + sc_post_norm

    ffn_in = ffn_norm(res1)
    w1_out = F.linear(ffn_in, w1_w)
    w3_out = F.linear(ffn_in, w3_w)
    swiglu_act = F.silu(w1_out) * w3_out
    w2_out = F.linear(swiglu_act, w2_w)
    ffn_post_norm = post_ffn_norm(w2_out)
    out = res1 + ffn_post_norm

    return {
        "input_last": residual[:, -1:, :],
        "state_6tap_in": state_6tap_in,
        "state_6tap_out": state_6tap_out,
        "op_norm_last": normed[:, -1:, :],
        "sc_out_last": sc_out[:, -1:, :],
        "res1_last": res1[:, -1:, :],
        "output_last": out[:, -1:, :],
        "full_out": out,
    }


def run_attn_layer_seq(
    x_seq: torch.Tensor,  # [1, T, 2048]
    weights: Dict[str, torch.Tensor],
    rope_theta: float,
    partial_rotary_factor: float,
    sliding_window: int = 0,
    eps: float = 1e-5,
):
    """Exact reference of `Lfm3DecoderLayer` (`full_attention` or `sliding_attention`)."""
    op_norm = ExactLfm3RMSNorm(weights["operator_norm.weight"], eps)
    post_op_norm = ExactLfm3RMSNorm(weights["post_operator_norm.weight"], eps)
    ffn_norm = ExactLfm3RMSNorm(weights["ffn_norm.weight"], eps)
    post_ffn_norm = ExactLfm3RMSNorm(weights["post_ffn_norm.weight"], eps)
    q_norm = ExactLfm3RMSNorm(weights["self_attn.q_norm.weight"], eps)
    k_norm = ExactLfm3RMSNorm(weights["self_attn.k_norm.weight"], eps)

    q_w = weights["self_attn.q_proj.weight"].float()        # [2048, 2048]
    k_w = weights["self_attn.k_proj.weight"].float()        # [512, 2048]
    v_w = weights["self_attn.v_proj.weight"].float()        # [512, 2048]
    o_w = weights["self_attn.o_proj.weight"].float()        # [2048, 2048]
    gate_w = weights["self_attn.gate_proj.weight"].float()  # [16, 2048]
    w1_w = weights["feed_forward.w1.weight"].float()        # [7680, 2048]
    w3_w = weights["feed_forward.w3.weight"].float()        # [7680, 2048]
    w2_w = weights["feed_forward.w2.weight"].float()        # [2048, 7680]

    T = x_seq.shape[1]
    H_Q = 16
    H_KV = 4
    D_H = 128
    scaling = D_H ** -0.5

    residual = x_seq.float()
    normed = op_norm(residual)  # [1, T, 2048]

    q_states = q_norm(F.linear(normed, q_w).view(1, T, H_Q, D_H)).transpose(1, 2).contiguous()   # [1, 16, T, 128]
    k_states = k_norm(F.linear(normed, k_w).view(1, T, H_KV, D_H)).transpose(1, 2).contiguous()  # [1, 4, T, 128]
    v_states = F.linear(normed, v_w).view(1, T, H_KV, D_H).transpose(1, 2).contiguous()          # [1, 4, T, 128]

    pos_ids = torch.arange(T, dtype=torch.long)
    cos, sin = compute_lfm3_rope_cos_sin(pos_ids, D_H, rope_theta, partial_rotary_factor)
    q_rope, k_rope = apply_rotary_pos_emb(q_states, k_states, cos, sin)

    # Pre-decode KV cache (first T-1 tokens) and post-decode KV cache (all T tokens)
    k_cache_in = k_rope[:, :, : T - 1, :].contiguous()   # [1, 4, T-1, 128]
    v_cache_in = v_states[:, :, : T - 1, :].contiguous() # [1, 4, T-1, 128]
    k_cache_out = k_rope.contiguous()                    # [1, 4, T, 128]
    v_cache_out = v_states.contiguous()                  # [1, 4, T, 128]

    # Compute last token (pos = T-1) attention with optional sliding_window
    q_last = q_rope[:, :, -1:, :]                        # [1, 16, 1, 128]
    k_rep = repeat_kv(k_cache_out, H_Q // H_KV)          # [1, 16, T, 128]
    v_rep = repeat_kv(v_cache_out, H_Q // H_KV)          # [1, 16, T, 128]

    scores = torch.matmul(q_last, k_rep.transpose(2, 3)) * scaling  # [1, 16, 1, T]
    if sliding_window > 0 and T > sliding_window:
        start_valid = T - sliding_window
        scores[:, :, :, :start_valid] = float("-inf")

    probs = F.softmax(scores, dim=-1, dtype=torch.float32)
    attn_ctx = torch.matmul(probs, v_rep).transpose(1, 2).contiguous()  # [1, 1, 16, 128]

    # Per-head Sigmoid Gate (`gate = torch.sigmoid(self.gate_proj(hidden_states)).unsqueeze(-1)`)
    normed_last = normed[:, -1:, :]                                     # [1, 1, 2048]
    gate = torch.sigmoid(F.linear(normed_last, gate_w)).unsqueeze(-1)   # [1, 1, 16, 1]
    gated_ctx = (attn_ctx * gate).reshape(1, 1, H_Q * D_H).contiguous() # [1, 1, 2048]

    o_out = F.linear(gated_ctx, o_w)                                    # [1, 1, 2048]
    o_post_norm = post_op_norm(o_out)
    res1_last = residual[:, -1:, :] + o_post_norm

    ffn_in = ffn_norm(res1_last)
    w1_out = F.linear(ffn_in, w1_w)
    w3_out = F.linear(ffn_in, w3_w)
    swiglu_act = F.silu(w1_out) * w3_out
    w2_out = F.linear(swiglu_act, w2_w)
    ffn_post_norm = post_ffn_norm(w2_out)
    out_last = res1_last + ffn_post_norm

    return {
        "input_last": residual[:, -1:, :],
        "k_cache_in": k_cache_in,
        "v_cache_in": v_cache_in,
        "k_cache_out": k_cache_out,
        "v_cache_out": v_cache_out,
        "q_rope_last": q_last,
        "k_rope_last": k_rope[:, :, -1:, :],
        "gate_last": gate,
        "gated_ctx_last": gated_ctx,
        "output_last": out_last,
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    st_path = os.path.join(MODEL_DIR, "model.safetensors")
    if not os.path.exists(st_path):
        raise FileNotFoundError(f"Safetensors not found at {st_path}")

    print(f"[1/3] Inspecting {st_path}...")
    tensor_summary = {}
    l0_weights = {}
    l2_weights = {}
    l4_weights = {}

    with safe_open(st_path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        print(f"  -> Total tensors in LFM3-VL-2B: {len(keys)}")
        for k in keys:
            sl = f.get_slice(k)
            tensor_summary[k] = {"shape": list(sl.get_shape()), "dtype": str(sl.get_dtype())}
            if k.startswith("model.language_model.layers.0."):
                sub_k = k[len("model.language_model.layers.0.") :]
                l0_weights[sub_k] = f.get_tensor(k).to(torch.float32)
            elif k.startswith("model.language_model.layers.2."):
                sub_k = k[len("model.language_model.layers.2.") :]
                l2_weights[sub_k] = f.get_tensor(k).to(torch.float32)
            elif k.startswith("model.language_model.layers.4."):
                sub_k = k[len("model.language_model.layers.4.") :]
                l4_weights[sub_k] = f.get_tensor(k).to(torch.float32)

    with open(os.path.join(OUT_DIR, "safetensors_index.json"), "w", encoding="utf-8") as jf:
        json.dump(tensor_summary, jf, indent=2)

    print("  -> Layer 0 (ShortConv K=7) keys:", sorted(l0_weights.keys()))
    print("  -> Layer 2 (Full GQA d=128) keys:", sorted(l2_weights.keys()))
    print("  -> Layer 4 (SWA W=256 d=128) keys:", sorted(l4_weights.keys()))

    print("[2/3] Generating deterministic 7-token sequence (6 past + 1 decode at pos=6) for Layer 0 & Layer 2...")
    torch.manual_seed(2026)
    T_SEQ = 7      # 6 past tokens (fills K=7 conv history of 6 taps!) + 1 current decode token at pos_id = 6
    PAST_LEN = 6
    DECODE_POS = 6
    x_seq = torch.randn(1, T_SEQ, 2048, dtype=torch.float32) * 0.5

    manifest = {}
    dump_bin(
        np.array([PAST_LEN, DECODE_POS], dtype=np.int32),
        "decode_meta_int32.bin",
        "LFM3 Decode metadata: [past_seq_len=6, decode_pos=6]",
        manifest,
    )

    # Layer 0 (ShortConv K=7 + Sandwich Norm)
    l0_res = run_shortconv_layer_seq(x_seq, l0_weights)
    for name, w in l0_weights.items():
        dump_bin(w, f"layer0_{name.replace('.', '_')}.bin", f"LFM3 Layer 0 weight {name}", manifest)
    dump_bin(l0_res["input_last"], "layer0_input.bin", "LFM3 Layer 0 input [1, 1, 2048]", manifest)
    dump_bin(l0_res["state_6tap_in"], "layer0_conv_state_6tap_in.bin", "LFM3 Layer 0 6-tap state in [6, 2048]", manifest)
    dump_bin(l0_res["state_6tap_out"], "layer0_conv_state_6tap_out.bin", "LFM3 Layer 0 6-tap state out [6, 2048]", manifest)
    dump_bin(l0_res["output_last"], "layer0_output.bin", "LFM3 Layer 0 final output [1, 1, 2048]", manifest)

    # Layer 2 (Full GQA 16Q/4KV, d=128, Partial RoPE 0.5 @ 1e6, Head Gate, Sandwich Norm)
    l2_res = run_attn_layer_seq(x_seq, l2_weights, rope_theta=1000000.0, partial_rotary_factor=0.5, sliding_window=0)
    for name, w in l2_weights.items():
        dump_bin(w, f"layer2_{name.replace('.', '_')}.bin", f"LFM3 Layer 2 weight {name}", manifest)
    dump_bin(l2_res["input_last"], "layer2_input.bin", "LFM3 Layer 2 input [1, 1, 2048]", manifest)
    dump_bin(l2_res["k_cache_in"], "layer2_k_cache_in.bin", "LFM3 Layer 2 K cache in [1, 4, 6, 128]", manifest)
    dump_bin(l2_res["v_cache_in"], "layer2_v_cache_in.bin", "LFM3 Layer 2 V cache in [1, 4, 6, 128]", manifest)
    dump_bin(l2_res["k_cache_out"], "layer2_k_cache_out.bin", "LFM3 Layer 2 K cache out [1, 4, 7, 128]", manifest)
    dump_bin(l2_res["v_cache_out"], "layer2_v_cache_out.bin", "LFM3 Layer 2 V cache out [1, 4, 7, 128]", manifest)
    dump_bin(l2_res["output_last"], "layer2_output.bin", "LFM3 Layer 2 final output [1, 1, 2048]", manifest)

    # Layer 4 (Sliding Window Attention W=256, 16Q/4KV, d=128, Full RoPE 1.0 @ 1e4, Head Gate, Sandwich Norm)
    # Test at T_SWA = 300 tokens (past_len = 299, decode_pos = 299 > W=256 so sliding window truncation is actively verified!)
    print("[3/3] Generating 300-token sequence (pos=299 > W=256) for Layer 4 (Sliding Window Attention)...")
    T_SWA = 300
    x_swa_seq = torch.randn(1, T_SWA, 2048, dtype=torch.float32) * 0.5
    l4_res = run_attn_layer_seq(x_swa_seq, l4_weights, rope_theta=10000.0, partial_rotary_factor=1.0, sliding_window=256)
    for name, w in l4_weights.items():
        dump_bin(w, f"layer4_{name.replace('.', '_')}.bin", f"LFM3 Layer 4 weight {name}", manifest)
    dump_bin(l4_res["input_last"], "layer4_input.bin", "LFM3 Layer 4 SWA input at pos=299 [1, 1, 2048]", manifest)
    dump_bin(l4_res["k_cache_in"], "layer4_k_cache_in.bin", "LFM3 Layer 4 K cache in [1, 4, 299, 128]", manifest)
    dump_bin(l4_res["v_cache_in"], "layer4_v_cache_in.bin", "LFM3 Layer 4 V cache in [1, 4, 299, 128]", manifest)
    dump_bin(l4_res["output_last"], "layer4_output.bin", "LFM3 Layer 4 SWA final output at pos=299 [1, 1, 2048]", manifest)

    with open(os.path.join(OUT_DIR, "manifest.json"), "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)

    print("==========================================================================")
    print(f"[SUCCESS] Stage 1 LFM3-VL-2B Golden Vectors exported to: {OUT_DIR}")
    print(f"  -> Layer 0 (ShortConv K=7) output norm : {l0_res['output_last'].norm().item():.4f}")
    print(f"  -> Layer 2 (Full GQA d=128) output norm: {l2_res['output_last'].norm().item():.4f}")
    print(f"  -> Layer 4 (SWA W=256 pos=299) out norm: {l4_res['output_last'].norm().item():.4f}")
    print("==========================================================================")


if __name__ == "__main__":
    main()
