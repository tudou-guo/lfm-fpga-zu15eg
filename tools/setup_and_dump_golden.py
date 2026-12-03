import json
import os
import shutil
import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.models.lfm2.modeling_lfm2 import apply_rotary_pos_emb, repeat_kv

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def dump_bin(tensor_or_arr, filename: str, desc: str, manifest: dict, out_dir: str = "02_golden_vectors"):
    """Save a tensor or numpy array as a contiguous binary file and record metadata in manifest."""
    if isinstance(tensor_or_arr, torch.Tensor):
        arr = tensor_or_arr.detach().cpu().contiguous().numpy()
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


def main():
    # 1. 创建标准工作区目录
    os.makedirs("01_model_ref", exist_ok=True)
    os.makedirs("02_golden_vectors", exist_ok=True)

    model_id = "LiquidAI/LFM2-350M"
    print(f"[1/4] 正在获取 {model_id} 配置与源码...")

    # 保存 config.json
    config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    config.save_pretrained("01_model_ref")

    # 自动定位并复制 transformers 库中的 modeling_lfm2.py 源码到工作区供参考
    tf_path = os.path.dirname(transformers.__file__)
    lfm2_src = os.path.join(tf_path, "models", "lfm2", "modeling_lfm2.py")
    if os.path.exists(lfm2_src):
        shutil.copy(lfm2_src, "01_model_ref/modeling_lfm2.py")
        print("  -> 已成功复制 modeling_lfm2.py 到 01_model_ref/")
    else:
        raise RuntimeError("未找到原生 lfm2 源码，请确保 transformers >= 4.55.0")

    # 2. 加载模型 (FP32, Eager Attention 以保证数学算子完全透明可复现)
    print(f"[2/4] 正在加载 FP32 模型并执行 Prefill 预热历史状态...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float32,
        attn_implementation="eager",
    )
    model.to(device="cpu", dtype=torch.float32)
    model.eval()

    torch.manual_seed(42)
    # 设定 Prefill 历史长度为 4 个 Token (pos = 0, 1, 2, 3)，Decode 阶段输入第 5 个 Token (pos = 4)
    # 这样既填满了 ShortConv 的历史窗口 (L_cache=3，需要前 2 个真实历史状态)，也让 GQA KV Cache 拥有 4 个真实历史位置
    prefill_ids = torch.tensor([[1, 1504, 3829, 9021]], dtype=torch.long)  # shape: [1, 4]
    decode_id = torch.tensor([[4217]], dtype=torch.long)                   # shape: [1, 1]
    past_seq_len = prefill_ids.shape[1]
    decode_pos = past_seq_len

    manifest = {}
    dump_bin(
        np.array([past_seq_len, decode_pos], dtype=np.int32),
        "decode_meta_int32.bin",
        "Decode metadata: [past_seq_len, decode_pos] as int32",
        manifest,
    )

    with torch.no_grad():
        # 2.1 一致性自检：验证 5-Token 全序列前向 vs (4-Token Prefill + 1-Token Decode) 输出完全一致
        full_ids = torch.cat([prefill_ids, decode_id], dim=1)
        full_logits = model(input_ids=full_ids, use_cache=False).logits[:, -1, :]

        # 执行 4-Token Prefill，生成包含真实历史状态的 Lfm2HybridConvCache
        prefill_out = model(input_ids=prefill_ids, use_cache=True)
        past_key_values = prefill_out.past_key_values

        # 在执行 Decode 步之前，深拷贝保存第 0 层 (ShortConv) 和第 2 层 (GQA) 的输入历史状态
        layer0_conv_cache_in = past_key_values.conv_cache[0].clone()  # [1, 1024, 3]
        # 提取硬件实际所需的 2-tap 历史状态 [Bx_{t-2}, Bx_{t-1}] -> shape [2, 1024]
        layer0_conv_state_2tap_in = layer0_conv_cache_in[0, :, 1:].transpose(0, 1).contiguous()

        layer2_k_cache_in = past_key_values.key_cache[2].clone()      # [1, 8, 4, 64]
        layer2_v_cache_in = past_key_values.value_cache[2].clone()    # [1, 8, 4, 64]

        # 通过 forward hook 捕获官方模型在 Decode 单步时进入/离开第 0 层与第 2 层的精确张量
        hooked_io = {}

        def make_hook(tag):
            def _hook(module, args, kwargs, output):
                h_in = args[0] if len(args) > 0 else kwargs["hidden_states"]
                hooked_io[f"{tag}_in"] = h_in.detach().clone()
                hooked_io[f"{tag}_out"] = output.detach().clone()
            return _hook

        h0 = model.model.layers[0].register_forward_hook(make_hook("layer0"), with_kwargs=True)
        h2 = model.model.layers[2].register_forward_hook(make_hook("layer2"), with_kwargs=True)

        cache_position = torch.tensor([decode_pos], dtype=torch.long)
        position_ids = torch.tensor([[decode_pos]], dtype=torch.long)
        decode_out = model(
            input_ids=decode_id,
            past_key_values=past_key_values,
            use_cache=True,
            cache_position=cache_position,
            position_ids=position_ids,
        )
        h0.remove()
        h2.remove()

        prefill_vs_decode_diff = torch.max(torch.abs(full_logits - decode_out.logits[:, 0, :])).item()
        print(f"  -> [PyTorch 自检] Prefill(5) vs Prefill(4)+Decode(1) Logits 最大绝对误差: {prefill_vs_decode_diff:.3e}")
        assert prefill_vs_decode_diff < 1e-4, f"Prefill/Decode 不一致: {prefill_vs_decode_diff}"

        # Decode 执行完毕后的官方更新状态
        official_layer0_conv_cache_out = past_key_values.conv_cache[0].clone()
        official_layer2_k_cache_out = past_key_values.key_cache[2].clone()
        official_layer2_v_cache_out = past_key_values.value_cache[2].clone()

        # =========================================================================
        # 3. 导出权重与逐子算子拆解导出 Golden Vectors (并与官方层输出做 0 误差交叉核对)
        # =========================================================================
        print("[3/4] 正在拆解并导出 Layer 0 (ShortConv) 与 Layer 2 (GQA) 权重、历史状态及子算子中间结果...")

        # 3.1 导出第 0 层 (ShortConv Layer) 全部权重
        layer0 = model.model.layers[0]
        for name, param in layer0.named_parameters():
            clean_name = name.replace(".", "_")
            dump_bin(param, f"layer0_{clean_name}.bin", f"Layer 0 weight: {name}", manifest)

        # 3.2 逐子算子复现第 0 层 (ShortConv Layer) Decode 步并导出中间输出
        x0 = hooked_io["layer0_in"]  # [1, 1, 1024]
        dump_bin(x0, "layer0_input.bin", "Layer 0 decode input hidden_states [1, 1, 1024]", manifest)
        # 兼容保留原脚本输入文件名指向第 0 层输入
        dump_bin(x0, "layer_input_fp32.bin", "Alias of layer0_input.bin [1, 1, 1024]", manifest)
        dump_bin(layer0_conv_cache_in, "layer0_conv_cache_in.bin", "Layer 0 pre-decode conv_cache [1, 1024, 3]", manifest)
        dump_bin(layer0_conv_state_2tap_in, "layer0_conv_state_2tap_in.bin", "Layer 0 pre-decode 2-tap state [2, 1024]", manifest)

        # 子算子 1: operator_norm (RMSNorm, dim=1024)
        l0_op_norm_out = layer0.operator_norm(x0)  # [1, 1, 1024]
        dump_bin(l0_op_norm_out, "layer0_op_norm_out.bin", "Layer 0 operator_norm (RMSNorm) output [1, 1, 1024]", manifest)

        # 子算子 2: in_proj (1024 -> 3072) 与 Pre-gate (Bx = B * x_in)
        l0_in_proj_out = layer0.conv.in_proj(l0_op_norm_out)  # [1, 1, 3072]
        dump_bin(l0_in_proj_out, "layer0_in_proj_out.bin", "Layer 0 ShortConv in_proj output [1, 1, 3072]", manifest)

        bcx = l0_in_proj_out.transpose(-1, -2)  # [1, 3072, 1]
        B_gate, C_gate, x_in = bcx.chunk(3, dim=-2)  # 各 [1, 1024, 1]
        l0_bx = B_gate * x_in  # [1, 1024, 1]
        dump_bin(l0_bx, "layer0_conv_bx.bin", "Layer 0 ShortConv pre-gate Bx = B * x_in [1, 1024, 1]", manifest)

        # 子算子 3: 3-tap 因果深度可分离短卷积 + 状态滚动更新 + Post-gate + out_proj
        conv_state = layer0_conv_cache_in.clone().roll(shifts=-1, dims=-1)
        clamped_pos = cache_position.clamp(0, layer0.conv.L_cache - 1)
        conv_state[:, :, clamped_pos] = l0_bx
        l0_conv_cache_out = conv_state  # [1, 1024, 3]
        l0_conv_state_2tap_out = l0_conv_cache_out[0, :, 1:].transpose(0, 1).contiguous()  # [2, 1024]
        dump_bin(l0_conv_cache_out, "layer0_conv_cache_out.bin", "Layer 0 post-decode conv_cache [1, 1024, 3]", manifest)
        dump_bin(l0_conv_state_2tap_out, "layer0_conv_state_2tap_out.bin", "Layer 0 post-decode 2-tap state [2, 1024]", manifest)

        l0_conv_1d_out = torch.sum(l0_conv_cache_out * layer0.conv.conv.weight[:, 0, :], dim=-1).unsqueeze(-1)  # [1, 1024, 1]
        dump_bin(l0_conv_1d_out, "layer0_conv_1d_out.bin", "Layer 0 depthwise 1D causal conv output [1, 1024, 1]", manifest)

        l0_conv_gated_out = (C_gate * l0_conv_1d_out).transpose(-1, -2).contiguous()  # [1, 1, 1024]
        dump_bin(l0_conv_gated_out, "layer0_conv_gated_out.bin", "Layer 0 ShortConv post-gate C * conv_out [1, 1, 1024]", manifest)

        l0_shortconv_out = layer0.conv.out_proj(l0_conv_gated_out)  # [1, 1, 1024]
        dump_bin(l0_shortconv_out, "layer0_shortconv_out.bin", "Layer 0 ShortConv out_proj output [1, 1, 1024]", manifest)

        l0_res1_out = x0 + l0_shortconv_out  # [1, 1, 1024]
        dump_bin(l0_res1_out, "layer0_res1_out.bin", "Layer 0 first residual add output [1, 1, 1024]", manifest)

        # 子算子 4: ffn_norm (RMSNorm, dim=1024)
        l0_ffn_norm_out = layer0.ffn_norm(l0_res1_out)  # [1, 1, 1024]
        dump_bin(l0_ffn_norm_out, "layer0_ffn_norm_out.bin", "Layer 0 ffn_norm (RMSNorm) output [1, 1, 1024]", manifest)

        # 子算子 5: SwiGLU MLP (w1, w3, silu(w1)*w3, w2)
        l0_w1_out = layer0.feed_forward.w1(l0_ffn_norm_out)  # [1, 1, 4608]
        l0_w3_out = layer0.feed_forward.w3(l0_ffn_norm_out)  # [1, 1, 4608]
        l0_swiglu_act = F.silu(l0_w1_out) * l0_w3_out        # [1, 1, 4608]
        l0_swiglu_out = layer0.feed_forward.w2(l0_swiglu_act)  # [1, 1, 1024]
        dump_bin(l0_w1_out, "layer0_swiglu_w1_out.bin", "Layer 0 SwiGLU w1 output [1, 1, 4608]", manifest)
        dump_bin(l0_w3_out, "layer0_swiglu_w3_out.bin", "Layer 0 SwiGLU w3 output [1, 1, 4608]", manifest)
        dump_bin(l0_swiglu_act, "layer0_swiglu_act_out.bin", "Layer 0 SwiGLU silu(w1)*w3 output [1, 1, 4608]", manifest)
        dump_bin(l0_swiglu_out, "layer0_swiglu_out.bin", "Layer 0 SwiGLU w2 output [1, 1, 1024]", manifest)

        l0_output = l0_res1_out + l0_swiglu_out  # [1, 1, 1024]
        dump_bin(l0_output, "layer0_output.bin", "Layer 0 final decode output [1, 1, 1024]", manifest)

        # 核对第 0 层拆解结果与官方模型层输出完全一致
        l0_diff = torch.max(torch.abs(l0_output - hooked_io["layer0_out"])).item()
        l0_cache_diff = torch.max(torch.abs(l0_conv_cache_out - official_layer0_conv_cache_out)).item()
        print(f"  -> [Layer 0 拆解核对] 与官方层输出误差: {l0_diff:.3e}, 缓存状态误差: {l0_cache_diff:.3e}")
        assert l0_diff == 0.0 and l0_cache_diff == 0.0

        # =========================================================================
        # 3.3 导出第 2 层 (GQA Attention Layer) 全部权重
        # =========================================================================
        layer2 = model.model.layers[2]
        for name, param in layer2.named_parameters():
            clean_name = name.replace(".", "_")
            dump_bin(param, f"layer2_{clean_name}.bin", f"Layer 2 weight: {name}", manifest)

        # 3.4 逐子算子复现第 2 层 (GQA Attention Layer) Decode 步并导出中间输出
        x2 = hooked_io["layer2_in"]  # [1, 1, 1024]
        dump_bin(x2, "layer2_input.bin", "Layer 2 decode input hidden_states [1, 1, 1024]", manifest)
        dump_bin(layer2_k_cache_in, "layer2_k_cache_in.bin", "Layer 2 pre-decode Key cache [1, 8, 4, 64]", manifest)
        dump_bin(layer2_v_cache_in, "layer2_v_cache_in.bin", "Layer 2 pre-decode Value cache [1, 8, 4, 64]", manifest)

        # 子算子 1: operator_norm (RMSNorm, dim=1024)
        l2_op_norm_out = layer2.operator_norm(x2)  # [1, 1, 1024]
        dump_bin(l2_op_norm_out, "layer2_op_norm_out.bin", "Layer 2 operator_norm (RMSNorm) output [1, 1, 1024]", manifest)

        # 子算子 2: GQA Attention (q/k/v_proj -> per-head q/k RMSNorm -> RoPE -> KV Cache -> GQA Softmax -> out_proj)
        attn = layer2.self_attn
        head_dim = attn.head_dim  # 64
        l2_q_proj = attn.q_proj(l2_op_norm_out)  # [1, 1, 1024]
        l2_k_proj = attn.k_proj(l2_op_norm_out)  # [1, 1, 512]
        l2_v_proj = attn.v_proj(l2_op_norm_out)  # [1, 1, 512]
        dump_bin(l2_q_proj, "layer2_gqa_q_proj_out.bin", "Layer 2 GQA q_proj output [1, 1, 1024]", manifest)
        dump_bin(l2_k_proj, "layer2_gqa_k_proj_out.bin", "Layer 2 GQA k_proj output [1, 1, 512]", manifest)

        l2_v_states = l2_v_proj.view(1, 1, -1, head_dim).transpose(1, 2).contiguous()  # [1, 8, 1, 64]
        dump_bin(l2_v_states, "layer2_gqa_v_proj_out.bin", "Layer 2 GQA v_proj reshaped [1, 8, 1, 64]", manifest)

        # Per-head RMSNorm (dim=64) BEFORE RoPE
        l2_q_norm = attn.q_layernorm(l2_q_proj.view(1, 1, -1, head_dim)).transpose(1, 2).contiguous()  # [1, 16, 1, 64]
        l2_k_norm = attn.k_layernorm(l2_k_proj.view(1, 1, -1, head_dim)).transpose(1, 2).contiguous()  # [1, 8, 1, 64]
        dump_bin(l2_q_norm, "layer2_gqa_q_norm_out.bin", "Layer 2 GQA per-head q_layernorm output [1, 16, 1, 64]", manifest)
        dump_bin(l2_k_norm, "layer2_gqa_k_norm_out.bin", "Layer 2 GQA per-head k_layernorm output [1, 8, 1, 64]", manifest)

        # RoPE (rope_theta = 1000000.0, pos = 4)
        cos, sin = model.model.pos_emb(x2, position_ids)  # 各 [1, 1, 64]
        dump_bin(cos, "layer2_rope_cos.bin", "Layer 2 RoPE cos at decode_pos [1, 1, 64]", manifest)
        dump_bin(sin, "layer2_rope_sin.bin", "Layer 2 RoPE sin at decode_pos [1, 1, 64]", manifest)

        l2_q_rope, l2_k_rope = apply_rotary_pos_emb(l2_q_norm, l2_k_norm, cos, sin)
        dump_bin(l2_q_rope, "layer2_gqa_q_rope_out.bin", "Layer 2 GQA query after RoPE [1, 16, 1, 64]", manifest)
        dump_bin(l2_k_rope, "layer2_gqa_k_rope_out.bin", "Layer 2 GQA key after RoPE [1, 8, 1, 64]", manifest)

        # KV Cache 拼接历史状态 (4 past + 1 current = 5)
        l2_k_cache_out = torch.cat([layer2_k_cache_in, l2_k_rope], dim=-2).contiguous()    # [1, 8, 5, 64]
        l2_v_cache_out = torch.cat([layer2_v_cache_in, l2_v_states], dim=-2).contiguous()  # [1, 8, 5, 64]
        dump_bin(l2_k_cache_out, "layer2_k_cache_out.bin", "Layer 2 post-decode Key cache [1, 8, 5, 64]", manifest)
        dump_bin(l2_v_cache_out, "layer2_v_cache_out.bin", "Layer 2 post-decode Value cache [1, 8, 5, 64]", manifest)

        # Grouped-Query Attention (16 Q heads, 8 KV heads, group=2)
        k_repeated = repeat_kv(l2_k_cache_out, attn.num_key_value_groups)  # [1, 16, 5, 64]
        v_repeated = repeat_kv(l2_v_cache_out, attn.num_key_value_groups)  # [1, 16, 5, 64]
        l2_attn_scores = torch.matmul(l2_q_rope, k_repeated.transpose(2, 3)) * attn.scaling  # [1, 16, 1, 5]
        l2_attn_probs = F.softmax(l2_attn_scores, dim=-1, dtype=torch.float32)               # [1, 16, 1, 5]
        l2_attn_ctx = torch.matmul(l2_attn_probs, v_repeated).transpose(1, 2).contiguous().reshape(1, 1, -1)  # [1, 1, 1024]
        l2_gqa_out = attn.out_proj(l2_attn_ctx)  # [1, 1, 1024]

        dump_bin(l2_attn_scores, "layer2_gqa_attn_scores.bin", "Layer 2 GQA scaled attention scores [1, 16, 1, 5]", manifest)
        dump_bin(l2_attn_probs, "layer2_gqa_attn_probs.bin", "Layer 2 GQA softmax attention probs [1, 16, 1, 5]", manifest)
        dump_bin(l2_attn_ctx, "layer2_gqa_attn_context.bin", "Layer 2 GQA weighted value context [1, 1, 1024]", manifest)
        dump_bin(l2_gqa_out, "layer2_gqa_out.bin", "Layer 2 GQA out_proj output [1, 1, 1024]", manifest)

        l2_res1_out = x2 + l2_gqa_out  # [1, 1, 1024]
        dump_bin(l2_res1_out, "layer2_res1_out.bin", "Layer 2 first residual add output [1, 1, 1024]", manifest)

        # 子算子 3: ffn_norm (RMSNorm, dim=1024)
        l2_ffn_norm_out = layer2.ffn_norm(l2_res1_out)  # [1, 1, 1024]
        dump_bin(l2_ffn_norm_out, "layer2_ffn_norm_out.bin", "Layer 2 ffn_norm (RMSNorm) output [1, 1, 1024]", manifest)

        # 子算子 4: SwiGLU MLP (w1, w3, silu(w1)*w3, w2)
        l2_w1_out = layer2.feed_forward.w1(l2_ffn_norm_out)    # [1, 1, 4608]
        l2_w3_out = layer2.feed_forward.w3(l2_ffn_norm_out)    # [1, 1, 4608]
        l2_swiglu_act = F.silu(l2_w1_out) * l2_w3_out          # [1, 1, 4608]
        l2_swiglu_out = layer2.feed_forward.w2(l2_swiglu_act)  # [1, 1, 1024]
        dump_bin(l2_w1_out, "layer2_swiglu_w1_out.bin", "Layer 2 SwiGLU w1 output [1, 1, 4608]", manifest)
        dump_bin(l2_w3_out, "layer2_swiglu_w3_out.bin", "Layer 2 SwiGLU w3 output [1, 1, 4608]", manifest)
        dump_bin(l2_swiglu_act, "layer2_swiglu_act_out.bin", "Layer 2 SwiGLU silu(w1)*w3 output [1, 1, 4608]", manifest)
        dump_bin(l2_swiglu_out, "layer2_swiglu_out.bin", "Layer 2 SwiGLU w2 output [1, 1, 1024]", manifest)

        l2_output = l2_res1_out + l2_swiglu_out  # [1, 1, 1024]
        dump_bin(l2_output, "layer2_output.bin", "Layer 2 final decode output [1, 1, 1024]", manifest)

        # 核对第 2 层拆解结果与官方模型层输出完全一致
        l2_diff = torch.max(torch.abs(l2_output - hooked_io["layer2_out"])).item()
        l2_k_diff = torch.max(torch.abs(l2_k_cache_out - official_layer2_k_cache_out)).item()
        l2_v_diff = torch.max(torch.abs(l2_v_cache_out - official_layer2_v_cache_out)).item()
        print(f"  -> [Layer 2 拆解核对] 与官方层输出误差: {l2_diff:.3e}, KV Cache 误差: ({l2_k_diff:.3e}, {l2_v_diff:.3e})")
        assert l2_diff == 0.0 and l2_k_diff == 0.0 and l2_v_diff == 0.0

    # 保存 manifest.json 供查阅每个二进制文件的维度和物理含义
    manifest_path = os.path.join("02_golden_vectors", "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_id": model_id,
                "mode": "decode_single_token_with_history",
                "past_seq_len": past_seq_len,
                "decode_position_id": decode_pos,
                "hidden_size": config.hidden_size,
                "intermediate_size": int(layer0.feed_forward.w1.out_features),
                "num_attention_heads": config.num_attention_heads,
                "num_key_value_heads": config.num_key_value_heads,
                "head_dim": int(layer2.self_attn.head_dim),
                "conv_L_cache": config.conv_L_cache,
                "norm_eps": config.norm_eps,
                "rope_theta": config.rope_theta,
                "files": manifest,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"[4/4] 成功导出 {len(manifest)} 个二进制 Golden 文件与 manifest.json 至 02_golden_vectors/ 目录！")


if __name__ == "__main__":
    main()
