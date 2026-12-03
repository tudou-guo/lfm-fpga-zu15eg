#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pre-Vivado HLS Synthesis & Dual-DDR4 Roofline Performance Predictor (`predict_hls_perf.py`)
===========================================================================================
Parses Vitis HLS synthesis reports (`hls_proj_csynth/solution1/syn/report/*.rpt`) in <1 second
and evaluates 5 Pre-Vivado Hardware Gates + exact token-generation latency (`ms/tok` & `Tokens/s`)
for both `LFM3-Omni-2B` (24L) and `LFM2-350M` (16L) across `Batch=1`, `Batch=2` (1-Draft), and
`Batch=4` (3-Draft) BEFORE launching a long Vivado synthesis/implementation build.
"""

import os
import re
import sys
from typing import Any, Dict, Optional, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RPT_DIR = os.path.join(REPO_ROOT, "hls_proj_csynth", "solution1", "syn", "report")
if not os.path.isdir(RPT_DIR):
    RPT_DIR = os.path.join(REPO_ROOT, "docs", "reports")
F_CLK_MHZ = 250.0  # PL Clock = 250 MHz (4.0 ns period)


def _read_text(path: str) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def parse_top_rpt(rpt_dir: str) -> Dict[str, Any]:
    top_txt = _read_text(os.path.join(rpt_dir, "lfm2_layer_top_csynth.rpt"))
    info: Dict[str, Any] = {
        "clk_target_ns": 4.00,
        "clk_est_ns": 0.0,
        "bram_used": 0,
        "bram_avail": 1488,
        "dsp_used": 0,
        "dsp_avail": 3528,
        "ff_used": 0,
        "ff_avail": 682560,
        "lut_used": 0,
        "lut_avail": 341280,
        "uram_used": 0,
        "uram_avail": 112,
        "m_axi_widths": {},
        "has_rms_load_w": False,
        "has_init_conv_pad": True,
        "has_norm_4x": False,
        "has_quant_4x": False,
        "has_swiglu_4x": False,
        "has_merge_4x": False,
        "has_inplace_argmax_16x": False,
        "has_dual_mac": False,
    }
    m_clk = re.search(r"\|\s*ap_clk\s*\|\s*([0-9.]+)\s*ns\s*\|\s*([0-9.]+)\s*ns\s*\|", top_txt)
    if m_clk:
        info["clk_target_ns"] = float(m_clk.group(1))
        info["clk_est_ns"] = float(m_clk.group(2))

    m_tot = re.search(
        r"\|\s*Total\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|",
        top_txt,
    )
    if m_tot:
        info["bram_used"] = int(m_tot.group(1))
        info["dsp_used"] = int(m_tot.group(2))
        info["ff_used"] = int(m_tot.group(3))
        info["lut_used"] = int(m_tot.group(4))
        info["uram_used"] = int(m_tot.group(5))

    for m_axi in re.finditer(r"\|\s*(m_axi_gmem_\w+_RDATA)\s*\|\s*in\s*\|\s*(\d+)\|", top_txt):
        port_name = m_axi.group(1).replace("_RDATA", "")
        info["m_axi_widths"][port_name] = int(m_axi.group(2))

    rms_txt = _read_text(os.path.join(rpt_dir, "rmsnorm_csynth.rpt"))
    info["has_rms_load_w"] = "RMS_LOAD_W" in rms_txt
    info["has_norm_4x"] = "RMS_ACC_LOOP_4X" in rms_txt

    sc_txt = _read_text(os.path.join(rpt_dir, "short_conv_eval_core_csynth.rpt"))
    info["has_init_conv_pad"] = "INIT_CONV_W_PAD" in sc_txt
    info["has_conv_w_4x"] = "LOAD_CONV_W_128" in sc_txt

    q_txt = _read_text(os.path.join(rpt_dir, "quantize_x_8ch_csynth.rpt"))
    info["has_quant_4x"] = "QUANT_SCAN_MAX_4X" in q_txt

    sw_txt = _read_text(os.path.join(rpt_dir, "swiglu_gate_eval_csynth.rpt"))
    info["has_swiglu_4x"] = "SWIGLU_EVAL_LOOP_4X" in sw_txt

    ge_txt = _read_text(os.path.join(rpt_dir, "gemv_8ch_exec_csynth.rpt"))
    info["has_merge_4x"] = "GEMV_MERGE_OUT_4X" in ge_txt
    info["has_inplace_argmax_16x"] = "GEMV_INPLACE_ARGMAX_SCAN_16X" in ge_txt

    gc_txt = _read_text(os.path.join(rpt_dir, "p_anonymous_namespace_gemv_compute_ch_csynth.rpt"))
    info["has_dual_mac"] = ("y_even_local" in gc_txt) or ("y_odd_local" in gc_txt)
    return info


def parse_dataflow_rpt(rpt_dir: str) -> Dict[str, Any]:
    df_txt = _read_text(
        os.path.join(rpt_dir, "p_anonymous_namespace_gemv_8ch_dataflow_core_csynth.rpt")
    )
    lat_sec = df_txt.split("== Utilization Estimates")[0]
    res: Dict[str, Any] = {
        "ps_channels": 0,
        "pl_loader_name": "unknown",
        "ps_max_cycles": 12300,
        "pl_max_cycles": 12300,
        "compute_max_cycles": 73758,
    }
    ps_ch = len(re.findall(r"gemv_burst_load_ch\d*_U\d+\s*\|", lat_sec))
    res["ps_channels"] = ps_ch if ps_ch > 0 else 4

    m_ps = re.search(
        r"gemv_burst_load_ch_U0\s*\|\s*\S*gemv_burst_load_ch\s*\|\s*(\d+)\|\s*(\d+)\|",
        lat_sec,
    )
    if m_ps:
        res["ps_max_cycles"] = int(m_ps.group(2))

    m_pl = re.search(
        r"(gemv_burst_load_pl_\w+_U0)\s*\|\s*\S*(gemv_burst_load_pl_\w+)\s*\|\s*(\d+)\|\s*(\d+)\|",
        lat_sec,
    )
    if m_pl:
        res["pl_loader_name"] = m_pl.group(2)
        res["pl_max_cycles"] = int(m_pl.group(4))
    else:
        res["pl_loader_name"] = "gemv_burst_load_ch (parallel)"
        res["pl_max_cycles"] = res["ps_max_cycles"]

    m_cmp = re.search(
        r"(?:gemv_compute_ch|gemv_mac_ch)_U0\s*\|\s*\S*(?:gemv_compute_ch|gemv_mac_ch)\s*\|\s*(\d+)\|\s*(\d+)\|",
        lat_sec,
    )
    if m_cmp:
        res["compute_max_cycles"] = int(m_cmp.group(2))
    res["has_df_wscales"] = "gemv_load_wscales" in lat_sec
    return res


def _non_gemv_cycles_for_batch(
    model_name: str,
    B: int,
    lm_chunks: int,
    lm_vocab_chunk: int,
    top_info: Dict[str, Any],
) -> int:
    param_w = top_info["m_axi_widths"].get("m_axi_gmem_param", 32)
    w_div = 4 if param_w >= 128 else 1

    if model_name == "LFM3-Omni-2B":
        H, F, D, K, num_sc, num_gqa = 2048, 7680, 128, 7, 13, 11
    else:
        H, F, D, K, num_sc, num_gqa = 1024, 4608, 64, 3, 10, 6

    if top_info["has_norm_4x"]:
        # 4-wide RMSNorm + 128-bit weight load
        n_hid = 24 * 4 if model_name == "LFM3-Omni-2B" else 16 * 2
        n_head_vecs = 20 if model_name == "LFM3-Omni-2B" else 24
        norm_cycles = (
            (n_hid + 1) * ((H // w_div + 12) + B * (H // 2 + 22))
            + num_gqa * (2 * (D // w_div + 12) + (n_head_vecs * B) * (D // 2 + 22))
        )
    else:
        rms_extra = 1 if top_info["has_rms_load_w"] else 0
        if model_name == "LFM3-Omni-2B":
            base_norm = (24 * 4 + 1) * ((3 + rms_extra) * H + 40) + 11 * (20 * (2 * D + 25) + rms_extra * D)
        else:
            base_norm = (16 * 2 + 1) * ((3 + rms_extra) * H + 40) + 6 * (24 * (2 * D + 25) + rms_extra * D)
        norm_cycles = base_norm if B == 1 else int(base_norm * (1.0 + 0.82 * (B - 1)))

    if top_info["has_quant_4x"]:
        num_layers = num_sc + num_gqa
        pairs = (B + 1) // 2
        q_h = B * (H // 4) + pairs * (H // 4) + 28
        q_f = B * (F // 4) + pairs * (F // 4) + 28
        quant_cycles = num_layers * (2 * q_h + q_f) + q_h
    else:
        num_layers = num_sc + num_gqa
        base_q = num_layers * (2 * (H + H // 4 + 30) + (F + F // 4 + 30)) + (H + H // 4 + 30)
        quant_cycles = base_q if B == 1 else int(base_q * (1.0 + 0.85 * (B - 1)))

    sc_pad_cyc = H if top_info["has_init_conv_pad"] else 0
    if w_div == 4:
        cw_load_cyc = ((K * H) // 4) if top_info.get("has_conv_w_4x", False) else (K * H)
        sc_cycles = num_sc * (sc_pad_cyc + cw_load_cyc + B * ((3 * H) // 2 + 36) + 30)
    else:
        base_sc = num_sc * (sc_pad_cyc + K * H + B * (3 * H) + 80)
        sc_cycles = base_sc

    if top_info["has_norm_4x"]:
        # 4x RoPE stage/unstage + Q-block fused Online Softmax (DDR KV blocks loaded once for all B tokens)
        rope_per_tok = 3 * (H // 4) + 2 * (512 // 4) + (H // 2 + 296) + 1100
        sm_blk_load = 600
        sm_per_tok = 2100 if model_name == "LFM3-Omni-2B" else 1500
        gqa_cycles = num_gqa * (sm_blk_load + B * (rope_per_tok + sm_per_tok))
    else:
        base_gqa = 11 * (2 * H + 2 * 512 + 2100 + 4800) if model_name == "LFM3-Omni-2B" else 6 * (2 * H + 2 * 512 + 1200 + 3600)
        gqa_cycles = base_gqa if B == 1 else int(base_gqa * (1.0 + 0.80 * (B - 1)))

    num_layers = num_sc + num_gqa
    if top_info["has_swiglu_4x"]:
        lm_tail = 0 if top_info["has_inplace_argmax_16x"] else (lm_chunks * (B * lm_vocab_chunk + 20))
        ffn_res_cycles = num_layers * (B * ((F + H) // 2) + 48) + lm_tail
    else:
        ffn_res_cycles = num_layers * (B * (2 * F + 2 * H) + 60) + lm_chunks * (B * lm_vocab_chunk + 20)

    return norm_cycles + quant_cycles + sc_cycles + gqa_cycles + ffn_res_cycles


def predict_model_perf(
    model_name: str,
    top_info: Dict[str, Any],
    df_info: Dict[str, Any],
    lm_chunks_override: Optional[int] = None,
) -> Dict[str, float]:
    ps_ch = df_info["ps_channels"]
    pl_ch = 8 - ps_ch
    pl_cycle_mult = max(1.0, round((df_info["pl_max_cycles"] - 12) / 12288.0, 2))
    param_w = top_info["m_axi_widths"].get("m_axi_gmem_param", 32)
    ws_div = 4 if param_w >= 128 else 1
    merge_div = 4 if top_info["has_merge_4x"] else 1
    dual_mac = top_info["has_dual_mac"]
    inplace_argmax = top_info["has_inplace_argmax_16x"]

    if model_name == "LFM3-Omni-2B":
        num_sc = 13
        num_gqa = 11
        lm_chunks = lm_chunks_override if lm_chunks_override is not None else 25
        lm_vocab_chunk = 5120
        sc_words = [24576, 8192,  30720, 30720, 30720]
        sc_w4    = [True,  True,  True,  True,  True]
        sc_out   = [6144,  2048,  7680,  7680,  2048]
        gqa_words = [8192,  2048,  128,   2048,  8192,  30720, 30720, 30720]
        gqa_w4    = [True,  True,  False, True,  True,  True,  True,  True]
        gqa_out   = [2048,  512,   16,    512,   2048,  7680,  7680,  2048]
        lm_words_chunk = 20480
    else:
        num_sc = 10
        num_gqa = 6
        lm_chunks = lm_chunks_override if lm_chunks_override is not None else 16
        lm_vocab_chunk = 4096
        sc_words = [12288, 4096, 9216, 9216, 9216]
        sc_w4    = [False, False, True, True, True]
        sc_out   = [3072,  1024, 4608, 4608, 1024]
        gqa_words = [4096, 2048, 2048, 4096, 9216, 9216, 9216]
        gqa_w4    = [False, False, False, False, True, True, True]
        gqa_out   = [1024, 512,  512,  1024, 4608, 4608, 1024]
        lm_words_chunk = 8192

    total_w_words_ch = (
        num_sc * sum(sc_words)
        + num_gqa * sum(gqa_words)
        + lm_chunks * lm_words_chunk
    )
    total_w_bytes_ch = total_w_words_ch * 32

    b1_df_cycles = 0
    b2_df_cycles = 0
    b4_df_cycles = 0
    b1_ovh_cycles = 0
    b2_ovh_cycles = 0
    b4_ovh_cycles = 0

    for n_layers, words_list, w4_list, out_list, is_lm in (
        (num_sc, sc_words, sc_w4, sc_out, False),
        (num_gqa, gqa_words, gqa_w4, gqa_out, False),
        (lm_chunks, [lm_words_chunk], [True], [lm_vocab_chunk], True),
    ):
        for w_ch, is_w4, out_d in zip(words_list, w4_list, out_list):
            ps_cyc = w_ch + 12
            pl_cyc = int(w_ch * pl_cycle_mult) + 12

            b1_cmp = w_ch + 20
            if dual_mac:
                # WP486 INT8 Dual-MAC (1,024 MACs/cyc): Batch=2 is single-pass (w_ch cyc); Batch=4 is 2*w_ch (W4) / 1.5*w_ch (W8)
                b2_cmp = w_ch + 20
                b4_cmp = (2 * w_ch if is_w4 else (3 * w_ch) // 2) + 20
            else:
                b2_cmp = (2 * w_ch if is_w4 else w_ch) + 20
                b4_cmp = (4 * w_ch if is_w4 else 2 * w_ch) + 20

            b1_df_cycles += n_layers * (max(ps_cyc, pl_cyc, b1_cmp) + 40)
            b2_df_cycles += n_layers * (max(ps_cyc, pl_cyc, b2_cmp) + 40)
            b4_df_cycles += n_layers * (max(ps_cyc, pl_cyc, b4_cmp) + 40)

            ws_cyc = 0 if df_info.get("has_df_wscales", False) else ((out_d // ws_div) + 15)
            if is_lm and inplace_argmax:
                m1 = (out_d // 16) + 20
                m2 = (out_d // 16) + 20
                m4 = 2 * (out_d // 16) + 24
            else:
                m1 = (out_d // merge_div) + 20
                m2 = 2 * (out_d // merge_div) + 20
                m4 = 4 * (out_d // merge_div) + 24

            b1_ovh_cycles += n_layers * (ws_cyc + m1)
            b2_ovh_cycles += n_layers * (ws_cyc + m2)
            b4_ovh_cycles += n_layers * (ws_cyc + m4)

    b1_non_gemv_cycles = _non_gemv_cycles_for_batch(model_name, 1, lm_chunks, lm_vocab_chunk, top_info)
    b2_non_gemv_cycles = _non_gemv_cycles_for_batch(model_name, 2, lm_chunks, lm_vocab_chunk, top_info)
    b4_non_gemv_cycles = _non_gemv_cycles_for_batch(model_name, 4, lm_chunks, lm_vocab_chunk, top_info)

    ps_bytes = ps_ch * total_w_bytes_ch
    ps_eff_gemv_bw_gbs = 11.45
    ps_active_df_bw_gbs = 13.02
    ps_dram_ms = (ps_bytes / (ps_active_df_bw_gbs * 1e9)) * 1000.0
    ps_uncolored_dram_ms = (ps_bytes / (9.62 * 1e9)) * 1000.0

    pl_bytes = pl_ch * total_w_bytes_ch
    pl_axi_width = max(
        top_info["m_axi_widths"].get("m_axi_gmem_w4", 256),
        top_info["m_axi_widths"].get("m_axi_gmem_w5", 256),
    )
    pl_mig_bw_gbs = 8.20 if pl_axi_width >= 512 else 6.31
    pl_dram_ms = (pl_bytes / (pl_mig_bw_gbs * 1e9)) * 1000.0

    hls_gemv_df_ms = (b1_df_cycles / (F_CLK_MHZ * 1e6)) * 1000.0
    hls_gemv_ovh_ms = (b1_ovh_cycles / (F_CLK_MHZ * 1e6)) * 1000.0
    non_gemv_ms = (b1_non_gemv_cycles / (F_CLK_MHZ * 1e6)) * 1000.0
    kv_dram_ms = (11 if model_name == "LFM3-Omni-2B" else 6) * 0.045

    eff_gemv_df_ms = max(hls_gemv_df_ms, ps_dram_ms, pl_dram_ms)
    uncolored_df_ms = max(hls_gemv_df_ms, ps_uncolored_dram_ms, pl_dram_ms)
    total_gemv_exec_ms = eff_gemv_df_ms + hls_gemv_ovh_ms
    total_hw_ms = total_gemv_exec_ms + non_gemv_ms + kv_dram_ms
    uncolored_hw_ms = uncolored_df_ms + hls_gemv_ovh_ms + non_gemv_ms + kv_dram_ms
    pure_tok_s = 1000.0 / total_hw_ms
    e2e_tok_s = 1000.0 / (total_hw_ms + 0.55)

    # Batch=2 (1-Draft Speculative Verification)
    b2_gemv_df_ms = (b2_df_cycles / (F_CLK_MHZ * 1e6)) * 1000.0
    b2_eff_df_ms = max(b2_gemv_df_ms, ps_dram_ms, pl_dram_ms)
    b2_gemv_ovh_ms = (b2_ovh_cycles / (F_CLK_MHZ * 1e6)) * 1000.0
    b2_non_gemv_ms = (b2_non_gemv_cycles / (F_CLK_MHZ * 1e6)) * 1000.0 + kv_dram_ms * 1.12
    b2_step_hw_ms = b2_eff_df_ms + b2_gemv_ovh_ms + b2_non_gemv_ms

    # Batch=4 (3-Draft Speculative Verification — single DDR4 weight pass via row_even_buf!)
    b4_gemv_df_ms = (b4_df_cycles / (F_CLK_MHZ * 1e6)) * 1000.0
    b4_eff_df_ms = max(b4_gemv_df_ms, ps_dram_ms, pl_dram_ms)
    b4_gemv_ovh_ms = (b4_ovh_cycles / (F_CLK_MHZ * 1e6)) * 1000.0
    b4_non_gemv_ms = (b4_non_gemv_cycles / (F_CLK_MHZ * 1e6)) * 1000.0 + kv_dram_ms * 1.30
    b4_step_hw_ms = b4_eff_df_ms + b4_gemv_ovh_ms + b4_non_gemv_ms

    # Expected tokens/step for 3-draft Batch=4 under geometric acceptance rate alpha: 1 + alpha + alpha^2 + alpha^3
    e_tok_b4_70 = 1.0 + 0.70 + 0.49 + 0.343  # 2.533 tokens/step
    e_tok_b4_50 = 1.0 + 0.50 + 0.25 + 0.125  # 1.875 tokens/step

    return {
        "ps_ch": ps_ch,
        "pl_ch": pl_ch,
        "pl_cycle_mult": pl_cycle_mult,
        "total_w_mb": (ps_bytes + pl_bytes) / 1e6,
        "total_w_mb_ch": total_w_bytes_ch / 1e6,
        "ps_bytes_mb": ps_bytes / 1e6,
        "pl_bytes_mb": pl_bytes / 1e6,
        "ps_eff_gemv_bw_gbs": ps_bytes / (total_gemv_exec_ms * 1e6),
        "pl_mig_bw_gbs": pl_mig_bw_gbs,
        "hls_gemv_df_ms": hls_gemv_df_ms,
        "ps_dram_ms": ps_dram_ms,
        "pl_dram_ms": pl_dram_ms,
        "eff_gemv_df_ms": eff_gemv_df_ms,
        "hls_gemv_ovh_ms": hls_gemv_ovh_ms,
        "total_gemv_exec_ms": total_gemv_exec_ms,
        "non_gemv_ms": non_gemv_ms + kv_dram_ms,
        "total_hw_ms": total_hw_ms,
        "uncolored_hw_ms": uncolored_hw_ms,
        "pure_tok_s": pure_tok_s,
        "e2e_tok_s": e2e_tok_s,
        "b2_gemv_df_ms": b2_gemv_df_ms,
        "b2_step_hw_ms": b2_step_hw_ms,
        "b2_hit_tok_s": 2000.0 / b2_step_hw_ms,
        "b2_avg50_tok_s": 1500.0 / b2_step_hw_ms,
        "b2_avg70_tok_s": 1700.0 / b2_step_hw_ms,
        "b4_gemv_df_ms": b4_gemv_df_ms,
        "b4_step_hw_ms": b4_step_hw_ms,
        "b4_hit_tok_s": 4000.0 / b4_step_hw_ms,
        "b4_avg70_tok_s": (e_tok_b4_70 * 1000.0) / b4_step_hw_ms,
        "b4_avg50_tok_s": (e_tok_b4_50 * 1000.0) / b4_step_hw_ms,
    }


def audit_rtl_uram_pipelines(rpt_dir: str) -> Tuple[int, list]:
    verilog_dir = os.path.join(os.path.dirname(rpt_dir), "verilog")
    if not os.path.isdir(verilog_dir):
        return 0, []
    total_uram_mods = 0
    unpipelined_mods = []
    for fname in sorted(os.listdir(verilog_dir)):
        if not fname.endswith(".v"):
            continue
        vtxt = _read_text(os.path.join(verilog_dir, fname))
        if 'ram_style = "hls_ultra"' not in vtxt:
            continue
        total_uram_mods += 1
        if ("q0_t0" not in vtxt) and ("q0_t1" not in vtxt) and ("dreg" not in vtxt):
            unpipelined_mods.append(fname)
    return total_uram_mods, unpipelined_mods


def main() -> int:
    rpt_dir = sys.argv[1] if len(sys.argv) > 1 else RPT_DIR
    if not os.path.exists(os.path.join(rpt_dir, "lfm2_layer_top_csynth.rpt")):
        print(f"[ERROR] HLS report not found at {rpt_dir}/lfm2_layer_top_csynth.rpt")
        return 1

    top = parse_top_rpt(rpt_dir)
    df = parse_dataflow_rpt(rpt_dir)

    print("=" * 98)
    print(" LFM-NPU Pre-Vivado HLS Synthesis & Dual-DDR4 Roofline Performance Predictor")
    print("=" * 98)
    clk_ok = top["clk_est_ns"] <= 3.65
    res_ok = (
        top["bram_used"] <= int(0.85 * top["bram_avail"])
        and top["uram_used"] <= int(0.85 * top["uram_avail"])
        and top["dsp_used"] <= int(0.85 * top["dsp_avail"])
        and top["lut_used"] <= int(0.75 * top["lut_avail"])
    )
    print(
        f" [Gate 1: Timing]    Target={top['clk_target_ns']:.2f} ns (250 MHz) | "
        f"Estimated={top['clk_est_ns']:.3f} ns | {'[PASS]' if clk_ok else '[WARN]'}"
    )
    print(
        f" [Gate 2: Resources] BRAM={top['bram_used']}/{top['bram_avail']} ({100*top['bram_used']/top['bram_avail']:.1f}%) | "
        f"URAM={top['uram_used']}/{top['uram_avail']} ({100*top['uram_used']/top['uram_avail']:.1f}%) | "
        f"DSP={top['dsp_used']}/{top['dsp_avail']} ({100*top['dsp_used']/top['dsp_avail']:.1f}%) | "
        f"LUT={top['lut_used']}/{top['lut_avail']} ({100*top['lut_used']/top['lut_avail']:.1f}%) | "
        f"FF={top['ff_used']}/{top['ff_avail']} ({100*top['ff_used']/top['ff_avail']:.1f}%) | "
        f"{'[PASS]' if res_ok else '[WARN]'}"
    )
    print(
        f" [Gate 3: AXI Ports] Weight Channels: {df['ps_channels']} PS + {8 - df['ps_channels']} PL | "
        f"Dual-MAC={top['has_dual_mac']} | InPlaceArgmax={top['has_inplace_argmax_16x']} | "
        f"m_axi={top['m_axi_widths']}"
    )
    df_ratio = df["pl_max_cycles"] / max(1, df["ps_max_cycles"])
    df_ok = df_ratio <= 1.60
    print(
        f" [Gate 4: DATAFLOW]  PS Loader Max={df['ps_max_cycles']} cyc | "
        f"PL Loader (`{df['pl_loader_name']}`) Max={df['pl_max_cycles']} cyc "
        f"(Ratio={df_ratio:.2f}x) | {'[PASS]' if df_ok else '[BOTTLENECK!]'}"
    )
    uram_mod_cnt, unpipe_urams = audit_rtl_uram_pipelines(rpt_dir)
    uram_pipe_ok = (uram_mod_cnt == 0) or (len(unpipe_urams) == 0)
    print(
        f" [Gate 5: URAM RTL]  URAM Modules={uram_mod_cnt} | "
        f"Unpipelined (latency=1)={len(unpipe_urams)} {unpipe_urams if unpipe_urams else ''} | "
        f"{'[PASS (All OREG+MUX Pipelined)]' if (uram_mod_cnt > 0 and len(unpipe_urams) == 0) else ('[N/A]' if uram_mod_cnt == 0 else '[FAIL - TIMING RISK!]')}"
    )
    print("-" * 98)

    for label, m_name, chunks in (
        ("LFM3-Omni-2B (24L + Full 128K LM-Head, 25 Chunks)", "LFM3-Omni-2B", 25),
        ("LFM2-350M    (16L + Full  65K LM-Head, 16 Chunks)", "LFM2-350M", 16),
    ):
        p = predict_model_perf(m_name, top, df, lm_chunks_override=chunks)
        print(f" >>> {label}:")
        print(
            f"     Weight Traffic/tok : Total = {p['total_w_mb']:.2f} MB | "
            f"PS DDR4 ({p['ps_ch']}ch) = {p['ps_bytes_mb']:.2f} MB | "
            f"PL DDR4 ({p['pl_ch']}ch) = {p['pl_bytes_mb']:.2f} MB"
        )
        print(
            f"     GEMV Dataflow Floor: HLS_Cycles = {p['hls_gemv_df_ms']:.2f} ms | "
            f"PS_Dataflow = {p['ps_dram_ms']:.2f} ms | "
            f"PL_Dataflow = {p['pl_dram_ms']:.2f} ms -> "
            f"Dataflow_Bound = {p['eff_gemv_df_ms']:.2f} ms"
        )
        print(
            f"     Serial Overhead    : GEMV_Scale/Merge = {p['hls_gemv_ovh_ms']:.2f} ms "
            f"(Total GEMV_Exec = {p['total_gemv_exec_ms']:.2f} ms @ {p['ps_eff_gemv_bw_gbs']:.2f} GB/s PS) | "
            f"Non-GEMV = {p['non_gemv_ms']:.2f} ms"
        )
        print(
            f"     PREDICTED BATCH=1  : Bank-Colored (16KB Skew) = {p['total_hw_ms']:.2f} ms/tok "
            f"({p['pure_tok_s']:.2f} Tokens/s, E2E {p['e2e_tok_s']:.2f} tok/s)"
        )
        b2_cmp_op = "<" if p["b2_gemv_df_ms"] <= p["ps_dram_ms"] else ">"
        b4_cmp_op = "<" if p["b4_gemv_df_ms"] <= p["ps_dram_ms"] else ">"
        print(
            f"     SPECULATIVE BATCH=2: Verify_2_Step = {p['b2_step_hw_ms']:.2f} ms "
            f"(Compute = {p['b2_gemv_df_ms']:.2f} ms {b2_cmp_op} DDR {p['ps_dram_ms']:.2f} ms) -> "
            f"Hit_Peak (2 tok) = {p['b2_hit_tok_s']:.2f} tok/s | "
            f"Avg_70% = {p['b2_avg70_tok_s']:.2f} tok/s | "
            f"Avg_50% = {p['b2_avg50_tok_s']:.2f} tok/s"
        )
        print(
            f"     SPECULATIVE BATCH=4: Verify_4_Step = {p['b4_step_hw_ms']:.2f} ms "
            f"(Compute = {p['b4_gemv_df_ms']:.2f} ms {b4_cmp_op} DDR {p['ps_dram_ms']:.2f} ms!) -> "
            f"Hit_Peak (4 tok) = {p['b4_hit_tok_s']:.2f} tok/s | "
            f"Avg_70% = {p['b4_avg70_tok_s']:.2f} tok/s | "
            f"Avg_50% = {p['b4_avg50_tok_s']:.2f} tok/s"
        )
        print("-" * 98)
    return 0


if __name__ == "__main__":
    sys.exit(main())
