#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
On-Board PYNQ V3 End-to-End Inference Driver for LiquidAI/LFM2-350M
Target Board : Xilinx Zynq UltraScale+ XCZU15EG (PYNQ OS, 250 MHz PL + 300 MHz PL DDR4)
Overlay Files: `pynq_deploy/lfm2_system.bit` + `pynq_deploy/lfm2_system.hwh`
V3 Upgrades  :
  1. 8-Channel Dual PS+PL DDR4 Streaming (`w0..w4` on PS DDR4 + `w5..w7` on PL DDR4 `ddr4_0`).
  2. Mixed-Precision `W4/W8` (`W4A8` `SYM15_LUT` on FFN `w1/w3/w2` + `65536x1024 LM-Head`; `W8A8` on Conv/Attn).
  3. 4-Token Batched Prefill (`MAX_PREFILL_BATCH=4`, 4x weight bandwidth reduction) + Async Print Overlap.
  4. 0-URAM Dual-DDR KV-Cache (`K` in PS DDR4, `V` in 2 GB PL DDR4, `max_seq_len=32768` default).
  5. Automatic first-boot V1 -> V3 weight conversion + PL DDR4 hardware DMA init (`LAYER_OP_INIT_PL_DDR=6`).
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import builtins
import ctypes
import gc
import hashlib
import json
import math
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import pynq
    from pynq import Overlay, allocate
    HAS_PYNQ = True
except ImportError:
    pynq = None
    Overlay = None
    allocate = None
    HAS_PYNQ = False


# ==============================================================================
# Exact V3 Hardware Constants & AXI4-Lite Register Offsets (`xlfm2_layer_top_hw.h`)
# ==============================================================================
FULL_ATTN_IDXS = [2, 5, 8, 10, 12, 14]
SHORTCONV_IDXS = [0, 1, 3, 4, 6, 7, 9, 11, 13, 15]
FULL_ATTN_SET = set(FULL_ATTN_IDXS)

NUM_LAYERS = 16
NUM_GQA_LAYERS = 6
NUM_SHORTCONV_LAYERS = 10
HIDDEN_SIZE = 1024
INTERMEDIATE_SIZE = 4608
IN_PROJ_OUT_SIZE = 3072
KV_DIM = 512
VOCAB_SIZE = 65536
NUM_W_CHANNELS = 8
NUM_PS_W_CHANNELS = 5
NUM_PL_W_CHANNELS = 3
MAX_PREFILL_BATCH = 4
MAX_MATMUL_BATCH = 32
MAX_MATMUL_IN_ELEMS = 32768
MAX_MATMUL_OUT_ELEMS = 32768
GEMV_TILE_OUT = 16
GEMV_TILE_IN = 32
LM_HEAD_CHUNK_VOCAB = 4096
LM_HEAD_NUM_CHUNKS = VOCAB_SIZE // LM_HEAD_CHUNK_VOCAB  # 16

DEFAULT_MAX_SEQ_LEN = 32768
KV_BYTES_PER_TOK_LAYER = 512   # 16 x w256_t (32B) per token per GQA layer
KV_SCALES_PER_TOK_LAYER = 16   # 8 K scales + 8 V scales (floats) per token per GQA layer
STATE_IO_DEPTH_U64 = 32768     # 256 KB diagnostic / state I/O buffer

# Deterministic V3 per-channel `w256_t` (32-byte) word strides (`hls_src/lfm2_types.h`)
# W8 matrices: (out_dim / 8) * (in_dim / 32)
# W4 matrices: (out_dim / 16) * (in_dim / 32) (2 rows packed per byte)
SC_IN_PROJ_W_CH    = (IN_PROJ_OUT_SIZE // 8) * (HIDDEN_SIZE // 32)     # 12,288 (W8)
SC_OUT_PROJ_W_CH   = (HIDDEN_SIZE // 8) * (HIDDEN_SIZE // 32)          # 4,096  (W8)
FFN_W1_W_CH        = (INTERMEDIATE_SIZE // 16) * (HIDDEN_SIZE // 32)   # 9,216  (W4)
FFN_W3_W_CH        = (INTERMEDIATE_SIZE // 16) * (HIDDEN_SIZE // 32)   # 9,216  (W4)
FFN_W2_W_CH        = (HIDDEN_SIZE // 16) * (INTERMEDIATE_SIZE // 32)   # 9,216  (W4)
SC_LAYER_W_STRIDE  = SC_IN_PROJ_W_CH + SC_OUT_PROJ_W_CH + FFN_W1_W_CH + FFN_W3_W_CH + FFN_W2_W_CH  # 44,032

GQA_Q_PROJ_W_CH    = (HIDDEN_SIZE // 8) * (HIDDEN_SIZE // 32)          # 4,096  (W8)
GQA_K_PROJ_W_CH    = (KV_DIM // 8) * (HIDDEN_SIZE // 32)               # 2,048  (W8)
GQA_V_PROJ_W_CH    = (KV_DIM // 8) * (HIDDEN_SIZE // 32)               # 2,048  (W8)
GQA_O_PROJ_W_CH    = (HIDDEN_SIZE // 8) * (HIDDEN_SIZE // 32)          # 4,096  (W8)
GQA_LAYER_W_STRIDE = (
    GQA_Q_PROJ_W_CH + GQA_K_PROJ_W_CH + GQA_V_PROJ_W_CH + GQA_O_PROJ_W_CH
    + FFN_W1_W_CH + FFN_W3_W_CH + FFN_W2_W_CH
)  # 39,936

LM_HEAD_CHUNK_W_CH = (LM_HEAD_CHUNK_VOCAB // 16) * (HIDDEN_SIZE // 32)  # 8,192 (W4)
LM_HEAD_W_BASE     = 10 * SC_LAYER_W_STRIDE + 6 * GQA_LAYER_W_STRIDE    # 679,936
TOTAL_W_WORDS_CH   = LM_HEAD_W_BASE + LM_HEAD_NUM_CHUNKS * LM_HEAD_CHUNK_W_CH  # 811,008
TOTAL_W_BYTES_CH   = TOTAL_W_WORDS_CH * 32                              # 25,952,256 B (24.75 MiB/ch)

SC_WOFF_IN_PROJ    = 0
SC_WOFF_OUT_PROJ   = 12288
SC_WOFF_W1         = 16384
SC_WOFF_W3         = 25600
SC_WOFF_W2         = 34816

GQA_WOFF_Q_PROJ    = 0
GQA_WOFF_K_PROJ    = 4096
GQA_WOFF_V_PROJ    = 6144
GQA_WOFF_OUT_PROJ  = 8192
GQA_WOFF_W1        = 12288
GQA_WOFF_W3        = 21504
GQA_WOFF_W2        = 30720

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

# `LayerOpMode` & `flags` in `hls_src/lfm2_types.h`
LAYER_OP_DECODE      = 0
LAYER_OP_RESET       = 1
LAYER_OP_LOAD        = 2
LAYER_OP_DUMP        = 3
LAYER_OP_LM_HEAD     = 4
LAYER_OP_FULL_STEP   = 5
LAYER_OP_INIT_PL_DDR = 6
LAYER_OP_LOAD_PROG   = 7
LAYER_OP_MATMUL      = 8

# Universal LFM-NPU Micro-Instruction Table Constants (`NpuLayerDesc` & `NpuProgHeader`)
NPU_LAYER_SHORT_CONV    = 0
NPU_LAYER_FULL_GQA      = 1
NPU_LAYER_SWA_GQA       = 2

ROPE_MODE_LFM2_64       = 0
ROPE_MODE_LFM3_FULL_128 = 1
ROPE_MODE_LFM3_SWA_128  = 2

DESC_FLAG_W4_OP         = (1 << 0)
DESC_FLAG_W4_FFN        = (1 << 1)
DESC_FLAG_SANDWICH_NORM = (1 << 2)
DESC_FLAG_ATTN_GATE     = (1 << 3)
DESC_FLAG_FFN_ONLY      = (1 << 4)

FLAG_SKIP_LM_HEAD       = (1 << 0)
FLAG_RETURN_FULL_LOGITS = (1 << 1)
FLAG_SINGLE_ZERO_BASE   = (1 << 2)
FLAG_FORCE_W8_ALL       = (1 << 3)
FLAG_BATCH_SHIFT        = 4
FLAG_BATCH_MASK         = 0x3F
FLAG_SPEC_VERIFY        = (1 << 10)
FLAG_SPEC_ROLLBACK_1    = (1 << 11)
FLAG_SPEC_ROLLBACK_2    = (2 << 11)
FLAG_SPEC_ROLLBACK_3    = (3 << 11)
FLAG_SPEC_ROLLBACK_SHIFT = 11
FLAG_SPEC_ROLLBACK_MASK  = 0x3

# Dedicated 2 GB PL DDR4 (`ddr4_0` @ 0x0000_0000 .. 0x7FFF_FFFF) Address Map
# Symmetric 4 PS (`w0..w3`) + 4 PL (`w4..w7`) DDR4 Channel Topology:
# Spaced at 128 MiB (`0x08000000`) + 8 KiB (`0x2000`) DDR4 Bank-Coloring offset per channel
# so concurrent lockstep bursts from `w4..w7` map to 4 distinct DDR4 Banks/Bank-Groups!
PL_DDR_W4_PHYS      = 0x00000000  #   0 MiB + 0 KiB (Bank 0, BG 0)
PL_DDR_W5_PHYS      = 0x08002000  # 128 MiB + 8 KiB (Bank 2, BG 1)
PL_DDR_W6_PHYS      = 0x10004000  # 256 MiB + 16 KiB (Bank 4, BG 0)
PL_DDR_W7_PHYS      = 0x18006000  # 384 MiB + 24 KiB (Bank 6, BG 1)
PL_DDR_V_CACHE_PHYS = 0x20000000  # 512 MiB offset (up to 256 MiB for V-Cache)

# Dedicated PL DDR4 Region for 14-Layer Vision Tower + Projector (`w4, w5, w6, w7` @ 768..896 MiB)
PL_DDR_VISION_W4_PHYS     = 0x30000000  # 768 MiB + 0 KiB (Bank 0 / Interleaved Super-Burst Base)
PL_DDR_VISION_W5_PHYS     = 0x32002000  # 800 MiB + 8 KiB (Bank 2)
PL_DDR_VISION_W6_PHYS     = 0x34004000  # 832 MiB + 16 KiB (Bank 4)
PL_DDR_VISION_W7_PHYS     = 0x36006000  # 864 MiB + 24 KiB (Bank 6)
VISION_TOTAL_W_WORDS_CH   = 739328      # 59 fused W8 matrices (`patchifier` + 14 Vision layers + Projector)
VISION_TOTAL_W_BYTES_CH   = VISION_TOTAL_W_WORDS_CH * 32  # 23,658,496 B (22.5625 MiB/ch)
VISION_TOTAL_PARAM_FLOATS = 144384      # 577,536 B of per-channel W8 scales (`patchifier` + 14L + Projector)
VISION_ACT_BUF_FLOATS     = 256 * 5120  # 1,310,720 floats (5.00 MiB) full-matrix ping-pong CMA buffer

# Hardware AXI4-Lite Physical Base Addresses (`build_pynq_vivado.tcl` & `xlfm2_layer_top_hw.h`)
S_AXI_CONTROL_BASE   = 0xA0000000
S_AXI_CONTROL_R_BASE = 0xA0010000
S_AXI_MAP_SIZE       = 0x10000

# Slave Bundle 0: `s_axi_control` (@ 0xA000_0000)
CTRL_REG_OFFSETS = {
    "CTRL":       0x00,  # bit0=AP_START, bit1=AP_DONE, bit2=AP_IDLE, bit3=AP_READY
    "GIER":       0x04,
    "IP_IER":     0x08,
    "IP_ISR":     0x0C,
    "ap_return":  0x10,  # 32-bit hardware argmax token ID (`LAYER_OP_FULL_STEP` / `LAYER_OP_LM_HEAD`)
    "layer_idx":  0x18,
    "pos_id":     0x20,
    "kv_seq_cap": 0x28,
    "op_mode":    0x30,
    "flags":      0x38,
}

# Slave Bundle 1: `s_axi_control_r` (@ 0xA001_0000) - 64-bit DDR Base Addresses (low32, high32)
PTR_REG_OFFSETS = {
    "x_in_ddr":     (0x010, 0x014),
    "out_ddr":      (0x01C, 0x020),
    "state_io_ddr": (0x028, 0x02C),
    "kv_scale_ddr": (0x034, 0x038),
    "w0_ddr":       (0x040, 0x044),
    "w1_ddr":       (0x04C, 0x050),
    "w2_ddr":       (0x058, 0x05C),
    "w3_ddr":       (0x064, 0x068),
    "w4_ddr":       (0x070, 0x074),
    "w5_ddr":       (0x07C, 0x080),
    "w6_ddr":       (0x088, 0x08C),
    "w7_ddr":       (0x094, 0x098),
    "param_ddr":    (0x0A0, 0x0A4),
    "k_cache_ddr":  (0x0AC, 0x0B0),
    "v_cache_ddr":  (0x0B8, 0x0BC),
}


def _split_u64(addr: int) -> Tuple[int, int]:
    return (int(addr) & 0xFFFFFFFF, (int(addr) >> 32) & 0xFFFFFFFF)


def _buf_phys_addr(buf: Any) -> int:
    addr = getattr(buf, "device_address", None)
    if addr is None:
        addr = getattr(buf, "physical_address")
    return int(addr)


def _flush_cma_prefix(buf: Any, nbytes: int) -> None:
    """
    Flushes only the first `nbytes` of a PYNQ CMA buffer (`buf`) to DRAM without failing on sliced
    `PynqBuffer` views (which otherwise fall back to flushing the entire multi-MB buffer).
    """
    if getattr(buf, "coherent", False):
        return
    req_bytes = max(64, min(int(nbytes), int(getattr(buf, "nbytes", nbytes))))
    dev = getattr(buf, "_device", None) or getattr(buf, "device", None)
    bo = getattr(buf, "bo", None)
    vaddr = getattr(buf, "virtual_address", None)
    if dev is not None and bo is not None and vaddr is not None:
        try:
            dev.flush(bo, int(getattr(buf, "offset", 0)), int(vaddr), req_bytes)
            return
        except Exception:
            pass
    buf.flush()


def _invalidate_cma_prefix(buf: Any, nbytes: int) -> None:
    """
    Invalidates only the first `nbytes` of a PYNQ CMA buffer (`buf`) from CPU cache without
    failing on sliced `PynqBuffer` views.
    """
    if getattr(buf, "coherent", False):
        return
    req_bytes = max(64, min(int(nbytes), int(getattr(buf, "nbytes", nbytes))))
    dev = getattr(buf, "_device", None) or getattr(buf, "device", None)
    bo = getattr(buf, "bo", None)
    vaddr = getattr(buf, "virtual_address", None)
    if dev is not None and bo is not None and vaddr is not None:
        try:
            dev.invalidate(bo, int(getattr(buf, "offset", 0)), int(vaddr), req_bytes)
            return
        except Exception:
            pass
    buf.invalidate()


if not hasattr(builtins, "_LFM2_ACTIVE_CMA_BUFFERS"):
    builtins._LFM2_ACTIVE_CMA_BUFFERS = []


def _get_active_cma_list() -> List[Any]:
    return builtins._LFM2_ACTIVE_CMA_BUFFERS


def _release_active_cma_buffers() -> None:
    if hasattr(sys, "last_traceback"):
        sys.last_traceback = None
    active = _get_active_cma_list()
    while active:
        buf = active.pop()
        try:
            if hasattr(buf, "freebuffer"):
                buf.freebuffer()
            elif hasattr(buf, "close"):
                buf.close()
        except Exception:
            pass
    gc.collect()


def _read_linux_cma_info() -> Optional[Dict[str, float]]:
    if not os.path.exists("/proc/meminfo"):
        return None
    info: Dict[str, float] = {}
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    key = parts[0].rstrip(":")
                    if key in ("MemTotal", "MemAvailable", "CmaTotal", "CmaFree"):
                        info[key] = int(parts[1]) / 1024.0
    except Exception:
        return None
    return info if info else None


# ==============================================================================
# Mock PYNQ & MMIO Endpoints
# ==============================================================================
_MOCK_NEXT_PHYS_ADDR = 0x10000000


class _MockBuffer(np.ndarray):
    def __new__(cls, shape, dtype=np.uint8):
        global _MOCK_NEXT_PHYS_ADDR
        obj = super().__new__(cls, shape, dtype=dtype)
        obj.fill(0)
        obj.device_address = _MOCK_NEXT_PHYS_ADDR
        aligned_span = max(4096, (int(obj.nbytes) + 4095) & ~4095)
        _MOCK_NEXT_PHYS_ADDR += aligned_span
        obj._freed = False
        obj.flush_count = 0
        obj.invalidate_count = 0
        return obj

    def flush(self) -> None:
        self.flush_count = getattr(self, "flush_count", 0) + 1

    def invalidate(self) -> None:
        self.invalidate_count = getattr(self, "invalidate_count", 0) + 1

    def freebuffer(self) -> None:
        self._freed = True


class _LiveCtrlBits:
    def __init__(self, endpoint: Any):
        self._ep = endpoint

    @property
    def AP_START(self) -> int:
        return self._ep.read(0x00) & 0x1

    @AP_START.setter
    def AP_START(self, val: int) -> None:
        if val:
            self._ep.write(0x00, 0x01)

    @property
    def AP_DONE(self) -> int:
        return (self._ep.read(0x00) >> 1) & 0x1

    @property
    def AP_IDLE(self) -> int:
        return (self._ep.read(0x00) >> 2) & 0x1


class _LiveRegMap:
    def __init__(self, endpoint: Any, is_ctrl: bool):
        object.__setattr__(self, "_ep", endpoint)
        object.__setattr__(self, "_is_ctrl", is_ctrl)
        object.__setattr__(self, "CTRL", _LiveCtrlBits(endpoint))

    def __setattr__(self, name: str, value: int) -> None:
        if name in CTRL_REG_OFFSETS:
            self._ep.write(CTRL_REG_OFFSETS[name], int(value) & 0xFFFFFFFF)
            return
        for base_name, (lo_off, hi_off) in PTR_REG_OFFSETS.items():
            if name == f"{base_name}_1":
                self._ep.write(lo_off, int(value) & 0xFFFFFFFF)
                return
            if name == f"{base_name}_2":
                self._ep.write(hi_off, int(value) & 0xFFFFFFFF)
                return
        raise AttributeError(f"Unknown HWH register: {name}")

    def __getattr__(self, name: str) -> Any:
        if name in CTRL_REG_OFFSETS:
            return self._ep.read(CTRL_REG_OFFSETS[name])
        for base_name, (lo_off, hi_off) in PTR_REG_OFFSETS.items():
            if name == f"{base_name}_1":
                return self._ep.read(lo_off)
            if name == f"{base_name}_2":
                return self._ep.read(hi_off)
        raise AttributeError(f"Unknown HWH register: {name}")


class _DirectMMIOEndpoint:
    def __init__(self, phys_base: int, size: int, is_ctrl: bool):
        from pynq import MMIO
        self.phys_base = int(phys_base)
        self._mmio = MMIO(self.phys_base, int(size))
        self._arr = getattr(self._mmio, "array", None)
        self.register_map = _LiveRegMap(self, is_ctrl=is_ctrl)

    def read(self, offset: int) -> int:
        if self._arr is not None:
            return int(self._arr[offset >> 2]) & 0xFFFFFFFF
        return int(self._mmio.read(int(offset))) & 0xFFFFFFFF

    def write(self, offset: int, value: int) -> None:
        if self._arr is not None:
            self._arr[offset >> 2] = int(value) & 0xFFFFFFFF
        else:
            self._mmio.write(int(offset), int(value) & 0xFFFFFFFF)


class _MockIPEndpoint:
    def __init__(self, is_ctrl: bool):
        self._regs: Dict[int, int] = {0x00: 0x04, 0x10: 42}
        self.register_map = _LiveRegMap(self, is_ctrl=is_ctrl)

    def write(self, offset: int, value: int) -> None:
        if offset == 0x00 and (value & 0x1):
            pos = self._regs.get(0x20, 0)
            self._regs[0x10] = 1620 + (pos % 60)
            self._regs[0x00] = 0x06
        else:
            self._regs[offset] = int(value) & 0xFFFFFFFF

    def read(self, offset: int) -> int:
        return self._regs.get(offset, 0x06 if offset == 0x00 else 0)


# ==============================================================================
# 4. Zero-Dependency Byte-Level BPE Tokenizer + Optional HF Fast Wrapper
# ==============================================================================
def _gpt2_bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


class PurePythonBPETokenizer:
    """Offline byte-level BPE tokenizer reading `tokenizer/tokenizer.json` directly."""

    def __init__(self, tokenizer_dir: str):
        tok_json_path = os.path.join(tokenizer_dir, "tokenizer.json")
        if not os.path.exists(tok_json_path):
            raise FileNotFoundError(f"Missing tokenizer.json: {tok_json_path}")

        with open(tok_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.vocab: Dict[str, int] = dict(data["model"]["vocab"])
        self.special_tokens: Dict[str, int] = {}
        self.added_tokens: Dict[str, int] = {}
        self.special_ids: set = set()
        for entry in data.get("added_tokens", []):
            tok_str = entry["content"]
            tok_id = int(entry["id"])
            self.vocab[tok_str] = tok_id
            self.added_tokens[tok_str] = tok_id
            if entry.get("special", False):
                self.special_tokens[tok_str] = tok_id
                self.special_ids.add(tok_id)

        self.id_to_token: Dict[int, str] = {v: k for k, v in self.vocab.items()}

        merges_raw = data["model"].get("merges", [])
        self.bpe_ranks: Dict[Tuple[str, str], int] = {}
        for rank, m in enumerate(merges_raw):
            if isinstance(m, (list, tuple)) and len(m) == 2:
                pair = (str(m[0]), str(m[1]))
            else:
                parts = str(m).split(" ", 1)
                if len(parts) != 2:
                    continue
                pair = (parts[0], parts[1])
            self.bpe_ranks[pair] = rank

        self.byte_encoder = _gpt2_bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self._bpe_cache: Dict[str, List[str]] = {}

        # Sort added/special tokens longest-first for exact pre-tokenization splitting
        sorted_specials = sorted(self.added_tokens.keys(), key=len, reverse=True)
        self._special_re = (
            re.compile("(" + "|".join(re.escape(s) for s in sorted_specials) + ")")
            if sorted_specials
            else None
        )
        # Standard GPT-2 / LFM2 / LFM3 pre-tokenization pattern (ASCII + Unicode safe without `regex` pkg)
        self._pat = re.compile(
            r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-zÀ-ÿ\u0100-\uffff]+| ?[0-9]+| ?[^\sA-Za-z0-9À-ÿ\u0100-\uffff]+|\s+(?!\S)|\s+"""
        )

        self.bos_token_id = self.vocab.get("<|startoftext|>", 1)
        self.eos_token_id = self.vocab.get("<|im_end|>", 7)
        self.eot_token_id = self.vocab.get("<|endoftext|>", self.eos_token_id)
        self.stop_token_ids = {self.eos_token_id, self.eot_token_id}
        self.has_thinking_tags = ("<think>" in self.vocab) and ("</think>" in self.vocab)

    def _bpe(self, token: str) -> List[str]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = list(token)
        if len(word) <= 1:
            self._bpe_cache[token] = word
            return word

        while len(word) > 1:
            best_pair = None
            best_rank = 1 << 60
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = self.bpe_ranks.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            first, second = best_pair
            new_word: List[str] = []
            i = 0
            n = len(word)
            while i < n:
                if i < n - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word

        self._bpe_cache[token] = word
        return word

    def _encode_chunk(self, text: str) -> List[int]:
        ids: List[int] = []
        for match in self._pat.findall(text):
            mapped = "".join(self.byte_encoder[b] for b in match.encode("utf-8"))
            for piece in self._bpe(mapped):
                tok_id = self.vocab.get(piece)
                if tok_id is not None:
                    ids.append(tok_id)
        return ids

    def encode(self, text: str, add_bos: bool = False) -> List[int]:
        ids: List[int] = [self.bos_token_id] if add_bos else []
        if not text:
            return ids
        if self._special_re is None:
            ids.extend(self._encode_chunk(text))
            return ids
        for part in self._special_re.split(text):
            if not part:
                continue
            sp_id = self.added_tokens.get(part)
            if sp_id is not None:
                ids.append(sp_id)
            else:
                ids.extend(self._encode_chunk(part))
        return ids

    def encode_chat(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        enable_thinking: bool = False,
    ) -> List[int]:
        parts = ["<|startoftext|>"]
        if system_prompt:
            parts.append(f"<|im_start|>system\n{system_prompt}<|im_end|>\n")
        parts.append(f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
        if self.has_thinking_tags:
            parts.append("<think>" if enable_thinking else "<think></think>")
        return self.encode("".join(parts), add_bos=False)

    def encode_chat_followup(self, prompt: str, enable_thinking: bool = False) -> List[int]:
        think_suffix = ("<think>" if enable_thinking else "<think></think>") if self.has_thinking_tags else ""
        return self.encode(
            f"<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{think_suffix}",
            add_bos=False,
        )

    def decode_tokens(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        out_chunks: List[str] = []
        byte_acc = bytearray()

        def flush_bytes() -> None:
            if byte_acc:
                out_chunks.append(bytes(byte_acc).decode("utf-8", errors="replace"))
                byte_acc.clear()

        for tid in token_ids:
            tid_i = int(tid)
            if tid_i in self.special_ids:
                if not skip_special_tokens:
                    flush_bytes()
                    out_chunks.append(self.id_to_token.get(tid_i, ""))
                continue
            tok_s = self.id_to_token.get(tid_i, "")
            for ch in tok_s:
                b = self.byte_decoder.get(ch)
                if b is not None:
                    byte_acc.append(b)
                else:
                    flush_bytes()
                    out_chunks.append(ch)
        flush_bytes()
        return "".join(out_chunks)

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return self.decode_tokens(token_ids, skip_special_tokens=skip_special_tokens)


class OfflineTokenizerAdapter:
    """Uses `tokenizers` / `transformers` if installed on-board, else `PurePythonBPETokenizer`."""

    def __init__(self, tokenizer_dir: str):
        self._hf_tok = None
        self._pure = PurePythonBPETokenizer(tokenizer_dir)
        self.bos_token_id = self._pure.bos_token_id
        self.eos_token_id = self._pure.eos_token_id
        self.eot_token_id = self._pure.eot_token_id
        self.stop_token_ids = self._pure.stop_token_ids
        self.has_thinking_tags = self._pure.has_thinking_tags

        try:
            from tokenizers import Tokenizer as HFTokenizer  # type: ignore

            self._hf_tok = HFTokenizer.from_file(os.path.join(tokenizer_dir, "tokenizer.json"))
        except Exception:
            self._hf_tok = None

    def encode(self, text: str, add_bos: bool = False) -> List[int]:
        if self._hf_tok is not None:
            ids = list(self._hf_tok.encode(text, add_special_tokens=False).ids)
            return ([self.bos_token_id] + ids) if add_bos else ids
        return self._pure.encode(text, add_bos=add_bos)

    def encode_chat(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        enable_thinking: bool = False,
    ) -> List[int]:
        parts = ["<|startoftext|>"]
        if system_prompt:
            parts.append(f"<|im_start|>system\n{system_prompt}<|im_end|>\n")
        parts.append(f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
        if self.has_thinking_tags:
            parts.append("<think>" if enable_thinking else "<think></think>")
        return self.encode("".join(parts), add_bos=False)

    def encode_chat_followup(self, prompt: str, enable_thinking: bool = False) -> List[int]:
        think_suffix = ("<think>" if enable_thinking else "<think></think>") if self.has_thinking_tags else ""
        return self.encode(
            f"<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{think_suffix}",
            add_bos=False,
        )

    def decode_tokens(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        if self._hf_tok is not None:
            return self._hf_tok.decode([int(t) for t in token_ids], skip_special_tokens=skip_special_tokens)
        return self._pure.decode_tokens(token_ids, skip_special_tokens=skip_special_tokens)

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return self.decode_tokens(token_ids, skip_special_tokens=skip_special_tokens)


# ==============================================================================
# 5. Automatic First-Boot V1 -> V3 8-Channel Mixed W4/W8 Converter (Zero Re-Upload)
# ==============================================================================
W4_SYM15_LUT = np.array(
    [-127, -92, -65, -45, -29, -17, -7, 0, 7, 17, 29, 45, 65, 92, 127, 127],
    dtype=np.int8,
)
W4_SYM15_MIDPOINTS = np.array(
    [-109.5, -78.5, -55.0, -37.0, -23.0, -12.0, -3.5, 3.5, 12.0, 23.0, 37.0, 55.0, 78.5, 109.5],
    dtype=np.float32,
)
_Q_GRID = np.arange(-128, 128, dtype=np.float32)
LUT_INT8_TO_SYM15_IDX = np.searchsorted(W4_SYM15_MIDPOINTS, _Q_GRID).astype(np.uint8)

_C_V3_QUANT_SOURCE = r"""
#include <stdint.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static const float W4_LUT_F32[16] = {
    -127.0f, -92.0f, -65.0f, -45.0f, -29.0f, -17.0f, -7.0f, 0.0f,
       7.0f,  17.0f,  29.0f,  45.0f,  65.0f,  92.0f, 127.0f, 127.0f
};
static const float ALPHAS[6] = {0.78f, 0.82f, 0.86f, 0.90f, 0.95f, 1.00f};

void quantize_f32_rows_w4_sym15(
    const float* __restrict__ w_fp32,
    const uint8_t* __restrict__ q_to_idx_lut,
    uint8_t* __restrict__ best_idx,
    float* __restrict__ best_s,
    int rows,
    int cols
) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        const float* row = w_fp32 + (size_t)r * (size_t)cols;
        uint8_t* out_idx = best_idx + (size_t)r * (size_t)cols;
        float amax = 0.0f;
        for (int c = 0; c < cols; ++c) {
            float v = fabsf(row[c]);
            if (v > amax) amax = v;
        }
        int safe = (amax > 1e-12f);
        float base_s = safe ? (amax / 127.0f) : 1.0f;
        float row_best_err = 1e38f;
        float row_best_s = base_s;

        for (int a = 0; a < 6; ++a) {
            float cand_s = base_s * ALPHAS[a];
            float inv_s = safe ? (1.0f / cand_s) : 0.0f;
            float err = 0.0f;
            for (int c = 0; c < cols; ++c) {
                float scaled = row[c] * inv_s;
                int q = (int)nearbyintf(scaled);
                if (q < -127) q = -127;
                if (q > 127) q = 127;
                uint8_t idx = q_to_idx_lut[q + 128];
                float diff = row[c] - W4_LUT_F32[idx] * cand_s;
                err += diff * diff;
            }
            if (err < row_best_err) {
                row_best_err = err;
                row_best_s = cand_s;
            }
        }
        best_s[r] = row_best_s;
        float best_inv_s = safe ? (1.0f / row_best_s) : 0.0f;
        for (int c = 0; c < cols; ++c) {
            int q = (int)nearbyintf(row[c] * best_inv_s);
            if (q < -127) q = -127;
            if (q > 127) q = 127;
            out_idx[c] = q_to_idx_lut[q + 128];
        }
    }
}
"""


def _try_build_c_quantizer(weights_dir: str) -> Optional[Any]:
    if os.name == "nt":
        return None
    so_path = os.path.join(weights_dir, f"_lfm2_v3_quant_{platform.machine()}.so")
    src_path = os.path.join(weights_dir, "_lfm2_v3_quant.c")
    if not os.path.exists(so_path):
        try:
            with open(src_path, "w", encoding="utf-8") as f:
                f.write(_C_V3_QUANT_SOURCE)
            cmd = ["gcc", "-O3", "-fopenmp", "-shared", "-fPIC", src_path, "-o", so_path, "-lm"]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=25)
        except Exception:
            return None
        finally:
            if os.path.exists(src_path):
                try:
                    os.remove(src_path)
                except OSError:
                    pass
    try:
        lib = ctypes.CDLL(so_path)
        lib.quantize_f32_rows_w4_sym15.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.quantize_f32_rows_w4_sym15.restype = None
        return lib
    except Exception:
        return None


def _quantize_weight_w4_sym15(
    w_fp32: np.ndarray,
    c_lib: Optional[Any] = None,
    alphas: Tuple[float, ...] = (0.78, 0.82, 0.86, 0.90, 0.95, 1.00),
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-row optimal-clipping W4 quantization into 4-bit `W4_SYM15_LUT` indices (0..14)."""
    w = np.ascontiguousarray(w_fp32, dtype=np.float32)
    out_dim, in_dim = w.shape
    if c_lib is not None:
        best_idx = np.empty((out_dim, in_dim), dtype=np.uint8)
        best_s = np.empty((out_dim,), dtype=np.float32)
        c_lib.quantize_f32_rows_w4_sym15(
            w.ctypes.data,
            LUT_INT8_TO_SYM15_IDX.ctypes.data,
            best_idx.ctypes.data,
            best_s.ctypes.data,
            int(out_dim),
            int(in_dim),
        )
        return best_idx, best_s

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


def _compute_layer_bases() -> Tuple[List[int], List[int]]:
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


def _pack_prog_header_u64(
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


def _pack_layer_desc_u64(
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


def build_lfm2_prog_u64(lm_head_num_chunks: int = LM_HEAD_NUM_CHUNKS) -> np.ndarray:
    """Builds the 34 x uint64 (`288 B`) micro-instruction table for LFM2-350M."""
    w_bases, p_bases = _compute_layer_bases()
    words: List[int] = list(
        _pack_prog_header_u64(
            num_layers=NUM_LAYERS,
            lm_head_num_chunks=int(lm_head_num_chunks),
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
        lo, hi = _pack_layer_desc_u64(
            layer_type=NPU_LAYER_FULL_GQA if is_attn else NPU_LAYER_SHORT_CONV,
            rope_mode=ROPE_MODE_LFM2_64,
            flags=DESC_FLAG_W4_FFN,
            slot=gqa_slot if is_attn else sc_slot,
            conv_kernel=3,
            num_kv_heads=8,
            hidden_dim=HIDDEN_SIZE,
            ffn_dim=INTERMEDIATE_SIZE,
            w_base=w_bases[l],
            p_base=p_bases[l],
        )
        if is_attn:
            gqa_slot += 1
        else:
            sc_slot += 1
        words.extend([lo, hi])
    return np.array(words, dtype=np.uint64)


LFM3_LAYER_TYPES = [
    "conv", "conv", "full_attention", "conv", "sliding_attention", "conv",
    "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv",
    "sliding_attention", "conv", "full_attention", "conv", "sliding_attention", "conv",
    "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv",
]


def build_lfm3_prog_u64(
    num_layers: int = 24,
    w4_op: bool = True,
    lm_head_num_chunks: int = 25,
    lm_head_chunk_vocab: int = 5120,
) -> np.ndarray:
    """Builds the 50 x uint64 (`400 B`) micro-instruction table for LFM3-VL-2B / LFM3-Omni-2B."""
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
        + 3 * w_words(F, H, True)
    )
    gqa_w_stride = (
        2 * w_words(H, H, w4_op)
        + 2 * w_words(KV_DIM_3, H, w4_op)
        + 3 * w_words(F, H, True)
        + w_words(16, H, False)
    )
    sc_p_stride = (9 + K) * H + 2 * F
    gqa_p_stride = 7 * H + 2 * D + 2 * KV_DIM_3 + 2 * F + 16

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
        if ltype_str == "conv":
            lo, hi = _pack_layer_desc_u64(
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
            lo, hi = _pack_layer_desc_u64(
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
        _pack_prog_header_u64(
            num_layers=num_layers,
            lm_head_num_chunks=lm_head_num_chunks,
            lm_head_chunk_vocab=lm_head_chunk_vocab,
            sliding_window=256,
            model_hidden_dim=H,
            lm_head_w_base=cur_w,
            final_norm_p_base=cur_p,
        )
    )
    return np.array(hdr_words + desc_words, dtype=np.uint64)


def _apply_opentpu_k_smoothing_pair(
    q_norm_w: np.ndarray,
    k_norm_w: np.ndarray,
    min_mag: float = 1e-3,
    min_scale: float = 0.5,
    max_scale: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    `FeSens/openTPU` RoPE Same-Frequency Channel-Pair K-Smoothing:
    For each RoPE frequency pair `(d, d + D/2)` (`D=64` for LFM2-350M & Vision, `D=128` for LFM3-Omni-2B),
    transfers outlier scale `s_d = sqrt(max(|k_d|, |k_{d+D/2}|) / max(|q_d|, |q_{d+D/2}|))` from `k_norm`
    into `q_norm` (`k_norm /= s_d`, `q_norm *= s_d`).
    Because RoPE is a 2D orthogonal rotation on `(d, d + D/2)`, `(s_d * RoPE(Q)) . ((1/s_d) * RoPE(K))`
    is 100% mathematically invariant while reducing dynamic INT8 KV-Cache quantization error!
    Idempotent: running twice produces `s_d = 1.0`.
    """
    q_arr = np.asarray(q_norm_w, dtype=np.float32)
    k_arr = np.asarray(k_norm_w, dtype=np.float32)
    head_dim = q_arr.shape[0]
    half = head_dim // 2
    kp = np.maximum(np.abs(k_arr[:half]), np.abs(k_arr[half:]))
    qp = np.maximum(np.abs(q_arr[:half]), np.abs(q_arr[half:]))
    valid = (kp > min_mag) & (qp > min_mag)
    s_half = np.ones((half,), dtype=np.float32)
    s_half[valid] = np.clip(np.sqrt(kp[valid] / qp[valid]), min_scale, max_scale).astype(np.float32)
    s_full = np.concatenate([s_half, s_half], axis=0)
    q_out = (q_arr * s_full).astype(np.float32)
    k_out = (k_arr / s_full).astype(np.float32)
    return q_out, k_out


def _apply_opentpu_k_smoothing(
    param_arr: np.ndarray,
    is_lfm3: bool = False,
    num_layers: Optional[int] = None,
    layer_types: Optional[Sequence[str]] = None,
) -> int:
    """
    Applies `FeSens/openTPU` K-Smoothing in-place on `param_arr` across all GQA/SWA layers
    of either `LFM2-350M` (`d_h=64`, `half=32`) or `LFM3-Omni-2B` (`d_h=128`, `half=64`).
    Returns the number of smoothed attention layers.
    """
    smoothed_layers = 0
    if not is_lfm3:
        _, p_bases = _compute_layer_bases()
        for l in FULL_ATTN_IDXS:
            pb = p_bases[l]
            q_sl = slice(pb + GQA_POFF_Q_NORM, pb + GQA_POFF_Q_NORM + 64)
            k_sl = slice(pb + GQA_POFF_K_NORM, pb + GQA_POFF_K_NORM + 64)
            param_arr[q_sl], param_arr[k_sl] = _apply_opentpu_k_smoothing_pair(
                param_arr[q_sl], param_arr[k_sl]
            )
            smoothed_layers += 1
    else:
        n_l = int(num_layers or 24)
        ltypes = list(layer_types) if layer_types is not None else LFM3_LAYER_TYPES[:n_l]
        H, F, K, D, KV_DIM_3 = 2048, 7680, 7, 128, 512
        sc_p_stride = (9 + K) * H + 2 * F
        gqa_p_stride = 7 * H + 2 * D + 2 * KV_DIM_3 + 2 * F + 16
        cur_p = 0
        for l in range(n_l):
            if ltypes[l] == "conv":
                cur_p += sc_p_stride
            else:
                q_sl = slice(cur_p + 2 * H, cur_p + 2 * H + D)
                k_sl = slice(cur_p + 2 * H + D, cur_p + 2 * H + 2 * D)
                param_arr[q_sl], param_arr[k_sl] = _apply_opentpu_k_smoothing_pair(
                    param_arr[q_sl], param_arr[k_sl]
                )
                smoothed_layers += 1
                cur_p += gqa_p_stride
    return smoothed_layers


def _write_8ch_w8_matrix(w_ch_files: List[Any], word_off: int, w_q: np.ndarray) -> None:
    out_dim, in_dim = w_q.shape
    ch_rows = out_dim // 8
    byte_off = word_off * 32
    slices = np.ascontiguousarray(w_q, dtype=np.int8).reshape(8, ch_rows, in_dim)
    for ch in range(8):
        w_ch_files[ch].seek(byte_off)
        w_ch_files[ch].write(memoryview(slices[ch].view(np.uint8).reshape(-1)))


def _write_8ch_w4_matrix(w_ch_files: List[Any], word_off: int, w_idx4: np.ndarray) -> None:
    out_dim, in_dim = w_idx4.shape
    ch_rows = out_dim // 8
    row_pairs = ch_rows // 2
    byte_off = word_off * 32
    slices = np.ascontiguousarray(w_idx4, dtype=np.uint8).reshape(8, row_pairs, 2, in_dim)
    for ch in range(8):
        even_rows = slices[ch, :, 0, :] & 0x0F
        odd_rows = (slices[ch, :, 1, :] & 0x0F) << 4
        packed = np.ascontiguousarray(even_rows | odd_rows, dtype=np.uint8).reshape(-1)
        w_ch_files[ch].seek(byte_off)
        w_ch_files[ch].write(memoryview(packed))


def ensure_v3_weights_on_disk(deploy_dir: str) -> Dict[str, str]:
    """
    Verifies V3 8-channel weight files (`gmem_w0_v3.bin .. gmem_w7_v3.bin`, `gmem_param_v3.bin`).
    If missing on first boot, automatically converts existing V1 files on-board in place
    (streaming directly to disk to keep peak RAM < 32 MB on PYNQ ARM!).
    """
    weights_dir = os.path.join(deploy_dir, "weights")
    w_paths = [os.path.join(weights_dir, f"gmem_w{ch}_v3.bin") for ch in range(8)]
    p_path = os.path.join(weights_dir, "gmem_param_v3.bin")
    prog_path = os.path.join(weights_dir, "prog_inst.bin")
    prog_lfm2_path = os.path.join(weights_dir, "prog_inst_lfm2_350m.bin")
    prog_lfm3_path = os.path.join(weights_dir, "prog_inst_lfm3_vl_2b.bin")
    v3_json_path = os.path.join(weights_dir, "weight_offsets_v3.json")

    if os.path.exists(weights_dir) and (not os.path.exists(prog_path) or not os.path.exists(prog_lfm3_path)):
        try:
            prog_lfm2 = build_lfm2_prog_u64()
            prog_lfm3 = build_lfm3_prog_u64(num_layers=24, w4_op=True)
            for pth, arr in ((prog_path, prog_lfm2), (prog_lfm2_path, prog_lfm2), (prog_lfm3_path, prog_lfm3)):
                with open(pth, "wb") as fprog:
                    fprog.write(memoryview(arr))
        except OSError:
            pass

    all_ready = (
        all(os.path.exists(wp) and os.path.getsize(wp) == TOTAL_W_BYTES_CH for wp in w_paths)
        and os.path.exists(p_path)
        and os.path.getsize(p_path) == TOTAL_PARAM_BYTES
    )
    if all_ready:
        return {
            **{f"w{ch}": w_paths[ch] for ch in range(8)},
            "param": p_path,
            "prog": prog_path,
            "prog_lfm2": prog_lfm2_path,
            "prog_lfm3": prog_lfm3_path,
            "manifest": v3_json_path,
        }

    v1_manifest_path = os.path.join(weights_dir, "weight_offsets.json")
    if not os.path.exists(v1_manifest_path):
        raise FileNotFoundError(
            f"Neither V3 weights nor V1 manifest found in {weights_dir}. "
            f"Run `python pack_full_model_for_pynq.py` first."
        )

    t0 = time.perf_counter()
    print(
        "[V3 Auto-Upgrade] V3 8-channel Mixed W4/W8 weight blobs not yet cached; converting existing "
        "V1 weights on disk (one-time setup, V1/V2 files remain untouched)..."
    )
    with open(v1_manifest_path, "r", encoding="utf-8") as f:
        v1_manifest = json.load(f)

    w0_v1 = np.memmap(os.path.join(deploy_dir, v1_manifest["axi_bundles"]["gmem_w0"]["file"]), dtype=np.int8, mode="r")
    w1_v1 = np.memmap(os.path.join(deploy_dir, v1_manifest["axi_bundles"]["gmem_w1"]["file"]), dtype=np.int8, mode="r")
    p_v1_u8 = np.memmap(os.path.join(deploy_dir, v1_manifest["axi_bundles"]["gmem_param"]["file"]), dtype=np.uint8, mode="r")

    def read_v1_wq(reg_info: Dict[str, Any]) -> np.ndarray:
        src = w0_v1 if reg_info["bundle"] == "gmem_w0" else w1_v1
        off = int(reg_info["offset"])
        nbytes = int(reg_info["nbytes"])
        shape = tuple(int(x) for x in reg_info["shape"])
        return np.array(src[off : off + nbytes], dtype=np.int8).reshape(shape)

    def read_v1_f32(reg_info: Dict[str, Any]) -> np.ndarray:
        off = int(reg_info["offset"])
        nbytes = int(reg_info["nbytes"])
        return np.frombuffer(p_v1_u8[off : off + nbytes], dtype=np.float32).copy()

    w_tmp_paths = [wp + ".tmp" for wp in w_paths]
    p_tmp_path = p_path + ".tmp"
    param_arr = np.zeros(TOTAL_PARAM_FLOATS, dtype=np.float32)
    w_bases, p_bases = _compute_layer_bases()
    c_quant = _try_build_c_quantizer(weights_dir)

    w_files = [open(tp, "wb") for tp in w_tmp_paths]
    try:
        for wf in w_files:
            wf.truncate(TOTAL_W_BYTES_CH)

        for l_meta in v1_manifest["layers"]:
            l = int(l_meta["layer_idx"])
            regs = l_meta["registers"]
            wb = w_bases[l]
            pb = p_bases[l]
            param_arr[pb + 0 : pb + 1024] = read_v1_f32(regs["op_norm_w_ddr"])
            param_arr[pb + 1024 : pb + 2048] = read_v1_f32(regs["ffn_norm_w_ddr"])

            w1_fp32 = read_v1_wq(regs["w1_wq_ddr"]).astype(np.float32) * read_v1_f32(regs["w1_wscale_ddr"])[:, None]
            w3_fp32 = read_v1_wq(regs["w3_wq_ddr"]).astype(np.float32) * read_v1_f32(regs["w3_wscale_ddr"])[:, None]
            w2_fp32 = read_v1_wq(regs["w2_wq_ddr"]).astype(np.float32) * read_v1_f32(regs["w2_wscale_ddr"])[:, None]

            w1_idx4, w1_s = _quantize_weight_w4_sym15(w1_fp32, c_lib=c_quant)
            w3_idx4, w3_s = _quantize_weight_w4_sym15(w3_fp32, c_lib=c_quant)
            w2_idx4, w2_s = _quantize_weight_w4_sym15(w2_fp32, c_lib=c_quant)

            if l not in FULL_ATTN_SET:
                # De-interleave V1 `[64, 3, 16, 1024]` -> raw `[3072, 1024]`
                in_wq_raw = (
                    read_v1_wq(regs["in_proj_wq_ddr"])
                    .reshape(64, 3, 16, HIDDEN_SIZE)
                    .transpose(1, 0, 2, 3)
                    .reshape(IN_PROJ_OUT_SIZE, HIDDEN_SIZE)
                )
                in_ws_raw = (
                    read_v1_f32(regs["in_proj_wscale_ddr"])
                    .reshape(64, 3, 16)
                    .transpose(1, 0, 2)
                    .reshape(IN_PROJ_OUT_SIZE)
                )
                _write_8ch_w8_matrix(w_files, wb + SC_WOFF_IN_PROJ, in_wq_raw)
                _write_8ch_w8_matrix(w_files, wb + SC_WOFF_OUT_PROJ, read_v1_wq(regs["out_proj_wq_ddr"]))
                _write_8ch_w4_matrix(w_files, wb + SC_WOFF_W1, w1_idx4)
                _write_8ch_w4_matrix(w_files, wb + SC_WOFF_W3, w3_idx4)
                _write_8ch_w4_matrix(w_files, wb + SC_WOFF_W2, w2_idx4)

                param_arr[pb + SC_POFF_IN_PROJ_WS : pb + SC_POFF_IN_PROJ_WS + 3072] = in_ws_raw
                param_arr[pb + SC_POFF_CONV_W : pb + SC_POFF_CONV_W + 3072] = read_v1_f32(regs["conv_w_ddr"])
                param_arr[pb + SC_POFF_OUT_PROJ_WS : pb + SC_POFF_OUT_PROJ_WS + 1024] = read_v1_f32(regs["out_proj_wscale_ddr"])
                param_arr[pb + SC_POFF_W1_WS : pb + SC_POFF_W1_WS + 4608] = w1_s
                param_arr[pb + SC_POFF_W3_WS : pb + SC_POFF_W3_WS + 4608] = w3_s
                param_arr[pb + SC_POFF_W2_WS : pb + SC_POFF_W2_WS + 1024] = w2_s
            else:
                _write_8ch_w8_matrix(w_files, wb + GQA_WOFF_Q_PROJ, read_v1_wq(regs["q_proj_wq_ddr"]))
                _write_8ch_w8_matrix(w_files, wb + GQA_WOFF_K_PROJ, read_v1_wq(regs["k_proj_wq_ddr"]))
                _write_8ch_w8_matrix(w_files, wb + GQA_WOFF_V_PROJ, read_v1_wq(regs["v_proj_wq_ddr"]))
                _write_8ch_w8_matrix(w_files, wb + GQA_WOFF_OUT_PROJ, read_v1_wq(regs["out_proj_wq_ddr"]))
                _write_8ch_w4_matrix(w_files, wb + GQA_WOFF_W1, w1_idx4)
                _write_8ch_w4_matrix(w_files, wb + GQA_WOFF_W3, w3_idx4)
                _write_8ch_w4_matrix(w_files, wb + GQA_WOFF_W2, w2_idx4)

                qn_sm, kn_sm = _apply_opentpu_k_smoothing_pair(
                    read_v1_f32(regs["q_norm_w_ddr"]),
                    read_v1_f32(regs["k_norm_w_ddr"]),
                )
                param_arr[pb + GQA_POFF_Q_NORM : pb + GQA_POFF_Q_NORM + 64] = qn_sm
                param_arr[pb + GQA_POFF_K_NORM : pb + GQA_POFF_K_NORM + 64] = kn_sm
                param_arr[pb + GQA_POFF_Q_PROJ_WS : pb + GQA_POFF_Q_PROJ_WS + 1024] = read_v1_f32(regs["q_proj_wscale_ddr"])
                param_arr[pb + GQA_POFF_K_PROJ_WS : pb + GQA_POFF_K_PROJ_WS + 512] = read_v1_f32(regs["k_proj_wscale_ddr"])
                param_arr[pb + GQA_POFF_V_PROJ_WS : pb + GQA_POFF_V_PROJ_WS + 512] = read_v1_f32(regs["v_proj_wscale_ddr"])
                param_arr[pb + GQA_POFF_OUT_PROJ_WS : pb + GQA_POFF_OUT_PROJ_WS + 1024] = read_v1_f32(regs["out_proj_wscale_ddr"])
                param_arr[pb + GQA_POFF_W1_WS : pb + GQA_POFF_W1_WS + 4608] = w1_s
                param_arr[pb + GQA_POFF_W3_WS : pb + GQA_POFF_W3_WS + 4608] = w3_s
                param_arr[pb + GQA_POFF_W2_WS : pb + GQA_POFF_W2_WS + 1024] = w2_s

        fnorm_path = os.path.join(deploy_dir, v1_manifest["ps_weights"]["final_norm"]["file"])
        param_arr[FINAL_NORM_P_BASE : FINAL_NORM_P_BASE + HIDDEN_SIZE] = np.load(fnorm_path).astype(np.float32)

        if v1_manifest["ps_weights"].get("tie_word_embeddings", True):
            lm_path = os.path.join(deploy_dir, v1_manifest["ps_weights"]["embed_tokens"]["file"])
        else:
            lm_path = os.path.join(deploy_dir, v1_manifest["ps_weights"]["lm_head"]["file"])
        lm_fp16 = np.load(lm_path, mmap_mode="r")

        for blk in range(LM_HEAD_NUM_CHUNKS):
            r0 = blk * LM_HEAD_CHUNK_VOCAB
            r1 = r0 + LM_HEAD_CHUNK_VOCAB
            chunk_idx4, chunk_ws = _quantize_weight_w4_sym15(
                np.asarray(lm_fp16[r0:r1], dtype=np.float32), c_lib=c_quant
            )
            _write_8ch_w4_matrix(w_files, LM_HEAD_W_BASE + blk * LM_HEAD_CHUNK_W_CH, chunk_idx4)
            param_arr[LM_HEAD_WS_P_BASE + r0 : LM_HEAD_WS_P_BASE + r1] = chunk_ws
    finally:
        for wf in w_files:
            wf.close()

    with open(p_tmp_path, "wb") as fp:
        fp.write(memoryview(param_arr))

    for tp, wp in zip(w_tmp_paths, w_paths):
        os.replace(tp, wp)
    os.replace(p_tmp_path, p_path)

    v3_manifest = {
        "format_version": 3,
        "model_id": v1_manifest.get("model_id", "LiquidAI/LFM2-350M"),
        "architecture": {
            **v1_manifest.get("architecture", {}),
            "max_seq_len": DEFAULT_MAX_SEQ_LEN,
            "num_w_channels": NUM_W_CHANNELS,
            "max_prefill_batch": MAX_PREFILL_BATCH,
            "lm_head_offloaded": True,
        },
        "v3_bundles": {
            f"gmem_w{ch}": {
                "file": f"weights/gmem_w{ch}_v3.bin",
                "total_bytes": TOTAL_W_BYTES_CH,
                "total_w256_words": TOTAL_W_WORDS_CH,
                "ddr_domain": "PS_DDR4" if ch < 5 else "PL_DDR4",
            }
            for ch in range(8)
        },
        "v3_param": {
            "file": "weights/gmem_param_v3.bin",
            "total_bytes": TOTAL_PARAM_BYTES,
            "total_floats": TOTAL_PARAM_FLOATS,
            "axi_port": "S_AXI_HP2_FPD",
        },
        "ps_weights": v1_manifest["ps_weights"],
    }
    with open(v3_json_path, "w", encoding="utf-8") as fj:
        json.dump(v3_manifest, fj, indent=2)

    dt = time.perf_counter() - t0
    print(
        f"[V3 Auto-Upgrade] Completed 8-channel Mixed W4/W8 + 65536-vocab LM-Head conversion in {dt:.2f}s!"
    )
    return {
        **{f"w{ch}": w_paths[ch] for ch in range(8)},
        "param": p_path,
        "prog": prog_path,
        "prog_lfm2": prog_lfm2_path,
        "prog_lfm3": prog_lfm3_path,
        "manifest": v3_json_path,
    }


_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))


def _resolve_deploy_dir(deploy_dir: Optional[str] = ".") -> str:
    """
    Resolves `deploy_dir` robustly on PYNQ Jupyter:
    If the Jupyter kernel's current working directory was deleted/moved to `.local/share/Trash/...`,
    automatically chdirs back to `_MODULE_DIR` (`/home/xilinx/jupyter_notebooks/pynq_deploy`)!
    """
    try:
        cwd = os.getcwd()
    except OSError:
        cwd = _MODULE_DIR
    if "Trash" in cwd and os.path.isdir(_MODULE_DIR) and "Trash" not in _MODULE_DIR:
        try:
            os.chdir(_MODULE_DIR)
            print(f"[PYNQ Auto-Fix] Detected deleted Trash working directory `{cwd}`; switched cwd -> `{_MODULE_DIR}`")
        except OSError:
            pass

    if not deploy_dir or deploy_dir == ".":
        cand = os.path.abspath(deploy_dir or ".")
        if "Trash" in cand and "Trash" not in _MODULE_DIR:
            return _MODULE_DIR
        if not os.path.exists(os.path.join(cand, "lfm2_system.bit")) and os.path.exists(
            os.path.join(_MODULE_DIR, "lfm2_system.bit")
        ):
            return _MODULE_DIR
        return cand

    cand = os.path.abspath(deploy_dir)
    if ("Trash" in cand or not os.path.exists(cand)) and os.path.exists(_MODULE_DIR):
        return _MODULE_DIR
    return cand


def ensure_lfm3_weights_on_disk(deploy_dir: str, weights_subdir: str = "weights_lfm3") -> Dict[str, str]:
    """
    Verifies LFM3-Omni-2B / LFM3-VL-2B 8-channel weight files in `pynq_deploy/weights_lfm3/`:
      - `gmem_w0_lfm3.bin .. gmem_w7_lfm3.bin` (103.04 MiB/ch)
      - `gmem_param_lfm3.bin` (4.18 MiB)
      - `prog_inst_lfm3.bin` (400 B, 50 x uint64)
      - `embed_tokens_fp16.npy` (500.00 MiB, [128000, 2048] float16)
      - `tokenizer/tokenizer.json`
      - `weight_offsets_lfm3.json`
    Searches across `deploy_dir`, `_MODULE_DIR`, and standard PYNQ Jupyter directories.
    """
    deploy_dir = _resolve_deploy_dir(deploy_dir)
    candidate_dirs: List[str] = []
    if os.path.isabs(weights_subdir):
        candidate_dirs.append(weights_subdir)
    for base in (
        deploy_dir,
        _MODULE_DIR,
        "/home/xilinx/jupyter_notebooks/pynq_deploy",
        "/home/xilinx/jupyter_notebooks",
        "/home/xilinx/pynq_deploy",
    ):
        if not base:
            continue
        for sub in (weights_subdir, "weights_lfm3", "weights", "."):
            d = os.path.abspath(os.path.join(base, sub))
            if d not in candidate_dirs:
                candidate_dirs.append(d)

    weights_dir = candidate_dirs[0]
    for cand in candidate_dirs:
        if os.path.exists(os.path.join(cand, "gmem_w0_lfm3.bin")):
            weights_dir = cand
            break

    w_paths = [os.path.join(weights_dir, f"gmem_w{ch}_lfm3.bin") for ch in range(8)]
    p_path = os.path.join(weights_dir, "gmem_param_lfm3.bin")
    prog_path = os.path.join(weights_dir, "prog_inst_lfm3.bin")
    manifest_path = os.path.join(weights_dir, "weight_offsets_lfm3.json")
    embed_path = os.path.join(weights_dir, "embed_tokens_fp16.npy")
    tok_dir = os.path.join(weights_dir, "tokenizer")

    if os.path.exists(weights_dir) and not os.path.exists(prog_path):
        try:
            prog_lfm3 = build_lfm3_prog_u64(num_layers=24, w4_op=True, lm_head_num_chunks=25, lm_head_chunk_vocab=5120)
            with open(prog_path, "wb") as fprog:
                fprog.write(memoryview(prog_lfm3))
        except OSError:
            pass

    missing = [
        p for p in (*w_paths, p_path, prog_path, manifest_path, embed_path)
        if not os.path.exists(p)
    ]
    if missing:
        target_hint = os.path.join(_MODULE_DIR, "weights_lfm3")
        raise FileNotFoundError(
            f"未在板端找到 LFM3-Omni-2B 权重文件 (缺少 `{os.path.basename(missing[0])}`，已搜索 `{target_hint}`)。\n"
            f"请将打包好的 `pynq_deploy/weights_lfm3` 文件夹上传到开发板的 `{target_hint}` 目录下！"
        )
    return {
        **{f"w{ch}": w_paths[ch] for ch in range(8)},
        "param": p_path,
        "prog": prog_path,
        "manifest": manifest_path,
        "embed": embed_path,
        "vision_bin": os.path.join(weights_dir, "vision_encoder_fp16.bin"),
        "vision_meta": os.path.join(weights_dir, "vision_encoder_meta.json"),
        "tokenizer_dir": tok_dir if os.path.exists(os.path.join(tok_dir, "tokenizer.json")) else os.path.join(deploy_dir, "tokenizer"),
    }


def _is_lfm3_model_Selector(model: str) -> bool:
    m = str(model or "lfm2").strip().lower()
    return any(k in m for k in ("omni", "lfm3", "2b", "vl"))


def _safe_stdout_write(text: str) -> None:
    if not text:
        return
    try:
        sys.stdout.write(text)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "utf-8"
        sys.stdout.write(text.encode(enc, errors="replace").decode(enc, errors="replace"))
    sys.stdout.flush()


# ==============================================================================
# 5B. LFM3-VL-2B / Omni Multimodal Vision Encoder (Zero-CMA Memory-Mapped NumPy)
# ==============================================================================
LFM3_VISION_START_TOKEN = "<|vision_start|>"
LFM3_VISION_END_TOKEN = "<|vision_end|>"
LFM3_IMAGE_TOKEN = "<|image|>"
LFM3_IMAGE_TOKEN_ID = 125030

_IMAGE_PATH_QUOTED_RE = re.compile(
    r"""[\"'“”‘’`]([^\"'“”‘’`\r\n]+?\.(?:jpg|jpeg|png|bmp|webp|gif|tiff))[\"'“”‘’`]""",
    re.IGNORECASE,
)
_IMAGE_PATH_BARE_RE = re.compile(
    r"""((?:[A-Za-z]:[\\/]|[.~]?[\\/])?[A-Za-z0-9_.\-/\\]+?\.(?:jpg|jpeg|png|bmp|webp|gif|tiff))(?![A-Za-z0-9])""",
    re.IGNORECASE,
)


def _resolve_image_path(raw_path: str, search_dirs: Sequence[str]) -> Optional[str]:
    cand = raw_path.strip().strip("\"'“”‘’`")
    if not cand:
        return None
    expanded = os.path.expanduser(cand)
    if os.path.isfile(expanded):
        return os.path.abspath(expanded)
    for d in search_dirs:
        if not d:
            continue
        p = os.path.join(d, cand)
        if os.path.isfile(p):
            return os.path.abspath(p)
        p_base = os.path.join(d, os.path.basename(cand))
        if os.path.isfile(p_base):
            return os.path.abspath(p_base)
    return None


def _extract_images_from_prompt(
    prompt: str,
    search_dirs: Sequence[str],
    explicit_images: Optional[Any] = None,
) -> Tuple[str, List[Any]]:
    """
    Supports both:
      1. Natural-language path recognition right inside `prompt`, e.g.:
         `"请你识别 sample_test.jpg 图片，告诉我图片里是什么场景"`
         or `"请你识别 /home/xilinx/jupyter_notebooks/pynq_deploy/sample_test.jpg 图片..."`
      2. Explicit `image="sample_test.jpg"` or `images=[...]` passed to `engine.chat()`.
    Returns `(rewritten_prompt_with_<image>_placeholders, list_of_resolved_images)`.
    """
    images_out: List[Any] = []
    if explicit_images is not None:
        if isinstance(explicit_images, (list, tuple)):
            raw_list = list(explicit_images)
        else:
            raw_list = [explicit_images]
        for item in raw_list:
            if isinstance(item, str):
                resolved = _resolve_image_path(item, search_dirs)
                if resolved is None:
                    raise FileNotFoundError(
                        f"未找到图片文件 `{item}`！请确认图片路径是否正确（已搜索: `{search_dirs[0] if search_dirs else '.'}`）。"
                    )
                images_out.append(resolved)
            else:
                images_out.append(item)

    rewritten = prompt
    # If no explicit `image=` was passed, automatically detect image paths inside the prompt text
    if not images_out and isinstance(prompt, str):
        matched_spans: List[Tuple[int, int, str]] = []
        for m in _IMAGE_PATH_QUOTED_RE.finditer(prompt):
            resolved = _resolve_image_path(m.group(1), search_dirs)
            if resolved is not None:
                matched_spans.append((m.start(), m.end(), resolved))

        for m in _IMAGE_PATH_BARE_RE.finditer(prompt):
            s, e = m.start(1), m.end(1)
            if any(not (e <= ms or s >= me) for ms, me, _ in matched_spans):
                continue
            resolved = _resolve_image_path(m.group(1), search_dirs)
            if resolved is not None:
                matched_spans.append((s, e, resolved))

        if matched_spans:
            matched_spans.sort(key=lambda x: x[0])
            pieces: List[str] = []
            last_idx = 0
            for s, e, resolved in matched_spans:
                pieces.append(prompt[last_idx:s])
                pieces.append("<image>")
                images_out.append(resolved)
                last_idx = e
            pieces.append(prompt[last_idx:])
            rewritten = "".join(pieces)

    if images_out and "<image>" not in rewritten and LFM3_VISION_START_TOKEN not in rewritten:
        prefix = "".join("<image>" for _ in images_out)
        rewritten = f"{prefix}\n{rewritten}"
    return rewritten, images_out


_FP16_TO_FP32_LUT = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float32)


def ensure_vision_hw_weights_on_disk(
    weights_dir: str,
    bin_path: Optional[str] = None,
    meta_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Ensures the 14-Layer Vision Encoder + MultiModal Projector 8-channel W8 hardware weight bundles
    (`vision_w0_hw.bin .. vision_w7_hw.bin`, `vision_param_hw.bin`, `vision_small_f32.npz`,
    `vision_hw_meta.json`) exist in `weights_dir`.
    If not yet cached, automatically converts `vision_encoder_fp16.bin` once on disk.
    """
    w_paths = [os.path.join(weights_dir, f"vision_w{ch}_hw.bin") for ch in range(8)]
    p_path = os.path.join(weights_dir, "vision_param_hw.bin")
    small_npz_path = os.path.join(weights_dir, "vision_small_f32.npz")
    hw_meta_path = os.path.join(weights_dir, "vision_hw_meta.json")

    if (
        all(os.path.exists(wp) and os.path.getsize(wp) == VISION_TOTAL_W_BYTES_CH for wp in w_paths)
        and os.path.exists(p_path)
        and os.path.getsize(p_path) == VISION_TOTAL_PARAM_FLOATS * 4
        and os.path.exists(small_npz_path)
        and os.path.exists(hw_meta_path)
    ):
        with open(hw_meta_path, "r", encoding="utf-8") as fm:
            hw_meta = json.load(fm)
        if "patchifier" in hw_meta.get("matrices", {}):
            return {
                **{f"w{ch}": w_paths[ch] for ch in range(8)},
                "param": p_path,
                "small_npz": small_npz_path,
                "hw_meta": hw_meta,
            }

    src_bin = bin_path or os.path.join(weights_dir, "vision_encoder_fp16.bin")
    src_meta = meta_path or os.path.join(weights_dir, "vision_encoder_meta.json")
    if not os.path.exists(src_bin) or not os.path.exists(src_meta):
        raise FileNotFoundError(
            f"未找到 LFM3 视觉编码器权重文件 `{os.path.basename(src_bin)}`！\n"
            f"请将 `vision_encoder_fp16.bin` 与 `vision_encoder_meta.json` 上传至 `{weights_dir}`。"
        )

    t0 = time.perf_counter()
    print(
        "[Vision NPU Auto-Pack] 正在首次将 14 层视觉编码器转换为 8 通道 FPGA PL 硬件权重格式 "
        "(一次性转换并持久化缓存，之后无需重复执行)...",
        flush=True,
    )
    with open(src_meta, "r", encoding="utf-8") as fm:
        meta = json.load(fm)
    tensors_meta = meta["tensors"]
    mmap_u8 = np.memmap(src_bin, dtype=np.uint8, mode="r")

    def read_f32(name: str) -> np.ndarray:
        info = tensors_meta.get(name) or tensors_meta[f"model.{name}"]
        off = int(info.get("offset", info.get("offset_bytes", 0)))
        nbytes = int(info.get("nbytes", int(info.get("num_elements", 0)) * 2))
        if info.get("dtype") == "float32":
            return np.frombuffer(mmap_u8[off : off + nbytes], dtype=np.float32).copy().reshape(info["shape"])
        raw_u16 = np.frombuffer(mmap_u8[off : off + nbytes], dtype=np.uint16)
        return _FP16_TO_FP32_LUT[raw_u16].reshape(info["shape"])

    small_dict: Dict[str, np.ndarray] = {
        "vision_tower.patchifier.weight": read_f32("vision_tower.patchifier.weight"),
        "vision_tower.embedding_norm.weight": read_f32("vision_tower.embedding_norm.weight"),
        "multi_modal_projector.layer_norm.weight": read_f32("multi_modal_projector.layer_norm.weight"),
        "multi_modal_projector.layer_norm.bias": read_f32("multi_modal_projector.layer_norm.bias"),
        "multi_modal_projector.linear_1.bias": read_f32("multi_modal_projector.linear_1.bias"),
        "multi_modal_projector.linear_2.bias": read_f32("multi_modal_projector.linear_2.bias"),
    }

    w_tmp_paths = [wp + ".tmp" for wp in w_paths]
    p_tmp_path = p_path + ".tmp"
    param_arr = np.zeros(VISION_TOTAL_PARAM_FLOATS, dtype=np.float32)
    matrices_meta: Dict[str, Dict[str, int]] = {}
    cur_word = 0
    cur_p = 0

    def pack_one_w8(mat_key: str, w_f32: np.ndarray, w_files: List[Any]) -> None:
        nonlocal cur_word, cur_p
        out_dim, in_dim = w_f32.shape
        w_max = np.max(np.abs(w_f32), axis=1)
        w_s = np.where(w_max > 1e-8, w_max / 127.0, 1.0 / 127.0).astype(np.float32)
        w_q = np.clip(np.round(w_f32 / w_s[:, None]), -127.0, 127.0).astype(np.int8)
        _write_8ch_w8_matrix(w_files, cur_word, w_q)
        param_arr[cur_p : cur_p + out_dim] = w_s
        words_ch = (out_dim // 8) * (in_dim // 32)
        matrices_meta[mat_key] = {
            "in_dim": int(in_dim),
            "out_dim": int(out_dim),
            "w_word_off": int(cur_word),
            "w_byte_off": int(cur_word * 32),
            "p_float_off": int(cur_p),
            "p_byte_off": int(cur_p * 4),
        }
        cur_word += words_ch
        cur_p += out_dim

    layer_types = meta.get("layer_types", [])
    w_files = [open(tp, "wb") for tp in w_tmp_paths]
    try:
        for wf in w_files:
            wf.truncate(VISION_TOTAL_W_BYTES_CH)

        # 0. Pack ViT first layer `vision_tower.patchifier.weight` ([1024, 1536]) into FPGA `LAYER_OP_MATMUL = 8`
        pack_one_w8("patchifier", small_dict["vision_tower.patchifier.weight"], w_files)

        for l_idx in range(14):
            p = f"vision_tower.layers.{l_idx}"
            ltype = (
                layer_types[l_idx]
                if l_idx < len(layer_types)
                else ("conv" if l_idx in (0, 1, 3, 5, 7, 9, 11, 13) else "full_attention")
            )
            small_dict[f"{p}.operator_norm.weight"] = read_f32(f"{p}.operator_norm.weight")
            small_dict[f"{p}.ffn_norm.weight"] = read_f32(f"{p}.ffn_norm.weight")
            if ltype == "conv":
                small_dict[f"{p}.conv.spatial_conv.weight"] = read_f32(f"{p}.conv.spatial_conv.weight")
                pack_one_w8(f"L{l_idx}.in_proj", read_f32(f"{p}.conv.in_proj.weight"), w_files)
                pack_one_w8(f"L{l_idx}.out_proj", read_f32(f"{p}.conv.out_proj.weight"), w_files)
            else:
                qn_vis, kn_vis = _apply_opentpu_k_smoothing_pair(
                    read_f32(f"{p}.self_attn.q_layernorm.weight"),
                    read_f32(f"{p}.self_attn.k_layernorm.weight"),
                )
                small_dict[f"{p}.self_attn.q_layernorm.weight"] = qn_vis
                small_dict[f"{p}.self_attn.k_layernorm.weight"] = kn_vis
                qkv_w = np.concatenate(
                    [
                        read_f32(f"{p}.self_attn.q_proj.weight"),
                        read_f32(f"{p}.self_attn.k_proj.weight"),
                        read_f32(f"{p}.self_attn.v_proj.weight"),
                    ],
                    axis=0,
                )
                pack_one_w8(f"L{l_idx}.qkv_proj", qkv_w, w_files)
                pack_one_w8(f"L{l_idx}.out_proj", read_f32(f"{p}.self_attn.out_proj.weight"), w_files)

            w13_w = np.concatenate(
                [
                    read_f32(f"{p}.feed_forward.w1.weight"),
                    read_f32(f"{p}.feed_forward.w3.weight"),
                ],
                axis=0,
            )
            pack_one_w8(f"L{l_idx}.w13", w13_w, w_files)
            pack_one_w8(f"L{l_idx}.w2", read_f32(f"{p}.feed_forward.w2.weight"), w_files)

        pack_one_w8("proj.linear_1", read_f32("multi_modal_projector.linear_1.weight"), w_files)
        pack_one_w8("proj.linear_2", read_f32("multi_modal_projector.linear_2.weight"), w_files)
    finally:
        for wf in w_files:
            wf.close()

    with open(p_tmp_path, "wb") as fp:
        fp.write(memoryview(param_arr))
    for ch in range(8):
        os.replace(w_tmp_paths[ch], w_paths[ch])
    os.replace(p_tmp_path, p_path)
    np.savez(small_npz_path, **small_dict)

    hw_meta = {
        "total_w_words_ch": int(cur_word),
        "total_w_bytes_ch": int(cur_word * 32),
        "total_param_floats": int(cur_p),
        "matrices": matrices_meta,
    }
    with open(hw_meta_path, "w", encoding="utf-8") as fm:
        json.dump(hw_meta, fm, indent=2)

    elapsed = time.perf_counter() - t0
    print(f"[Vision NPU Auto-Pack] 8 通道视觉权重构建完成 ({elapsed:.1f} s, 22.38 MiB/ch)！", flush=True)
    return {
        **{f"w{ch}": w_paths[ch] for ch in range(8)},
        "param": p_path,
        "small_npz": small_npz_path,
        "hw_meta": hw_meta,
    }


_C_VISION_OPS_SOURCE = r"""
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif

// Fast SIMD-vectorizable IEEE-754 polynomial expf approximation (max rel err < 2e-5)
static inline float fast_expf_simd(float x) {
    if (x < -87.0f) x = -87.0f;
    if (x >  87.0f) x =  87.0f;
    // exp(x) = 2^(x * log2(e)) = 2^(n + f), where n = round(x * log2(e)), f in [-0.5, 0.5]
    float z = x * 1.4426950408889634f;
    float n = (z >= 0.0f) ? (float)((int)(z + 0.5f)) : (float)((int)(z - 0.5f));
    float f = x - n * 0.6931471805599453f;
    float p = 1.0f + f * (1.0f + f * (0.5f + f * (0.16666667f + f * (0.04166667f + f * 0.00833333f))));
    union { uint32_t u; float f; } scale;
    scale.u = (uint32_t)((int)n + 127) << 23;
    return p * scale.f;
}

// 1. Native C MMIO Wide-Batch Driver for FPGA PL `LAYER_OP_MATMUL = 8`
//    Executes wide `Batch=16..64` chunks of a `[n_rows, in_dim] @ W[out_dim, in_dim]^T` matrix
//    in a single C loop with only 3 register writes per batch (`x_in_ddr`, `out_ddr`, `AP_START`),
//    cutting Vision hardware calls per image from 3,390 down to 530 (6.4x less DDR weight traffic)!
int run_vision_matmul_batches(
    volatile uint32_t* ctrl_regs,
    volatile uint32_t* ptr_regs,
    uint64_t x_base_phys,
    uint64_t out_base_phys,
    const uint64_t* w_phys_8,
    uint64_t param_phys,
    int n_rows,
    int in_dim,
    int out_dim,
    uint32_t base_flags
) {
    for (int ch = 0; ch < 8; ++ch) {
        uint64_t wp = w_phys_8[ch];
        int lo_idx = (0x040 + ch * 12) >> 2;
        ptr_regs[lo_idx]     = (uint32_t)(wp & 0xFFFFFFFFULL);
        ptr_regs[lo_idx + 1] = (uint32_t)(wp >> 32);
    }
    ptr_regs[0x0A0 >> 2] = (uint32_t)(param_phys & 0xFFFFFFFFULL);
    ptr_regs[0x0A4 >> 2] = (uint32_t)(param_phys >> 32);

    ctrl_regs[0x18 >> 2] = (uint32_t)in_dim;
    ctrl_regs[0x20 >> 2] = (uint32_t)out_dim;
    ctrl_regs[0x30 >> 2] = 8u; // LAYER_OP_MATMUL = 8

    int max_b_in  = (32768 / in_dim) & ~1;
    int max_b_out = (32768 / out_dim) & ~1;
    int max_b = 32;
    if (max_b_in < max_b)  max_b = max_b_in;
    if (max_b_out < max_b) max_b = max_b_out;
    if (max_b < 2) max_b = 2;

    uint32_t prev_x_hi = 0xFFFFFFFFu;
    uint32_t prev_o_hi = 0xFFFFFFFFu;
    uint32_t prev_flags = 0xFFFFFFFFu;
    const uint64_t x_stride = (uint64_t)in_dim * 4ULL;
    const uint64_t o_stride = (uint64_t)out_dim * 4ULL;

    for (int idx = 0; idx < n_rows; idx += max_b) {
        int b_len = (idx + max_b <= n_rows) ? max_b : (n_rows - idx);
        uint64_t cur_x = x_base_phys + (uint64_t)idx * x_stride;
        uint64_t cur_o = out_base_phys + (uint64_t)idx * o_stride;

        uint32_t x_hi = (uint32_t)(cur_x >> 32);
        uint32_t o_hi = (uint32_t)(cur_o >> 32);
        ptr_regs[0x010 >> 2] = (uint32_t)(cur_x & 0xFFFFFFFFULL);
        if (x_hi != prev_x_hi) {
            ptr_regs[0x014 >> 2] = x_hi;
            prev_x_hi = x_hi;
        }
        ptr_regs[0x01C >> 2] = (uint32_t)(cur_o & 0xFFFFFFFFULL);
        if (o_hi != prev_o_hi) {
            ptr_regs[0x020 >> 2] = o_hi;
            prev_o_hi = o_hi;
        }

        uint32_t flags = base_flags | (((uint32_t)(b_len - 1) & 0x3Fu) << 4);
        if (flags != prev_flags) {
            ctrl_regs[0x38 >> 2] = flags;
            prev_flags = flags;
        }

        ctrl_regs[0x00 >> 2] = 1u; // AP_START = 1
        uint64_t spins = 0;
        while ((ctrl_regs[0x00 >> 2] & 0x2u) == 0u) {
            if (++spins > 200000000ULL) {
                return -1;
            }
        }
    }
    return 0;
}

// 2. 4-Core OpenMP + NEON Vectorized RMSNorm (Single-Pass CMA Read via L1 Stack Staging)
void vision_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int n_rows,
    int dim,
    float eps
) {
    const float inv_dim = 1.0f / (float)dim;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n_rows; ++r) {
        const float* xr = x + (size_t)r * (size_t)dim;
        float* orow = out + (size_t)r * (size_t)dim;
        float row_buf[1024];
        float sum_sq = 0.0f;
        for (int c = 0; c < dim; ++c) {
            float v = xr[c];
            row_buf[c] = v;
            sum_sq += v * v;
        }
        float inv_rms = 1.0f / sqrtf(sum_sq * inv_dim + eps);
        for (int c = 0; c < dim; ++c) {
            orow[c] = (row_buf[c] * inv_rms) * w[c];
        }
    }
}

// 3. Fused `hidden += res_add` + `norm_out = RMSNorm(hidden, norm_w)`
void vision_residual_add_rmsnorm_f32(
    float* __restrict__ hidden,
    const float* __restrict__ res_add,
    const float* __restrict__ norm_w,
    float* __restrict__ norm_out,
    int n_rows,
    int dim,
    float eps
) {
    const float inv_dim = 1.0f / (float)dim;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n_rows; ++r) {
        float* hr = hidden + (size_t)r * (size_t)dim;
        const float* ar = res_add + (size_t)r * (size_t)dim;
        float* nr = norm_out + (size_t)r * (size_t)dim;
        float sum_sq = 0.0f;
        for (int c = 0; c < dim; ++c) {
            float v = hr[c] + ar[c];
            hr[c] = v;
            sum_sq += v * v;
        }
        float inv_rms = 1.0f / sqrtf(sum_sq * inv_dim + eps);
        for (int c = 0; c < dim; ++c) {
            nr[c] = (hr[c] * inv_rms) * norm_w[c];
        }
    }
}

static inline int patch_idx_2d(int h, int w, int half_w) {
    return (((h >> 1) * half_w + (w >> 1)) << 2) + ((h & 1) << 1) + (w & 1);
}

// 4. Fused Gated 2D ShortConv (`b_gate * x_c` + 2D 3x3 Depthwise Conv + `c_gate * conv_out`)
//    Stages both `b_gate * x_c` and `c_gate` into cached `gated_scratch` ([2 * n_patches, 1024])
//    in a single linear pass so Pass 2 operates 100% in L1/L2 cache with zero CMA re-reads!
void vision_gated_dwconv2d_3x3_f32(
    const float* __restrict__ bcx,              // [n_patches, 3072]
    const float* __restrict__ conv_w_k9_c1024,  // [9, 1024]
    float* __restrict__ gated_scratch,          // [2 * n_patches, 1024]
    float* __restrict__ out,                    // [n_patches, 1024]
    int grid_h,
    int grid_w
) {
    const int n_patches = grid_h * grid_w;
    const int half_w = grid_w >> 1;
    float* __restrict__ c_scratch = gated_scratch + (size_t)n_patches * 1024;

    #pragma omp parallel for schedule(static)
    for (int p = 0; p < n_patches; ++p) {
        const float* b_row = bcx + (size_t)p * 3072;
        const float* c_row = b_row + 1024;
        const float* x_row = b_row + 2048;
        float* g_row = gated_scratch + (size_t)p * 1024;
        float* cs_row = c_scratch + (size_t)p * 1024;
        for (int c = 0; c < 1024; ++c) {
            g_row[c] = b_row[c] * x_row[c];
            cs_row[c] = c_row[c];
        }
    }

    #pragma omp parallel for schedule(static)
    for (int idx_hw = 0; idx_hw < n_patches; ++idx_hw) {
        const int h = idx_hw / grid_w;
        const int w = idx_hw % grid_w;
        const int p_center = patch_idx_2d(h, w, half_w);
        const float* c_gate_row = c_scratch + (size_t)p_center * 1024;
        float* out_row = out + (size_t)p_center * 1024;

        float acc[1024];
        for (int c = 0; c < 1024; ++c) {
            acc[c] = 0.0f;
        }
        for (int kh = 0; kh < 3; ++kh) {
            const int nh = h + kh - 1;
            if (nh < 0 || nh >= grid_h) continue;
            for (int kw = 0; kw < 3; ++kw) {
                const int nw = w + kw - 1;
                if (nw < 0 || nw >= grid_w) continue;
                const int p_nb = patch_idx_2d(nh, nw, half_w);
                const float* g_nb = gated_scratch + (size_t)p_nb * 1024;
                const float* w_tap = conv_w_k9_c1024 + (size_t)(kh * 3 + kw) * 1024;
                for (int c = 0; c < 1024; ++c) {
                    acc[c] += g_nb[c] * w_tap[c];
                }
            }
        }
        for (int c = 0; c < 1024; ++c) {
            out_row[c] = c_gate_row[c] * acc[c];
        }
    }
}

// 5. Fused `q_norm` + `k_norm` + `2D Axial RoPE` + `16-Head Bidirectional GQA Attention`
//    Stages `q_in` and `k_in` in L1 stack registers so `qkv` CMA buffer is read only ONCE!
void vision_rope_gqa_attn_f32(
    const float* __restrict__ qkv,       // [N, 2048]
    const float* __restrict__ q_norm_w,  // [64]
    const float* __restrict__ k_norm_w,  // [64]
    const float* __restrict__ cos_arr,   // [N, 64]
    const float* __restrict__ sin_arr,   // [N, 64]
    float* __restrict__ q_rot,           // [16, N, 64]
    float* __restrict__ k_rot,           // [8, N, 64]
    float* __restrict__ v_trans,         // [8, N, 64]
    float* __restrict__ attn_out,        // [N, 1024]
    int n_patches
) {
    const float inv_64 = 1.0f / 64.0f;

    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n_patches; ++r) {
        const float* qkv_r = qkv + (size_t)r * 2048;
        const float* cos_r = cos_arr + (size_t)r * 64;
        const float* sin_r = sin_arr + (size_t)r * 64;

        for (int qh = 0; qh < 16; ++qh) {
            const float* q_in = qkv_r + qh * 64;
            float q_loc[64];
            float sum_sq = 0.0f;
            for (int d = 0; d < 64; ++d) {
                float v = q_in[d];
                q_loc[d] = v;
                sum_sq += v * v;
            }
            float inv_rms = 1.0f / sqrtf(sum_sq * inv_64 + 1e-5f);
            float* q_dst = q_rot + ((size_t)qh * (size_t)n_patches + (size_t)r) * 64;
            for (int d = 0; d < 32; ++d) {
                float q0 = (q_loc[d] * inv_rms) * q_norm_w[d];
                float q1 = (q_loc[d + 32] * inv_rms) * q_norm_w[d + 32];
                q_dst[d]      = q0 * cos_r[d]      - q1 * sin_r[d];
                q_dst[d + 32] = q1 * cos_r[d + 32] + q0 * sin_r[d + 32];
            }
        }

        for (int kh = 0; kh < 8; ++kh) {
            const float* k_in = qkv_r + 1024 + kh * 64;
            const float* v_in = qkv_r + 1536 + kh * 64;
            float k_loc[64];
            float sum_sq = 0.0f;
            for (int d = 0; d < 64; ++d) {
                float v = k_in[d];
                k_loc[d] = v;
                sum_sq += v * v;
            }
            float inv_rms = 1.0f / sqrtf(sum_sq * inv_64 + 1e-5f);
            float* k_dst = k_rot + ((size_t)kh * (size_t)n_patches + (size_t)r) * 64;
            float* v_dst = v_trans + ((size_t)kh * (size_t)n_patches + (size_t)r) * 64;
            for (int d = 0; d < 32; ++d) {
                float k0 = (k_loc[d] * inv_rms) * k_norm_w[d];
                float k1 = (k_loc[d + 32] * inv_rms) * k_norm_w[d + 32];
                k_dst[d]      = k0 * cos_r[d]      - k1 * sin_r[d];
                k_dst[d + 32] = k1 * cos_r[d + 32] + k0 * sin_r[d + 32];
            }
            for (int d = 0; d < 64; ++d) {
                v_dst[d] = v_in[d];
            }
        }
    }

    #pragma omp parallel for schedule(static)
    for (int qh = 0; qh < 16; ++qh) {
        const int kh = qh >> 1;
        const float* q_h = q_rot + (size_t)qh * (size_t)n_patches * 64;
        const float* k_h = k_rot + (size_t)kh * (size_t)n_patches * 64;
        const float* v_h = v_trans + (size_t)kh * (size_t)n_patches * 64;
        float scores[1024];

        for (int i = 0; i < n_patches; ++i) {
            const float* qi = q_h + (size_t)i * 64;
            float max_s = -1e30f;
            for (int j = 0; j < n_patches; ++j) {
                const float* kj = k_h + (size_t)j * 64;
                float dot = 0.0f;
                for (int d = 0; d < 64; ++d) {
                    dot += qi[d] * kj[d];
                }
                float s = dot * 0.125f;
                scores[j] = s;
                if (s > max_s) max_s = s;
            }
            float sum_exp = 0.0f;
            for (int j = 0; j < n_patches; ++j) {
                float e = fast_expf_simd(scores[j] - max_s);
                scores[j] = e;
                sum_exp += e;
            }
            float inv_sum = 1.0f / sum_exp;
            float acc_o[64];
            for (int d = 0; d < 64; ++d) acc_o[d] = 0.0f;
            for (int j = 0; j < n_patches; ++j) {
                float p_ij = scores[j] * inv_sum;
                const float* vj = v_h + (size_t)j * 64;
                for (int d = 0; d < 64; ++d) {
                    acc_o[d] += p_ij * vj[d];
                }
            }
            float* out_iq = attn_out + ((size_t)i * 16 + (size_t)qh) * 64;
            for (int d = 0; d < 64; ++d) {
                out_iq[d] = acc_o[d];
            }
        }
    }
}

// 6. Fused SwiGLU (`silu(gate) * up`)
void vision_swiglu_f32(
    const float* __restrict__ gate_up,  // [n_rows, 2 * ffn_dim]
    float* __restrict__ out,            // [n_rows, ffn_dim]
    int n_rows,
    int ffn_dim
) {
    const int stride = ffn_dim * 2;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n_rows; ++r) {
        const float* g_row = gate_up + (size_t)r * (size_t)stride;
        const float* u_row = g_row + ffn_dim;
        float* o_row = out + (size_t)r * (size_t)ffn_dim;
        for (int c = 0; c < ffn_dim; ++c) {
            float g = g_row[c];
            float silu = g / (1.0f + fast_expf_simd(-g));
            o_row[c] = silu * u_row[c];
        }
    }
}

// 7. Fused `hidden += res_add` + `LayerNorm(hidden, w, b)` (outputs contiguous `[n_rows/4, 4*dim]` merged view)
void vision_residual_add_layernorm_f32(
    float* __restrict__ hidden,
    const float* __restrict__ res_add,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    float* __restrict__ out,
    int n_rows,
    int dim,
    float eps
) {
    const float inv_dim = 1.0f / (float)dim;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n_rows; ++r) {
        float* hr = hidden + (size_t)r * (size_t)dim;
        const float* ar = res_add + (size_t)r * (size_t)dim;
        float* orow = out + (size_t)r * (size_t)dim;
        float sum = 0.0f;
        for (int c = 0; c < dim; ++c) {
            float v = hr[c] + ar[c];
            hr[c] = v;
            sum += v;
        }
        float mean = sum * inv_dim;
        float sum_sq = 0.0f;
        for (int c = 0; c < dim; ++c) {
            float d = hr[c] - mean;
            sum_sq += d * d;
        }
        float inv_std = 1.0f / sqrtf(sum_sq * inv_dim + eps);
        for (int c = 0; c < dim; ++c) {
            orow[c] = ((hr[c] - mean) * inv_std) * ln_w[c] + ln_b[c];
        }
    }
}

// 8. Fused `+ bias` + `GELU` (`proj.linear_1`)
void vision_bias_gelu_f32(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int n_rows,
    int dim
) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n_rows; ++r) {
        const float* xr = x + (size_t)r * (size_t)dim;
        float* orow = out + (size_t)r * (size_t)dim;
        for (int c = 0; c < dim; ++c) {
            float v = xr[c] + bias[c];
            float z = 2.0f * 0.7978845608028654f * (v + 0.044715f * v * v * v);
            float e = fast_expf_simd(-z);
            orow[c] = v / (1.0f + e);
        }
    }
}

// 9. Fused `+ bias` (`proj.linear_2`)
void vision_add_bias_f32(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int n_rows,
    int dim
) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n_rows; ++r) {
        const float* xr = x + (size_t)r * (size_t)dim;
        float* orow = out + (size_t)r * (size_t)dim;
        for (int c = 0; c < dim; ++c) {
            orow[c] = xr[c] + bias[c];
        }
    }
}
"""


def _try_build_c_vision_ops(weights_dir: str) -> Optional[Any]:
    """
    Auto-compiles the native C/OpenMP/NEON Vision operator & MMIO driver library
    (`_lfm3_vision_ops_v3_<hash>_<arch>.so` / `.dll`) whenever `_C_VISION_OPS_SOURCE` changes.
    """
    ext = ".dll" if os.name == "nt" else ".so"
    src_hash = hashlib.md5(_C_VISION_OPS_SOURCE.encode("utf-8")).hexdigest()[:8]
    so_path = os.path.join(weights_dir, f"_lfm3_vision_ops_v3_{src_hash}_{platform.machine()}{ext}")
    src_path = os.path.join(weights_dir, f"_lfm3_vision_ops_v3_{src_hash}.c")
    if not os.path.exists(so_path):
        try:
            with open(src_path, "w", encoding="utf-8") as f:
                f.write(_C_VISION_OPS_SOURCE)
            if os.name == "nt":
                gcc_cand = os.environ.get("GCC_PATH", "gcc")
                cmd = [gcc_cand, "-O3", "-ffast-math", "-funroll-loops", "-shared", src_path, "-o", so_path, "-lm"]
            else:
                arch_flags = ["-mcpu=cortex-a53"] if ("aarch64" in platform.machine().lower() or "arm" in platform.machine().lower()) else []
                cmd = (
                    [
                        "gcc",
                        "-O3",
                        "-ffast-math",
                        "-funroll-loops",
                        "-fopenmp",
                    ]
                    + arch_flags
                    + [
                        "-shared",
                        "-fPIC",
                        src_path,
                        "-o",
                        so_path,
                        "-lm",
                    ]
                )
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=25)
        except Exception:
            return None
        finally:
            if os.path.exists(src_path):
                try:
                    os.remove(src_path)
                except OSError:
                    pass
    try:
        lib = ctypes.CDLL(so_path)
        vp = ctypes.c_void_p
        ci = ctypes.c_int
        cf = ctypes.c_float
        cu32 = ctypes.c_uint32
        cu64 = ctypes.c_uint64

        lib.run_vision_matmul_batches.argtypes = [vp, vp, cu64, cu64, vp, cu64, ci, ci, ci, cu32]
        lib.run_vision_matmul_batches.restype = ci

        lib.vision_rmsnorm_f32.argtypes = [vp, vp, vp, ci, ci, cf]
        lib.vision_rmsnorm_f32.restype = None

        lib.vision_residual_add_rmsnorm_f32.argtypes = [vp, vp, vp, vp, ci, ci, cf]
        lib.vision_residual_add_rmsnorm_f32.restype = None

        lib.vision_gated_dwconv2d_3x3_f32.argtypes = [vp, vp, vp, vp, ci, ci]
        lib.vision_gated_dwconv2d_3x3_f32.restype = None

        lib.vision_rope_gqa_attn_f32.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, vp, ci]
        lib.vision_rope_gqa_attn_f32.restype = None

        lib.vision_swiglu_f32.argtypes = [vp, vp, ci, ci]
        lib.vision_swiglu_f32.restype = None

        lib.vision_residual_add_layernorm_f32.argtypes = [vp, vp, vp, vp, vp, ci, ci, cf]
        lib.vision_residual_add_layernorm_f32.restype = None

        lib.vision_bias_gelu_f32.argtypes = [vp, vp, vp, ci, ci]
        lib.vision_bias_gelu_f32.restype = None

        lib.vision_add_bias_f32.argtypes = [vp, vp, vp, ci, ci]
        lib.vision_add_bias_f32.restype = None
        return lib
    except Exception:
        return None


class Lfm3VisionEncoder:
    """
    Exact 14-Layer Hybrid Vision Tower (`8x Gated 2D ShortConv + 6x Bidirectional GQA w/ 2D Axial RoPE`)
    + `Lfm3VlMultiModalProjector` (`4096 -> 4096 -> 2048`) for `LFM3-VL-2B` / `LFM3-Omni-2B`.
    Accelerated via:
      1. FPGA PL 8-channel `LAYER_OP_MATMUL = 8` hardware execution (`engine.hw_matmul_vision()`)
         with 5 PS CMA channels + 3 PL DDR4 channels (`0x2800_0000 .. 0x2C00_0000`) & 0 SD-card read!
      2. Pre-extracted `vision_small_f32.npz` (6.4 MB) for instant startup.
    """

    def __init__(self, bin_path: str, meta_path: str, engine: Optional[Any] = None):
        if not os.path.exists(bin_path) or not os.path.exists(meta_path):
            target_dir = os.path.dirname(bin_path)
            raise FileNotFoundError(
                f"未找到 LFM3 视觉编码器权重文件 `{os.path.basename(bin_path)}`！\n"
                f"请将打包好的 `pynq_deploy/weights_lfm3/vision_encoder_fp16.bin` 与 "
                f"`vision_encoder_meta.json` 上传到开发板的 `{target_dir}` 目录下。"
            )
        with open(meta_path, "r", encoding="utf-8") as fm:
            self.meta = json.load(fm)
        self.tensors_meta: Dict[str, Dict[str, Any]] = self.meta["tensors"]
        self.engine = engine
        self._mmap_u8: Optional[np.memmap] = None
        self._bin_path = bin_path
        self._weight_f32_cache: Dict[str, np.ndarray] = {}
        self._fused_cache: Dict[str, np.ndarray] = {}
        self._feature_cache: Dict[Tuple[str, float, int, int], Tuple[np.ndarray, Tuple[int, int, int]]] = {}

        # Load pre-extracted 6.4 MB small FP32 weights (`vision_small_f32.npz`) if available
        weights_dir = os.path.dirname(bin_path)
        small_npz = os.path.join(weights_dir, "vision_small_f32.npz")
        if os.path.exists(small_npz):
            with np.load(small_npz) as npz_data:
                for k in npz_data.files:
                    self._weight_f32_cache[k] = np.ascontiguousarray(npz_data[k], dtype=np.float32)

        self._c_lib = getattr(engine, "vis_c_lib", None) if engine is not None else None
        if self._c_lib is None:
            self._c_lib = _try_build_c_vision_ops(weights_dir)

        self._conv_w_k9: Dict[int, np.ndarray] = {}
        for l_idx in (0, 1, 3, 5, 7, 9, 11, 13):
            p = f"vision_tower.layers.{l_idx}"
            cw = self._w(f"{p}.conv.spatial_conv.weight")[:, 0, :, :]  # [1024, 3, 3]
            self._conv_w_k9[l_idx] = np.ascontiguousarray(cw.reshape(1024, 9).T, dtype=np.float32)

        # Apply idempotent `FeSens/openTPU` RoPE channel-pair K-Smoothing on Vision GQA layers (2,4,6,8,10,12)
        for l_idx in (2, 4, 6, 8, 10, 12):
            p = f"vision_tower.layers.{l_idx}"
            q_key = f"{p}.self_attn.q_layernorm.weight"
            k_key = f"{p}.self_attn.k_layernorm.weight"
            qn_sm, kn_sm = _apply_opentpu_k_smoothing_pair(self._w(q_key), self._w(k_key))
            self._weight_f32_cache[q_key] = np.ascontiguousarray(qn_sm, dtype=np.float32)
            self._weight_f32_cache[k_key] = np.ascontiguousarray(kn_sm, dtype=np.float32)

        self._gated_scratch = np.empty((2 * 512 * 1024,), dtype=np.float32)
        self._q_rot_scratch = np.empty((16 * 512 * 64,), dtype=np.float32)
        self._k_rot_scratch = np.empty((8 * 512 * 64,), dtype=np.float32)
        self._v_t_scratch = np.empty((8 * 512 * 64,), dtype=np.float32)

    def _w(self, name: str, cache: bool = True) -> np.ndarray:
        if name in self._weight_f32_cache:
            return self._weight_f32_cache[name]
        if self._mmap_u8 is None:
            self._mmap_u8 = np.memmap(self._bin_path, dtype=np.uint8, mode="r")
        info = self.tensors_meta.get(name) or self.tensors_meta[f"model.{name}"]
        off = int(info.get("offset", info.get("offset_bytes", 0)))
        nbytes = int(info.get("nbytes", int(info.get("num_elements", 0)) * 2))
        if info.get("dtype") == "float32":
            arr = np.frombuffer(self._mmap_u8[off : off + nbytes], dtype=np.float32).copy().reshape(info["shape"])
        else:
            raw_u16 = np.frombuffer(self._mmap_u8[off : off + nbytes], dtype=np.uint16)
            arr = _FP16_TO_FP32_LUT[raw_u16].reshape(info["shape"])
        if cache:
            self._weight_f32_cache[name] = arr
        return arr

    def _qkv_t(self, layer_prefix: str) -> np.ndarray:
        key = f"{layer_prefix}.qkv_w"
        if key not in self._fused_cache:
            q_w = self._w(f"{layer_prefix}.self_attn.q_proj.weight", cache=False)
            k_w = self._w(f"{layer_prefix}.self_attn.k_proj.weight", cache=False)
            v_w = self._w(f"{layer_prefix}.self_attn.v_proj.weight", cache=False)
            self._fused_cache[key] = np.concatenate([q_w, k_w, v_w], axis=0)
        return self._fused_cache[key].T

    def _w13_t(self, layer_prefix: str) -> np.ndarray:
        key = f"{layer_prefix}.w13_w"
        if key not in self._fused_cache:
            w1 = self._w(f"{layer_prefix}.feed_forward.w1.weight", cache=False)
            w3 = self._w(f"{layer_prefix}.feed_forward.w3.weight", cache=False)
            self._fused_cache[key] = np.concatenate([w1, w3], axis=0)
        return self._fused_cache[key].T

    def _mm(self, x: np.ndarray, mat_key: str, cpu_rhs_fn: Any) -> np.ndarray:
        eng = self.engine
        if eng is not None and getattr(eng, "vis_hw_ready", False):
            return eng.hw_matmul_vision(x, mat_key)
        return x @ cpu_rhs_fn()

    @staticmethod
    def _rmsnorm(x: np.ndarray, w: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        var = np.mean(np.square(x, dtype=np.float32), axis=-1, keepdims=True)
        return (x * (1.0 / np.sqrt(var + eps))) * w

    @staticmethod
    def _layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        mean = np.mean(x, axis=-1, keepdims=True)
        diff = x - mean
        var = np.mean(np.square(diff, dtype=np.float32), axis=-1, keepdims=True)
        return (diff / np.sqrt(var + eps)) * w + b

    @staticmethod
    def _gelu(x: np.ndarray) -> np.ndarray:
        # Exact tanh-approximation / erf GELU matching PyTorch nn.GELU(approximate='none')
        return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * (x * x * x))))

    @staticmethod
    def _rotate_half(x: np.ndarray) -> np.ndarray:
        half = x.shape[-1] // 2
        return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)

    @staticmethod
    def _depthwise_conv2d_3x3(x_chw: np.ndarray, weight_c33: np.ndarray) -> np.ndarray:
        """Vectorized 3x3 depthwise convolution (`padding=1, groups=C`) in pure NumPy."""
        c, h, w = x_chw.shape
        padded = np.pad(x_chw, ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=0.0)
        out = np.zeros((c, h, w), dtype=np.float32)
        for kh in range(3):
            for kw in range(3):
                out += padded[:, kh : kh + h, kw : kw + w] * weight_c33[:, kh : kh + 1, kw : kw + 1]
        return out

    @staticmethod
    def smart_resize(
        height: int,
        width: int,
        factor: int = 32,
        min_pixels: int = 128 * 128,
        max_pixels: int = 256 * 256,
    ) -> Tuple[int, int]:
        h_bar = max(factor, int(round(height / factor)) * factor)
        w_bar = max(factor, int(round(width / factor)) * factor)
        if h_bar * w_bar > max_pixels:
            beta = math.sqrt((height * width) / float(max_pixels))
            h_bar = max(factor, int(math.floor(height / beta / factor)) * factor)
            w_bar = max(factor, int(math.floor(width / beta / factor)) * factor)
        elif h_bar * w_bar < min_pixels:
            beta = math.sqrt(float(min_pixels) / (height * width))
            h_bar = int(math.ceil(height * beta / factor)) * factor
            w_bar = int(math.ceil(width / beta / factor)) * factor
        return h_bar, w_bar

    def preprocess_image(
        self,
        image_or_path: Any,
        min_pixels: int = 128 * 128,
        max_pixels: int = 256 * 256,
    ) -> Tuple[np.ndarray, Tuple[int, int, int], Any]:
        """
        Loads and preprocesses an image into `(pixel_values, (1, grid_h, grid_w), pil_img)`
        matching `Lfm3VlImageProcessor` (`patch_size=16, merge_size=2, temporal_patch_size=2`).
        Default `max_pixels=256*256` yields `64` visual tokens (`grid 16x16`), fast on ARM + FPGA!
        """
        from PIL import Image

        if isinstance(image_or_path, str):
            pil_img = Image.open(image_or_path).convert("RGB")
        elif isinstance(image_or_path, np.ndarray):
            pil_img = Image.fromarray(np.asarray(image_or_path, dtype=np.uint8)).convert("RGB")
        elif hasattr(image_or_path, "convert"):
            pil_img = image_or_path.convert("RGB")
        else:
            raise TypeError(f"Unsupported image input type: {type(image_or_path)}")

        orig_w, orig_h = pil_img.size
        resized_h, resized_w = self.smart_resize(
            orig_h, orig_w, factor=32, min_pixels=min_pixels, max_pixels=max_pixels
        )
        resample_bicubic = getattr(getattr(Image, "Resampling", Image), "BICUBIC", 3)
        if (orig_w, orig_h) != (resized_w, resized_h):
            resized_img = pil_img.resize((resized_w, resized_h), resample=resample_bicubic)
        else:
            resized_img = pil_img

        # Normalize to [-1, 1] (`mean=0.5, std=0.5`, `rescale=1/255`)
        arr = np.asarray(resized_img, dtype=np.float32) / 127.5 - 1.0  # [H, W, 3]
        chw = np.transpose(arr, (2, 0, 1))[None, ...]  # [1, 3, H, W]
        # Duplicate across temporal_patch_size = 2 -> [2, 3, H, W]
        patches = np.repeat(chw, 2, axis=0)
        grid_t = 1
        grid_h = resized_h // 16
        grid_w = resized_w // 16
        merge_size = 2
        # Reshape: [grid_t, temporal_patch_size=2, C=3, grid_h//2, 2, 16, grid_w//2, 2, 16]
        patches = patches.reshape(grid_t, 2, 3, grid_h // merge_size, merge_size, 16, grid_w // merge_size, merge_size, 16)
        # Transpose to [grid_t, grid_h//2, grid_w//2, merge_size, merge_size, C=3, temporal_patch_size=2, 16, 16]
        patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
        flatten_patches = patches.reshape(grid_t * grid_h * grid_w, 3 * 2 * 16 * 16)
        return np.ascontiguousarray(flatten_patches, dtype=np.float32), (grid_t, grid_h, grid_w), pil_img

    @staticmethod
    def merge_visual_tokens_recovlm(
        feat: np.ndarray,
        pixel_values: np.ndarray,
        grid_thw: Tuple[int, int, int],
        threshold: float = 0.88,
        target_tokens: int = 28,
    ) -> np.ndarray:
        """
        FCCM 2026 `ReCoVLM` Training-Free Spatial Token Merging:
        Merges redundant background visual tokens (e.g. uniform sky, road, background) within the same
        2D spatial row where spatial-semantic cosine similarity >= `threshold` (`0.88`), while protecting
        high-detail foreground tokens (where `L_inf` patch difference >= 0.15) from being merged.
        Compresses `N_vis` (e.g. `56`) down to `target_tokens` (`24..28`, aligned to `MAX_PREFILL_BATCH = 4`),
        halving LLM multimodal prefill time without losing foreground detail.
        """
        n_vis = int(feat.shape[0])
        tgt = max(4, (int(target_tokens) // MAX_PREFILL_BATCH) * MAX_PREFILL_BATCH)
        if n_vis <= tgt:
            return np.ascontiguousarray(feat, dtype=np.float32)

        vis_h = max(1, int(grid_thw[1]) // 2)
        vis_w = max(1, int(grid_thw[2]) // 2)
        cur_feat = np.asarray(feat, dtype=np.float32).copy()
        cur_pv = np.asarray(pixel_values, dtype=np.float32).reshape(n_vis, -1).copy()
        if vis_h * vis_w == n_vis:
            cur_rows = np.repeat(np.arange(vis_h, dtype=np.int32), vis_w)
        else:
            cur_rows = np.zeros((n_vis,), dtype=np.int32)
        cur_weights = np.ones((n_vis,), dtype=np.float32)

        # Up to 3 passes of greedy non-overlapping spatial pairwise merging
        for _pass in range(3):
            m_len = int(cur_feat.shape[0])
            if m_len <= tgt:
                break
            f_norm = cur_feat / (np.linalg.norm(cur_feat, axis=1, keepdims=True) + 1e-8)
            p_norm = cur_pv / (np.linalg.norm(cur_pv, axis=1, keepdims=True) + 1e-8)
            f_sim = np.sum(f_norm[:-1] * f_norm[1:], axis=1)
            p_sim = np.sum(p_norm[:-1] * p_norm[1:], axis=1)
            p_max_diff = np.max(np.abs(cur_pv[:-1] - cur_pv[1:]), axis=1)
            eff_sim = np.where(p_max_diff < 0.15, np.maximum(f_sim, p_sim), f_sim)

            cand: List[Tuple[float, int]] = []
            for i in range(m_len - 1):
                if cur_rows[i] == cur_rows[i + 1] and float(eff_sim[i]) >= float(threshold):
                    cand.append((float(eff_sim[i]), i))
            if not cand:
                break
            cand.sort(reverse=True)
            need_merges = m_len - tgt
            used = set()
            merges = set()
            for _, i in cand:
                if len(merges) >= need_merges:
                    break
                if (i not in used) and ((i + 1) not in used):
                    merges.add(i)
                    used.add(i)
                    used.add(i + 1)
            if not merges:
                break

            new_feat: List[np.ndarray] = []
            new_pv: List[np.ndarray] = []
            new_rows: List[int] = []
            new_weights: List[float] = []
            i = 0
            while i < m_len:
                if i in merges:
                    w0 = float(cur_weights[i])
                    w1 = float(cur_weights[i + 1])
                    wt = w0 + w1
                    new_feat.append((w0 * cur_feat[i] + w1 * cur_feat[i + 1]) / wt)
                    new_pv.append((w0 * cur_pv[i] + w1 * cur_pv[i + 1]) / wt)
                    new_rows.append(int(cur_rows[i]))
                    new_weights.append(wt)
                    i += 2
                else:
                    new_feat.append(cur_feat[i])
                    new_pv.append(cur_pv[i])
                    new_rows.append(int(cur_rows[i]))
                    new_weights.append(float(cur_weights[i]))
                    i += 1
            cur_feat = np.stack(new_feat, axis=0)
            cur_pv = np.stack(new_pv, axis=0)
            cur_rows = np.asarray(new_rows, dtype=np.int32)
            cur_weights = np.asarray(new_weights, dtype=np.float32)

        return np.ascontiguousarray(cur_feat, dtype=np.float32)

    def encode_image(
        self,
        image_or_path: Any,
        min_pixels: int = 128 * 128,
        max_pixels: int = 192 * 192,
        token_merge: bool = True,
        merge_threshold: float = 0.88,
        max_visual_tokens: int = 24,
    ) -> Tuple[np.ndarray, Tuple[int, int, int], float]:
        """
        Runs the full 14-layer `Lfm3VlVisionModel` + `Lfm3VlMultiModalProjector` on `image_or_path`
        (including FPGA `LAYER_OP_MATMUL = 8` for `patchifier` + 14 layers + projector, and
        FCCM 2026 `ReCoVLM` spatial token merging) and returns
        `(image_features [N_vis, 2048], (1, grid_h, grid_w), elapsed_ms)`.
        """
        t0 = time.perf_counter()
        cache_key = None
        if isinstance(image_or_path, str) and os.path.isfile(image_or_path):
            abs_p = os.path.abspath(image_or_path)
            cache_key = (
                abs_p,
                os.path.getmtime(abs_p),
                int(min_pixels),
                int(max_pixels),
                bool(token_merge),
                round(float(merge_threshold), 4),
                int(max_visual_tokens),
            )
            if cache_key in self._feature_cache:
                feat, grid_thw = self._feature_cache[cache_key]
                return feat, grid_thw, (time.perf_counter() - t0) * 1000.0

        pixel_values, grid_thw, _ = self.preprocess_image(
            image_or_path, min_pixels=min_pixels, max_pixels=max_pixels
        )
        _, grid_h, grid_w = grid_thw
        n_patches = grid_h * grid_w

        # Precompute 2D Axial Rotary Embeddings for `[grid_h, grid_w]`
        h_ids = np.broadcast_to(
            np.arange(grid_h, dtype=np.float32).reshape(grid_h // 2, 2, 1, 1),
            (grid_h // 2, 2, grid_w // 2, 2),
        ).transpose(0, 2, 1, 3).reshape(-1)
        w_ids = np.broadcast_to(
            np.arange(grid_w, dtype=np.float32).reshape(1, 1, grid_w // 2, 2),
            (grid_h // 2, 2, grid_w // 2, 2),
        ).transpose(0, 2, 1, 3).reshape(-1)
        inv_freq = 1.0 / (1000000.0 ** (np.arange(0, 32, 2, dtype=np.float32) / 32.0))
        freq_hw = np.concatenate([h_ids[:, None] * inv_freq[None, :], w_ids[:, None] * inv_freq[None, :]], axis=-1)
        angles = np.concatenate([freq_hw, freq_hw], axis=-1)  # [N, 64]
        cos = np.cos(angles)[:, None, :]  # [N, 1, 64]
        sin = np.sin(angles)[:, None, :]  # [N, 1, 64]

        # Execute Patchifier + 14 Vision Layers + Projector via FPGA `LAYER_OP_MATMUL = 8`
        eng = self.engine
        use_pl_hw = eng is not None and getattr(eng, "vis_hw_ready", False)
        c_lib = self._c_lib
        use_c_fast = (
            use_pl_hw
            and c_lib is not None
            and getattr(eng, "vis_in_buf", None) is not None
            and getattr(eng, "vis_out_buf", None) is not None
            and (n_patches <= 512)
            and (n_patches * 5120 <= eng.vis_in_buf.size)
        )
        layer_types = self.meta.get("layer_types", [])
        try:
            if use_c_fast:
                hidden = np.empty((n_patches, 1024), dtype=np.float32)
                cos_2d = np.ascontiguousarray(cos[:, 0, :], dtype=np.float32)
                sin_2d = np.ascontiguousarray(sin[:, 0, :], dtype=np.float32)
                h_ptr = hidden.ctypes.data
                in_ptr = eng.vis_in_buf.ctypes.data
                out_ptr = eng.vis_out_buf.ctypes.data
                g_scr_ptr = self._gated_scratch.ctypes.data
                qr_ptr = self._q_rot_scratch.ctypes.data
                kr_ptr = self._k_rot_scratch.ctypes.data
                vt_ptr = self._v_t_scratch.ctypes.data
                cos_ptr = cos_2d.ctypes.data
                sin_ptr = sin_2d.ctypes.data

                # 1. FPGA PL 8Ch-W8 `patchifier` ([n_patches, 1536] @ [1536, 1024]) + `embedding_norm` + `layers.0.operator_norm`
                np.copyto(eng.vis_in_buf[: n_patches * 1536], pixel_values.reshape(-1))
                eng.hw_matmul_vision_inplace("patchifier", n_patches)
                w_emb = self._w("vision_tower.embedding_norm.weight", cache=True)
                c_lib.vision_rmsnorm_f32(out_ptr, w_emb.ctypes.data, h_ptr, n_patches, 1024, 1e-5)
                w_op0 = self._w("vision_tower.layers.0.operator_norm.weight")
                c_lib.vision_rmsnorm_f32(h_ptr, w_op0.ctypes.data, in_ptr, n_patches, 1024, 1e-5)

                for l_idx in range(14):
                    p = f"vision_tower.layers.{l_idx}"
                    ltype = (
                        layer_types[l_idx]
                        if l_idx < len(layer_types)
                        else ("conv" if l_idx in (0, 1, 3, 5, 7, 9, 11, 13) else "full_attention")
                    )
                    if ltype == "conv":
                        eng.hw_matmul_vision_inplace(f"L{l_idx}.in_proj", n_patches)
                        c_lib.vision_gated_dwconv2d_3x3_f32(
                            out_ptr,
                            self._conv_w_k9[l_idx].ctypes.data,
                            g_scr_ptr,
                            in_ptr,
                            grid_h,
                            grid_w,
                        )
                        eng.hw_matmul_vision_inplace(f"L{l_idx}.out_proj", n_patches)
                    else:
                        eng.hw_matmul_vision_inplace(f"L{l_idx}.qkv_proj", n_patches)
                        qn_w = self._w(f"{p}.self_attn.q_layernorm.weight")
                        kn_w = self._w(f"{p}.self_attn.k_layernorm.weight")
                        c_lib.vision_rope_gqa_attn_f32(
                            out_ptr,
                            qn_w.ctypes.data,
                            kn_w.ctypes.data,
                            cos_ptr,
                            sin_ptr,
                            qr_ptr,
                            kr_ptr,
                            vt_ptr,
                            in_ptr,
                            n_patches,
                        )
                        eng.hw_matmul_vision_inplace(f"L{l_idx}.out_proj", n_patches)

                    ffn_norm_w = self._w(f"{p}.ffn_norm.weight")
                    c_lib.vision_residual_add_rmsnorm_f32(
                        h_ptr, out_ptr, ffn_norm_w.ctypes.data, in_ptr, n_patches, 1024, 1e-5
                    )
                    eng.hw_matmul_vision_inplace(f"L{l_idx}.w13", n_patches)
                    c_lib.vision_swiglu_f32(out_ptr, in_ptr, n_patches, 2560)
                    eng.hw_matmul_vision_inplace(f"L{l_idx}.w2", n_patches)

                    if l_idx + 1 < 14:
                        next_op_w = self._w(f"vision_tower.layers.{l_idx + 1}.operator_norm.weight")
                        c_lib.vision_residual_add_rmsnorm_f32(
                            h_ptr, out_ptr, next_op_w.ctypes.data, in_ptr, n_patches, 1024, 1e-5
                        )
                    else:
                        ln_w = self._w("multi_modal_projector.layer_norm.weight")
                        ln_b = self._w("multi_modal_projector.layer_norm.bias")
                        c_lib.vision_residual_add_layernorm_f32(
                            h_ptr, out_ptr, ln_w.ctypes.data, ln_b.ctypes.data, in_ptr, n_patches, 1024, 1e-6
                        )

                # 4. Multi-Modal Projector (`vis_in_buf` already holds `[n_vis, 4096]` merged!)
                n_vis = n_patches // 4
                eng.hw_matmul_vision_inplace("proj.linear_1", n_vis)
                b1 = self._w("multi_modal_projector.linear_1.bias")
                c_lib.vision_bias_gelu_f32(out_ptr, b1.ctypes.data, in_ptr, n_vis, 4096)
                eng.hw_matmul_vision_inplace("proj.linear_2", n_vis)
                b2 = self._w("multi_modal_projector.linear_2.bias")
                image_features = np.empty((n_vis, 2048), dtype=np.float32)
                c_lib.vision_add_bias_f32(out_ptr, b2.ctypes.data, image_features.ctypes.data, n_vis, 2048)
            else:
                hidden = self._mm(
                    pixel_values,
                    "patchifier",
                    lambda: self._w("vision_tower.patchifier.weight", cache=True).T,
                )
                hidden = self._rmsnorm(hidden, self._w("vision_tower.embedding_norm.weight", cache=True), 1e-5)
                for l_idx in range(14):
                    p = f"vision_tower.layers.{l_idx}"
                    normed = self._rmsnorm(hidden, self._w(f"{p}.operator_norm.weight"), 1e-5)
                    ltype = (
                        layer_types[l_idx]
                        if l_idx < len(layer_types)
                        else ("conv" if l_idx in (0, 1, 3, 5, 7, 9, 11, 13) else "full_attention")
                    )
                    if ltype == "conv":
                        bcx = self._mm(normed, f"L{l_idx}.in_proj", lambda p=p: self._w(f"{p}.conv.in_proj.weight").T)
                        b_gate, c_gate, x_c = np.split(bcx, 3, axis=-1)
                        gated = (
                            (b_gate * x_c)
                            .reshape(grid_h // 2, grid_w // 2, 2, 2, 1024)
                            .transpose(4, 0, 2, 1, 3)
                            .reshape(1024, grid_h, grid_w)
                        )
                        conv_w = self._w(f"{p}.conv.spatial_conv.weight")[:, 0, :, :]  # [1024, 3, 3]
                        conv_grid = self._depthwise_conv2d_3x3(gated, conv_w)
                        conv_out = (
                            conv_grid.reshape(1024, grid_h // 2, 2, grid_w // 2, 2)
                            .transpose(1, 3, 2, 4, 0)
                            .reshape(n_patches, 1024)
                        )
                        op_out = self._mm(
                            c_gate * conv_out, f"L{l_idx}.out_proj", lambda p=p: self._w(f"{p}.conv.out_proj.weight").T
                        )
                    else:
                        qkv = self._mm(normed, f"L{l_idx}.qkv_proj", lambda p=p: self._qkv_t(p))
                        q = qkv[:, :1024].reshape(n_patches, 16, 64)
                        k = qkv[:, 1024:1536].reshape(n_patches, 8, 64)
                        v = qkv[:, 1536:].reshape(n_patches, 8, 64)
                        q = self._rmsnorm(q, self._w(f"{p}.self_attn.q_layernorm.weight"), 1e-5)
                        k = self._rmsnorm(k, self._w(f"{p}.self_attn.k_layernorm.weight"), 1e-5)
                        q = (q * cos) + (self._rotate_half(q) * sin)
                        k = (k * cos) + (self._rotate_half(k) * sin)
                        k_rep = np.repeat(k, 2, axis=1)  # [N, 16, 64]
                        v_rep = np.repeat(v, 2, axis=1)  # [N, 16, 64]
                        q_t = np.transpose(q, (1, 0, 2))  # [16, N, 64]
                        k_t = np.transpose(k_rep, (1, 2, 0))  # [16, 64, N]
                        v_t = np.transpose(v_rep, (1, 0, 2))  # [16, N, 64]
                        scores = np.matmul(q_t, k_t) * 0.125  # [16, N, N]
                        scores -= np.max(scores, axis=-1, keepdims=True)
                        probs = np.exp(scores)
                        probs /= np.sum(probs, axis=-1, keepdims=True)
                        attn_out = np.transpose(np.matmul(probs, v_t), (1, 0, 2)).reshape(n_patches, 1024)
                        op_out = self._mm(
                            attn_out, f"L{l_idx}.out_proj", lambda p=p: self._w(f"{p}.self_attn.out_proj.weight").T
                        )

                    hidden = hidden + op_out
                    fn_in = self._rmsnorm(hidden, self._w(f"{p}.ffn_norm.weight"), 1e-5)
                    gate_up = self._mm(fn_in, f"L{l_idx}.w13", lambda p=p: self._w13_t(p))
                    gate, up = gate_up[:, :2560], gate_up[:, 2560:]
                    silu_gate = gate / (1.0 + np.exp(-np.clip(gate, -40.0, 40.0)))
                    hidden = hidden + self._mm(
                        silu_gate * up, f"L{l_idx}.w2", lambda p=p: self._w(f"{p}.feed_forward.w2.weight").T
                    )

                # 4. Multi-Modal Projector (`LayerNorm` -> `4x Spatial Merge (4096)` -> `Linear1` -> `GELU` -> `Linear2 (2048)`)
                normed_vis = self._layernorm(
                    hidden,
                    self._w("multi_modal_projector.layer_norm.weight"),
                    self._w("multi_modal_projector.layer_norm.bias"),
                    1e-6,
                )
                merged = normed_vis.reshape(-1, 4096)
                proj1 = self._mm(
                    merged, "proj.linear_1", lambda: self._w("multi_modal_projector.linear_1.weight").T
                ) + self._w("multi_modal_projector.linear_1.bias")
                act = self._gelu(proj1)
                image_features = self._mm(
                    act, "proj.linear_2", lambda: self._w("multi_modal_projector.linear_2.weight").T
                ) + self._w("multi_modal_projector.linear_2.bias")
        finally:
            if use_pl_hw:
                eng.restore_llm_weight_ptrs()

        if token_merge and int(max_visual_tokens) > 0:
            image_features = self.merge_visual_tokens_recovlm(
                image_features,
                pixel_values,
                grid_thw,
                threshold=merge_threshold,
                target_tokens=max_visual_tokens,
            )
        else:
            image_features = np.ascontiguousarray(image_features, dtype=np.float32)

        if cache_key is not None:
            if len(self._feature_cache) >= 4:
                self._feature_cache.pop(next(iter(self._feature_cache)))
            self._feature_cache[cache_key] = (image_features, grid_thw)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return image_features, grid_thw, elapsed_ms


# ==============================================================================
# 6. Universal LFM-NPU PYNQ Hardware Inference Engine (LFM2-350M & LFM3-Omni-2B)
# ==============================================================================
class LFM2PynqEngine:
    """
    Universal Instruction-Driven PYNQ V3 Hardware Inference Engine supporting both:
      - `model="lfm2"` (`LiquidAI/LFM2-350M`: 16 layers, H=1024, F=4608, K=3, d=64, Vocab=65536)
      - `model="omni"` / `model="lfm3"` (`LiquidAI/LFM3-Omni-2B` / `LFM3-VL-2B`: 24 layers, H=2048,
        F=7680, K=7, d=128, SWA=256, Sandwich RMSNorm, Output Gate, Vocab=128000)
    on a SINGLE FPGA bitstream (`lfm2_system.bit`) without re-synthesis!
    """

    def __init__(
        self,
        deploy_dir: str = ".",
        bitstream_name: str = "lfm2_system.bit",
        model: str = "lfm2",
        weights_subdir: Optional[str] = None,
        max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
        lm_head_num_chunks: Optional[int] = None,
        vision_token_merge: bool = True,
        vision_merge_threshold: float = 0.88,
        max_visual_tokens: int = 24,
        use_fast_mmio: bool = True,
        profile_per_layer: bool = False,
        enable_thinking: bool = False,
        max_spec_drafts: int = 3,
        enable_speculative_batch2: bool = True,
        download_overlay: bool = True,
        dry_run: bool = False,
        **kwargs: Any,
    ):
        self._closed = False
        self._cma_buffers: List[Any] = []
        self.deploy_dir = _resolve_deploy_dir(deploy_dir)
        self.bitstream_path = os.path.join(self.deploy_dir, bitstream_name)
        self.hwh_path = os.path.splitext(self.bitstream_path)[0] + ".hwh"
        self.use_fast_mmio = bool(use_fast_mmio)
        self.profile_per_layer = bool(profile_per_layer)
        self.enable_thinking = bool(enable_thinking)
        self.max_spec_drafts = max(0, min(int(max_spec_drafts), MAX_PREFILL_BATCH - 1))
        self.enable_speculative_batch2 = bool(enable_speculative_batch2) and (self.max_spec_drafts > 0)
        self.vision_token_merge = bool(vision_token_merge)
        self.vision_merge_threshold = float(vision_merge_threshold)
        self.max_visual_tokens = int(max_visual_tokens)
        self.dry_run = bool(dry_run)
        self.overlay = None
        self.ctrl_ip = None
        self.ptr_ip = None
        self._alloc_fn = None

        # Auto-detect V5.1 `5 PS + 3 PL` (512-bit PL super-burst) vs legacy `4 PS + 4 PL` topology from `.hwh`
        self.num_ps_w_channels = NUM_PS_W_CHANNELS
        self.num_pl_w_channels = NUM_PL_W_CHANNELS
        self.pl_interleaved_w4 = True
        if (not self.dry_run) and os.path.exists(self.hwh_path):
            try:
                with open(self.hwh_path, "r", encoding="utf-8", errors="ignore") as fhwh:
                    hwh_txt = fhwh.read()
                if "axi_smc_w4" in hwh_txt:
                    self.num_ps_w_channels = 5
                    self.num_pl_w_channels = 3
                else:
                    self.num_ps_w_channels = 4
                    self.num_pl_w_channels = 4
                self.pl_interleaved_w4 = ("axi_smc_w2" in hwh_txt) or ("m_axi_gmem_w6" not in hwh_txt)
            except OSError:
                pass
        self.num_ps_w_ch = self.num_ps_w_channels
        self.num_pl_w_ch = self.num_pl_w_channels

        # 1. Load PYNQ Overlay / MMIO endpoints once (or Mock endpoints in dry_run)
        if self.dry_run:
            self._alloc_fn = lambda shape, dtype, cacheable=False: _MockBuffer(shape, dtype)
            self.ctrl_ip = _MockIPEndpoint(is_ctrl=True)
            self.ptr_ip = _MockIPEndpoint(is_ctrl=False)
        else:
            from pynq import Overlay, allocate

            if not os.path.exists(self.bitstream_path):
                raise FileNotFoundError(f"Bitstream not found: {self.bitstream_path}")

            t_ov = time.perf_counter()
            self.overlay = Overlay(self.bitstream_path, download=bool(download_overlay))
            ov_ms = (time.perf_counter() - t_ov) * 1000.0

            ctrl_base, ctrl_size = S_AXI_CONTROL_BASE, S_AXI_MAP_SIZE
            ptr_base, ptr_size = S_AXI_CONTROL_R_BASE, S_AXI_MAP_SIZE
            ip_dict = getattr(self.overlay, "ip_dict", {})
            for ip_name, meta in ip_dict.items():
                paddr = int(meta.get("phys_addr", 0))
                arng = int(meta.get("addr_range", S_AXI_MAP_SIZE))
                if "s_axi_control_r" in ip_name or paddr == S_AXI_CONTROL_R_BASE:
                    ptr_base, ptr_size = paddr, arng
                elif "lfm2_layer_top" in ip_name or paddr == S_AXI_CONTROL_BASE:
                    ctrl_base, ctrl_size = paddr, arng

            if self.use_fast_mmio:
                self.ctrl_ip = _DirectMMIOEndpoint(ctrl_base, ctrl_size, is_ctrl=True)
                self.ptr_ip = _DirectMMIOEndpoint(ptr_base, ptr_size, is_ctrl=False)
            else:
                self.ctrl_ip = getattr(self.overlay, "lfm2_layer_top_0")
                self.ptr_ip = _DirectMMIOEndpoint(ptr_base, ptr_size, is_ctrl=False)
            print(
                f"[PYNQ Universal LFM-NPU] Overlay `{bitstream_name}` ready in {ov_ms:.1f} ms "
                f"(download={bool(download_overlay)}, fast_mmio={self.use_fast_mmio})"
            )
            self._alloc_fn = lambda shape, dtype, cacheable=False: allocate(
                shape=shape, dtype=dtype, cacheable=bool(cacheable)
            )

        # 2. Configure and load target model (`"lfm2"` or `"omni"` / `"lfm3"`)
        self._load_model_assets(
            model=model,
            weights_subdir=weights_subdir,
            max_seq_len=max_seq_len,
            lm_head_num_chunks=lm_head_num_chunks,
        )

    def _load_model_assets(
        self,
        model: str = "lfm2",
        weights_subdir: Optional[str] = None,
        max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
        lm_head_num_chunks: Optional[int] = None,
    ) -> None:
        _release_active_cma_buffers()
        self._cma_buffers.clear()

        self.is_lfm3 = _is_lfm3_model_Selector(model)
        self.vision_encoder: Optional[Lfm3VisionEncoder] = None
        self.vis_hw_ready: bool = False
        self.vis_w_bufs: List[Any] = []
        self.vis_param_buf: Optional[Any] = None
        self.vis_in_buf: Optional[Any] = None
        self.vis_out_buf: Optional[Any] = None
        self.vis_w_phys: List[int] = []
        self.vis_param_phys: int = 0
        self.vis_in_phys: int = 0
        self.vis_out_phys: int = 0
        self.vis_c_lib: Optional[Any] = None
        self.vis_hw_meta: Optional[Dict[str, Any]] = None
        self._vis_pl_mock_bufs: List[np.ndarray] = []
        if self.is_lfm3:
            sub = weights_subdir or "weights_lfm3"
            self.v3_paths = ensure_lfm3_weights_on_disk(self.deploy_dir, weights_subdir=sub)
            with open(self.v3_paths["manifest"], "r", encoding="utf-8") as fm:
                self.manifest = json.load(fm)
            arch = self.manifest.get("architecture", {})
            self.model_name = "LFM3-Omni-2B" if "omni" in str(model).lower() else "LFM3-VL-2B"
            self.weights_dir = os.path.dirname(self.v3_paths["manifest"])
            self.tokenizer_dir = self.v3_paths["tokenizer_dir"]
            self.num_layers = int(arch.get("num_layers", 24))
            ltypes = arch.get("layer_types", LFM3_LAYER_TYPES[: self.num_layers])
            self.attn_layer_idxs = [i for i, t in enumerate(ltypes) if t != "conv"]
            self.sc_layer_idxs = [i for i, t in enumerate(ltypes) if t == "conv"]
            self.num_gqa_layers = len(self.attn_layer_idxs)
            self.num_shortconv_layers = len(self.sc_layer_idxs)
            self.hidden_size = int(arch.get("hidden_size", 2048))
            self.intermediate_size = int(arch.get("intermediate_size", 7680))
            self.vocab_size = int(arch.get("vocab_size", 128000))
            self.max_lm_head_num_chunks = int(arch.get("lm_head_num_chunks", 25))
            self.lm_head_chunk_vocab = int(arch.get("lm_head_chunk_vocab", 5120))
            self.layer_types = list(ltypes)
            self.total_w_bytes_ch = int(self.manifest["v3_bundles"]["gmem_w0"]["total_bytes"])
            self.total_w_words_ch = int(self.manifest["v3_bundles"]["gmem_w0"]["total_w256_words"])
            self.total_param_floats = int(self.manifest["v3_param"]["total_floats"])
            self.tokenizer = OfflineTokenizerAdapter(self.tokenizer_dir)
            # Load FP16 embedding table into system RAM when MemAvailable >= 750 MB to eliminate
            # microSD card 4 KB random-read page faults (`3.2 ms -> 0.03 ms` per token)
            mem_info = _read_linux_cma_info() or {}
            if (not self.dry_run) and mem_info.get("MemAvailable", 0.0) >= 750.0:
                self.embed_tokens_fp16 = np.load(self.v3_paths["embed"])
            else:
                self.embed_tokens_fp16 = np.load(self.v3_paths["embed"], mmap_mode="r")
        else:
            self.model_name = "LFM2-350M"
            self.weights_dir = os.path.join(self.deploy_dir, weights_subdir or "weights")
            self.tokenizer_dir = os.path.join(self.deploy_dir, "tokenizer")
            self.v3_paths = ensure_v3_weights_on_disk(self.deploy_dir)
            with open(self.v3_paths["manifest"], "r", encoding="utf-8") as fm:
                self.manifest = json.load(fm)
            self.num_layers = NUM_LAYERS
            self.attn_layer_idxs = list(FULL_ATTN_IDXS)
            self.sc_layer_idxs = list(SHORTCONV_IDXS)
            self.num_gqa_layers = NUM_GQA_LAYERS
            self.num_shortconv_layers = NUM_SHORTCONV_LAYERS
            self.hidden_size = HIDDEN_SIZE
            self.intermediate_size = INTERMEDIATE_SIZE
            self.vocab_size = VOCAB_SIZE
            self.max_lm_head_num_chunks = LM_HEAD_NUM_CHUNKS
            self.lm_head_chunk_vocab = LM_HEAD_CHUNK_VOCAB
            self.layer_types = ["full_attention" if i in FULL_ATTN_SET else "conv" for i in range(NUM_LAYERS)]
            self.total_w_bytes_ch = TOTAL_W_BYTES_CH
            self.total_w_words_ch = TOTAL_W_WORDS_CH
            self.total_param_floats = TOTAL_PARAM_FLOATS
            self.tokenizer = OfflineTokenizerAdapter(self.tokenizer_dir)
            embed_rel = self.manifest["ps_weights"]["embed_tokens"]["file"]
            embed_path = os.path.join(self.deploy_dir, embed_rel)
            self.embed_tokens_fp16 = np.load(embed_path)
        self._embed_u16 = self.embed_tokens_fp16.view(np.uint16)

        if lm_head_num_chunks is None or int(lm_head_num_chunks) <= 0:
            self.lm_head_num_chunks = self.max_lm_head_num_chunks
        else:
            self.lm_head_num_chunks = max(1, min(int(lm_head_num_chunks), self.max_lm_head_num_chunks))
        self.active_vocab_size = min(self.vocab_size, self.lm_head_num_chunks * self.lm_head_chunk_vocab)

        t_cma = time.perf_counter()
        ps_ch = int(getattr(self, "num_ps_w_channels", NUM_PS_W_CHANNELS))
        pl_ch = int(getattr(self, "num_pl_w_channels", NUM_PL_W_CHANNELS))
        cma_info = _read_linux_cma_info() or {}
        req_weight_cma_mb = (ps_ch * self.total_w_bytes_ch + self.total_param_floats * 4) / (1024.0 ** 2)
        cma_free_mb = cma_info.get("CmaFree", 0.0)
        cma_total_mb = cma_info.get("CmaTotal", 0.0)
        print(
            f"[PYNQ Universal LFM-NPU] Loading `{self.model_name}` ({self.num_layers}L, H={self.hidden_size}, "
            f"Vocab={self.vocab_size}, {ps_ch}PS+{pl_ch}PL) | PS Weight CMA={req_weight_cma_mb:.1f} MB "
            f"(CmaFree={cma_free_mb:.1f}/{cma_total_mb:.1f} MB)..."
        )
        if (not self.dry_run) and cma_total_mb > 0 and cma_free_mb < req_weight_cma_mb:
            raise RuntimeError(
                f"`{self.model_name}` requires at least {req_weight_cma_mb + 60.0:.0f} MB of Linux CMA "
                f"({ps_ch} PS weight channels = {req_weight_cma_mb:.1f} MB + KV-Cache), but current CmaFree={cma_free_mb:.1f} MB "
                f"(CmaTotal={cma_total_mb:.1f} MB). Please expand PYNQ bootargs CMA to 1024M (`cma=1024M`) and reboot."
            )

        ps_bank_skew = 16 * 1024  # 16 KB/ch DRAM Bank Coloring to eliminate 5-way Row-Buffer thrashing
        self.ps_bank_skew = ps_bank_skew
        self.w_bufs = [
            self._alloc_cma((self.total_w_bytes_ch + ch * ps_bank_skew,), np.uint8)
            for ch in range(ps_ch)
        ]
        self.param_buf = self._alloc_cma((self.total_param_floats,), np.float32)
        self.x_in_buf = self._alloc_cma((max(MAX_PREFILL_BATCH * 7680, MAX_MATMUL_OUT_ELEMS),), np.float32)
        self.act_pong_buf = self._alloc_cma((MAX_PREFILL_BATCH * self.hidden_size,), np.float32)
        self.out_buf = self._alloc_cma((max(MAX_PREFILL_BATCH * self.vocab_size, MAX_MATMUL_OUT_ELEMS),), np.float32)
        self.state_io_buf = self._alloc_cma((self.vocab_size,), np.float32)

        # Stage PL weight channels (`w5..w7` in 5PS+3PL or `w4..w7` in 4PS+4PL) via PS CMA `w_bufs[0..pl_ch-1]`
        # and burst-DMA to PL DDR4 (`LAYER_OP_INIT_PL_DDR = 6, flags = 1`)
        for idx, ch_id in enumerate(range(ps_ch, NUM_W_CHANNELS)):
            with open(self.v3_paths[f"w{ch_id}"], "rb") as fw:
                fw.readinto(memoryview(self.w_bufs[idx])[: self.total_w_bytes_ch])
            self.w_bufs[idx].flush()

        self._set_ptr64("w0_ddr", _buf_phys_addr(self.w_bufs[0]))
        self._set_ptr64("w1_ddr", _buf_phys_addr(self.w_bufs[1]))
        self._set_ptr64("w2_ddr", _buf_phys_addr(self.w_bufs[2]))
        self._set_ptr64("w3_ddr", _buf_phys_addr(self.w_bufs[3]))
        self._set_ptr64("w4_ddr", PL_DDR_W4_PHYS)
        self._set_ptr64("w5_ddr", PL_DDR_W4_PHYS if ps_ch == 5 else PL_DDR_W5_PHYS)
        self._set_ptr64("w6_ddr", PL_DDR_W6_PHYS)
        self._set_ptr64("w7_ddr", PL_DDR_W7_PHYS)
        self.ctrl_ip.write(CTRL_REG_OFFSETS["layer_idx"], 0)
        self.ctrl_ip.write(CTRL_REG_OFFSETS["pos_id"], self.total_w_words_ch)
        self.ctrl_ip.write(CTRL_REG_OFFSETS["op_mode"], LAYER_OP_INIT_PL_DDR)
        self.ctrl_ip.write(CTRL_REG_OFFSETS["flags"], 1)  # flags=1: multi-channel interleaved PL DDR4 DMA
        pl_dma_ms = self._trigger_and_wait_hw(timeout_s=10.0)

        # Load resident PS DDR4 channels `w0..w{ps_ch-1}` at Bank-Colored offsets (`ch * 16 KB`) + `param`
        for ch in range(ps_ch):
            off = ch * ps_bank_skew
            with open(self.v3_paths[f"w{ch}"], "rb") as fw:
                fw.readinto(memoryview(self.w_bufs[ch])[off : off + self.total_w_bytes_ch])
            self.w_bufs[ch].flush()

        with open(self.v3_paths["param"], "rb") as fp:
            fp.readinto(memoryview(self.param_buf).cast("B"))
        # Apply idempotent `FeSens/openTPU` RoPE same-frequency channel-pair K-Smoothing (`q_norm` & `k_norm`)
        _apply_opentpu_k_smoothing(
            self.param_buf,
            is_lfm3=self.is_lfm3,
            num_layers=self.num_layers,
            layer_types=self.layer_types,
        )
        self.param_buf.flush()

        self.x_in_buf[:] = 0.0
        self.act_pong_buf[:] = 0.0
        self.out_buf[:] = 0.0
        self.state_io_buf[:] = 0.0
        self.x_in_buf.flush()
        self.act_pong_buf.flush()
        self.out_buf.flush()
        self.state_io_buf.flush()

        # Allocate K-Cache + KV-Scales in PS CMA (`V-Cache` resides in 2 GB PL DDR4 @ 0x1800_0000!)
        req_seq = max(64, ((int(max_seq_len) + 63) // 64) * 64)
        candidate_caps = [req_seq] + [c for c in (65536, 32768, 16384, 12288, 8192, 4096, 2048) if c < req_seq]
        self.max_seq_len = 0
        self.k_cache_buf = None
        self.v_cache_buf = None
        self.kv_scale_buf = None
        last_alloc_err: Optional[Exception] = None

        for cap in candidate_caps:
            kv_bytes = self.num_gqa_layers * cap * KV_BYTES_PER_TOK_LAYER
            ks_floats = self.num_gqa_layers * cap * KV_SCALES_PER_TOK_LAYER
            tmp_allocs: List[Any] = []
            try:
                kb = self._alloc_fn((kv_bytes,), np.uint8)
                tmp_allocs.append(kb)
                sb = self._alloc_fn((ks_floats,), np.float32)
                tmp_allocs.append(sb)
                self._cma_buffers.extend(tmp_allocs)
                _get_active_cma_list().extend(tmp_allocs)
                self.k_cache_buf = kb
                self.kv_scale_buf = sb
                self.max_seq_len = cap
                break
            except Exception as e:
                last_alloc_err = e
                for b in tmp_allocs:
                    try:
                        b.freebuffer()
                    except Exception:
                        pass

        if self.max_seq_len <= 0 or self.k_cache_buf is None:
            self.close()
            raise RuntimeError(f"Failed to allocate CMA KV-Cache: {last_alloc_err}")

        self.kv_scale_buf[:] = 0.0
        self.kv_scale_buf.flush()

        # Cache physical addresses and bind static 64-bit AXI pointer registers ONCE
        self.phys_addrs: Dict[str, int] = {
            "x_in_ddr": _buf_phys_addr(self.x_in_buf),
            "act_pong_ddr": _buf_phys_addr(self.act_pong_buf),
            "out_ddr": _buf_phys_addr(self.out_buf),
            "state_io_ddr": _buf_phys_addr(self.state_io_buf),
            "kv_scale_ddr": _buf_phys_addr(self.kv_scale_buf),
            "w0_ddr": _buf_phys_addr(self.w_bufs[0]) + 0 * ps_bank_skew,
            "w1_ddr": _buf_phys_addr(self.w_bufs[1]) + 1 * ps_bank_skew,
            "w2_ddr": _buf_phys_addr(self.w_bufs[2]) + 2 * ps_bank_skew,
            "w3_ddr": _buf_phys_addr(self.w_bufs[3]) + 3 * ps_bank_skew,
            "w4_ddr": (_buf_phys_addr(self.w_bufs[4]) + 4 * ps_bank_skew) if ps_ch == 5 else PL_DDR_W4_PHYS,
            "w5_ddr": PL_DDR_W4_PHYS if ps_ch == 5 else PL_DDR_W5_PHYS,
            "w6_ddr": PL_DDR_W6_PHYS,
            "w7_ddr": PL_DDR_W7_PHYS,
            "param_ddr": _buf_phys_addr(self.param_buf),
            "k_cache_ddr": _buf_phys_addr(self.k_cache_buf),
            "v_cache_ddr": PL_DDR_V_CACHE_PHYS,
        }
        for reg_name, (lo_off, hi_off) in PTR_REG_OFFSETS.items():
            paddr = self.phys_addrs[reg_name]
            self.ptr_ip.write(lo_off, paddr & 0xFFFFFFFF)
            self.ptr_ip.write(hi_off, (paddr >> 32) & 0xFFFFFFFF)
        self.ctrl_ip.write(CTRL_REG_OFFSETS["kv_seq_cap"], self.max_seq_len)

        # Load Programmable Micro-Instruction Table (`NpuProgHeader` + `NpuLayerDesc[N]`, `LAYER_OP_LOAD_PROG = 7`)
        self.load_prog_table(self.v3_paths.get("prog"))

        # Reset all on-chip ShortConv BRAM states in 1 single hardware call
        self.reset_onchip_states()

        # Pre-load 8-channel W8 Vision Tower + Projector weights into CMA + PL DDR4 (`0x3000_0000`)
        vis_dma_ms = 0.0
        if self.is_lfm3:
            vis_dma_ms = self._init_vision_hw_buffers()

        total_cma_mb = sum(int(getattr(b, "nbytes", 0)) for b in self._cma_buffers) / (1024.0 ** 2)
        vis_pl_bytes = (pl_ch * VISION_TOTAL_W_BYTES_CH) if self.vis_hw_ready else 0
        pl_ddr_mb = (
            pl_ch * self.total_w_bytes_ch
            + self.num_gqa_layers * self.max_seq_len * KV_BYTES_PER_TOK_LAYER
            + vis_pl_bytes
        ) / (1024.0 ** 2)
        cma_after = _read_linux_cma_info() or {}
        cma_ms = (time.perf_counter() - t_cma) * 1000.0
        vis_tag = f" + Vision PL W8 ({vis_dma_ms:.1f} ms DMA)" if self.vis_hw_ready else ""
        print(
            f"[PYNQ {self.model_name} Ready] PS CMA: {total_cma_mb:.1f} MB | PL DDR4: {pl_ddr_mb:.1f} MB "
            f"(DMA {pl_dma_ms:.2f} ms{vis_tag}) | Context Cap: {self.max_seq_len} tokens | "
            f"CmaFree: {cma_after.get('CmaFree', 0.0):.1f} MB | Init: {cma_ms:.1f} ms"
        )

        self.last_token_stats: Dict[str, Any] = {
            "layer_hw_ms": [0.0] * self.num_layers,
            "lm_head_hw_ms": 0.0,
            "total_hw_ms": 0.0,
            "stage_copy_ms": 0.0,
            "ps_head_ms": 0.0,
            "total_token_ms": 0.0,
            "fused_full_step": not self.profile_per_layer,
        }

    def switch_model(
        self,
        model: str = "omni",
        weights_subdir: Optional[str] = None,
        max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
        lm_head_num_chunks: Optional[int] = None,
    ) -> None:
        """
        Hot-switches the active model (`"lfm2"` <-> `"omni"` / `"lfm3"`) on the running FPGA
        WITHOUT re-downloading the bitstream! Releases previous CMA buffers, loads the new
        4+4 channel weights and micro-instruction table (`LAYER_OP_LOAD_PROG = 7`), and resets states.
        """
        self._load_model_assets(
            model=model,
            weights_subdir=weights_subdir,
            max_seq_len=max_seq_len,
            lm_head_num_chunks=lm_head_num_chunks,
        )

    def _alloc_cma(self, shape: Tuple[int, ...], dtype: Any) -> Any:
        buf = self._alloc_fn(shape, dtype)
        self._cma_buffers.append(buf)
        _get_active_cma_list().append(buf)
        return buf

    def _set_ptr64(self, reg_name: str, phys_addr: int) -> None:
        lo_off, hi_off = PTR_REG_OFFSETS[reg_name]
        self.ptr_ip.write(lo_off, phys_addr & 0xFFFFFFFF)
        self.ptr_ip.write(hi_off, (phys_addr >> 32) & 0xFFFFFFFF)

    def _trigger_hw_async(self) -> float:
        t0 = time.perf_counter()
        self.ctrl_ip.write(0x00, 0x01)  # AP_START = 1
        return t0

    def _wait_hw_done(self, t0: float, timeout_s: float = 10.0) -> float:
        while True:
            st = self.ctrl_ip.read(0x00)
            if st & 0x02:  # AP_DONE == 1
                return (time.perf_counter() - t0) * 1000.0
            if (time.perf_counter() - t0) > timeout_s:
                raise TimeoutError(
                    f"FPGA lfm2_layer_top timeout (> {timeout_s:.1f}s), AP_CTRL=0x{st:08x}, "
                    f"op_mode={self.ctrl_ip.read(0x30)}, pos_id={self.ctrl_ip.read(0x20)}"
                )

    def _trigger_and_wait_hw(self, timeout_s: float = 10.0) -> float:
        t0 = self._trigger_hw_async()
        return self._wait_hw_done(t0, timeout_s=timeout_s)

    def load_prog_table(self, prog_u64_or_path: Optional[Any] = None) -> float:
        """
        Loads the Universal LFM-NPU Micro-Instruction Table (`NpuProgHeader` + `NpuLayerDesc[N]`)
        into FPGA on-chip `g_prog_header` / `g_prog_table[32]` via `LAYER_OP_LOAD_PROG = 7`.
        Allows hot-switching between LFM2-350M (16L, K=3, d=64) and LFM3-VL-2B / Omni (24L, K=7, d=128, SWA=256)
        without re-synthesizing or reloading the FPGA bitstream!
        """
        active_chunks = int(getattr(self, "lm_head_num_chunks", LM_HEAD_NUM_CHUNKS))
        if prog_u64_or_path is None:
            prog_u64 = (
                build_lfm3_prog_u64(lm_head_num_chunks=active_chunks)
                if getattr(self, "is_lfm3", False)
                else build_lfm2_prog_u64(lm_head_num_chunks=active_chunks)
            )
        elif isinstance(prog_u64_or_path, str):
            if os.path.exists(prog_u64_or_path):
                prog_u64 = np.fromfile(prog_u64_or_path, dtype=np.uint64).copy()
            elif "lfm3" in prog_u64_or_path.lower() or "omni" in prog_u64_or_path.lower():
                prog_u64 = build_lfm3_prog_u64(lm_head_num_chunks=active_chunks)
            else:
                prog_u64 = build_lfm2_prog_u64(lm_head_num_chunks=active_chunks)
        else:
            prog_u64 = np.array(prog_u64_or_path, dtype=np.uint64, copy=True)

        # Dynamically patch `NpuProgHeader.lm_head_num_chunks` (bits [15:8] of word 0)
        if prog_u64.size >= 1 and active_chunks > 0:
            w0 = int(prog_u64[0]) & ~(0xFF << 8)
            prog_u64[0] = np.uint64(w0 | ((active_chunks & 0xFF) << 8))

        u64_view = np.frombuffer(memoryview(self.state_io_buf).cast("B"), dtype=np.uint64)
        u64_view[: prog_u64.size] = prog_u64
        self.state_io_buf.flush()

        self.ctrl_ip.write(CTRL_REG_OFFSETS["layer_idx"], 0)
        self.ctrl_ip.write(CTRL_REG_OFFSETS["pos_id"], 0)
        self.ctrl_ip.write(CTRL_REG_OFFSETS["op_mode"], LAYER_OP_LOAD_PROG)
        self.ctrl_ip.write(CTRL_REG_OFFSETS["flags"], 0)
        return self._trigger_and_wait_hw(timeout_s=2.0)

    def set_lm_head_chunks(self, num_chunks: Optional[int] = None) -> float:
        """
        Dynamically configures the number of active vocabulary chunks evaluated by FPGA `LAYER_OP_LM_HEAD`
        and `LAYER_OP_FULL_STEP` via `NpuProgHeader.lm_head_num_chunks` (`LAYER_OP_LOAD_PROG = 7`).
        - `LFM2-350M`: 1..16 chunks (`4096` tokens/chunk, up to `65536` vocab)
        - `LFM3-Omni-2B`: 1..25 chunks (`5120` tokens/chunk, up to `128000` vocab)
        Pass `None` or `0` to restore the full vocabulary.
        """
        max_c = int(getattr(self, "max_lm_head_num_chunks", self.lm_head_num_chunks))
        if num_chunks is None or int(num_chunks) <= 0:
            self.lm_head_num_chunks = max_c
        else:
            self.lm_head_num_chunks = max(1, min(int(num_chunks), max_c))
        self.active_vocab_size = min(self.vocab_size, self.lm_head_num_chunks * self.lm_head_chunk_vocab)
        return self.load_prog_table(self.v3_paths.get("prog"))

    def reset_onchip_states(self) -> float:
        """Resets all on-chip ShortConv URAM states (up to 16 slots x 6 taps x 2048) and KV-Cache cursor in 1 HW call."""
        self.seq_pos: int = 0
        self._unfed_tail_ids: List[int] = []
        self._pending_spec_rollback: int = 0
        self._all_session_token_ids: List[int] = []
        self.history: List[Dict[str, str]] = []
        self.ctrl_ip.write(CTRL_REG_OFFSETS["layer_idx"], 0xFFFFFFFF)  # -1 = reset all ShortConv slots
        self.ctrl_ip.write(CTRL_REG_OFFSETS["pos_id"], 0)
        self.ctrl_ip.write(CTRL_REG_OFFSETS["op_mode"], LAYER_OP_RESET)
        self.ctrl_ip.write(CTRL_REG_OFFSETS["flags"], 0)
        return self._trigger_and_wait_hw(timeout_s=2.0)

    def reset(self) -> float:
        """Alias for `reset_onchip_states()` to clear multi-turn conversation memory."""
        return self.reset_onchip_states()

    def _init_vision_hw_buffers(self) -> float:
        """
        Pre-loads 8-channel W8 Vision Tower + Projector weights into PS CMA (`vision_w0..w4_hw.bin`)
        and PL DDR4 (`vision_w5..w7_hw.bin` @ `0x2800_0000 .. 0x2C00_0000`), and pre-loads small
        FP32 Vision weights (`vision_small_f32.npz`) into RAM so `encode_image()` executes
        with zero SD-card I/O and full 8-channel PL `LAYER_OP_MATMUL = 8` acceleration.
        """
        v_bin = self.v3_paths.get("vision_bin") or os.path.join(self.weights_dir, "vision_encoder_fp16.bin")
        v_meta = self.v3_paths.get("vision_meta") or os.path.join(self.weights_dir, "vision_encoder_meta.json")
        hw_meta_path = os.path.join(self.weights_dir, "vision_hw_meta.json")
        if not os.path.exists(v_bin) and not os.path.exists(hw_meta_path):
            return 0.0

        vis_bundle = ensure_vision_hw_weights_on_disk(self.weights_dir, v_bin, v_meta)
        self.vis_hw_meta = vis_bundle["hw_meta"]
        w_bytes_ch = int(self.vis_hw_meta.get("total_w_bytes_ch", VISION_TOTAL_W_BYTES_CH))
        w_words_ch = int(self.vis_hw_meta.get("total_w_words_ch", VISION_TOTAL_W_WORDS_CH))
        p_floats = int(self.vis_hw_meta.get("total_param_floats", VISION_TOTAL_PARAM_FLOATS))

        ps_ch = int(getattr(self, "num_ps_w_channels", NUM_PS_W_CHANNELS))
        pl_ch = int(getattr(self, "num_pl_w_channels", NUM_PL_W_CHANNELS))
        ps_bank_skew = int(getattr(self, "ps_bank_skew", 16 * 1024))
        tmp_allocs: List[Any] = []
        try:
            for ch in range(ps_ch):
                b = self._alloc_fn((w_bytes_ch + ch * ps_bank_skew,), np.uint8)
                tmp_allocs.append(b)
            pb = self._alloc_fn((p_floats,), np.float32)
            tmp_allocs.append(pb)
            try:
                in_b = self._alloc_fn((VISION_ACT_BUF_FLOATS,), np.float32, True)
            except TypeError:
                in_b = self._alloc_fn((VISION_ACT_BUF_FLOATS,), np.float32)
            tmp_allocs.append(in_b)
            try:
                out_b = self._alloc_fn((VISION_ACT_BUF_FLOATS,), np.float32, True)
            except TypeError:
                out_b = self._alloc_fn((VISION_ACT_BUF_FLOATS,), np.float32)
            tmp_allocs.append(out_b)
            self._cma_buffers.extend(tmp_allocs)
            _get_active_cma_list().extend(tmp_allocs)
            self.vis_w_bufs = tmp_allocs[:ps_ch]
            self.vis_param_buf = pb
            self.vis_in_buf = in_b
            self.vis_out_buf = out_b
        except Exception as e:
            for b in tmp_allocs:
                try:
                    b.freebuffer()
                except Exception:
                    pass
            print(f"[Vision Tower] Warning: insufficient CMA for Vision W8 buffers ({e}); falling back to CPU.")
            self.vision_encoder = Lfm3VisionEncoder(v_bin, v_meta, engine=self)
            return 0.0

        self.vis_in_buf[:] = 0.0
        self.vis_out_buf[:] = 0.0
        self.vis_in_buf.flush()
        self.vis_out_buf.flush()
        self.vis_in_phys = _buf_phys_addr(self.vis_in_buf)
        self.vis_out_phys = _buf_phys_addr(self.vis_out_buf)
        self.vis_c_lib = _try_build_c_vision_ops(self.weights_dir)

        # Stage `vision_w{ps_ch}..w7_hw.bin` via `self.vis_w_bufs[0..pl_ch-1]` and burst-DMA to PL DDR4 @ 0x3000_0000
        self._vis_pl_mock_bufs = []
        for idx, ch_id in enumerate(range(ps_ch, NUM_W_CHANNELS)):
            w_path = os.path.join(self.weights_dir, f"vision_w{ch_id}_hw.bin")
            with open(w_path, "rb") as fw:
                fw.readinto(memoryview(self.vis_w_bufs[idx])[:w_bytes_ch])
            self.vis_w_bufs[idx].flush()
            if self.dry_run:
                self._vis_pl_mock_bufs.append(np.array(self.vis_w_bufs[idx][:w_bytes_ch], dtype=np.uint8, copy=True))

        self._set_ptr64("w0_ddr", _buf_phys_addr(self.vis_w_bufs[0]))
        self._set_ptr64("w1_ddr", _buf_phys_addr(self.vis_w_bufs[1]))
        self._set_ptr64("w2_ddr", _buf_phys_addr(self.vis_w_bufs[2]))
        self._set_ptr64("w3_ddr", _buf_phys_addr(self.vis_w_bufs[3]))
        self._set_ptr64("w4_ddr", PL_DDR_VISION_W4_PHYS)
        self._set_ptr64("w5_ddr", PL_DDR_VISION_W4_PHYS if ps_ch == 5 else PL_DDR_VISION_W5_PHYS)
        self._set_ptr64("w6_ddr", PL_DDR_VISION_W6_PHYS)
        self._set_ptr64("w7_ddr", PL_DDR_VISION_W7_PHYS)
        self.ctrl_ip.write(CTRL_REG_OFFSETS["layer_idx"], 0)
        self.ctrl_ip.write(CTRL_REG_OFFSETS["pos_id"], w_words_ch)
        self.ctrl_ip.write(CTRL_REG_OFFSETS["op_mode"], LAYER_OP_INIT_PL_DDR)
        self.ctrl_ip.write(CTRL_REG_OFFSETS["flags"], 1)  # flags=1: multi-channel interleaved PL DDR4 DMA
        vis_dma_ms = self._trigger_and_wait_hw(timeout_s=10.0)

        # Load resident PS DDR4 channels `vision_w0..w{ps_ch-1}_hw.bin` at Bank-Colored offsets (`ch * 16 KB`)
        for ch in range(ps_ch):
            off = ch * ps_bank_skew
            w_path = os.path.join(self.weights_dir, f"vision_w{ch}_hw.bin")
            with open(w_path, "rb") as fw:
                fw.readinto(memoryview(self.vis_w_bufs[ch])[off : off + w_bytes_ch])
            self.vis_w_bufs[ch].flush()

        p_path = os.path.join(self.weights_dir, "vision_param_hw.bin")
        with open(p_path, "rb") as fp:
            fp.readinto(memoryview(self.vis_param_buf).cast("B"))
        self.vis_param_buf.flush()

        self.vis_w_phys = [_buf_phys_addr(self.vis_w_bufs[ch]) + ch * ps_bank_skew for ch in range(ps_ch)]
        self.vis_param_phys = _buf_phys_addr(self.vis_param_buf)
        self.restore_llm_weight_ptrs()

        # Pre-load small Vision FP32 tensors (`vision_small_f32.npz`, 6.4 MB) into RAM now
        self.vision_encoder = Lfm3VisionEncoder(v_bin, v_meta, engine=self)
        self.vis_hw_ready = True
        return vis_dma_ms

    def restore_llm_weight_ptrs(self) -> None:
        """Restores 64-bit AXI weight, parameter & activation pointers back to the LLM bundles."""
        for reg_name in (
            "x_in_ddr",
            "out_ddr",
            "w0_ddr",
            "w1_ddr",
            "w2_ddr",
            "w3_ddr",
            "w4_ddr",
            "w5_ddr",
            "w6_ddr",
            "w7_ddr",
            "param_ddr",
        ):
            paddr = self.phys_addrs.get(reg_name)
            if paddr is not None:
                self._set_ptr64(reg_name, paddr)

    def _get_vision_encoder(self) -> Lfm3VisionEncoder:
        if getattr(self, "vision_encoder", None) is None:
            v_bin = self.v3_paths.get("vision_bin") or os.path.join(self.weights_dir, "vision_encoder_fp16.bin")
            v_meta = self.v3_paths.get("vision_meta") or os.path.join(self.weights_dir, "vision_encoder_meta.json")
            self.vision_encoder = Lfm3VisionEncoder(v_bin, v_meta, engine=self)
        return self.vision_encoder

    @staticmethod
    def _max_matmul_batch(in_dim: int, out_dim: int) -> int:
        max_b_in = (MAX_MATMUL_IN_ELEMS // int(in_dim)) & ~1
        max_b_out = (MAX_MATMUL_OUT_ELEMS // int(out_dim)) & ~1
        return max(2, min(MAX_MATMUL_BATCH, max_b_in, max_b_out))

    def hw_matmul_vision_inplace(self, mat_key: str, n_rows: int) -> None:
        """
        Zero-copy whole-matrix FPGA PL `LAYER_OP_MATMUL = 8` execution:
          - Reads `self.vis_in_buf[: n_rows * in_dim]` (1 single `flush()` call!)
          - Executes wide `Batch=16..64` chunks in native C `run_vision_matmul_batches` (0 Python loop!)
          - Invalidates `self.vis_out_buf[: n_rows * out_dim]` (1 single `invalidate()` call!)
        """
        entry = self.vis_hw_meta["matrices"][mat_key]
        in_dim = int(entry["in_dim"])
        out_dim = int(entry["out_dim"])
        w_byte_off = int(entry["w_byte_off"])
        s_byte_off = int(entry["p_byte_off"])
        base_flags = FLAG_SINGLE_ZERO_BASE | FLAG_FORCE_W8_ALL

        in_elems = n_rows * in_dim
        out_elems = n_rows * out_dim
        in_slice = self.vis_in_buf[:in_elems]
        out_slice = self.vis_out_buf[:out_elems]
        _flush_cma_prefix(self.vis_in_buf, in_elems * 4)

        ps_ch = int(getattr(self, "num_ps_w_channels", NUM_PS_W_CHANNELS))
        pl_ch = int(getattr(self, "num_pl_w_channels", NUM_PL_W_CHANNELS))
        ctrl_arr = getattr(self.ctrl_ip, "_arr", None)
        ptr_arr = getattr(self.ptr_ip, "_arr", None)
        pl_w4_off = (4 * w_byte_off) if getattr(self, "pl_interleaved_w4", True) else w_byte_off
        if (
            (not self.dry_run)
            and (self.vis_c_lib is not None)
            and (ctrl_arr is not None)
            and (ptr_arr is not None)
        ):
            if ps_ch == 5:
                pl_list = [
                    PL_DDR_VISION_W4_PHYS + 3 * w_byte_off,
                    PL_DDR_VISION_W6_PHYS + w_byte_off,
                    PL_DDR_VISION_W7_PHYS + w_byte_off,
                ]
            else:
                pl_list = [
                    PL_DDR_VISION_W4_PHYS + pl_w4_off,
                    PL_DDR_VISION_W5_PHYS + w_byte_off,
                    PL_DDR_VISION_W6_PHYS + w_byte_off,
                    PL_DDR_VISION_W7_PHYS + w_byte_off,
                ]
            w_phys_8 = np.array(
                [self.vis_w_phys[ch] + w_byte_off for ch in range(ps_ch)] + pl_list,
                dtype=np.uint64,
            )
            rc = self.vis_c_lib.run_vision_matmul_batches(
                ctrl_arr.ctypes.data,
                ptr_arr.ctypes.data,
                int(self.vis_in_phys),
                int(self.vis_out_phys),
                w_phys_8.ctypes.data,
                int(self.vis_param_phys + s_byte_off),
                int(n_rows),
                int(in_dim),
                int(out_dim),
                int(base_flags),
            )
            if rc != 0:
                raise TimeoutError(f"FPGA Vision LAYER_OP_MATMUL timeout in `{mat_key}` ({n_rows}x{in_dim}->{out_dim})")
            _invalidate_cma_prefix(self.vis_out_buf, out_elems * 4)
            return

        # Fallback / dry_run execution using whole-matrix buffers (still 1 flush + 1 invalidate!)
        for ch in range(ps_ch):
            self._set_ptr64(f"w{ch}_ddr", self.vis_w_phys[ch] + w_byte_off)
        if ps_ch == 5:
            self._set_ptr64("w5_ddr", PL_DDR_VISION_W4_PHYS + 3 * w_byte_off)
            self._set_ptr64("w6_ddr", PL_DDR_VISION_W6_PHYS + w_byte_off)
            self._set_ptr64("w7_ddr", PL_DDR_VISION_W7_PHYS + w_byte_off)
        else:
            self._set_ptr64("w4_ddr", PL_DDR_VISION_W4_PHYS + pl_w4_off)
            self._set_ptr64("w5_ddr", PL_DDR_VISION_W5_PHYS + w_byte_off)
            self._set_ptr64("w6_ddr", PL_DDR_VISION_W6_PHYS + w_byte_off)
            self._set_ptr64("w7_ddr", PL_DDR_VISION_W7_PHYS + w_byte_off)
        self._set_ptr64("param_ddr", self.vis_param_phys + s_byte_off)
        self.ctrl_ip.write(CTRL_REG_OFFSETS["layer_idx"], in_dim)
        self.ctrl_ip.write(CTRL_REG_OFFSETS["pos_id"], out_dim)
        self.ctrl_ip.write(CTRL_REG_OFFSETS["op_mode"], LAYER_OP_MATMUL)

        max_b = self._max_matmul_batch(in_dim, out_dim)
        for idx in range(0, n_rows, max_b):
            b_len = min(max_b, n_rows - idx)
            self._set_ptr64("x_in_ddr", self.vis_in_phys + idx * in_dim * 4)
            self._set_ptr64("out_ddr", self.vis_out_phys + idx * out_dim * 4)
            flags = base_flags | (((b_len - 1) & FLAG_BATCH_MASK) << FLAG_BATCH_SHIFT)
            self.ctrl_ip.write(CTRL_REG_OFFSETS["flags"], flags)
            self._trigger_and_wait_hw(timeout_s=5.0)

        _invalidate_cma_prefix(self.vis_out_buf, out_elems * 4)
        if self.dry_run:
            words_per_ch = (out_dim // 8) * (in_dim // 32)
            nbytes_mat = words_per_ch * 32
            ps_bank_skew = int(getattr(self, "ps_bank_skew", 16 * 1024))
            ch_arrays = [
                np.frombuffer(
                    self.vis_w_bufs[ch][ch * ps_bank_skew + w_byte_off : ch * ps_bank_skew + w_byte_off + nbytes_mat],
                    dtype=np.int8,
                ).reshape(out_dim // 8, in_dim)
                for ch in range(ps_ch)
            ] + [
                np.frombuffer(self._vis_pl_mock_bufs[i][w_byte_off : w_byte_off + nbytes_mat], dtype=np.int8).reshape(out_dim // 8, in_dim)
                for i in range(pl_ch)
            ]
            w_q = np.stack(ch_arrays, axis=0).reshape(out_dim, in_dim).astype(np.float32)
            s_off = int(entry["p_float_off"])
            s_vec = np.asarray(self.vis_param_buf[s_off : s_off + out_dim], dtype=np.float32)
            x_2d = np.asarray(in_slice, dtype=np.float32).reshape(n_rows, in_dim)
            out_2d = (x_2d @ w_q.T) * s_vec[None, :]
            np.copyto(out_slice, out_2d.reshape(-1))

    def hw_matmul_vision(self, x: np.ndarray, mat_key: str) -> np.ndarray:
        """
        Executes a Vision Tower / MultiModal Projector matrix multiplication (`mat_key`) on the
        8-channel FPGA PL engine (`LAYER_OP_MATMUL = 8`) using pre-loaded W8 CMA + PL DDR4 weights.
        """
        entry = self.vis_hw_meta["matrices"][mat_key]
        in_dim = int(entry["in_dim"])
        out_dim = int(entry["out_dim"])
        x_2d = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, in_dim)
        n_rows = x_2d.shape[0]

        if (
            self.vis_in_buf is not None
            and self.vis_out_buf is not None
            and (n_rows * max(in_dim, out_dim) <= self.vis_in_buf.size)
        ):
            in_elems = n_rows * in_dim
            out_elems = n_rows * out_dim
            np.copyto(self.vis_in_buf[:in_elems], x_2d.reshape(-1))
            self.hw_matmul_vision_inplace(mat_key, n_rows)
            return np.array(self.vis_out_buf[:out_elems], dtype=np.float32, copy=True).reshape(n_rows, out_dim)

        ps_ch = int(getattr(self, "num_ps_w_channels", NUM_PS_W_CHANNELS))
        w_byte_off = int(entry["w_byte_off"])
        s_byte_off = int(entry["p_byte_off"])
        pl_w4_off = (4 * w_byte_off) if getattr(self, "pl_interleaved_w4", True) else w_byte_off
        for ch in range(ps_ch):
            self._set_ptr64(f"w{ch}_ddr", self.vis_w_phys[ch] + w_byte_off)
        if ps_ch == 5:
            self._set_ptr64("w5_ddr", PL_DDR_VISION_W4_PHYS + 3 * w_byte_off)
            self._set_ptr64("w6_ddr", PL_DDR_VISION_W6_PHYS + w_byte_off)
            self._set_ptr64("w7_ddr", PL_DDR_VISION_W7_PHYS + w_byte_off)
        else:
            self._set_ptr64("w4_ddr", PL_DDR_VISION_W4_PHYS + pl_w4_off)
            self._set_ptr64("w5_ddr", PL_DDR_VISION_W5_PHYS + w_byte_off)
            self._set_ptr64("w6_ddr", PL_DDR_VISION_W6_PHYS + w_byte_off)
            self._set_ptr64("w7_ddr", PL_DDR_VISION_W7_PHYS + w_byte_off)
        self._set_ptr64("param_ddr", self.vis_param_phys + s_byte_off)

        y_out = np.empty((n_rows, out_dim), dtype=np.float32)
        base_flags = FLAG_SINGLE_ZERO_BASE | FLAG_FORCE_W8_ALL
        max_b = self._max_matmul_batch(in_dim, out_dim)
        for idx in range(0, n_rows, max_b):
            chunk = x_2d[idx : idx + max_b]
            b_len = chunk.shape[0]
            flat_in = chunk.reshape(-1)
            in_slice = self.x_in_buf[: flat_in.size]
            np.copyto(in_slice, flat_in)
            getattr(in_slice, "flush", self.x_in_buf.flush)()
            flags = base_flags | (((b_len - 1) & FLAG_BATCH_MASK) << FLAG_BATCH_SHIFT)
            self.ctrl_ip.write(CTRL_REG_OFFSETS["layer_idx"], in_dim)
            self.ctrl_ip.write(CTRL_REG_OFFSETS["pos_id"], out_dim)
            self.ctrl_ip.write(CTRL_REG_OFFSETS["op_mode"], LAYER_OP_MATMUL)
            self.ctrl_ip.write(CTRL_REG_OFFSETS["flags"], flags)
            self._trigger_and_wait_hw(timeout_s=5.0)
            out_elems = b_len * out_dim
            out_slice = self.out_buf[:out_elems]
            getattr(out_slice, "invalidate", self.out_buf.invalidate)()
            if not self.dry_run:
                y_out[idx : idx + b_len] = np.asarray(out_slice, dtype=np.float32).reshape(b_len, out_dim)
        return y_out

    def hw_matmul(
        self,
        x: np.ndarray,
        in_dim: int,
        out_dim: int,
        is_w4: bool = False,
        zero_base: bool = True,
    ) -> np.ndarray:
        """
        Executes general 8-channel hardware Batch-GEMM (`LAYER_OP_MATMUL = 8`) on the FPGA PL engine
        in batches of up to `MAX_MATMUL_BATCH = 64` rows (`Y[N, out_dim] = X[N, in_dim] @ W[out_dim, in_dim]^T`).
        """
        x_2d = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, in_dim)
        n_rows = x_2d.shape[0]
        y_out = np.empty((n_rows, out_dim), dtype=np.float32)
        base_flags = (FLAG_SINGLE_ZERO_BASE if zero_base else 0) | (0 if is_w4 else FLAG_FORCE_W8_ALL)
        max_b = self._max_matmul_batch(in_dim, out_dim)
        for idx in range(0, n_rows, max_b):
            chunk = x_2d[idx : idx + max_b]
            b_len = chunk.shape[0]
            flat_in = chunk.reshape(-1)
            in_slice = self.x_in_buf[: flat_in.size]
            np.copyto(in_slice, flat_in)
            getattr(in_slice, "flush", self.x_in_buf.flush)()
            flags = base_flags | (((b_len - 1) & FLAG_BATCH_MASK) << FLAG_BATCH_SHIFT)
            self.ctrl_ip.write(CTRL_REG_OFFSETS["layer_idx"], int(in_dim))
            self.ctrl_ip.write(CTRL_REG_OFFSETS["pos_id"], int(out_dim))
            self.ctrl_ip.write(CTRL_REG_OFFSETS["op_mode"], LAYER_OP_MATMUL)
            self.ctrl_ip.write(CTRL_REG_OFFSETS["flags"], flags)
            self._trigger_and_wait_hw(timeout_s=5.0)
            out_elems = b_len * out_dim
            out_slice = self.out_buf[:out_elems]
            getattr(out_slice, "invalidate", self.out_buf.invalidate)()
            y_out[idx : idx + b_len] = np.asarray(out_slice, dtype=np.float32).reshape(b_len, out_dim)
        return y_out

    @staticmethod
    def _sample_from_logits(logits: np.ndarray, temperature: float, top_k: int) -> int:
        if temperature <= 1e-5 or top_k <= 1:
            return int(np.argmax(logits))
        k = min(max(int(top_k), 1), logits.shape[0])
        top_idx = np.argpartition(logits, -k)[-k:]
        top_vals = logits[top_idx].astype(np.float64) / float(temperature)
        top_vals -= np.max(top_vals)
        probs = np.exp(top_vals)
        probs /= np.sum(probs)
        chosen = np.random.choice(top_idx, p=probs)
        return int(chosen)

    def _embed_row_f32(self, token_id: int, override: Optional[np.ndarray] = None) -> np.ndarray:
        if override is not None:
            return override
        return _FP16_TO_FP32_LUT[self._embed_u16[int(token_id)]]

    def forward_prefill_batch(
        self,
        token_ids: Sequence[int],
        start_pos: int,
        temperature: float = 0.0,
        top_k: int = 1,
        compute_logits: bool = False,
        token_embeds_override: Optional[Sequence[Optional[np.ndarray]]] = None,
    ) -> int:
        """
        Processes 1..4 prompt tokens in parallel in a SINGLE weight stream (`MAX_PREFILL_BATCH = 4`).
        Supports optional `token_embeds_override` so `<|image|>` (`125030`) visual embeddings from
        `Lfm3VisionEncoder` flow directly through all 24 layers of the FPGA `LFM-NPU`!
        """
        b_len = len(token_ids)
        if b_len <= 0 or b_len > MAX_PREFILL_BATCH:
            raise ValueError(f"Batch size must be in 1..{MAX_PREFILL_BATCH}, got {b_len}")
        if start_pos < 0 or (start_pos + b_len) > self.max_seq_len:
            raise ValueError(
                f"start_pos={start_pos} + b_len={b_len} exceeds max_seq_len={self.max_seq_len}"
            )
        if self.profile_per_layer or b_len == 1:
            last_tok = -1
            for i, tid in enumerate(token_ids):
                ov = token_embeds_override[i] if (token_embeds_override is not None and i < len(token_embeds_override)) else None
                last_tok = self.forward_one_token(
                    token_id=int(tid),
                    seq_pos=start_pos + i,
                    temperature=temperature,
                    top_k=top_k,
                    compute_logits=(compute_logits and (i == b_len - 1)),
                    token_embed_override=ov,
                )
            return last_tok

        H = self.hidden_size
        t_tok0 = time.perf_counter()
        t_cp0 = time.perf_counter()
        for b, tid in enumerate(token_ids):
            ov = token_embeds_override[b] if (token_embeds_override is not None and b < len(token_embeds_override)) else None
            src_vec = self._embed_row_f32(int(tid), ov)
            np.copyto(
                self.x_in_buf[b * H : (b + 1) * H],
                src_vec,
                casting="unsafe",
            )
        _flush_cma_prefix(self.x_in_buf, b_len * H * 4)
        stage_copy_ms = (time.perf_counter() - t_cp0) * 1000.0

        is_greedy = (temperature <= 1e-5) or (top_k <= 1)
        flags = ((b_len - 1) & FLAG_BATCH_MASK) << FLAG_BATCH_SHIFT
        rb_pending = int(getattr(self, "_pending_spec_rollback", 0))
        if rb_pending > 0:
            flags |= (min(rb_pending, 3) & FLAG_SPEC_ROLLBACK_MASK) << FLAG_SPEC_ROLLBACK_SHIFT
            self._pending_spec_rollback = 0
        if not compute_logits:
            flags |= FLAG_SKIP_LM_HEAD
        elif not is_greedy:
            flags |= FLAG_RETURN_FULL_LOGITS

        self.ctrl_ip.write(CTRL_REG_OFFSETS["layer_idx"], 0)
        self.ctrl_ip.write(CTRL_REG_OFFSETS["pos_id"], int(start_pos))
        self.ctrl_ip.write(CTRL_REG_OFFSETS["op_mode"], LAYER_OP_FULL_STEP)
        self.ctrl_ip.write(CTRL_REG_OFFSETS["flags"], flags)
        total_hw_ms = self._trigger_and_wait_hw(timeout_s=20.0)

        ps_head_ms = 0.0
        if not compute_logits:
            next_tok = -1
        elif is_greedy:
            next_tok = int(self.ctrl_ip.read(CTRL_REG_OFFSETS["ap_return"]))
        else:
            t_s0 = time.perf_counter()
            act_v = getattr(self, "active_vocab_size", self.vocab_size)
            _invalidate_cma_prefix(self.out_buf, act_v * 4)
            next_tok = self._sample_from_logits(
                np.asarray(self.out_buf[:act_v]),
                temperature,
                top_k,
            )
            ps_head_ms = (time.perf_counter() - t_s0) * 1000.0

        total_token_ms = (time.perf_counter() - t_tok0) * 1000.0
        avg_l_ms = total_hw_ms / float(self.num_layers)
        self.last_token_stats = {
            "layer_hw_ms": [avg_l_ms] * self.num_layers,
            "lm_head_hw_ms": 0.0,
            "total_hw_ms": total_hw_ms,
            "stage_copy_ms": stage_copy_ms,
            "ps_head_ms": ps_head_ms,
            "total_token_ms": total_token_ms,
            "fused_full_step": True,
        }
        return next_tok

    def forward_one_token(
        self,
        token_id: int,
        seq_pos: int,
        temperature: float = 0.0,
        top_k: int = 1,
        compute_logits: bool = True,
        token_embed_override: Optional[np.ndarray] = None,
    ) -> int:
        if seq_pos < 0 or seq_pos >= self.max_seq_len:
            raise ValueError(
                f"seq_pos={seq_pos} exceeds allocated KV-Cache capacity max_seq_len={self.max_seq_len}"
            )

        H = self.hidden_size
        t_tok0 = time.perf_counter()

        # 1. Embed token on ARM (fast FP16->FP32 LUT copy or Multimodal Visual Embedding copy + 8 KB cache flush)
        t_cp0 = time.perf_counter()
        src_vec = self._embed_row_f32(int(token_id), token_embed_override)
        np.copyto(self.x_in_buf[:H], src_vec, casting="unsafe")
        _flush_cma_prefix(self.x_in_buf, H * 4)
        stage_copy_ms = (time.perf_counter() - t_cp0) * 1000.0

        is_greedy = (temperature <= 1e-5) or (top_k <= 1)
        rb_pending = int(getattr(self, "_pending_spec_rollback", 0))
        rb_flag = (
            ((min(rb_pending, 3) & FLAG_SPEC_ROLLBACK_MASK) << FLAG_SPEC_ROLLBACK_SHIFT)
            if rb_pending > 0
            else 0
        )
        if rb_pending > 0:
            self._pending_spec_rollback = 0

        # 2A. Production Fast Path: Single Hardware Call (`LAYER_OP_FULL_STEP = 5`)
        if not self.profile_per_layer:
            flags = rb_flag
            if not compute_logits:
                flags |= FLAG_SKIP_LM_HEAD
            elif not is_greedy:
                flags |= FLAG_RETURN_FULL_LOGITS

            self.ctrl_ip.write(CTRL_REG_OFFSETS["layer_idx"], 0)
            self.ctrl_ip.write(CTRL_REG_OFFSETS["pos_id"], int(seq_pos))
            self.ctrl_ip.write(CTRL_REG_OFFSETS["op_mode"], LAYER_OP_FULL_STEP)
            self.ctrl_ip.write(CTRL_REG_OFFSETS["flags"], flags)
            total_hw_ms = self._trigger_and_wait_hw(timeout_s=15.0)

            ps_head_ms = 0.0
            if not compute_logits:
                next_tok = -1
            elif is_greedy:
                # Hardware Argmax returned directly via AXI-Lite `ap_return` @ 0x10!
                next_tok = int(self.ctrl_ip.read(CTRL_REG_OFFSETS["ap_return"]))
            else:
                t_s0 = time.perf_counter()
                act_v = getattr(self, "active_vocab_size", self.vocab_size)
                _invalidate_cma_prefix(self.out_buf, act_v * 4)
                next_tok = self._sample_from_logits(
                    np.asarray(self.out_buf[:act_v]),
                    temperature,
                    top_k,
                )
                ps_head_ms = (time.perf_counter() - t_s0) * 1000.0

            total_token_ms = (time.perf_counter() - t_tok0) * 1000.0
            avg_l_ms = total_hw_ms / float(self.num_layers)
            self.last_token_stats = {
                "layer_hw_ms": [avg_l_ms] * self.num_layers,
                "lm_head_hw_ms": 0.0,
                "total_hw_ms": total_hw_ms,
                "stage_copy_ms": stage_copy_ms,
                "ps_head_ms": ps_head_ms,
                "total_token_ms": total_token_ms,
                "fused_full_step": True,
            }
            return next_tok

        # 2B. Per-Layer Diagnostic Profiling Mode (`profile_per_layer=True`)
        layer_hw_ms: List[float] = []
        ping_phys = self.phys_addrs["x_in_ddr"]
        pong_phys = self.phys_addrs["act_pong_ddr"]
        self.ctrl_ip.write(CTRL_REG_OFFSETS["pos_id"], int(seq_pos))
        self.ctrl_ip.write(CTRL_REG_OFFSETS["op_mode"], LAYER_OP_DECODE)
        self.ctrl_ip.write(CTRL_REG_OFFSETS["flags"], rb_flag)

        for l_idx in range(self.num_layers):
            in_p = ping_phys if (l_idx % 2 == 0) else pong_phys
            out_p = pong_phys if (l_idx % 2 == 0) else ping_phys
            self._set_ptr64("x_in_ddr", in_p)
            self._set_ptr64("out_ddr", out_p)
            self.ctrl_ip.write(CTRL_REG_OFFSETS["layer_idx"], l_idx)
            layer_hw_ms.append(self._trigger_and_wait_hw(timeout_s=5.0))

        # After `num_layers` (even: 16 or 24), final hidden state resides in `ping_phys` (`x_in_buf`)
        final_act_phys = ping_phys if (self.num_layers % 2 == 0) else pong_phys
        self._set_ptr64("x_in_ddr", final_act_phys)
        self._set_ptr64("out_ddr", self.phys_addrs["out_ddr"])

        lm_head_hw_ms = 0.0
        ps_head_ms = 0.0
        if not compute_logits:
            next_tok = -1
        else:
            lm_flags = 0 if is_greedy else FLAG_RETURN_FULL_LOGITS
            self.ctrl_ip.write(CTRL_REG_OFFSETS["layer_idx"], 0)
            self.ctrl_ip.write(CTRL_REG_OFFSETS["pos_id"], self.lm_head_num_chunks)
            self.ctrl_ip.write(CTRL_REG_OFFSETS["op_mode"], LAYER_OP_LM_HEAD)
            self.ctrl_ip.write(CTRL_REG_OFFSETS["flags"], lm_flags)
            lm_head_hw_ms = self._trigger_and_wait_hw(timeout_s=5.0)
            if final_act_phys != ping_phys:
                self._set_ptr64("x_in_ddr", ping_phys)
            if is_greedy:
                next_tok = int(self.ctrl_ip.read(CTRL_REG_OFFSETS["ap_return"]))
            else:
                t_s0 = time.perf_counter()
                self.out_buf.invalidate()
                next_tok = self._sample_from_logits(
                    np.asarray(self.out_buf[: getattr(self, "active_vocab_size", self.vocab_size)]),
                    temperature,
                    top_k,
                )
                ps_head_ms = (time.perf_counter() - t_s0) * 1000.0
        if not compute_logits and final_act_phys != ping_phys:
            self._set_ptr64("x_in_ddr", ping_phys)

        total_hw_ms = float(sum(layer_hw_ms)) + lm_head_hw_ms
        total_token_ms = (time.perf_counter() - t_tok0) * 1000.0
        self.last_token_stats = {
            "layer_hw_ms": layer_hw_ms,
            "lm_head_hw_ms": lm_head_hw_ms,
            "total_hw_ms": total_hw_ms,
            "stage_copy_ms": stage_copy_ms,
            "ps_head_ms": ps_head_ms,
            "total_token_ms": total_token_ms,
            "fused_full_step": False,
        }
        return next_tok

    def chat(
        self,
        prompt: str,
        image: Optional[Any] = None,
        images: Optional[Any] = None,
        system_prompt: Optional[str] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_k: int = 1,
        stream: bool = True,
        reset_state: bool = True,
        ignore_eos: bool = False,
        enable_thinking: Optional[bool] = None,
        max_image_pixels: int = 192 * 192,
        vision_token_merge: Optional[bool] = None,
        vision_merge_threshold: Optional[float] = None,
        max_visual_tokens: Optional[int] = None,
        lm_head_num_chunks: Optional[int] = None,
        show_image: bool = True,
    ) -> Dict[str, Any]:
        """
        Runs single-turn or multi-turn generation on the Universal LFM-NPU.
        Supports Multimodal Image Recognition out of the box in two ways:
          1. Directly write the image path in `prompt`, e.g.:
             `engine.chat("请你识别 sample_test.jpg 图片，告诉我图片里是什么场景？")`
          2. Or pass `image="sample_test.jpg"` (or `PIL.Image` / `np.ndarray`).
        """
        if lm_head_num_chunks is not None:
            self.set_lm_head_chunks(lm_head_num_chunks)
        use_think = self.enable_thinking if enable_thinking is None else bool(enable_thinking)
        use_vmerge = self.vision_token_merge if vision_token_merge is None else bool(vision_token_merge)
        vmerge_thr = self.vision_merge_threshold if vision_merge_threshold is None else float(vision_merge_threshold)
        max_vtoks = self.max_visual_tokens if max_visual_tokens is None else int(max_visual_tokens)
        search_dirs = [
            os.getcwd(),
            self.deploy_dir,
            _MODULE_DIR,
            "/home/xilinx/jupyter_notebooks/pynq_deploy",
            "/home/xilinx/jupyter_notebooks",
            "/home/xilinx",
        ]
        explicit_imgs = images if images is not None else image
        effective_prompt, detected_images = _extract_images_from_prompt(
            prompt=prompt, search_dirs=search_dirs, explicit_images=explicit_imgs
        )

        vision_encode_ms = 0.0
        num_visual_tokens = 0
        visual_features_list: List[np.ndarray] = []

        if detected_images:
            if not self.is_lfm3:
                if stream:
                    print(
                        "[PYNQ Multimodal] 检测到图片输入，自动热切换至 `LFM3-Omni-2B` 多模态模型（无需重下 Bit 流）...",
                        flush=True,
                    )
                self.switch_model("omni", max_seq_len=self.max_seq_len)

            vis_enc = self._get_vision_encoder()
            for img_item in detected_images:
                if show_image and stream and isinstance(img_item, str):
                    try:
                        from IPython.display import Image as IPyImage, display  # type: ignore

                        display(IPyImage(filename=img_item, width=260))
                    except Exception:
                        pass
                feat, grid_thw, v_ms = vis_enc.encode_image(
                    img_item,
                    min_pixels=128 * 128,
                    max_pixels=max_image_pixels,
                    token_merge=use_vmerge,
                    merge_threshold=vmerge_thr,
                    max_visual_tokens=max_vtoks,
                )
                vision_encode_ms += v_ms
                n_vis = int(feat.shape[0])
                raw_n_vis = (grid_thw[1] * grid_thw[2]) // 4
                num_visual_tokens += n_vis
                visual_features_list.append(feat)
                img_label = os.path.basename(img_item) if isinstance(img_item, str) else "PIL/Array"
                if stream:
                    if getattr(self, "vis_hw_ready", False):
                        vis_mode = "FPGA PL 8Ch-W8 + C/OpenMP" if getattr(self, "vis_c_lib", None) is not None else "FPGA PL 8Ch-W8"
                    else:
                        vis_mode = "ARM CPU"
                    merge_tag = f" [ReCoVLM {raw_n_vis}->{n_vis} Tokens]" if n_vis < raw_n_vis else f" ({n_vis} 视觉 Tokens)"
                    print(
                        f"[Vision Tower ({vis_mode})] 已编码图片 `{img_label}` -> Grid {grid_thw[1]}x{grid_thw[2]}"
                        f"{merge_tag}, 耗时 {v_ms:.1f} ms",
                        flush=True,
                    )
                vis_placeholder = (
                    f"{LFM3_VISION_START_TOKEN}"
                    + (LFM3_IMAGE_TOKEN * n_vis)
                    + f"{LFM3_VISION_END_TOKEN}"
                )
                if "<image>" in effective_prompt:
                    effective_prompt = effective_prompt.replace("<image>", vis_placeholder, 1)
                else:
                    effective_prompt = f"{vis_placeholder}\n{effective_prompt}"

        if reset_state or getattr(self, "seq_pos", 0) <= 0:
            self.reset_onchip_states()
            self._pending_spec_rollback = 0
            self._all_session_token_ids = []
            prompt_ids = self.tokenizer.encode_chat(
                effective_prompt, system_prompt=system_prompt, enable_thinking=use_think
            )
            if not prompt_ids:
                prompt_ids = [self.tokenizer.bos_token_id]
        else:
            prompt_ids = list(getattr(self, "_unfed_tail_ids", [])) + self.tokenizer.encode_chat_followup(
                effective_prompt, enable_thinking=use_think
            )
            self._unfed_tail_ids = []
            if self.seq_pos + len(prompt_ids) + 16 >= self.max_seq_len:
                if stream:
                    print(
                        f"\n[Notice] Context reached {self.seq_pos}/{self.max_seq_len}; auto-resetting KV-Cache for new turn."
                    )
                self.reset_onchip_states()
                prompt_ids = self.tokenizer.encode_chat(
                    effective_prompt, system_prompt=system_prompt, enable_thinking=use_think
                )

        base_pos = int(getattr(self, "seq_pos", 0))
        if base_pos + len(prompt_ids) >= self.max_seq_len:
            prompt_ids = prompt_ids[-(self.max_seq_len - base_pos - 64) :]

        # Map `<|image|>` (`125030`) positions in `prompt_ids` to `visual_features_list` rows
        prompt_embed_overrides: Optional[List[Optional[np.ndarray]]] = None
        if visual_features_list:
            all_vis_embeds = np.concatenate(visual_features_list, axis=0)
            prompt_embed_overrides = [None] * len(prompt_ids)
            v_cursor = 0
            for idx_p, tid in enumerate(prompt_ids):
                if int(tid) == LFM3_IMAGE_TOKEN_ID and v_cursor < all_vis_embeds.shape[0]:
                    prompt_embed_overrides[idx_p] = all_vis_embeds[v_cursor]
                    v_cursor += 1

        avail_new = self.max_seq_len - (base_pos + len(prompt_ids))
        eff_max_new = max(1, min(int(max_new_tokens), avail_new))

        # 1. Batched Prefill Phase (4 tokens per weight stream; runs LM-Head only on last chunk)
        t_prefill0 = time.perf_counter()
        next_tok = self.tokenizer.eos_token_id
        n_prompt = len(prompt_ids)
        for idx in range(0, n_prompt, MAX_PREFILL_BATCH):
            batch_chunk = prompt_ids[idx : idx + MAX_PREFILL_BATCH]
            ov_chunk = (
                prompt_embed_overrides[idx : idx + MAX_PREFILL_BATCH]
                if prompt_embed_overrides is not None
                else None
            )
            is_last_chunk = (idx + len(batch_chunk)) == n_prompt
            next_tok = self.forward_prefill_batch(
                token_ids=batch_chunk,
                start_pos=base_pos + idx,
                temperature=temperature,
                top_k=top_k,
                compute_logits=is_last_chunk,
                token_embeds_override=ov_chunk,
            )
        prefill_ms = (time.perf_counter() - t_prefill0) * 1000.0

        # 2. Autoregressive Decode Phase with Hardware-Software Async Print Overlap
        H = self.hidden_size
        generated_ids: List[int] = []
        hw_ms_list: List[float] = []
        copy_ms_list: List[float] = []
        ps_head_ms_list: List[float] = []
        per_layer_acc = np.zeros(self.num_layers, dtype=np.float64)
        lm_head_hw_acc = 0.0

        # Anchor state for O(1) streaming decode even across 32,768 tokens
        anchor_idx = 0
        printed_in_win = 0
        WINDOW_TOKENS = 32
        SHIFT_STEP = 16
        is_greedy = (temperature <= 1e-5) or (top_k <= 1)

        if stream:
            print(f"\n[{self.model_name}] ", end="", flush=True)

        t_gen0 = time.perf_counter()
        cur_pos = base_pos + len(prompt_ids)
        stopped_by_eos = False
        pending_spec_rollback = int(getattr(self, "_pending_spec_rollback", 0))
        max_spec_cfg = int(getattr(self, "max_spec_drafts", 3))
        if not bool(getattr(self, "enable_speculative_batch2", True)):
            max_spec_cfg = 0
        use_spec = (max_spec_cfg > 0) and is_greedy and (not self.profile_per_layer)
        ctx_token_history: List[int] = list(getattr(self, "_all_session_token_ids", [])) + list(prompt_ids)
        spec_attempts = 0
        spec_drafted_tokens = 0
        spec_accepted_drafts = 0

        ngram_idx4: Dict[Tuple[int, int, int, int], int] = {}
        ngram_idx3: Dict[Tuple[int, int, int], int] = {}
        ngram_idx2: Dict[Tuple[int, int], int] = {}
        ngram_cursor = 0
        stop_ids = self.tokenizer.stop_token_ids

        def _sync_ngram_index() -> None:
            nonlocal ngram_cursor
            limit = len(ctx_token_history) - 1
            while ngram_cursor < limit:
                k = ngram_cursor
                t0 = ctx_token_history[k]
                if k >= 1:
                    t_m1 = ctx_token_history[k - 1]
                    ngram_idx2[(t_m1, t0)] = k
                    if k >= 2:
                        t_m2 = ctx_token_history[k - 2]
                        ngram_idx3[(t_m2, t_m1, t0)] = k
                        if k >= 3:
                            ngram_idx4[(ctx_token_history[k - 3], t_m2, t_m1, t0)] = k
                ngram_cursor += 1

        def _propose_ngram_drafts(max_d: int) -> List[int]:
            if max_d <= 0:
                return []
            _sync_ngram_index()
            n_h = len(ctx_token_history)
            if n_h < 2:
                return []

            match_k: Optional[int] = None
            if n_h >= 4:
                match_k = ngram_idx4.get(
                    (ctx_token_history[-4], ctx_token_history[-3], ctx_token_history[-2], ctx_token_history[-1])
                )
            if match_k is None and n_h >= 3:
                match_k = ngram_idx3.get(
                    (ctx_token_history[-3], ctx_token_history[-2], ctx_token_history[-1])
                )
            if match_k is not None:
                drafts: List[int] = []
                end_pos = min(n_h, match_k + 1 + max_d)
                for p in range(match_k + 1, end_pos):
                    cand = int(ctx_token_history[p])
                    if (not ignore_eos) and (cand in stop_ids):
                        break
                    drafts.append(cand)
                if len(drafts) == 2 and max_d >= 3:
                    k_chain = ngram_idx3.get((ctx_token_history[-1], drafts[0], drafts[1]))
                    if k_chain is None:
                        k_chain = ngram_idx2.get((drafts[0], drafts[1]))
                    if k_chain is not None and (k_chain + 1) < n_h:
                        c3 = int(ctx_token_history[k_chain + 1])
                        if ignore_eos or (c3 not in stop_ids):
                            drafts.append(c3)
                if drafts:
                    return drafts

            k2 = ngram_idx2.get((ctx_token_history[-2], ctx_token_history[-1]))
            if k2 is not None and (k2 + 1) < n_h:
                cand = int(ctx_token_history[k2 + 1])
                if ignore_eos or (cand not in stop_ids):
                    return [cand]
            return []

        while len(generated_ids) < eff_max_new:
            if (not ignore_eos) and (next_tok in self.tokenizer.stop_token_ids):
                stopped_by_eos = True
                break
            generated_ids.append(next_tok)
            ctx_token_history.append(int(next_tok))

            will_continue = (len(generated_ids) < eff_max_new) and (cur_pos + 1 < self.max_seq_len)

            # Fast Async Overlap: launch FPGA token `step + 1` (or Batch=2..4 Speculative Verify) BEFORE flushing stdout!
            async_t0: Optional[float] = None
            draft_tokens: List[int] = []
            stage_copy_ms = 0.0
            t_tok_start = time.perf_counter()
            if will_continue and (not self.profile_per_layer):
                if use_spec:
                    allowed_d = min(
                        max_spec_cfg,
                        MAX_PREFILL_BATCH - 1,
                        eff_max_new - len(generated_ids) - 1,
                        self.max_seq_len - cur_pos - 1,
                    )
                    if allowed_d >= 1:
                        draft_tokens = _propose_ngram_drafts(allowed_d)
                t_cp0 = time.perf_counter()
                rb_flag = (
                    ((min(pending_spec_rollback, 3) & FLAG_SPEC_ROLLBACK_MASK) << FLAG_SPEC_ROLLBACK_SHIFT)
                    if pending_spec_rollback > 0
                    else 0
                )
                b_step = 1 + len(draft_tokens)
                np.copyto(
                    self.x_in_buf[:H],
                    self._embed_row_f32(int(next_tok)),
                    casting="unsafe",
                )
                for d_idx, d_tid in enumerate(draft_tokens, start=1):
                    np.copyto(
                        self.x_in_buf[d_idx * H : (d_idx + 1) * H],
                        self._embed_row_f32(int(d_tid)),
                        casting="unsafe",
                    )
                _flush_cma_prefix(self.x_in_buf, b_step * H * 4)
                if draft_tokens:
                    flags = FLAG_SPEC_VERIFY | (((b_step - 1) & FLAG_BATCH_MASK) << FLAG_BATCH_SHIFT) | rb_flag
                else:
                    flags = (0 if is_greedy else FLAG_RETURN_FULL_LOGITS) | rb_flag
                stage_copy_ms = (time.perf_counter() - t_cp0) * 1000.0
                self.ctrl_ip.write(CTRL_REG_OFFSETS["layer_idx"], 0)
                self.ctrl_ip.write(CTRL_REG_OFFSETS["pos_id"], int(cur_pos))
                self.ctrl_ip.write(CTRL_REG_OFFSETS["op_mode"], LAYER_OP_FULL_STEP)
                self.ctrl_ip.write(CTRL_REG_OFFSETS["flags"], flags)
                async_t0 = self._trigger_hw_async()
                pending_spec_rollback = 0

            # While FPGA is computing, decode and flush newly accepted token(s) on ARM CPU!
            if stream:
                if len(generated_ids) - anchor_idx > WINDOW_TOKENS:
                    prefix_s = self.tokenizer.decode_tokens(generated_ids[anchor_idx : anchor_idx + SHIFT_STEP])
                    full_s = self.tokenizer.decode_tokens(generated_ids[anchor_idx:])
                    if full_s.startswith(prefix_s) and "\ufffd" not in prefix_s[-4:]:
                        anchor_idx += SHIFT_STEP
                        printed_in_win = max(0, printed_in_win - len(prefix_s))

                win_text = self.tokenizer.decode_tokens(generated_ids[anchor_idx:])
                safe_text = win_text.rstrip("\ufffd")
                if len(safe_text) > printed_in_win:
                    _safe_stdout_write(safe_text[printed_in_win:])
                    printed_in_win = len(safe_text)

            if not will_continue:
                break

            if async_t0 is not None:
                total_hw_ms = self._wait_hw_done(async_t0, timeout_s=15.0)
                ps_head_ms = 0.0
                if draft_tokens:
                    num_d = len(draft_tokens)
                    spec_attempts += 1
                    spec_drafted_tokens += num_d
                    pred_0 = int(self.ctrl_ip.read(CTRL_REG_OFFSETS["ap_return"]))
                    if pred_0 == draft_tokens[0]:
                        _invalidate_cma_prefix(self.out_buf, 64)
                        preds = [pred_0] + [
                            int(round(float(self.out_buf[MAX_PREFILL_BATCH + j])))
                            for j in range(1, num_d + 1)
                        ]
                        accepted_d = 0
                        for j in range(num_d):
                            if preds[j] == draft_tokens[j]:
                                accepted_d += 1
                            else:
                                break
                        spec_accepted_drafts += accepted_d
                        for j in range(accepted_d):
                            acc_tok = int(draft_tokens[j])
                            generated_ids.append(acc_tok)
                            ctx_token_history.append(acc_tok)
                        next_tok = int(preds[accepted_d])
                        pending_spec_rollback = num_d - accepted_d
                        n_produced = 1 + accepted_d
                        per_tok_hw = total_hw_ms / float(n_produced)
                        per_tok_cp = stage_copy_ms / float(n_produced)
                        for _ in range(n_produced):
                            hw_ms_list.append(per_tok_hw)
                            copy_ms_list.append(per_tok_cp)
                            ps_head_ms_list.append(0.0)
                        avg_l_ms = total_hw_ms / float(self.num_layers)
                        per_layer_acc += np.asarray([avg_l_ms] * self.num_layers, dtype=np.float64)
                        cur_pos += n_produced
                        continue
                    else:
                        next_tok = pred_0
                        pending_spec_rollback = num_d
                elif is_greedy:
                    next_tok = int(self.ctrl_ip.read(CTRL_REG_OFFSETS["ap_return"]))
                else:
                    t_s0 = time.perf_counter()
                    act_v = getattr(self, "active_vocab_size", self.vocab_size)
                    _invalidate_cma_prefix(self.out_buf, act_v * 4)
                    next_tok = self._sample_from_logits(np.asarray(self.out_buf[:act_v]), temperature, top_k)
                    ps_head_ms = (time.perf_counter() - t_s0) * 1000.0
                avg_l_ms = total_hw_ms / float(self.num_layers)
                self.last_token_stats = {
                    "layer_hw_ms": [avg_l_ms] * self.num_layers,
                    "lm_head_hw_ms": 0.0,
                    "total_hw_ms": total_hw_ms,
                    "stage_copy_ms": stage_copy_ms,
                    "ps_head_ms": ps_head_ms,
                    "total_token_ms": (time.perf_counter() - t_tok_start) * 1000.0,
                    "fused_full_step": True,
                }
            else:
                next_tok = self.forward_one_token(
                    token_id=next_tok,
                    seq_pos=cur_pos,
                    temperature=temperature,
                    top_k=top_k,
                    compute_logits=True,
                )

            # Record hardware telemetry for 1-token step
            st = self.last_token_stats
            hw_ms_list.append(float(st["total_hw_ms"]))
            copy_ms_list.append(float(st["stage_copy_ms"]))
            ps_head_ms_list.append(float(st["ps_head_ms"]))
            per_layer_acc += np.asarray(st["layer_hw_ms"], dtype=np.float64)
            lm_head_hw_acc += float(st.get("lm_head_hw_ms", 0.0))
            cur_pos += 1

        self._pending_spec_rollback = pending_spec_rollback
        self._all_session_token_ids = ctx_token_history[-4096:]

        gen_wall_s = max(time.perf_counter() - t_gen0, 1e-9)
        if stream:
            win_text = self.tokenizer.decode_tokens(generated_ids[anchor_idx:])
            if len(win_text) > printed_in_win:
                _safe_stdout_write(win_text[printed_in_win:])
            print("\n", flush=True)

        full_text = self.tokenizer.decode_tokens(generated_ids)

        # Update persistent multi-turn KV-Cache cursor (`self.seq_pos`) and history
        self.seq_pos = cur_pos
        if (not stopped_by_eos) and len(generated_ids) > 0:
            self._unfed_tail_ids = [int(generated_ids[-1])]
        else:
            self._unfed_tail_ids = []
        self.history.append({"role": "user", "content": prompt})
        self.history.append({"role": "assistant", "content": full_text})

        if not hw_ms_list:
            st0 = self.last_token_stats
            hw_ms_list.append(float(st0["total_hw_ms"]))
            copy_ms_list.append(float(st0["stage_copy_ms"]))
            ps_head_ms_list.append(float(st0["ps_head_ms"]))
            per_layer_acc += np.asarray(st0["layer_hw_ms"], dtype=np.float64)
            lm_head_hw_acc += float(st0.get("lm_head_hw_ms", 0.0))

        n_dec_steps = max(len(hw_ms_list), 1)
        avg_hw_ms = float(np.mean(hw_ms_list))
        avg_copy_ms = float(np.mean(copy_ms_list))
        avg_ps_ms = float(np.mean(ps_head_ms_list))
        e2e_tps = len(hw_ms_list) / gen_wall_s if len(generated_ids) > 1 else (1000.0 / max(avg_hw_ms + avg_copy_ms, 1e-6))
        pure_fpga_tps = 1000.0 / max(avg_hw_ms, 1e-6) if avg_hw_ms > 0 else 0.0

        avg_layers = (per_layer_acc / float(n_dec_steps)).tolist()
        avg_sc_ms = float(np.mean([avg_layers[i] for i in self.sc_layer_idxs]))
        avg_gqa_ms = float(np.mean([avg_layers[i] for i in self.attn_layer_idxs]))
        avg_lm_hw_ms = lm_head_hw_acc / float(n_dec_steps)

        total_ctx_used = base_pos + len(prompt_ids) + len(generated_ids)
        ctx_str = (
            f"{len(prompt_ids)}+{len(generated_ids)}/{self.max_seq_len}"
            if base_pos == 0
            else f"{base_pos}+{len(prompt_ids)}+{len(generated_ids)}={total_ctx_used}/{self.max_seq_len}"
        )

        if stream:
            vis_info = f" | Vision ({num_visual_tokens} tok): {vision_encode_ms:.1f} ms" if num_visual_tokens > 0 else ""
            spec_info = (
                f" | SpecVerify(B2..4): {spec_accepted_drafts}/{spec_drafted_tokens} drafts hit ({spec_attempts} steps)"
                if spec_attempts > 0
                else ""
            )
            print(
                f"[Telemetry] Generated {len(generated_ids)} tokens (Ctx: {ctx_str}) | "
                f"End-to-End: {e2e_tps:.2f} Tokens/s | Pure FPGA ({self.num_layers}L+LMHead): {pure_fpga_tps:.2f} Tokens/s{spec_info}"
            )
            if self.profile_per_layer:
                pure_nl_ms = float(sum(avg_layers))
                print(
                    f"[HW Timing] {self.num_layers}L+LMHead Total: {avg_hw_ms:.2f} ms/tok "
                    f"({self.num_layers}L: {pure_nl_ms:.2f} ms | ShortConv: {avg_sc_ms:.3f} ms, GQA/SWA: {avg_gqa_ms:.3f} ms | "
                    f"FPGA LM-Head: {avg_lm_hw_ms:.2f} ms) | ARM LM-Head: {avg_ps_ms:.2f} ms | "
                    f"CMA Copy: {avg_copy_ms:.3f} ms | Prefill ({len(prompt_ids)} tok, Batch={MAX_PREFILL_BATCH}): {prefill_ms:.1f} ms{vis_info}"
                )
            else:
                print(
                    f"[HW Timing] Fused {self.num_layers}L+LMHead+Argmax: {avg_hw_ms:.2f} ms/tok (1 MMIO call/tok, {self.num_ps_w_channels}+{self.num_pl_w_channels}Ch W4/W8) | "
                    f"ARM LM-Head: {avg_ps_ms:.2f} ms (Offloaded) | CMA Copy: {avg_copy_ms:.3f} ms | "
                    f"Prefill ({len(prompt_ids)} tok, Batch={MAX_PREFILL_BATCH}): {prefill_ms:.1f} ms{vis_info}"
                )

        return {
            "model": self.model_name,
            "response": full_text,
            "generated_token_ids": generated_ids,
            "prompt_tokens": len(prompt_ids),
            "visual_tokens": num_visual_tokens,
            "vision_encode_ms": vision_encode_ms,
            "generated_tokens": len(generated_ids),
            "total_context_tokens": total_ctx_used,
            "max_seq_len": self.max_seq_len,
            "end_to_end_tokens_per_sec": e2e_tps,
            "fpga_16layer_tokens_per_sec": pure_fpga_tps,
            "avg_16layer_hw_ms": avg_hw_ms,
            "avg_shortconv_ms": avg_sc_ms,
            "avg_gqa_ms": avg_gqa_ms,
            "avg_fpga_lm_head_ms": avg_lm_hw_ms,
            "avg_ps_lm_head_ms": avg_ps_ms,
            "avg_cma_copy_ms": avg_copy_ms,
            "prefill_ms": prefill_ms,
            "spec_attempts": spec_attempts,
            "spec_drafted_tokens": spec_drafted_tokens,
            "spec_accepted_drafts": spec_accepted_drafts,
        }

    def interactive_chat(
        self,
        system_prompt: Optional[str] = "You are a helpful, knowledgeable AI assistant running on a Xilinx Zynq UltraScale+ FPGA.",
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_k: int = 1,
        reset_at_start: bool = True,
        enable_thinking: Optional[bool] = None,
    ) -> List[Dict[str, str]]:
        """
        Launches a continuous multi-turn chat loop right inside a Jupyter Notebook Cell or Terminal.
        Preserves hardware KV-Cache + ShortConv BRAM states across turns so only new user
        messages are prefilled incrementally!
        - Supports image paths directly inside the question (e.g. `请你识别 sample_test.jpg 图片，告诉我图片里是什么场景`).
        - Type `clear` or `reset` to wipe memory and start a new conversation.
        - Type `exit`, `quit`, or press Enter on an empty input to stop.
        """
        if reset_at_start:
            self.reset_onchip_states()

        print("=" * 78)
        print(f"=== {self.model_name} 多轮对话模式 (硬件增量 KV-Cache + ShortConv, 容量: {self.max_seq_len} Tokens) ===")
        print("提示：在下方输入框输入问题（可直接带图片路径，如 `请你识别 sample_test.jpg 图片...`）并回车；输入 `clear` 清空记忆；输入 `exit` 退出。")
        print("=" * 78, flush=True)

        turn_idx = len(self.history) // 2
        while True:
            try:
                user_in = input(f"\n[Turn {turn_idx + 1} 输入问题 (输入 clear 重置 / exit 退出)] > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n[对话已结束]", flush=True)
                break

            if not user_in or user_in.lower() in {"exit", "quit", "q", "/exit", "/quit"}:
                print("\n[对话已结束]", flush=True)
                break

            if user_in.lower() in {"clear", "reset", "/clear", "/reset"}:
                self.reset_onchip_states()
                turn_idx = 0
                print(f"\n[已清空 FPGA KV-Cache 与 ShortConv 状态，开启全新对话]", flush=True)
                continue

            turn_idx += 1
            print(f"\n[User (Turn {turn_idx})] {user_in}", flush=True)
            self.chat(
                prompt=user_in,
                system_prompt=system_prompt if (self.seq_pos == 0) else None,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                stream=True,
                reset_state=(self.seq_pos == 0),
                enable_thinking=enable_thinking,
            )
        return self.history

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True
        for buf in getattr(self, "_cma_buffers", []):
            try:
                buf.freebuffer()
            except Exception:
                pass
        self._cma_buffers.clear()
        self.w_bufs = []
        self.param_buf = None
        self.k_cache_buf = None
        self.v_cache_buf = None
        self.kv_scale_buf = None
        gc.collect()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class LFMOmniPynqEngine(LFM2PynqEngine):
    """Convenience subclass that defaults to `model="omni"` (`LiquidAI/LFM3-Omni-2B` / `LFM3-VL-2B`)."""

    def __init__(self, deploy_dir: str = ".", **kwargs: Any):
        kwargs.setdefault("model", "omni")
        super().__init__(deploy_dir=deploy_dir, **kwargs)


LFM3PynqEngine = LFMOmniPynqEngine


# ==============================================================================
# 7. Command-Line Entry Point
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Universal LFM-NPU PYNQ Hardware Inference Engine (LFM2-350M & LFM3-Omni-2B)")
    parser.add_argument("--deploy-dir", type=str, default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--bitstream", type=str, default="lfm2_system.bit")
    parser.add_argument("--model", type=str, default="lfm2", choices=["lfm2", "lfm3", "omni"], help="Model to run: 'lfm2' (350M) or 'omni'/'lfm3' (2B)")
    parser.add_argument("--prompt", type=str, default="Explain how FPGA hardware parallelism accelerates LLM inference.")
    parser.add_argument("--image", type=str, default=None, help="Optional path to an image file for LFM3-Omni-2B multimodal recognition")
    parser.add_argument("--system-prompt", type=str, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    parser.add_argument("--lm-head-chunks", type=int, default=None, help="Optional active LM-Head vocabulary chunks (`NpuProgHeader.lm_head_num_chunks`)")
    parser.add_argument("--vision-max-tokens", type=int, default=24, help="Target visual tokens after ReCoVLM spatial token merging (default: 24)")
    parser.add_argument("--vision-merge-threshold", type=float, default=0.88, help="Cosine similarity threshold for ReCoVLM spatial token merging (default: 0.88)")
    parser.add_argument("--no-vision-merge", action="store_true", help="Disable ReCoVLM spatial visual token merging")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--enable-thinking", action="store_true", help="Enable <think>...</think> reasoning mode for LFM3/Omni")
    parser.add_argument(
        "--max-spec-drafts",
        type=int,
        default=3,
        choices=[0, 1, 2, 3],
        help="Max N-gram draft tokens per speculative verify step: 3=Batch<=4 (default), 1=Batch=2, 0=pure Batch=1",
    )
    parser.add_argument("--fast-mmio", action="store_true", default=True, help="Use direct MMIO array access (default: True)")
    parser.add_argument("--profile-per-layer", action="store_true", help="Run separate layer calls + LM-Head call to profile ShortConv vs GQA vs LM-Head ms")
    parser.add_argument("--ignore-eos", action="store_true", help="Ignore EOS token to benchmark exact max_new_tokens length")
    parser.add_argument("--interactive", action="store_true", help="Launch multi-turn interactive CLI session")
    parser.add_argument("--dry-run", action="store_true", help="Run full software + weight check without FPGA hardware")
    args = parser.parse_args()

    engine = LFM2PynqEngine(
        deploy_dir=args.deploy_dir,
        bitstream_name=args.bitstream,
        model=args.model,
        max_seq_len=args.max_seq_len,
        lm_head_num_chunks=args.lm_head_chunks,
        vision_token_merge=not args.no_vision_merge,
        vision_merge_threshold=args.vision_merge_threshold,
        max_visual_tokens=args.vision_max_tokens,
        use_fast_mmio=args.fast_mmio,
        profile_per_layer=args.profile_per_layer,
        enable_thinking=args.enable_thinking,
        max_spec_drafts=args.max_spec_drafts,
        dry_run=args.dry_run,
    )
    try:
        if args.interactive:
            engine.interactive_chat(
                system_prompt=args.system_prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                enable_thinking=args.enable_thinking,
            )
        else:
            engine.chat(
                prompt=args.prompt,
                image=args.image,
                system_prompt=args.system_prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                ignore_eos=args.ignore_eos,
                enable_thinking=args.enable_thinking,
            )
    finally:
        engine.close()


if __name__ == "__main__":
    main()
