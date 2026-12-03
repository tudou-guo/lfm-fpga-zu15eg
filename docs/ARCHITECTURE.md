# LFM-NPU 通用指令驱动型混合大模型 FPGA 架构深度说明

本文档记录 `LFM-fpga-zu15eg`（目标器件 Xilinx Zynq UltraScale+ `xczu15eg-ffvb1156-2-i`）的通用微指令集、5:3 双端 DDR4 存储子系统、WP486 双路 MAC GEMV 引擎以及 0 周期投机回滚机制。

---

## 1. 单比特流双模型兼容与通用微指令架构（`hls_src/lfm2_types.h`）

LFM-NPU 通过 `LAYER_OP_LOAD_PROG = 7` 动态载入 `NpuProgHeader` 与最多 `32` 条 `NpuLayerDesc` 层描述符，在不重新综合任何硬件逻辑的前提下统一覆盖三类架构：

| 目标模型 | 层数与混合拓扑 | `H` / `FFN` | ShortConv 核 | GQA 头配置 | 特殊特性 | 词表 |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| **`LiquidAI/LFM2-350M`** | 16L（10 ShortConv + 6 GQA） | `1024 / 4608` | `K=3` | `16Q / 8KV, d_h=64` | Full Attention, Per-Head QK-Norm | `65,536` |
| **`LiquidAI/LFM3-Omni-2B` / `VL-2B`** | 24L（16 ShortConv + 8 GQA） | `2048 / 7680` | `K=7` | `16Q / 4KV, d_h=128` | Full + SWA (`W=256`), Sandwich RMSNorm, Output Gate | `128,000` |
| **`Lfm3VisionEncoder`** | 14L 混合视觉编码器（59 个 W8 矩阵） | `1024 / 2560` | — | `16Q / 8KV, d_h=64` | 复用 `LAYER_OP_MATMUL = 8` (`MAX_MATMUL_BATCH=32`) | — |

### 关键控制操作码（`op_mode`）
- `LAYER_OP_FULL_STEP`：单次 MMIO 发射完成全模型 16/24 层推理 + LM-Head 分块投影 + 16 路原位硬件 Argmax（返回 `ap_return` 下一 token ID，ARM 侧 0 中间介入）；
- `LAYER_OP_INIT_PL_DDR = 6`：硬件 DMA 在线交错写入，将 PS 侧 `w0..w3` 暂存的 PL 权重按列对齐超级突发交错写入 2 GB PL DDR4（磁盘权重格式 100% 向后兼容）；
- `LAYER_OP_LOAD_PROG = 7`：热加载新模型的 `NpuProgHeader` 与 `NpuLayerDesc[]`，实现单比特流双模型秒级切换；
- `LAYER_OP_MATMUL = 8`：通用大批量 W8 矩阵乘（最高 `Batch=32`），驱动 14 层视觉编码器与 `patchifier`。

---

## 2. 5 : 3 全独占双端 DDR4 并发与 Bank Coloring（`scripts/build_pynq_vivado.tcl`）

大模型自回归解码受限于片外权重带宽。本系统充分挖掘 ZU15EG 双端 DDR4（PS 64-bit 4 GB + PL 32-bit 2 GB）物理拓扑：

1. **PS DDR4 端（5 路 256-bit 权重 + 1 路 128-bit 参数）**：
   - 根据 UG1085 DDRC 端口映射，`HP1` 与 `HP2` 共享 DDRC Port 4。本设计将 `w0..w3` 分别映射至 `S_AXI_HPC0_FPD`、`S_AXI_HPC1_FPD`、`S_AXI_HP0_FPD`、`S_AXI_HP1_FPD`（非一致性直通），`w4` 走 `LPD`，彻底消除 Port 4 双权重抢占；
   - `S_AXI_HP2_FPD` 仅承担轻量级 `m_axi_gmem_param`（128-bit 量化尺度、Norm 与短卷积权重），错峰预取不阻塞主权重流；
   - 各通道施加 `16 KB/ch` DRAM Bank Coloring 偏移，最大化 Open-Row 命中率。
2. **PL DDR4 端（1 路 512-bit @ 300 MHz 超级突发 → 喂给 `w5/w6/w7`）**：
   - 采用单颗 `MT40A512M16HA-083E`（32-bit DDR4-2400，2 GB），通过 `LAYER_OP_INIT_PL_DDR` 将 3 路 PL 权重按字交错排布于连续线性地址；
   - 推理时 `gemv_burst_load_pl_3ch` 在单一 `512-bit` AXI 端口发起长顺序突发读取，片上 `II=1` 解包分发至 `w_fifo5..w_fifo7`，消除多路乱序导致的 Row-Buffer Thrashing；
   - PL DDR4 同时承载 32K 长上下文 INT8 `V-Cache`（`K-Cache` 在 PS DDR4，实现读写并发）与视觉编码器 W8 权重。

---

## 3. WP486 双路 MAC 阵列与 0 周期投机回滚（`hls_src/gemv_engine.cpp`, `gqa_attention.cpp`）

- **WP486 27×18 双路打包（`1,024 MACs/cyc`）**：8 通道并行 GEMV 引擎通过 `DSP48E2` 预加器在单颗 DSP 上同时执行 2 路 INT8×INT8 乘加，512 颗阵列 MAC DSP 即可在 `250 MHz` 提供 `512 GOPS` 真实峰值算力（整系统仅用 `1,215` 颗 DSP = `34.44%`）。
- **Mixed W4 (`SYM15_LUT`) / W8 量化**：对参数占比最大的 FFN（`w1/w2/w3`）与 `LM-Head` 采用 15 级零偏对称非均匀 4-bit LUT 量化（`[-127, -92, -65, -45, -29, -17, -7, 0, 7, 17, 29, 45, 65, 92, 127]`），注意力投影与短卷积保持 W8，兼顾 2× 带宽节省与生成质量。
- **单遍 `Batch=1..4` 投机验证与 0 拍回滚**：
  - `Batch=2` 与 `Batch=4` 验证计算时间（`20.30 ms` / `27.05 ms` on 2B）均小于 DDR4 单遍权重扫描时间（`41.49 ms`），实现近乎“免费”的多 Token 并行验证；
  - 片上采用双 `72-bit` 流水线 URAM 快照保存 ShortConv 历史状态，遇到草稿拒绝时在 **0 额外时钟周期** 内回滚至最后接受步，数学上与 `Batch=1` 100% 逐比特等价。

---

## 4. 关键验证门控（`tools/predict_hls_perf.py`, `tb/tb_lfm2_layer.cpp`）

1. **HLS C-Simulation（14/14 PASS）**：覆盖 LFM2-350M ShortConv/GQA、LFM3-2B K=7/d=128/SWA/Sandwich-Norm、Vision MatMul 与 `Batch=2..4` 投机回滚。
2. **Pre-Vivado 5 门控检查**：自动核验 HLS 预估主频（`3.392 ns < 4.00 ns`）、资源上限、5:3 AXI 位宽与 Dual-MAC/InPlaceArgmax 综合属性、PS/PL DATAFLOW 平衡度及全部 8 个 URAM 模块 OREG+MUX 流水深度。
3. **Vivado 2021.1 Post-Route 签核**：`WNS = +0.055 ns`, `TNS = 0.000 ns`, `WPWS = +0.039 ns`, `0` 违例端点。
