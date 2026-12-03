# LFM-NPU：面向 Liquid AI LFM2 / LFM3 多模态大模型的 XCZU15EG 通用指令驱动 FPGA 加速器

面向 **Xilinx Zynq UltraScale+ XCZU15EG (`xczu15eg-ffvb1156-2-i`)** 的**单比特流通用指令驱动型混合大模型 FPGA NPU**，基于 **Vitis HLS C++** 从零构建，无需重编比特流即可通过片上微指令表热切换运行 **`LiquidAI/LFM2-350M`**（16 层文本大模型）与 **`LiquidAI/LFM3-Omni-2B` / `LFM3-VL-2B`**（24 层语言主干 + 14 层混合视觉编码器多模态模型），支持 **32K 上下文**、**5:3 全独占双端 DDR4 并发**与 **单遍权重扫描 `Batch=2..4` 硬件投机验证**。

> **核心收口指标（Vivado 2021.1 Post-Route 实测核验）**：
> `clk_pl_0 = 250.0 MHz` + PL DDR4 MIG `300.18 MHz` 全路径时序收敛（**`WNS = +0.055 ns`**, **`TNS = 0.000 ns`**, `0` 违例端点 / `764,278` 总端点）；仅消耗 **34.44% DSP48E2（1,215 颗）** 与 **48.10% LUT（164,148）** 实现 **`1,024 MACs/cyc`**（WP486 双路打包）；`LFM2-350M` 预测 `Batch=1` **`85.7 tok/s`**（投机 `Batch=2..4` 达 **`136–281 tok/s`**），`LFM3-Omni-2B` 预测 `Batch=1` **`21.6 tok/s`**（投机 `Batch=2..4` 达 **`34.9–74.6 tok/s`**）。

---

## 系统架构全景

```mermaid
flowchart LR
    subgraph MODEL["1. 双模型与视觉离线打包 (tools/)"]
        M1["LiquidAI/LFM2-350M\n16L (10 ShortConv + 6 GQA)\n207.6 MB/tok"] --> M3["8 通道 Mixed W4/W8\nSYM15_LUT 打包\n+ NpuProgHeader 微程序"]
        M2["LiquidAI/LFM3-Omni-2B\n24L + 14L Vision\n864.4 MB/tok"] --> M3
    end

    subgraph NPU["2. 单比特流通用 LFM-NPU (hls_src/, 250 MHz)"]
        H1["5:3 全独占双端 DDR4\nPS 5×256b + HP2 Param\nPL 1×512b@300MHz Super-Burst"] --> H2["WP486 Dual-MAC 阵列\n1,024 MACs/cyc (1,215 DSP)\n单遍 Batch=1..4 + 16路 Argmax"]
        H2 --> H3["流式 ShortConv (K=3/7)\nBlock-64 GQA + SWA(256)\n32K KV-Cache + 0拍 URAM 回滚"]
    end

    subgraph PYNQ["3. PYNQ-ZU15EG 多模态运行时 (pynq_deploy/)"]
        P1["LAYER_OP_LOAD_PROG\n单比特流无感热切换"] --> P2["4/3/2-gram 自适应草稿\nReCoVLM 视觉 Token 合并\nOpenTPU K-Smoothing"]
        P2 --> P3["CLI / JupyterLab 交互\n纯文本长生成 & 图文问答"]
    end

    MODEL --> NPU --> PYNQ
```

---

## 核心硬件与系统创新

1. **单比特流双模型无感热切换 + 共享视觉加速（`LAYER_OP_LOAD_PROG = 7`, `LAYER_OP_MATMUL = 8`）**
   - 硬件层数、维度、卷积核（`K=3` / `K=7`）、头维度（`d_h=64` / `d_h=128`）、滑窗注意力（`SWA=256`）、Sandwich RMSNorm 与 Output Gate 全部由片上微指令表（`NpuProgHeader` + `NpuLayerDesc[32]`）动态驱动，无需重刷 `.bit` 即可在 `LFM2-350M` 与 `LFM3-Omni-2B` 之间秒级切换，同时复用 `LAYER_OP_MATMUL` 加速 14 层视觉编码器（含首层 `patchifier`，59 矩阵 W8 相对 FP32 余弦相似度达 `0.999032`）。
2. **5 : 3 全独占双端 DDR4 并发 + 列对齐超级突发**
   - **PS DDR4（64-bit @ 2400 MT/s）**：5 路 256-bit 权重通道（`w0..w3` 独占 `HPC0/HPC1/HP0/HP1` 彻底解除 DDRC Port 4 拥塞，`w4` 走 `LPD`，开启 `16 KB/ch` DRAM Bank Coloring）+ 1 路 `128-bit` `S_AXI_HP2_FPD` 错峰预取量化尺度/Norm/短卷积参数。
   - **PL DDR4（2 GB 32-bit @ 2400 MT/s `MT40A512M16HA-083E`）**：1 路 `512-bit @ 300 MHz` 顺序超级突发（`LAYER_OP_INIT_PL_DDR = 6` 在线交错写入，消除跨行激活惩罚）片上解包喂给通道 `w5/w6/w7`，并承载片外 32K INT8 `V-Cache` 与视觉 W8 权重。
3. **WP486 `DSP48E2` 双路复用（`1,024 MACs/cyc`）+ 单遍 `Batch=2..4` 投机验证**
   - 利用 UltraScale+ `DSP48E2` 27×18 预加打包在 512 颗阵列 MAC DSP 上实现每拍 `1,024` 次乘加，配合 `W4_SYM15_LUT` 非均匀 4-bit 量化（FFN/LM-Head）与 W8 混合精度。
   - 仅需**单遍扫描 DDR4 权重**即可并行验证 `Batch=1..4` 步并完成 16 路原位硬件 Argmax；内置增量 `4/3/2-gram` 自适应草稿器，被拒草稿步通过片上双 `72-bit` 流水线 URAM 状态快照在 **0 额外时钟周期** 内 100% Bit-Exact 回滚。
4. **前沿算法-硬件协同算子集成（`pynq_deploy/lfm2_pynq_infer.py`）**
   - **ReCoVLM（FCCM 2026）免训练视觉 Token 空间合并**：带 $L_\infty$ 前景边缘保护的三阶段余弦合并，将视觉 Token 压缩约 50%（`56 → 28`）使多模态 Prefill 延迟减半；
   - **openTPU `q_norm / k_norm` K-Smoothing**：沿 RoPE 同频通道对 $(d, d+D/2)$ 数学恒等平滑离群值，降低 INT8 KV-Cache 量化误差；
   - **动态词表分块裁剪（`lm_head_num_chunks`）**：支持按需动态调节 `LM-Head` 词块数。

---

## 经验证的硬件资源、时序与性能指标

### 1. Vivado 2021.1 Post-Route 资源与时序（`xczu15eg-ffvb1156-2-i`，详见 `docs/reports/`）

| 指标项 | 已使用 | XCZU15EG 总量 | 占比 / 状态 |
| :--- | :---: | :---: | :---: |
| **CLB LUTs** | **164,148** | 341,280 | **48.10%** |
| **CLB Registers (FF)** | **199,976** | 682,560 | **29.30%**（`0` Latch） |
| **Block RAM Tile (BRAM36)** | **471** | 744 | **63.31%** |
| **UltraRAM (URAM288)** | **84** | 112 | **75.00%** |
| **DSP48E2** | **1,215** | 3,528 | **34.44%**（WP486 双路达 `1,024 MACs/cyc`） |
| **时钟与建立时序** | `250 MHz` PL + `300 MHz` MIG | **`WNS = +0.055 ns`** | **`TNS = 0.000 ns` / `0` 违例端点**（`764,278` 端点） |
| **脉宽检查** | `WPWS = +0.039 ns` | `TPWS = 0.000 ns` | **`0` 违例**（`224,765` 端点） |

### 2. 双模型 Dual-DDR4 Roofline 与板端实测性能（由 `tools/predict_hls_perf.py` 核验）

| 目标模型 | 单 Token 权重流量 (PS 5ch / PL 3ch) | `Batch=1` 预测速度 (E2E) | 投机 `Batch=2` (50% / 70% / 峰值) | 投机 `Batch=4` (50% / 70% / 峰值) |
| :--- | :---: | :---: | :---: | :---: |
| **`LiquidAI/LFM2-350M`** (16L, 65K) | `207.62 MB` (`129.8 / 77.9 MB`) | **`85.69 tok/s`** (`11.67 ms`, E2E `81.83`) | `120.2 / 136.2 / 160.2 tok/s` | `131.8 / 178.1 / 281.2 tok/s` |
| **`LiquidAI/LFM3-Omni-2B`** (24L, 128K) | `864.39 MB` (`540.2 / 324.2 MB`) | **`21.56 tok/s`** (`46.39 ms`, E2E `21.30`) | `30.8 / 34.9 / 41.1 tok/s` | `35.0 / 47.2 / 74.6 tok/s` |

> **说明**：升级前 V4 对称 4:4 基线已在 ZU15EG 真芯片实测跑通 `LFM3-Omni-2B` 多模态对话（`Batch=1` 实测 `13.41 tok/s`，`Prefill Batch=4` 实测 `39.4 tok/s`，ARM 耗时 `0.00 ms`）；上表为最新 5:3 独占双端 DDR4 + WP486 双路打包 + 512b PL Super-Burst 收口比特流经 5 项 Pre-Vivado HLS 门控全部 `PASS` 后的精确 Roofline 性能建模值。

---

## 仓库目录结构

```text
LFM-fpga-zu15eg/
├── README.md                              # 项目总览、架构图、指标表与全流程指南
├── LICENSE                                # MIT 开源协议
├── requirements.txt                       # Python 打包与运行时依赖
├── hls_src/                               # Vitis HLS 2021.1 核心可综合 C++ 源码（15 个文件）
│   ├── lfm2_types.h                       # 通用 NPU 微指令头、层描述符、W4_SYM15_LUT 与硬件常量
│   ├── lfm2_layer_top.{h,cpp}             # 顶层调度：5:3 双端 DDR4、单遍全层推理、投机验证、视觉 MatMul、PL-DDR 在线交错
│   ├── gemv_engine.{h,cpp}                # WP486 DSP48E2 双路复用 8 通道 W4/W8 GEMV + 512b PL 超级突发
│   ├── gqa_attention.{h,cpp}              # Block-64 Online Softmax GQA + SWA(256) + 32K KV-Cache + 0 拍状态回滚
│   ├── short_conv_coprocessor.{h,cpp}     # 流式 DATAFLOW II=1 门控因果 1D 短卷积（K=3/K=7）
│   ├── swiglu_ffn.{h,cpp}                 # 4 路并行 SwiGLU 门控前馈网络
│   ├── rope.{h,cpp}                       # 统一 Q/K 旋转位置编码（d=64 / d=128）
│   └── rmsnorm.{h,cpp}                    # 多粒度 4 路并行 RMSNorm（dim=64/128/1024/2048）
├── tb/
│   └── tb_lfm2_layer.cpp                  # 14 项全功能 HLS C-Simulation 统一测试台
├── scripts/                               # Vitis HLS & Vivado 2021.1 全自动重建脚本与物理约束
│   ├── run_csim.tcl                       # Vitis HLS C-Simulation 仿真脚本
│   ├── run_csynth.tcl                     # Vitis HLS 250 MHz C-Synthesis 综合脚本
│   ├── run_export_ip.tcl                  # 导出 Vivado IP Catalog 与 xlfm2_layer_top_hw.h
│   ├── build_pynq_vivado.tcl              # 自动创建 ZU15EG 5:3 PS+PL DDR4 Block Design、布局布线并导出 .bit/.hwh
│   ├── pin_pl_ddr4.xdc                    # ZU15EG 2GB 32-bit PL DDR4 (MT40A512M16HA-083E) 引脚约束
│   └── zu15eg_ps_preset.tcl               # XCZU15EG PS8 硬件配置预设
├── tools/                                 # 权重打包、金标准导出、Roofline 预测与模型参考
│   ├── pack_full_model_for_pynq.py        # LFM2-350M & LFM3-VL/Omni-2B 8 通道 W4/W8 权重与微程序打包工具
│   ├── setup_and_dump_golden.py           # LFM2-350M HLS C-Sim 金标准向量导出工具
│   ├── setup_and_dump_lfm3_golden.py      # LFM3-VL-2B HLS C-Sim 金标准向量导出工具
│   ├── predict_hls_perf.py                # Pre-Vivado 5 门控 HLS 报告解析与 Dual-DDR4 Roofline 预测器
│   └── model_ref/                         # LFM2 参考配置（config.json）与 PyTorch 实现（modeling_lfm2.py）
├── pynq_deploy/                           # PYNQ-ZU15EG 板端统一推理驱动与交互式演示
│   ├── README_PYNQ.md                     # 板端特性与运行命令速查
│   ├── lfm2_pynq_infer.py                 # 端到端 LFM2/LFM3 多模态引擎（投机草稿、ReCoVLM、K-Smoothing、C/NEON 视觉算子）
│   ├── lfm2_pynq_demo.ipynb               # JupyterLab 多模态问答、热切换与投机 A/B 测速 Notebook
│   ├── xlfm2_layer_top_hw.h               # AXI4-Lite 寄存器映射头文件
│   └── sample_test.jpg                    # 多模态视觉问答测试样例图
└── docs/
    ├── ARCHITECTURE.md                    # 硬件架构深度规格书（5:3 DDR4、WP486、投机回滚、通用 ISA）
    ├── RELEASE_ASSETS.md                  # GitHub Releases 比特流与 HuggingFace 权重准备说明
    └── reports/                           # Vivado 2021.1 布局布线与 HLS 顶层综合实测报告
```

---

## 快速开始

### 1. 模型权重打包与金标准生成（PC）

```bash
pip install -r requirements.txt

# 打包 LFM2-350M 为 8 通道 W4/W8 硬件格式（自动从 HuggingFace 加载 LiquidAI/LFM2-350M）
python tools/pack_full_model_for_pynq.py

# 打包 LFM3-VL-2B / LFM3-Omni-2B（先将官方模型下载至 models/LFM3-VL-2B）
python tools/pack_full_model_for_pynq.py --pack-lfm3 --lfm3-model-dir models/LFM3-VL-2B

# 可选：导出 C-Sim 金标准向量（用于 Vitis HLS C-Simulation 验证）
python tools/setup_and_dump_golden.py
python tools/setup_and_dump_lfm3_golden.py
```

### 2. Vitis HLS 仿真/综合 与 Vivado 2021.1 一键生成比特流

```bash
# Step 1 (可选): 运行 14 项 HLS C-Simulation 功能验证
vitis_hls -f scripts/run_csim.tcl

# Step 2: 250 MHz HLS C-Synthesis 综合
vitis_hls -f scripts/run_csynth.tcl

# Step 3: 解析综合报告并执行 5 项 Pre-Vivado 硬件门控与 Roofline 性能预测
python tools/predict_hls_perf.py

# Step 4: 导出 Vivado IP Catalog 与 AXI-Lite 头文件
vitis_hls -f scripts/run_export_ip.tcl

# Step 5: 一键创建 ZU15EG 5:3 PS+PL DDR4 工程、布局布线并导出 pynq_deploy/lfm2_system.{bit,hwh}
vivado -mode batch -source scripts/build_pynq_vivado.tcl
```

### 3. PYNQ-ZU15EG 板端运行

从 **GitHub Releases** 下载（或由上一步自编译）`lfm2_system.bit` 与 `lfm2_system.hwh` 放入 `pynq_deploy/`，并上传打包好的 `weights/`（及/或 `weights_lfm3/`、`tokenizer/`），参见 [`docs/RELEASE_ASSETS.md`](docs/RELEASE_ASSETS.md)：

```bash
cd pynq_deploy

# 1. LFM3-Omni-2B 多模态图文问答（默认开启 Batch=2..4 自适应投机加速）
sudo python3 lfm2_pynq_infer.py --model omni --image sample_test.jpg \
    --prompt "请用中文详细描述这张图片里的场景与细节。"

# 2. LFM3-Omni-2B 纯文本长生成（--max-spec-drafts 0 可切回纯 Batch=1 对比）
sudo python3 lfm2_pynq_infer.py --model omni --max-new-tokens 512 --max-spec-drafts 3 \
    --prompt "Explain how FPGA dataflow pipelines and dual-DDR4 burst memory accelerate LLM inference."

# 3. LFM2-350M 极速模型多轮交互对话（单比特流热切换）
sudo python3 lfm2_pynq_infer.py --model lfm2 --interactive --max-new-tokens 512
```

也可直接在板端 JupyterLab 中打开 [`pynq_deploy/lfm2_pynq_demo.ipynb`](pynq_deploy/lfm2_pynq_demo.ipynb) 进行可视化交互与投机 A/B 测速。

---

## 致谢与参考

- **基础模型**：感谢 [Liquid AI](https://www.liquid.ai/) 开源的 `LFM2-350M`、`LFM3-VL-2B` 与 `LFM3-Omni-2B` 混合架构模型（模型权重使用请遵循原模型对应许可协议）。
- **硬件架构与优化灵感**：
  - Xilinx WP486（`DSP48E2` 27×18 双路 INT8 乘加打包）与 UG1085（Zynq UltraScale+ DDRC 端口拓扑）；
  - `openTPU`（列对齐交错超级突发与 `q_norm/k_norm` RoPE 同频对 K-Smoothing）；
  - `Hummingbird`（ICCAD 2025，高带宽 DDR 顺序访问优化）；
  - `ReCoVLM`（FCCM 2026，免训练视觉 Token 空间合并）。
- 本仓库全部硬件 HLS/Tcl 代码与运行时源码采用 [MIT License](LICENSE) 开源。
