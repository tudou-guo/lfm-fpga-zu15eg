# 通用指令驱动型 LFM-NPU PYNQ 板端部署包 (`xczu15eg-ffvb1156-2-i` @ 250 MHz, 32K Context)

本目录包含 **通用指令驱动型 LFM-NPU** 在 **Xilinx Zynq UltraScale+ XCZU15EG** PYNQ 开发板上运行 **`LiquidAI/LFM2-350M`**（16 层，65K 词表）与 **`LiquidAI/LFM3-Omni-2B`**（24 层语言主干 + 14 层混合视觉编码器，128K 词表）高吞吐多模态推理所需的全部交付物。

## 1. 核心硬件与系统特性

1. **5 : 3 全独占双端 DDR4 并发 + 错峰参数预取**：
   - **PS DDR4**（64-bit @ 2400 MT/s）：5 路 256-bit 权重读通道（`w0..w3` 走 `HPC0/HPC1/HP0/HP1`，`w4` 走 `LPD`，开启 `16 KB/ch` DRAM Bank Coloring）+ 1 路 `128-bit` `S_AXI_HP2_FPD` 错峰预取 `wscales`/Norm/短卷积参数（避免 DDRC Port 4 并发抢占）。
   - **PL DDR4**（32-bit @ 2400 MT/s，2 GB）：1 路 `512-bit @ 300 MHz` 超级突发口在片上解包喂给通道 `5/6/7`，并承载片外 INT8 `V-Cache` 与视觉 W8 权重分片。
2. **WP486 `DSP48E2` 27×18 双路复用（`1,024 MACs/cyc`）+ 单遍权重扫描 `Batch=2..4` 投机验证**：
   - 在 `512` 颗阵列 MAC DSP 上实现每拍 `1,024` 次乘加，支持 `Batch=1..4` **单遍扫描 DDR4 权重**完成全层推理与 16 路原位硬件 Argmax。
   - 内置增量 `4/3/2-gram` 自适应草稿器：匹配到候选词时自动发射 `Batch=2..4`（`1..3` 个草稿词）并行验证；被拒草稿步通过片上双 `72-bit` 流水线 URAM 状态快照在 **0 额外时钟周期** 内回滚（100% Bit-Exact）。
3. **单比特流双模型热切换（`LAYER_OP_LOAD_PROG = 7`）与多模态视觉加速（`LAYER_OP_MATMUL = 8`）**：
   - 无需重刷 Bit 流、无需重打包现有 `weights/` 与 `weights_lfm3/` 权重，即可在 `LFM2-350M` 与 `LFM3-Omni-2B` 之间动态热切换。

## 2. 目录关键文件

- `lfm2_system.bit` / `lfm2_system.hwh`：Vivado 2021.1 收敛导出的 PYNQ Overlay 比特流与硬件描述文件（`clk_pl_0 = 250 MHz`, `WNS = +0.055 ns`, `WHS = +0.010 ns`）。
- `xlfm2_layer_top_hw.h`：Vitis HLS 导出的 AXI-Lite 寄存器偏移头文件（`s_axi_control` @ `0xA000_0000`, `s_axi_control_r` @ `0xA001_0000`）。
- `lfm2_pynq_infer.py`：端到端 PYNQ 硬件推理引擎（`LFM2PynqEngine` / `LFMOmniPynqEngine`）与命令行工具。
- `lfm2_pynq_demo.ipynb`：板端 JupyterLab 交互式演示 Notebook（含模型热切换、多模态图片问答、`Batch=1` vs `Batch=2..4` 投机 A/B 实测与多轮对话）。
- `weights/`：`LFM2-350M` 8 通道硬件权重包（`gmem_w0_v3.bin .. gmem_w7_v3.bin`、`gmem_param_v3.bin`、`embed_tokens.npy`）。
- `weights_lfm3/`：`LFM3-Omni-2B` 24 层语言 + 14 层视觉 8 通道硬件权重包（需板端开启 `cma=1024M`）。

## 3. 板端运行命令示例

```bash
cd /home/xilinx/jupyter_notebooks/pynq_deploy   # 或你的板端部署目录

# 1. 运行 LFM3-Omni-2B 多模态图文识别（默认开启 Batch=2..4 自适应投机加速）
sudo python3 lfm2_pynq_infer.py --model omni --image sample_test.jpg \
    --prompt "请用中文详细描述这张图片里的场景、交通标志形状颜色以及上面的英文单词。"

# 2. 运行 LFM3-Omni-2B 纯文本长生成（可通过 --max-spec-drafts 0 切换纯 Batch=1 保底测速）
sudo python3 lfm2_pynq_infer.py --model omni --max-new-tokens 512 --max-spec-drafts 3 \
    --prompt "Explain how FPGA dataflow pipelines and dual-DDR4 burst memory accelerate LLM inference."

# 3. 运行 LFM2-350M 极速模型多轮交互对话
sudo python3 lfm2_pynq_infer.py --model lfm2 --interactive --max-new-tokens 512
```
