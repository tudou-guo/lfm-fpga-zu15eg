# 二进制部署产物与大模型权重说明（GitHub Releases）

为保持 Git 仓库轻量与版本历史清晰，本仓库仅托管纯源码（Vitis HLS C++ 硬件代码、C-Sim 测试台、Vivado/HLS Tcl 一键重建脚本、权重打包脚本与 PYNQ 板端运行时）。

## 1. GitHub Releases 预编译硬件比特流

| 文件名 | 大小 | 说明 | 放置路径 | 生成方式 |
| :--- | :---: | :--- | :--- | :--- |
| `lfm2_system.bit` | ~27.4 MB | XCZU15EG 250 MHz 通用 LFM-NPU 比特流（单比特流支持 `LFM2-350M` & `LFM3-Omni-2B` 热切换 + 视觉加速） | `pynq_deploy/lfm2_system.bit` | `vitis_hls` + `vivado -mode batch -source scripts/build_pynq_vivado.tcl` |
| `lfm2_system.hwh` | ~735 KB | 对应比特流的 Vivado 硬件交接文件（PYNQ Overlay 必需） | `pynq_deploy/lfm2_system.hwh` | 同上，随 `.bit` 自动导出 |

## 2. 模型权重准备（请从 Liquid AI 官方获取并离线打包）

由于预训练权重体积较大（`LFM2-350M` 约 700 MB，`LFM3-Omni-2B / LFM3-VL-2B` 约 4 GB），且遵循原模型授权协议，本仓库**不直接分发大模型权重**。请在 PC 端通过 `tools/pack_full_model_for_pynq.py` 一键转换为 8 通道硬件格式：

```bash
# 1. 打包 LiquidAI/LFM2-350M（输出至 pynq_deploy/weights/ 与 pynq_deploy/tokenizer/）
python tools/pack_full_model_for_pynq.py

# 2. 打包 LiquidAI/LFM3-VL-2B / LFM3-Omni-2B（先下载官方权重至 models/LFM3-VL-2B）
python tools/pack_full_model_for_pynq.py --pack-lfm3 --lfm3-model-dir models/LFM3-VL-2B
```

随后将生成的 `pynq_deploy/weights/`（及/或 `pynq_deploy/weights_lfm3/`、`pynq_deploy/tokenizer/`）与 Releases 中的 `lfm2_system.{bit,hwh}` 一同上传到 PYNQ-ZU15EG 开发板即可运行。

> **板端 CMA 内存提示**：运行 `LFM3-Omni-2B` 需确保开发板 Linux 内核启动参数开启足够 CMA（建议 `cma=1024M`）。
