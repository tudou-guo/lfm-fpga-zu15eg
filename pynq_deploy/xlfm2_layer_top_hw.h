// ==============================================================
// Vitis HLS - High-Level Synthesis from C, C++ and OpenCL v2021.1 (64-bit)
// Copyright 1986-2021 Xilinx, Inc. All Rights Reserved.
// ==============================================================
// control
// 0x00 : Control signals
//        bit 0  - ap_start (Read/Write/COH)
//        bit 1  - ap_done (Read/COR)
//        bit 2  - ap_idle (Read)
//        bit 3  - ap_ready (Read/COR)
//        bit 7  - auto_restart (Read/Write)
//        others - reserved
// 0x04 : Global Interrupt Enable Register
//        bit 0  - Global Interrupt Enable (Read/Write)
//        others - reserved
// 0x08 : IP Interrupt Enable Register (Read/Write)
//        bit 0  - enable ap_done interrupt (Read/Write)
//        bit 1  - enable ap_ready interrupt (Read/Write)
//        others - reserved
// 0x0c : IP Interrupt Status Register (Read/TOW)
//        bit 0  - ap_done (COR/TOW)
//        bit 1  - ap_ready (COR/TOW)
//        others - reserved
// 0x10 : Data signal of ap_return
//        bit 31~0 - ap_return[31:0] (Read)
// 0x18 : Data signal of layer_idx
//        bit 31~0 - layer_idx[31:0] (Read/Write)
// 0x1c : reserved
// 0x20 : Data signal of pos_id
//        bit 31~0 - pos_id[31:0] (Read/Write)
// 0x24 : reserved
// 0x28 : Data signal of kv_seq_cap
//        bit 31~0 - kv_seq_cap[31:0] (Read/Write)
// 0x2c : reserved
// 0x30 : Data signal of op_mode
//        bit 31~0 - op_mode[31:0] (Read/Write)
// 0x34 : reserved
// 0x38 : Data signal of flags
//        bit 31~0 - flags[31:0] (Read/Write)
// 0x3c : reserved
// (SC = Self Clear, COR = Clear on Read, TOW = Toggle on Write, COH = Clear on Handshake)

#define XLFM2_LAYER_TOP_CONTROL_ADDR_AP_CTRL         0x00
#define XLFM2_LAYER_TOP_CONTROL_ADDR_GIE             0x04
#define XLFM2_LAYER_TOP_CONTROL_ADDR_IER             0x08
#define XLFM2_LAYER_TOP_CONTROL_ADDR_ISR             0x0c
#define XLFM2_LAYER_TOP_CONTROL_ADDR_AP_RETURN       0x10
#define XLFM2_LAYER_TOP_CONTROL_BITS_AP_RETURN       32
#define XLFM2_LAYER_TOP_CONTROL_ADDR_LAYER_IDX_DATA  0x18
#define XLFM2_LAYER_TOP_CONTROL_BITS_LAYER_IDX_DATA  32
#define XLFM2_LAYER_TOP_CONTROL_ADDR_POS_ID_DATA     0x20
#define XLFM2_LAYER_TOP_CONTROL_BITS_POS_ID_DATA     32
#define XLFM2_LAYER_TOP_CONTROL_ADDR_KV_SEQ_CAP_DATA 0x28
#define XLFM2_LAYER_TOP_CONTROL_BITS_KV_SEQ_CAP_DATA 32
#define XLFM2_LAYER_TOP_CONTROL_ADDR_OP_MODE_DATA    0x30
#define XLFM2_LAYER_TOP_CONTROL_BITS_OP_MODE_DATA    32
#define XLFM2_LAYER_TOP_CONTROL_ADDR_FLAGS_DATA      0x38
#define XLFM2_LAYER_TOP_CONTROL_BITS_FLAGS_DATA      32

// control_r
// 0x00 : reserved
// 0x04 : reserved
// 0x08 : reserved
// 0x0c : reserved
// 0x10 : Data signal of x_in_ddr
//        bit 31~0 - x_in_ddr[31:0] (Read/Write)
// 0x14 : Data signal of x_in_ddr
//        bit 31~0 - x_in_ddr[63:32] (Read/Write)
// 0x18 : reserved
// 0x1c : Data signal of out_ddr
//        bit 31~0 - out_ddr[31:0] (Read/Write)
// 0x20 : Data signal of out_ddr
//        bit 31~0 - out_ddr[63:32] (Read/Write)
// 0x24 : reserved
// 0x28 : Data signal of state_io_ddr
//        bit 31~0 - state_io_ddr[31:0] (Read/Write)
// 0x2c : Data signal of state_io_ddr
//        bit 31~0 - state_io_ddr[63:32] (Read/Write)
// 0x30 : reserved
// 0x34 : Data signal of kv_scale_ddr
//        bit 31~0 - kv_scale_ddr[31:0] (Read/Write)
// 0x38 : Data signal of kv_scale_ddr
//        bit 31~0 - kv_scale_ddr[63:32] (Read/Write)
// 0x3c : reserved
// 0x40 : Data signal of w0_ddr
//        bit 31~0 - w0_ddr[31:0] (Read/Write)
// 0x44 : Data signal of w0_ddr
//        bit 31~0 - w0_ddr[63:32] (Read/Write)
// 0x48 : reserved
// 0x4c : Data signal of w1_ddr
//        bit 31~0 - w1_ddr[31:0] (Read/Write)
// 0x50 : Data signal of w1_ddr
//        bit 31~0 - w1_ddr[63:32] (Read/Write)
// 0x54 : reserved
// 0x58 : Data signal of w2_ddr
//        bit 31~0 - w2_ddr[31:0] (Read/Write)
// 0x5c : Data signal of w2_ddr
//        bit 31~0 - w2_ddr[63:32] (Read/Write)
// 0x60 : reserved
// 0x64 : Data signal of w3_ddr
//        bit 31~0 - w3_ddr[31:0] (Read/Write)
// 0x68 : Data signal of w3_ddr
//        bit 31~0 - w3_ddr[63:32] (Read/Write)
// 0x6c : reserved
// 0x70 : Data signal of w4_ddr
//        bit 31~0 - w4_ddr[31:0] (Read/Write)
// 0x74 : Data signal of w4_ddr
//        bit 31~0 - w4_ddr[63:32] (Read/Write)
// 0x78 : reserved
// 0x7c : Data signal of w5_ddr
//        bit 31~0 - w5_ddr[31:0] (Read/Write)
// 0x80 : Data signal of w5_ddr
//        bit 31~0 - w5_ddr[63:32] (Read/Write)
// 0x84 : reserved
// 0x88 : Data signal of w6_ddr
//        bit 31~0 - w6_ddr[31:0] (Read/Write)
// 0x8c : Data signal of w6_ddr
//        bit 31~0 - w6_ddr[63:32] (Read/Write)
// 0x90 : reserved
// 0x94 : Data signal of w7_ddr
//        bit 31~0 - w7_ddr[31:0] (Read/Write)
// 0x98 : Data signal of w7_ddr
//        bit 31~0 - w7_ddr[63:32] (Read/Write)
// 0x9c : reserved
// 0xa0 : Data signal of param_ddr
//        bit 31~0 - param_ddr[31:0] (Read/Write)
// 0xa4 : Data signal of param_ddr
//        bit 31~0 - param_ddr[63:32] (Read/Write)
// 0xa8 : reserved
// 0xac : Data signal of k_cache_ddr
//        bit 31~0 - k_cache_ddr[31:0] (Read/Write)
// 0xb0 : Data signal of k_cache_ddr
//        bit 31~0 - k_cache_ddr[63:32] (Read/Write)
// 0xb4 : reserved
// 0xb8 : Data signal of v_cache_ddr
//        bit 31~0 - v_cache_ddr[31:0] (Read/Write)
// 0xbc : Data signal of v_cache_ddr
//        bit 31~0 - v_cache_ddr[63:32] (Read/Write)
// 0xc0 : reserved
// (SC = Self Clear, COR = Clear on Read, TOW = Toggle on Write, COH = Clear on Handshake)

#define XLFM2_LAYER_TOP_CONTROL_R_ADDR_X_IN_DDR_DATA     0x10
#define XLFM2_LAYER_TOP_CONTROL_R_BITS_X_IN_DDR_DATA     64
#define XLFM2_LAYER_TOP_CONTROL_R_ADDR_OUT_DDR_DATA      0x1c
#define XLFM2_LAYER_TOP_CONTROL_R_BITS_OUT_DDR_DATA      64
#define XLFM2_LAYER_TOP_CONTROL_R_ADDR_STATE_IO_DDR_DATA 0x28
#define XLFM2_LAYER_TOP_CONTROL_R_BITS_STATE_IO_DDR_DATA 64
#define XLFM2_LAYER_TOP_CONTROL_R_ADDR_KV_SCALE_DDR_DATA 0x34
#define XLFM2_LAYER_TOP_CONTROL_R_BITS_KV_SCALE_DDR_DATA 64
#define XLFM2_LAYER_TOP_CONTROL_R_ADDR_W0_DDR_DATA       0x40
#define XLFM2_LAYER_TOP_CONTROL_R_BITS_W0_DDR_DATA       64
#define XLFM2_LAYER_TOP_CONTROL_R_ADDR_W1_DDR_DATA       0x4c
#define XLFM2_LAYER_TOP_CONTROL_R_BITS_W1_DDR_DATA       64
#define XLFM2_LAYER_TOP_CONTROL_R_ADDR_W2_DDR_DATA       0x58
#define XLFM2_LAYER_TOP_CONTROL_R_BITS_W2_DDR_DATA       64
#define XLFM2_LAYER_TOP_CONTROL_R_ADDR_W3_DDR_DATA       0x64
#define XLFM2_LAYER_TOP_CONTROL_R_BITS_W3_DDR_DATA       64
#define XLFM2_LAYER_TOP_CONTROL_R_ADDR_W4_DDR_DATA       0x70
#define XLFM2_LAYER_TOP_CONTROL_R_BITS_W4_DDR_DATA       64
#define XLFM2_LAYER_TOP_CONTROL_R_ADDR_W5_DDR_DATA       0x7c
#define XLFM2_LAYER_TOP_CONTROL_R_BITS_W5_DDR_DATA       64
#define XLFM2_LAYER_TOP_CONTROL_R_ADDR_W6_DDR_DATA       0x88
#define XLFM2_LAYER_TOP_CONTROL_R_BITS_W6_DDR_DATA       64
#define XLFM2_LAYER_TOP_CONTROL_R_ADDR_W7_DDR_DATA       0x94
#define XLFM2_LAYER_TOP_CONTROL_R_BITS_W7_DDR_DATA       64
#define XLFM2_LAYER_TOP_CONTROL_R_ADDR_PARAM_DDR_DATA    0xa0
#define XLFM2_LAYER_TOP_CONTROL_R_BITS_PARAM_DDR_DATA    64
#define XLFM2_LAYER_TOP_CONTROL_R_ADDR_K_CACHE_DDR_DATA  0xac
#define XLFM2_LAYER_TOP_CONTROL_R_BITS_K_CACHE_DDR_DATA  64
#define XLFM2_LAYER_TOP_CONTROL_R_ADDR_V_CACHE_DDR_DATA  0xb8
#define XLFM2_LAYER_TOP_CONTROL_R_BITS_V_CACHE_DDR_DATA  64

