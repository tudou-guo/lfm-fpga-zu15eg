# ==============================================================================
# File: build_pynq_vivado.tcl
# Stage 5 (V3): Automated Vivado 2021.1 PYNQ Hardware Project & Bitstream
# Target Device : xczu15eg-ffvb1156-2-i
# Block Design  : lfm2_system (V3 Dual PS+PL DDR4 Subsystem:
#                 4x 128-bit S_AXI_HP0..3_FPD + 2GB 256-bit @ 300MHz PL DDR4 MIG)
# Deliverables  : pynq_deploy/lfm2_system.bit + pynq_deploy/lfm2_system.hwh
# ==============================================================================

set mode "full"
if {$argc > 0} {
    set mode [lindex $argv 0]
}

set script_dir   [file dirname [file normalize [info script]]]
set ws_root      [file normalize [file join $script_dir ..]]
set ip_repo_dir  "$ws_root/hls_proj_csynth/solution1/impl/ip"
set proj_dir     "$ws_root/vp"
set proj_name    "vp"
set bd_name      "lfm2_system"
set out_dir      "$ws_root/pynq_deploy"
set target_part  "xczu15eg-ffvb1156-2-i"

file mkdir $out_dir

if {![file exists "$ip_repo_dir/component.xml"]} {
    error "Exported HLS IP not found at $ip_repo_dir/component.xml! Run scripts/run_export_ip.tcl first."
}

if {$mode ne "impl_only"} {
    puts {==========================================================================}
    puts { [Step 1/4] Creating Vivado Project & Building Block Design (lfm2_system)}
    puts {==========================================================================}

    source "$script_dir/zu15eg_ps_preset.tcl"

    create_project -force $proj_name $proj_dir -part $target_part
    set_property ip_repo_paths [list $ip_repo_dir] [current_project]
    update_ip_catalog -rebuild

    # Add PL DDR4 physical pin constraints (`scripts/pin_pl_ddr4.xdc`)
    add_files -fileset constrs_1 -norecurse "$script_dir/pin_pl_ddr4.xdc"

    create_bd_design $bd_name

    # 1.0 External PL DDR4 Interface & Clock / Reset Ports (matching `pin_pl_ddr4.xdc`)
    set C0_DDR4_0 [create_bd_intf_port -mode Master -vlnv xilinx.com:interface:ddr4_rtl:1.0 C0_DDR4_0]
    set C0_SYS_CLK_0 [create_bd_intf_port -mode Slave -vlnv xilinx.com:interface:diff_clock_rtl:1.0 C0_SYS_CLK_0]
    set_property -dict [list CONFIG.FREQ_HZ {200120000}] $C0_SYS_CLK_0
    set sys_rst [create_bd_port -dir I sys_rst]

    # 1.1 Zynq UltraScale+ MPSoC PS (`zynq_ultra_ps_e_0`) with exact ZU15EG board preset
    set ps_0 [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:3.3 zynq_ultra_ps_e_0]
    apply_zu15eg_board_ps_preset $ps_0

    set_property -dict [list \
        CONFIG.PSU__USE__CLK0 {1} \
        CONFIG.PSU__CRL_APB__PL0_REF_CTRL__SRCSEL {IOPLL} \
        CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {250} \
        CONFIG.PSU__USE__FABRIC__RST {1} \
        CONFIG.PSU__USE__M_AXI_GP0 {1} \
        CONFIG.PSU__MAXIGP0__DATA_WIDTH {128} \
        CONFIG.PSU__USE__M_AXI_GP1 {0} \
        CONFIG.PSU__USE__M_AXI_GP2 {0} \
        CONFIG.PSU__USE__S_AXI_GP0 {1} \
        CONFIG.PSU__SAXIGP0__DATA_WIDTH {128} \
        CONFIG.PSU__FPDMASTERS_COHERENCY {0} \
        CONFIG.PSU__USE__S_AXI_GP1 {1} \
        CONFIG.PSU__SAXIGP1__DATA_WIDTH {128} \
        CONFIG.PSU__USE__S_AXI_GP2 {1} \
        CONFIG.PSU__SAXIGP2__DATA_WIDTH {128} \
        CONFIG.PSU__USE__S_AXI_GP3 {1} \
        CONFIG.PSU__SAXIGP3__DATA_WIDTH {128} \
        CONFIG.PSU__USE__S_AXI_GP4 {1} \
        CONFIG.PSU__SAXIGP4__DATA_WIDTH {128} \
        CONFIG.PSU__USE__S_AXI_GP5 {1} \
        CONFIG.PSU__SAXIGP5__DATA_WIDTH {128} \
        CONFIG.PSU__USE__IRQ0 {1} \
    ] $ps_0

    # 1.2 PL DDR4 MIG Controller (`ddr4_0`: 2GB MT40A512M16HA-083E, 32-bit DDR4-2400, 256-bit AXI @ 300MHz)
    set ddr4_0 [create_bd_cell -type ip -vlnv xilinx.com:ip:ddr4:2.2 ddr4_0]
    set_property -dict [list \
        CONFIG.C0.BANK_GROUP_WIDTH {1} \
        CONFIG.C0.DDR4_AxiAddressWidth {31} \
        CONFIG.C0.DDR4_AxiDataWidth {256} \
        CONFIG.C0.DDR4_CLKOUT0_DIVIDE {5} \
        CONFIG.C0.DDR4_CasWriteLatency {12} \
        CONFIG.C0.DDR4_DataWidth {32} \
        CONFIG.C0.DDR4_InputClockPeriod {4997} \
        CONFIG.C0.DDR4_MemoryPart {MT40A512M16HA-083E} \
        CONFIG.C0.DDR4_TimePeriod {833} \
    ] $ddr4_0

    # 1.3 Reset Logic for PS 250MHz domain (`rst_ps8_250M`) & PL DDR4 300MHz domain (`rst_ddr_inv`, `rst_or`, `rst_inv`)
    set rst_0 [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 rst_ps8_250M]

    set rst_ddr_inv [create_bd_cell -type ip -vlnv xilinx.com:ip:util_vector_logic:2.0 rst_ddr_inv]
    set_property -dict [list CONFIG.C_OPERATION {not} CONFIG.C_SIZE {1}] $rst_ddr_inv

    set rst_or [create_bd_cell -type ip -vlnv xilinx.com:ip:util_vector_logic:2.0 rst_or]
    set_property -dict [list CONFIG.C_OPERATION {or} CONFIG.C_SIZE {1}] $rst_or

    set rst_inv [create_bd_cell -type ip -vlnv xilinx.com:ip:util_vector_logic:2.0 rst_inv]
    set_property -dict [list CONFIG.C_OPERATION {not} CONFIG.C_SIZE {1}] $rst_inv

    # 1.4 Unified V4 LFM-NPU Accelerator IP (`lfm2_layer_top_0`)
    set lfm2_0 [create_bd_cell -type ip -vlnv xilinx.com:hls:lfm2_layer_top:1.0 lfm2_layer_top_0]

    # 1.5 AXI4-Lite Control Interconnect (`ps8_0_axi_periph`: M_AXI_HPM0_FPD -> s_axi_control + s_axi_control_r)
    set axi_ctrl_ic [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 ps8_0_axi_periph]
    set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {2}] $axi_ctrl_ic

    # 1.6 Seven AXI SmartConnects (5 Independent PS DDRC Ports + 512-bit Column-Aligned PL Super-Burst):
    #   PS DDR4 (`S_AXI_HP0, HP1, HPC0, HP2, HP3, HPC1_FPD` Non-Coherent 128-bit Ports):
    #     HP0  (DDRC Port 3, `axi_smc_w0`):    S00=m_axi_gmem_w0 (ch0), S01=m_axi_gmem_kv_k (Attn K-Cache)
    #     HP1  (DDRC Port 4, `axi_smc_w1`):    S00=m_axi_gmem_w1 (ch1)  [Dedicated Weight Port!]
    #     HPC0 (DDRC Port 1, `axi_smc_w2`):    S00=m_axi_gmem_w2 (ch2)  [Dedicated Weight Port on DDRC Port 1!]
    #     HP2  (DDRC Port 4, `axi_smc_param`): S00=m_axi_gmem_param     (Scales & Norms)
    #     HP3  (DDRC Port 5, `axi_smc_act`):   S00=m_axi_gmem_w3 (ch3), S01=m_axi_gmem_act  (x_in, out, kv_scale, state)
    #     HPC1 (DDRC Port 2, `axi_smc_w4`):    S00=m_axi_gmem_w4 (ch4)  [Dedicated Weight Port on DDRC Port 2!]
    #   PL DDR4 (`ddr4_0/C0_DDR4_S_AXI` 256-bit @ 300 MHz):
    #     PL   (`axi_smc_pl`):                 S00=m_axi_gmem_w5 (512-bit 3-Ch Interleaved Super-Burst ch5..ch7),
    #                                          S01=m_axi_gmem_kv_v (Attn V-Cache)
    set smc_w0    [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 axi_smc_w0]
    set smc_w1    [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 axi_smc_w1]
    set smc_w2    [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 axi_smc_w2]
    set smc_param [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 axi_smc_param]
    set smc_act   [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 axi_smc_act]
    set smc_w4    [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 axi_smc_w4]
    set smc_pl    [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 axi_smc_pl]

    set_property -dict [list CONFIG.NUM_SI {2} CONFIG.NUM_MI {1}] $smc_w0
    set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] $smc_w1
    set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] $smc_w2
    set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] $smc_param
    set_property -dict [list CONFIG.NUM_SI {2} CONFIG.NUM_MI {1}] $smc_act
    set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] $smc_w4
    set_property -dict [list CONFIG.NUM_SI {2} CONFIG.NUM_MI {1} CONFIG.NUM_CLKS {2}] $smc_pl

    # 1.7 External PL DDR4 Interface & Reset Connections
    connect_bd_intf_net [get_bd_intf_ports C0_SYS_CLK_0] [get_bd_intf_pins ddr4_0/C0_SYS_CLK]
    connect_bd_intf_net [get_bd_intf_ports C0_DDR4_0]    [get_bd_intf_pins ddr4_0/C0_DDR4]

    connect_bd_net [get_bd_ports sys_rst] [get_bd_pins rst_ddr_inv/Op1]
    connect_bd_net [get_bd_pins rst_ddr_inv/Res] [get_bd_pins ddr4_0/sys_rst] [get_bd_pins rst_or/Op1]
    connect_bd_net [get_bd_pins ddr4_0/c0_ddr4_ui_clk_sync_rst] [get_bd_pins rst_or/Op2]
    connect_bd_net [get_bd_pins rst_or/Res] [get_bd_pins rst_inv/Op1]
    connect_bd_net [get_bd_pins rst_inv/Res] [get_bd_pins ddr4_0/c0_ddr4_aresetn]

    # 1.8 Clock & Reset Wiring (`pl_clk0` = 250 MHz & `c0_ddr4_ui_clk` = 300 MHz)
    set pl_clk_pin [get_bd_pins zynq_ultra_ps_e_0/pl_clk0]
    connect_bd_net $pl_clk_pin \
        [get_bd_pins rst_ps8_250M/slowest_sync_clk] \
        [get_bd_pins zynq_ultra_ps_e_0/maxihpm0_fpd_aclk] \
        [get_bd_pins zynq_ultra_ps_e_0/saxihpc0_fpd_aclk] \
        [get_bd_pins zynq_ultra_ps_e_0/saxihpc1_fpd_aclk] \
        [get_bd_pins zynq_ultra_ps_e_0/saxihp0_fpd_aclk] \
        [get_bd_pins zynq_ultra_ps_e_0/saxihp1_fpd_aclk] \
        [get_bd_pins zynq_ultra_ps_e_0/saxihp2_fpd_aclk] \
        [get_bd_pins zynq_ultra_ps_e_0/saxihp3_fpd_aclk] \
        [get_bd_pins lfm2_layer_top_0/ap_clk] \
        [get_bd_pins ps8_0_axi_periph/ACLK] \
        [get_bd_pins ps8_0_axi_periph/S00_ACLK] \
        [get_bd_pins ps8_0_axi_periph/M00_ACLK] \
        [get_bd_pins ps8_0_axi_periph/M01_ACLK] \
        [get_bd_pins axi_smc_w0/aclk] \
        [get_bd_pins axi_smc_w1/aclk] \
        [get_bd_pins axi_smc_w2/aclk] \
        [get_bd_pins axi_smc_param/aclk] \
        [get_bd_pins axi_smc_act/aclk] \
        [get_bd_pins axi_smc_w4/aclk] \
        [get_bd_pins axi_smc_pl/aclk]

    connect_bd_net [get_bd_pins ddr4_0/c0_ddr4_ui_clk] [get_bd_pins axi_smc_pl/aclk1]

    connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_resetn0] [get_bd_pins rst_ps8_250M/ext_reset_in]

    connect_bd_net [get_bd_pins rst_ps8_250M/interconnect_aresetn] \
        [get_bd_pins ps8_0_axi_periph/ARESETN]

    connect_bd_net [get_bd_pins rst_ps8_250M/peripheral_aresetn] \
        [get_bd_pins ps8_0_axi_periph/S00_ARESETN] \
        [get_bd_pins ps8_0_axi_periph/M00_ARESETN] \
        [get_bd_pins ps8_0_axi_periph/M01_ARESETN] \
        [get_bd_pins axi_smc_w0/aresetn] \
        [get_bd_pins axi_smc_w1/aresetn] \
        [get_bd_pins axi_smc_w2/aresetn] \
        [get_bd_pins axi_smc_param/aresetn] \
        [get_bd_pins axi_smc_act/aresetn] \
        [get_bd_pins axi_smc_w4/aresetn] \
        [get_bd_pins axi_smc_pl/aresetn] \
        [get_bd_pins lfm2_layer_top_0/ap_rst_n]

    # 1.9 AXI4-Lite Control Connections (M_AXI_HPM0_FPD -> s_axi_control & s_axi_control_r)
    connect_bd_intf_net [get_bd_intf_pins zynq_ultra_ps_e_0/M_AXI_HPM0_FPD] [get_bd_intf_pins ps8_0_axi_periph/S00_AXI]
    connect_bd_intf_net [get_bd_intf_pins ps8_0_axi_periph/M00_AXI]        [get_bd_intf_pins lfm2_layer_top_0/s_axi_control]
    connect_bd_intf_net [get_bd_intf_pins ps8_0_axi_periph/M01_AXI]        [get_bd_intf_pins lfm2_layer_top_0/s_axi_control_r]

    # 1.10 PS DDR4 AXI4-MM Channels -> 5 Independent PS DDRC Ports (`HP0, HP1, HPC0, HP3, HPC1` + `HP2`)
    connect_bd_intf_net [get_bd_intf_pins lfm2_layer_top_0/m_axi_gmem_w0]    [get_bd_intf_pins axi_smc_w0/S00_AXI]
    connect_bd_intf_net [get_bd_intf_pins lfm2_layer_top_0/m_axi_gmem_kv_k]  [get_bd_intf_pins axi_smc_w0/S01_AXI]
    connect_bd_intf_net [get_bd_intf_pins axi_smc_w0/M00_AXI]                [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP0_FPD]

    connect_bd_intf_net [get_bd_intf_pins lfm2_layer_top_0/m_axi_gmem_w1]    [get_bd_intf_pins axi_smc_w1/S00_AXI]
    connect_bd_intf_net [get_bd_intf_pins axi_smc_w1/M00_AXI]                [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP1_FPD]

    connect_bd_intf_net [get_bd_intf_pins lfm2_layer_top_0/m_axi_gmem_w2]    [get_bd_intf_pins axi_smc_w2/S00_AXI]
    connect_bd_intf_net [get_bd_intf_pins axi_smc_w2/M00_AXI]                [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HPC0_FPD]

    connect_bd_intf_net [get_bd_intf_pins lfm2_layer_top_0/m_axi_gmem_param] [get_bd_intf_pins axi_smc_param/S00_AXI]
    connect_bd_intf_net [get_bd_intf_pins axi_smc_param/M00_AXI]             [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP2_FPD]

    connect_bd_intf_net [get_bd_intf_pins lfm2_layer_top_0/m_axi_gmem_w3]    [get_bd_intf_pins axi_smc_act/S00_AXI]
    connect_bd_intf_net [get_bd_intf_pins lfm2_layer_top_0/m_axi_gmem_act]   [get_bd_intf_pins axi_smc_act/S01_AXI]
    connect_bd_intf_net [get_bd_intf_pins axi_smc_act/M00_AXI]               [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP3_FPD]

    connect_bd_intf_net [get_bd_intf_pins lfm2_layer_top_0/m_axi_gmem_w4]    [get_bd_intf_pins axi_smc_w4/S00_AXI]
    connect_bd_intf_net [get_bd_intf_pins axi_smc_w4/M00_AXI]                [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HPC1_FPD]

    # 1.11 PL DDR4 AXI4-MM Channels -> 256-bit @ 300MHz `ddr4_0/C0_DDR4_S_AXI` (`w5` 512-bit Super-Burst + `kv_v`)
    connect_bd_intf_net [get_bd_intf_pins lfm2_layer_top_0/m_axi_gmem_w5]    [get_bd_intf_pins axi_smc_pl/S00_AXI]
    connect_bd_intf_net [get_bd_intf_pins lfm2_layer_top_0/m_axi_gmem_kv_v]  [get_bd_intf_pins axi_smc_pl/S01_AXI]
    connect_bd_intf_net [get_bd_intf_pins axi_smc_pl/M00_AXI]                [get_bd_intf_pins ddr4_0/C0_DDR4_S_AXI]

    # 1.12 Interrupt Wiring (`interrupt` -> `pl_ps_irq0`)
    connect_bd_net [get_bd_pins lfm2_layer_top_0/interrupt] [get_bd_pins zynq_ultra_ps_e_0/pl_ps_irq0]

    # 1.13 Address Assignment (`assign_bd_address`)
    assign_bd_address -offset 0x00A0000000 -range 0x00010000 \
        -target_address_space [get_bd_addr_spaces zynq_ultra_ps_e_0/Data] \
        [get_bd_addr_segs lfm2_layer_top_0/s_axi_control/Reg] -force

    assign_bd_address -offset 0x00A0010000 -range 0x00010000 \
        -target_address_space [get_bd_addr_spaces zynq_ultra_ps_e_0/Data] \
        [get_bd_addr_segs lfm2_layer_top_0/s_axi_control_r/Reg] -force

    # Map PS DDR4 Low (2 GB: 0x0000_0000..0x7FFF_FFFF) & High (0x8_0000_0000..) across HP0, HP1, HPC0, HP2, HP3, HPC1
    assign_bd_address -target_address_space [get_bd_addr_spaces lfm2_layer_top_0/Data_m_axi_gmem_w0] \
        [get_bd_addr_segs {zynq_ultra_ps_e_0/SAXIGP2/HP0_DDR_LOW zynq_ultra_ps_e_0/SAXIGP2/HP0_DDR_HIGH}]
    assign_bd_address -target_address_space [get_bd_addr_spaces lfm2_layer_top_0/Data_m_axi_gmem_kv_k] \
        [get_bd_addr_segs {zynq_ultra_ps_e_0/SAXIGP2/HP0_DDR_LOW zynq_ultra_ps_e_0/SAXIGP2/HP0_DDR_HIGH}]

    assign_bd_address -target_address_space [get_bd_addr_spaces lfm2_layer_top_0/Data_m_axi_gmem_w1] \
        [get_bd_addr_segs {zynq_ultra_ps_e_0/SAXIGP3/HP1_DDR_LOW zynq_ultra_ps_e_0/SAXIGP3/HP1_DDR_HIGH}]

    assign_bd_address -offset 0x00000000 -range 0x80000000 \
        -target_address_space [get_bd_addr_spaces lfm2_layer_top_0/Data_m_axi_gmem_w2] \
        [get_bd_addr_segs zynq_ultra_ps_e_0/SAXIGP0/HPC0_DDR_LOW] -force
    assign_bd_address -offset 0x800000000 -range 0x80000000 \
        -target_address_space [get_bd_addr_spaces lfm2_layer_top_0/Data_m_axi_gmem_w2] \
        [get_bd_addr_segs zynq_ultra_ps_e_0/SAXIGP0/HPC0_DDR_HIGH] -force

    assign_bd_address -target_address_space [get_bd_addr_spaces lfm2_layer_top_0/Data_m_axi_gmem_param] \
        [get_bd_addr_segs {zynq_ultra_ps_e_0/SAXIGP4/HP2_DDR_LOW zynq_ultra_ps_e_0/SAXIGP4/HP2_DDR_HIGH}]

    assign_bd_address -target_address_space [get_bd_addr_spaces lfm2_layer_top_0/Data_m_axi_gmem_w3] \
        [get_bd_addr_segs {zynq_ultra_ps_e_0/SAXIGP5/HP3_DDR_LOW zynq_ultra_ps_e_0/SAXIGP5/HP3_DDR_HIGH}]
    assign_bd_address -target_address_space [get_bd_addr_spaces lfm2_layer_top_0/Data_m_axi_gmem_act] \
        [get_bd_addr_segs {zynq_ultra_ps_e_0/SAXIGP5/HP3_DDR_LOW zynq_ultra_ps_e_0/SAXIGP5/HP3_DDR_HIGH}]

    assign_bd_address -offset 0x00000000 -range 0x80000000 \
        -target_address_space [get_bd_addr_spaces lfm2_layer_top_0/Data_m_axi_gmem_w4] \
        [get_bd_addr_segs zynq_ultra_ps_e_0/SAXIGP1/HPC1_DDR_LOW] -force
    assign_bd_address -offset 0x800000000 -range 0x80000000 \
        -target_address_space [get_bd_addr_spaces lfm2_layer_top_0/Data_m_axi_gmem_w4] \
        [get_bd_addr_segs zynq_ultra_ps_e_0/SAXIGP1/HPC1_DDR_HIGH] -force

    # Map PL DDR4 (2 GB: 0x0000_0000..0x7FFF_FFFF) to `gmem_w5` (3-Ch Interleaved Super-Burst) and `gmem_kv_v`
    assign_bd_address -offset 0x00000000 -range 0x80000000 \
        -target_address_space [get_bd_addr_spaces lfm2_layer_top_0/Data_m_axi_gmem_w5] \
        [get_bd_addr_segs ddr4_0/C0_DDR4_MEMORY_MAP/C0_DDR4_ADDRESS_BLOCK] -force
    assign_bd_address -offset 0x00000000 -range 0x80000000 \
        -target_address_space [get_bd_addr_spaces lfm2_layer_top_0/Data_m_axi_gmem_kv_v] \
        [get_bd_addr_segs ddr4_0/C0_DDR4_MEMORY_MAP/C0_DDR4_ADDRESS_BLOCK] -force

    puts {==========================================================================}
    puts { [Step 2/4] Validating Block Design & Generating Top-Level Wrapper + .hwh}
    puts {==========================================================================}

    validate_bd_design
    save_bd_design

    set bd_file [get_files "${bd_name}.bd"]
    set_property synth_checkpoint_mode None $bd_file
    generate_target all $bd_file

    set wrapper_path [make_wrapper -files $bd_file -top]
    add_files -norecurse $wrapper_path
    set_property top "${bd_name}_wrapper" [current_fileset]
    update_compile_order -fileset sources_1

    set hwh_candidates [glob -nocomplain "$proj_dir/${proj_name}.gen/sources_1/bd/$bd_name/hw_handoff/*.hwh"]
    if {[llength $hwh_candidates] == 0} {
        set hwh_candidates [glob -nocomplain "$proj_dir/${proj_name}.srcs/sources_1/bd/$bd_name/hw_handoff/*.hwh"]
    }
    if {[llength $hwh_candidates] == 0} {
        error "Failed to locate generated .hwh file under $proj_dir!"
    }
    file copy -force [lindex $hwh_candidates 0] "$out_dir/lfm2_system.hwh"
    puts " -> Exported PYNQ Hardware Handoff to: $out_dir/lfm2_system.hwh"

    if {$mode eq "bd_only"} {
        puts { -> bd_only mode complete! Block Design validated & lfm2_system.hwh exported.}
        close_project
        exit 0
    }
} else {
    open_project "$proj_dir/${proj_name}.xpr"
    catch {reset_run impl_1}
}

puts {==========================================================================}
puts { [Step 3/4] Running Vivado Synthesis, Implementation & Bitstream Generation}
puts {==========================================================================}

set_property strategy "Vivado Implementation Defaults" [get_runs impl_1]
set_property STEPS.OPT_DESIGN.ARGS.DIRECTIVE Default [get_runs impl_1]
set_property STEPS.PLACE_DESIGN.ARGS.DIRECTIVE ExtraTimingOpt [get_runs impl_1]
set_property STEPS.PHYS_OPT_DESIGN.IS_ENABLED true [get_runs impl_1]
set_property STEPS.PHYS_OPT_DESIGN.ARGS.DIRECTIVE AggressiveExplore [get_runs impl_1]
set_property STEPS.ROUTE_DESIGN.ARGS.DIRECTIVE AggressiveExplore [get_runs impl_1]
set_property STEPS.POST_ROUTE_PHYS_OPT_DESIGN.IS_ENABLED true [get_runs impl_1]
set_property STEPS.POST_ROUTE_PHYS_OPT_DESIGN.ARGS.DIRECTIVE AggressiveExplore [get_runs impl_1]
launch_runs impl_1 -to_step write_bitstream -jobs 8
wait_on_run impl_1

set impl_status [get_property STATUS [get_runs impl_1]]
puts " -> impl_1 Final Status: $impl_status"
if {![string match "*write_bitstream Complete*" $impl_status]} {
    error "Implementation / Bitstream failed with status: $impl_status"
}

puts {==========================================================================}
puts { [Step 4/4] Copying lfm2_system.bit + lfm2_system.hwh to pynq_deploy/}
puts {==========================================================================}

open_run impl_1
report_utilization    -file "$out_dir/post_route_utilization.rpt"
report_timing_summary -delay_type max -max_paths 10 -file "$out_dir/post_route_timing_summary.rpt"

set tp_routed  [get_timing_paths -max_paths 1 -setup]
set wns_routed [get_property SLACK $tp_routed]
set tp_hold    [get_timing_paths -max_paths 1 -hold]
set whs_routed [get_property SLACK $tp_hold]

set bit_src "$proj_dir/${proj_name}.runs/impl_1/${bd_name}_wrapper.bit"
if {![file exists $bit_src]} {
    error "Expected bitstream not found at $bit_src"
}
file copy -force $bit_src "$out_dir/lfm2_system.bit"

set hwh_candidates [glob -nocomplain "$proj_dir/${proj_name}.gen/sources_1/bd/$bd_name/hw_handoff/*.hwh"]
if {[llength $hwh_candidates] == 0} {
    set hwh_candidates [glob -nocomplain "$proj_dir/${proj_name}.srcs/sources_1/bd/$bd_name/hw_handoff/*.hwh"]
}
if {[llength $hwh_candidates] > 0} {
    file copy -force [lindex $hwh_candidates 0] "$out_dir/lfm2_system.hwh"
}

puts {==========================================================================}
puts { [SUCCESS] V3 PYNQ Overlay Hardware Build Complete!}
puts "   Bitstream (.bit)  : $out_dir/lfm2_system.bit"
puts "   HWH Handoff (.hwh): $out_dir/lfm2_system.hwh"
puts "   Post-Route WNS    : ${wns_routed} ns"
puts "   Post-Route WHS    : ${whs_routed} ns"
puts {==========================================================================}

close_project
exit 0
