# ==============================================================================
# Stage 5 (Task 1): Export Vitis HLS IP Catalog (`lfm2_layer_top`)
# Reuses the locked Stage 4.5 synthesized solution (`hls_proj_csynth/solution1`)
# without re-running C-Synthesis, generating Vivado IP Catalog package & drivers.
# ==============================================================================

set script_dir [file dirname [file normalize [info script]]]
set ws_root    [file normalize [file join $script_dir ..]]

open_project "$ws_root/hls_proj_csynth"
set_top lfm2_layer_top
open_solution "solution1" -flow_target vivado

file mkdir "$ws_root/hls_ip_repo"
file mkdir "$ws_root/pynq_deploy"

export_design -format ip_catalog \
    -description "Universal LFM2/LFM3 Instruction-Driven NPU Accelerator" \
    -vendor "xilinx.com" \
    -library "hls" \
    -ipname "lfm2_layer_top" \
    -version "1.0" \
    -output "$ws_root/hls_ip_repo/lfm2_layer_top_ip.zip"

set hw_hdr "$ws_root/hls_proj_csynth/solution1/impl/ip/drivers/lfm2_layer_top_v1_0/src/xlfm2_layer_top_hw.h"
if {[file exists $hw_hdr]} {
    file copy -force $hw_hdr "$ws_root/pynq_deploy/xlfm2_layer_top_hw.h"
    puts " -> Exported xlfm2_layer_top_hw.h to $ws_root/pynq_deploy/xlfm2_layer_top_hw.h"
}

exit
