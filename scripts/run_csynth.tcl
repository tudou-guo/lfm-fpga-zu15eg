# ==============================================================================
# Stage 4: Vitis HLS C-Simulation & C-Synthesis Script (`lfm2_layer_top`)
# Target Part : xczu15eg-ffvb1156-2-i (Xilinx Zynq UltraScale+ XCZU15EG)
# Target Clock: 4.0 ns (250 MHz)
# ==============================================================================

set script_dir [file dirname [file normalize [info script]]]
set ws_root    [file normalize [file join $script_dir ..]]

open_project -reset "$ws_root/hls_proj_csynth"
set_top lfm2_layer_top

set inc_flags "-std=c++14 -O3 -I$ws_root/hls_src"
add_files "$ws_root/hls_src/rmsnorm.cpp"                -cflags $inc_flags
add_files "$ws_root/hls_src/gemv_engine.cpp"            -cflags $inc_flags
add_files "$ws_root/hls_src/short_conv_coprocessor.cpp" -cflags $inc_flags
add_files "$ws_root/hls_src/swiglu_ffn.cpp"             -cflags $inc_flags
add_files "$ws_root/hls_src/rope.cpp"                   -cflags $inc_flags
add_files "$ws_root/hls_src/gqa_attention.cpp"          -cflags $inc_flags
add_files "$ws_root/hls_src/lfm2_layer_top.cpp"         -cflags $inc_flags

add_files -tb "$ws_root/tb/tb_lfm2_layer.cpp" -cflags "-std=c++14 -O3 -I$ws_root -I$ws_root/hls_src"

open_solution -reset "solution1" -flow_target vivado
set_part {xczu15eg-ffvb1156-2-i}
create_clock -period 4.0 -name default

# Step 1: Run C-Simulation via `scripts/run_csim.tcl`
# Step 2: Execute Full RTL C-Synthesis
csynth_design

exit
