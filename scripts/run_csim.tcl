# Vitis HLS 2021.1 C-Simulation Script: Unified LFM-NPU Layer Top
set script_dir [file dirname [file normalize [info script]]]
set ws_root    [file normalize [file join $script_dir ..]]

open_project -reset "$ws_root/hls_proj_lfm2_layer"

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

csim_design -O -clean -ldflags "-Wl,--stack,33554432" -argv [list "$ws_root/02_golden_vectors"]

exit
