{
  pkgs,
  yosys,
  sources,
  top,
  board,
}:
let
  inherit (pkgs) lib runCommand;
  flags = if board then "-nowidelut -nodsp -nocarry" else "-noiopad -noclkbuf";
  synth = "synth_xilinx -family xc7 -top ${top} ${flags}";
  compression = lib.optionalString board ".gz";
  stage =
    name: commands:
    runCommand "tinystories-${name}" { } ''
      mkdir "$out"
      cd "$out"
      # The full-sequence Calyx controllers contain deep priority muxes.
      ulimit -s 262144
      ${yosys}/bin/yosys -Q -s - <<'YOSYS'
      ${commands}
      YOSYS
    '';
  transform =
    name: input: commands:
    stage name ''
      read_rtlil ${input}/model.il${compression}
      ${commands}
      check -assert
      write_rtlil model.il${compression}
    '';
in
rec {
  rtlil = stage "rtlil" ''
    read_verilog -defer -sv ${lib.concatStringsSep " " sources}
    # Load Xilinx primitives before checking the wrapper's clock and JTAG ports.
    ${synth} -run begin:prepare
    proc
    memory_collect
    opt_dff *model_memory
    select *
    flatten -noscopeinfo
    opt_clean
    check -assert
    setattr -set fsm_encoding "none" w:*
    select *
    write_rtlil model.il${compression}
  '';
  prepared = transform "prepared" rtlil ''
    prep -top ${top}
  '';
  dsp = transform "dsp" prepared ''
    ${synth} -run map_dsp:coarse
    opt_clean
    stat -tech xilinx
  '';
  ram = transform "ram" dsp ''
    # -nodsp skips memory_dff in map_dsp. Fold the read registers before
    # coarse optimization splits off constant columns in the weight ROMs.
    ${lib.optionalString board "memory_dff"}
    ${synth} -run coarse:map_ffram
    opt_clean
    tee -o stat.json stat -json -tech xilinx
  '';
  # The standalone profiles export the memory-mapped design. Placement
  # additionally needs complete logic mapping, I/O pads and clock buffers.
  netlist = stage "netlist" ''
    read_rtlil ${ram}/model.il${compression}
    ${lib.optionalString board ''
      # Reload the Xilinx timing arcs for ABC9 as synth_xilinx does at startup.
      read_verilog -lib -overwrite -specify -DTIMING=1 +/xilinx/cells_sim.v
      read_verilog -lib -overwrite +/xilinx/cells_xtra.v
      # The fast preset avoids the white-box limit in &mfs and keeps &verify.
      scratchpad -copy abc9.script.default.fast abc9.script
      opt_balance_tree -logic t:$or
      ${synth} -run map_ffram:
      check -assert
      scc -expect 0
      tee -o stat.json stat -json -tech xilinx
      opt_clean -purge
      setattr -unset src -unset hdlname -unset fsm_encoding
    ''}
    blackbox =A:whitebox
    # Yosys 0.71 silently emits an empty gzip stream for JSON larger than 2 GiB.
    write_json model.json
    ${lib.optionalString board "exec -expect-return 0 -- gzip -n model.json"}
  '';
}
