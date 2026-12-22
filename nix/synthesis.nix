{
  runCommand,
  yosys,
  rtl,
}:
let
  synth = "synth_xilinx -family xc7 -top model_top -noiopad -noclkbuf";
  stage =
    name: commands:
    runCommand "tinystories-${name}" { } ''
      mkdir "$out"
      # The full-sequence Calyx controllers contain deep priority muxes.
      ulimit -s 262144
      ${yosys}/bin/yosys -Q -p "
        ${commands}
      "
    '';
  transform =
    name: input: commands:
    stage name ''
      read_rtlil ${input}/model.il;
      ${commands}
      write_rtlil $out/model.il
    '';
in
rec {
  rtlil = stage "rtlil" ''
    read_verilog -sv ${rtl}/core.sv ${rtl}/model.sv ${rtl}/memory.sv;
    hierarchy -check -top model_top;
    proc;
    memory_collect;
    opt_dff *model_memory;
    select *;
    flatten -noscopeinfo;
    opt_clean;
    check -assert;
    setattr -set fsm_encoding \"none\" w:*;
    select *;
    write_rtlil $out/model.il
  '';
  prepared = transform "prepared" rtlil ''
    prep -top model_top;
    check -assert;
  '';
  dsp = transform "dsp" prepared ''
    ${synth} -run begin:prepare;
    ${synth} -run map_dsp:coarse;
    opt_clean;
    check -assert;
    stat -tech xilinx;
  '';
  ram = transform "ram" dsp ''
    submod -name model_memories t:\$mem_v2;
    select *;
    memory -nomap;
    ${synth} -run map_memory:map_ffram;
    flatten -noscopeinfo;
    check -assert;
    stat -tech xilinx;
  '';
  netlist = stage "netlist" ''
    read_rtlil ${ram}/model.il;
    blackbox =A:whitebox;
    write_json $out/model.json
  '';
}
