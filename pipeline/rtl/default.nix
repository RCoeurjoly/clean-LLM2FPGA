{
  pkgs,
  yosys,
  snapshot,
  quantized,
  core-rtl,
  interface,
  calyx,
}:
let
  inherit (pkgs) runCommand;
  rtl = runCommand "tinystories-board-rtl" { } ''
    mkdir "$out"
    ln -s ${interface} "$out/interface.json"
    ln -s ${core-rtl}/core.sv "$out/core.sv"
    cp ${../../custom_toolchain/calyx/model_memory.sv} "$out/memory.sv"
    cp ${../../custom_toolchain/calyx/model_top.sv} "$out/model.sv"
    cp ${../../custom_toolchain/ypcb/ypcb.sv} "$out/ypcb.sv"
    ${pkgs.python3}/bin/python ${../../custom_toolchain/calyx/emit_memory_files.py} \
      "$out" ${interface} ${calyx}/memories.json ${quantized}/weights.json
  '';
  synthesis = import ./synthesis.nix {
    inherit pkgs yosys;
    sources = [
      "${rtl}/core.sv"
      "${rtl}/model.sv"
      "${rtl}/memory.sv"
      "${rtl}/ypcb.sv"
    ];
  };
  memory = runCommand "tinystories-board-memory.json" { } ''
    ${pkgs.python3}/bin/python ${../../custom_toolchain/calyx/board_memory.py} ${snapshot}/config.json \
      ${interface} > "$out"
  '';
in
synthesis // { inherit rtl memory; }
