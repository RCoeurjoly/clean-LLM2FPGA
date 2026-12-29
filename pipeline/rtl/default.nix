{
  pkgs,
  yosys,
  board,
  snapshot,
  variant,
  quantized,
  core-rtl,
  interface,
  calyx,
}:
let
  inherit (pkgs) lib runCommand;
  weights = lib.optionalString board "${quantized}/weights.json";
  rtl = runCommand "tinystories-${variant}rtl" { } ''
    mkdir "$out"
    ln -s ${interface} "$out/interface.json"
    ln -s ${core-rtl}/core.sv "$out/core.sv"
    cp ${../../custom_toolchain/calyx/model_memory.sv} "$out/memory.sv"
    cp ${../../custom_toolchain/calyx/model_top.sv} "$out/model.sv"
    ${lib.optionalString board "cp ${../../custom_toolchain/ypcb/ypcb.sv} \"$out/ypcb.sv\""}
    ${pkgs.python3}/bin/python ${../../custom_toolchain/calyx/emit_memory_files.py} \
      "$out" ${interface} ${calyx}/memories.json ${weights}
  '';
  synthesis = import ./synthesis.nix {
    inherit pkgs board yosys;
    top = if board then "ypcb" else "model_top";
    sources = [
      "${rtl}/core.sv"
      "${rtl}/model.sv"
      "${rtl}/memory.sv"
    ]
    ++ lib.optional board "${rtl}/ypcb.sv";
  };
  memory = runCommand "tinystories-board-memory.json" { } ''
    ${pkgs.python3}/bin/python ${../../custom_toolchain/calyx/board_memory.py} ${snapshot}/config.json \
      ${interface} > "$out"
  '';
in
{ inherit rtl; } // synthesis // lib.optionalAttrs board { inherit memory; }
