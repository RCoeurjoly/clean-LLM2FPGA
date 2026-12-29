{
  pkgs,
  tools,
  target,
}:
let
  inherit (tools) nextpnr prjxray-db;
  inherit (target) family die device;
in
{
  openxc7-nextpnr = nextpnr;
  openxc7-prjxray = tools.prjxray;
  openxc7-fasm = tools.fasm;

  # The pinned toolchain builds a whole family. Select the die before generation
  # as in https://github.com/openXC7/toolchain-nix/pull/24.
  openxc7-chipdb = pkgs.runCommand "nextpnr-xilinx-chipdb-${die}" { } ''
    mkdir -p "$out"
    ${pkgs.python3}/bin/python3 \
      ${nextpnr}/share/nextpnr/himbaechel/uarch/xilinx/gen/xilinx_gen.py \
      --xray ${prjxray-db}/${family} --device ${die} --bba ${die}.bba
    ${nextpnr}/bin/bbasm -l ${die}.bba "$out/chipdb-${die}.bin"
    ln -s "chipdb-${die}.bin" "$out/${device}.bin"
  '';
}
