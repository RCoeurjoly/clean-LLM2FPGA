{
  pkgs,
  tools,
  target,
}:
{
  inherit (tools) nextpnr prjxray fasm;
  fasm2frames = import ../../custom_toolchain/openxc7 { inherit pkgs tools; };

  # https://github.com/openXC7/toolchain-nix/pull/24
  chipdb = tools.nextpnr-xilinx-chipdb.${target.family}.override { dies = [ target.die ]; };
}
