{
  pkgs,
  tools,
  target,
}:
let
  inherit (tools)
    nextpnr
    prjxray-db
    prjxray
    fasm
    ;
  inherit (target) family die device;
  # The compiled FASM parser must run with its own Python interpreter.
  python = fasm.pythonModule.withPackages (ps: [
    fasm
    ps.pyyaml
    ps.intervaltree
    ps.simplejson
    ps.cython
    ps.setuptools
  ]);
in
{
  openxc7-nextpnr = nextpnr;
  openxc7-prjxray = prjxray;
  openxc7-fasm = fasm;
  openxc7-fasm2frames = pkgs.writeShellScriptBin "fasm2frames" ''
    set -o pipefail
    export PYTHONPATH=${prjxray}/usr/share/python3
    # Project X-Ray can report dropped configuration data and still exit zero.
    ${python}/bin/python ${prjxray}/bin/fasm2frames "$@" 2>&1 | ${pkgs.gawk}/bin/awk '
      { print }
      /invalid (frame|word) address|missing-feature lines suppressed/ { failed = 1 }
      END { exit failed }
    '
  '';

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
