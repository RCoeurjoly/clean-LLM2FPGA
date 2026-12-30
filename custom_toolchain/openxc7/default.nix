{ pkgs, tools }:
let
  # The compiled FASM parser must run with its own Python interpreter.
  python = tools.fasm.pythonModule.withPackages (ps: [
    tools.fasm
    ps.pyyaml
    ps.intervaltree
    ps.simplejson
    ps.cython
  ]);
in
pkgs.writeShellScriptBin "fasm2frames" ''
  set -o pipefail
  export PYTHONPATH=${tools.prjxray}/usr/share/python3
  # Project X-Ray can report dropped configuration data and still exit zero.
  ${python}/bin/python ${tools.prjxray}/bin/fasm2frames "$@" 2>&1 | ${pkgs.gawk}/bin/awk '
    { print }
    /invalid (frame|word) address|missing-feature lines suppressed/ { failed = 1 }
    END { exit failed }
  '
''
