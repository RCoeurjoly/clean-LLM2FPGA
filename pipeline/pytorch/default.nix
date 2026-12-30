{
  pkgs,
  snapshot,
  source,
}:
let
  python = pkgs.python311.withPackages (ps: [
    ps.torch
    ps.transformers
    (ps.callPackage ../../custom_toolchain/torchao { })
  ]);
  calibration = ./calibration.json;
  scripts = [
    ../../custom_toolchain/pytorch/quantize.py
    ../../custom_toolchain/pytorch/quantize_torchao.py
    ../../custom_toolchain/pytorch/export_board_model.py
  ];
  quantized =
    pkgs.runCommand "tinystories-board-quantized"
      {
        nativeBuildInputs = [ python ];
        PYTHONPATH = source scripts;
      }
      ''
        export HOME="$TMPDIR" OMP_NUM_THREADS=1
        mkdir "$out"
        ATEN_CPU_CAPABILITY=avx2 python -m custom_toolchain.pytorch.export_board_model ${snapshot} "$out"
      '';
in
{
  inherit
    python
    calibration
    scripts
    quantized
    ;
}
