{
  pkgs,
  board,
  torchao,
  variant,
  snapshot,
  source,
}:
let
  inherit (pkgs) lib runCommand;
  python = pkgs.python311.withPackages (
    ps:
    [
      ps.torch
      ps.transformers
    ]
    ++ lib.optional torchao (ps.callPackage ../../custom_toolchain/torchao { })
  );
  calibration = ./calibration.json;
  scripts = [
    ../../custom_toolchain/pytorch/quantize.py
  ]
  ++ lib.optional torchao ../../custom_toolchain/pytorch/quantize_torchao.py
  ++ lib.optional board ../../custom_toolchain/pytorch/export_board_model.py;
  quantizer = if torchao then "quantize_torchao" else "quantize";
  quantized =
    runCommand "tinystories-${variant}quantized"
      {
        nativeBuildInputs = [ python ];
        PYTHONPATH = source scripts;
      }
      ''
        export HOME="$TMPDIR" OMP_NUM_THREADS=1
        mkdir "$out"
        ${
          if board then
            ''ATEN_CPU_CAPABILITY=avx2 python -m custom_toolchain.pytorch.export_board_model ${snapshot} "$out"''
          else
            ''python -m custom_toolchain.pytorch.${quantizer} ${snapshot} ${calibration} "$out/model.pt2"''
        }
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
