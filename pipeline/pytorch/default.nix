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
    ./quantize.py
  ]
  ++ lib.optional torchao ./quantize_torchao.py
  ++ lib.optional board ./board.py;
  quantizer =
    if torchao then "${source scripts}/pipeline/pytorch/quantize_torchao.py" else ./quantize.py;
  quantized =
    runCommand "tinystories-${variant}quantized"
      (
        {
          nativeBuildInputs = [ python ];
        }
        // lib.optionalAttrs torchao {
          PYTHONPATH = source scripts;
        }
      )
      ''
        export HOME="$TMPDIR" OMP_NUM_THREADS=1
        mkdir "$out"
        ${
          if board then
            ''ATEN_CPU_CAPABILITY=avx2 python -m pipeline.pytorch.board ${snapshot} "$out"''
          else
            ''python ${quantizer} ${snapshot} ${calibration} "$out/model.pt2"''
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
