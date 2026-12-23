{
  pkgs,
  jq,
  inputs,
  tools,
  profile,
  snapshot,
}:
let
  inherit (pkgs) lib runCommand;
  board = profile == "board";
  torchao = board || profile == "torchao";
  python = pkgs.python311.withPackages (
    ps:
    [
      ps.torch
      ps.transformers
    ]
    ++ lib.optional torchao (ps.callPackage ./torchao.nix { })
  );
  calibration = "${inputs.kev-gpt-src}/model_packages/tinystories-1m/calibration_ids.bin";
  source =
    files:
    lib.fileset.toSource {
      root = ../.;
      fileset = lib.fileset.unions files;
    };
  scripts = [
    ../model/quantize.py
  ]
  ++ lib.optional torchao ../model/quantize_torchao.py
  ++ lib.optional board ../model/board.py;
  quantizer = if torchao then "${source scripts}/model/quantize_torchao.py" else ../model/quantize.py;
  variant = lib.optionalString torchao "${profile}-";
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
            ''ATEN_CPU_CAPABILITY=avx2 python -m model.board ${snapshot} "$out"''
          else
            ''python ${quantizer} ${snapshot} ${calibration} "$out/model.pt2"''
        }
      '';

  # The incremental application supplies its own typed entry point and
  # parameter banks. Neither checkpoint metadata nor token I/O enter passes.
  # step = runCommand "tinystories-step.mlir" { } ''
  #   read -r width layers < <(${jq}/bin/jq -r '[.hidden_size, .num_layers] | @tsv' ${snapshot}/config.json)
  #   test "$layers" -gt 0
  #   test "$width" -ge 32
  #   test $((width % 4)) -eq 0
  #   sed -e "s/@W@/$width/g;s/@F@/$((4 * width))/g;s/@N@/$((width / 4))/g;s/@L@/$layers/g" \
  #     ${../source/board/step.mlir} > "$out"
  # '';
  compiler = import ./pipeline.nix {
    inherit pkgs tools;
    kernels = {
      model = {
        file = "${quantized}/model.pt2";
        strided = board;
        symbol = "decoder";
      };
    }
    // lib.optionalAttrs board {
      projection = {
        file = "${quantized}/projection.pt2";
        symbol = "projection";
      };
    };
    caller = if board then step else null;
    compact = board;
  };
  stages = compiler.stages // {
    inherit quantized;
    rtl = import ./calyx-rtl.nix {
      inherit pkgs jq variant;
      inherit (compiler.stages) interface;
      io = tools.graph-calyx-backend;
      core = compiler.stages.core-rtl;
      memories = "${compiler.stages.calyx}/memories.json";
      weights = if board then "${quantized}/weights.json" else null;
    };
  };
  # Both the standalone report and its checks read the same Calyx layout.
  memoryScripts = [
    ../tools/board_fit.py
    ../tools/board_memory.py
  ];
  memory = runCommand "tinystories-board-memory.json" { PYTHONPATH = source memoryScripts; } ''
    ${python}/bin/python -m tools.board_memory ${snapshot}/config.json \
      ${stages.interface} > "$out"
  '';
in
{
  stages =
    stages
    // (
      if board then
        { inherit memory; }
      else
        import ./synthesis.nix {
          inherit runCommand;
          inherit (stages) rtl;
          yosys = tools.graph-yosys;
        }
    );
  checks = import ./checks.nix {
    inherit (compiler) checkedCore torchPath backend;
    inherit
      pkgs
      jq
      tools
      python
      source
      scripts
      memoryScripts
      calibration
      torchao
      variant
      snapshot
      stages
      ;
  };
}
