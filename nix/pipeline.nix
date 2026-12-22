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
  torchMlir = tools.graph-torch-mlir;
  mlir = tools.graph-torch-mlir-sdk;
  board1M = board && snapshot == tools.model-snapshot;
  boardMlir = import ./board-mlir.nix {
    inherit
      jq
      mlir
      torchMlir
      snapshot
      ;
  };
  driver = tools.graph-calyx-opt;
  backend = pkgs.callPackage ./float-calyx.nix { calyx = tools.graph-calyx-backend; };
  site = "${torchMlir}/${pkgs.python311.sitePackages}";
  torchPath = "${site}:${site}/torch_mlir";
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
  kernels = [ "model" ] ++ lib.optional board "projection";
  compile = command: lib.concatMapStringsSep "\n" command kernels;

  stage =
    name: commands:
    runCommand "tinystories-${name}" { } (
      ''
        mkdir "$out"
      ''
      + commands
    );
  pythonStage =
    name: env: command:
    runCommand "tinystories-${name}"
      (
        {
          nativeBuildInputs = [ python ];
        }
        // env
      )
      ''
        export HOME="$TMPDIR" OMP_NUM_THREADS=1
        mkdir "$out"
        ${command}
      '';
  emitCore =
    verify:
    stage "core-rtl" (
      ''
        library=${backend}/share/calyx
        program=${stages.futil}/model.futil
      ''
      + lib.optionalString board ''
        # Only registered, stable results may survive the loss of their operands.
        # In particular, intToFp is combinational and cannot be shared this way.
        cp -r "$library" library
        library="$PWD/library"
        chmod -R u+w "$library/primitives/float"
        sed -i -E 's/(primitive std_[[:alnum:]]+)\[/\1<"state_share"=1>[/; s/^( +)(out|exceptionFlags):/\1@stable \2:/' \
          "$library"/primitives/float/{addFN,mulFN,divSqrtFN,fpToInt}.futil
        sed 's/primitive std_float_fma\[/primitive std_float_fma<"state_share"=1>[/; s/ -> (out: WIDTH,/ -> (@stable out: WIDTH,/' \
          "$program" > shared.futil
        program=shared.futil
      ''
      + lib.optionalString (!board) ''
        # Give repeated loops their own Calyx state machines. A single
        # controller for the full sequence has over 21,000 priority arms.
        sed -E 's/^([ ]*)repeat /\1@new_fsm repeat /' "$program" > loops.futil
        program=loops.futil
      ''
      + ''
        # Morty recursively parses the remaining priority chains.
        ulimit -s 262144
        ${backend}/bin/calyx "$program" \
          -l "$library" -p external --synthesis ${lib.optionalString (!verify) "--disable-verify"} \
          -x cell-share:bounds=1,-1,-1 \
          -b verilog -o "$out/core.sv"
      ''
    );

  stages = rec {
    quantized =
      pythonStage "${variant}quantized"
        (lib.optionalAttrs torchao {
          PYTHONPATH = source scripts;
        })
        (
          if board then
            ''ATEN_CPU_CAPABILITY=avx2 python -m model.board ${snapshot} "$out"''
          else
            ''python ${quantizer} ${snapshot} ${calibration} "$out/model.pt2"''
        );

    torch-ir =
      pythonStage "torch-ir"
        {
          PYTHONPATH = torchPath;
        }
        (
          compile (name: ''python ${../model/import_torch.py} ${quantized}/${name}.pt2 "$out/${name}.mlir"'')
        );

    linalg = stage "linalg" (
      compile (
        name:
        if board1M && name == "model" then
          boardMlir.lower1M "${torch-ir}/model.mlir"
        else
          ''
            ${torchMlir}/bin/torch-mlir-opt ${torch-ir}/${name}.mlir \
              --torchdynamo-export-to-torch-backend-pipeline \
              --torch-backend-to-linalg-on-tensors-backend-pipeline \
              --canonicalize -o "$out/${name}.mlir"
          ''
      )
      + lib.optionalString board boardMlir.cache
    );

    loops = stage "loops" (
      compile (name: ''
        ${mlir}/bin/mlir-opt ${linalg}/${name}.mlir \
          ${lib.optionalString board "--linalg-generalize-named-ops --linalg-fuse-elementwise-ops --canonicalize --cse"} \
          --empty-tensor-to-alloc-tensor \
          --one-shot-bufferize="bufferize-function-boundaries \
            function-boundary-type-conversion=${
              if board && name == "model" then "fully-dynamic-layout-map" else "identity-layout-map"
            }" \
          --buffer-results-to-out-params="modify-public-functions hoist-static-allocs" \
          --convert-bufferization-to-memref --mlir-print-op-generic -o buffers.mlir
        # Expand copies while the module still contains Linalg. The reference
        # backend turns each copy into a generic identity map.
        ${torchMlir}/bin/torch-mlir-opt buffers.mlir --allow-unregistered-dialect \
          --refback-munge-memref-copy --mlir-print-op-generic -o copies.mlir
        ${mlir}/bin/mlir-opt copies.mlir \
          --convert-linalg-to-loops --fold-memref-alias-ops --lower-affine \
          --canonicalize --cse ${lib.optionalString board1M "--math-expand-ops=ops=fpowi"} \
          -o "$out/${name}.mlir"
      '')
    );

    arithmetic = stage "${variant}arithmetic" (
      compile (name: ''
        ${driver}/bin/llm2fpga-calyx-opt ${loops}/${name}.mlir \
          ${
            lib.optionalString (!board1M) "--prepare-calyx-math"
          } --prepare-calyx-arithmetic -o prepared.mlir
        ${mlir}/bin/mlir-opt prepared.mlir --arith-expand \
          ${lib.optionalString board "--int-range-optimizations"} \
          --canonicalize --cse -o "$out/${name}.mlir"
      '')
      + lib.optionalString board boardMlir.schedule
    );

    flat = stage "flat" ''
      # Calyx can share its unsigned divider for provably nonnegative indices.
      ${mlir}/bin/mlir-opt ${arithmetic}/model.mlir --arith-unsigned-when-equivalent \
        ${lib.optionalString board "--scf-for-to-while"} -o loops.mlir
      ${driver}/bin/llm2fpga-calyx-opt loops.mlir --flatten-memref --canonicalize -o "$out/model.mlir"
    '';

    calyx = stage "calyx" ''
      sed '/^module {/r ${backend}/share/calyx/primitives/float/declarations.mlir' ${flat}/model.mlir > model.mlir
      ${driver}/bin/llm2fpga-calyx-opt model.mlir \
        --lower-scf-to-calyx="top-level-function=main write-json=memories" \
        --symbol-dce -o "$out/model.mlir"
      cp memories.json "$out/"
    '';

    futil = stage "futil" ''
      ${tools.graph-circt}/bin/circt-translate ${calyx}/model.mlir \
        --export-calyx -o "$out/model.futil"
    '';
    interface = runCommand "tinystories-interface.json" { } ''
      ${tools.graph-calyx-backend}/bin/yxi -l ${backend}/share/calyx ${futil}/model.futil > "$out"
    '';

    core-rtl = emitCore false;

    rtl = import ./calyx-rtl.nix {
      inherit
        pkgs
        jq
        interface
        variant
        ;
      io = tools.graph-calyx-backend;
      core = core-rtl;
      memories = "${calyx}/memories.json";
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
    checkedCore = emitCore true;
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
      torchPath
      backend
      snapshot
      stages
      ;
  };
}
