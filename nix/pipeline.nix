{
  pkgs,
  inputs,
  tools,
  profile,
  snapshot ? tools.model-snapshot,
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
  stages = rec {
    quantized =
      pythonStage "${variant}quantized"
        (lib.optionalAttrs torchao {
          PYTHONPATH = source scripts;
        })
        (
          if board then
            ''python -m model.board ${snapshot} "$out"''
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
      compile (name: ''
        ${torchMlir}/bin/torch-mlir-opt ${torch-ir}/${name}.mlir \
          --torchdynamo-export-to-torch-backend-pipeline \
          --torch-backend-to-linalg-on-tensors-backend-pipeline \
          --canonicalize -o "$out/${name}.mlir"
      '')
      + lib.optionalString board ''
        PYTHONPATH=${torchPath} ${python}/bin/python ${../tools/cache_activations.py} \
          "$out/model.mlir" "$out/model.mlir"
      ''
    );

    loops = stage "loops" (
      compile (name: ''
        ${mlir}/bin/mlir-opt ${linalg}/${name}.mlir \
          ${lib.optionalString board "--linalg-generalize-named-ops --linalg-fuse-elementwise-ops --canonicalize --cse"} \
          --empty-tensor-to-alloc-tensor \
          --one-shot-bufferize="bufferize-function-boundaries \
            function-boundary-type-conversion=identity-layout-map" \
          --buffer-results-to-out-params="modify-public-functions hoist-static-allocs" \
          --convert-bufferization-to-memref \
          --convert-linalg-to-loops --fold-memref-alias-ops --lower-affine \
          --canonicalize --cse -o "$out/${name}.mlir"
      '')
    );

    # TorchAO's final logits view can only be folded after expanding memref.copy.
    arithmetic = stage "${variant}arithmetic" (
      compile (name: ''
        ${driver}/bin/llm2fpga-calyx-opt ${loops}/${name}.mlir \
          --prepare-calyx-math --prepare-calyx-arithmetic -o prepared.mlir
        ${mlir}/bin/mlir-opt prepared.mlir \
          ${lib.optionalString board "--fold-memref-alias-ops --lower-affine"} \
          --arith-expand ${lib.optionalString board "--int-range-optimizations"} \
          --canonicalize --cse -o "$out/${name}.mlir"
      '')
      + lib.optionalString board ''
        PYTHONPATH=${torchPath} ${python}/bin/python ${../tools/compose_board.py} \
          "$out/model.mlir" "$out/projection.mlir" ${snapshot}/config.json scheduled.mlir
        ${mlir}/bin/mlir-opt scheduled.mlir --canonicalize --cse --buffer-loop-hoisting \
          --loop-invariant-code-motion --canonicalize --cse -o "$out/model.mlir"
      ''
      + lib.optionalString (torchao && !board) ''
        ${mlir}/bin/mlir-opt "$out/model.mlir" \
          --fold-memref-alias-ops --lower-affine --canonicalize --cse -o normalized.mlir
        mv normalized.mlir "$out/model.mlir"
      ''
    );

    calyx = stage "calyx" ''
      cp ${arithmetic}/model.mlir model.mlir
      ${driver}/bin/llm2fpga-calyx-opt model.mlir \
        --calyx-float-cast-source=${backend}/share/calyx/primitives/float/float_cast.sv \
        --flatten-memref --canonicalize \
        --lower-scf-to-calyx="top-level-function=main write-json=memories" \
        --symbol-dce -o "$out/model.mlir"
      cp memories.json "$out/"
    '';

    futil = stage "futil" ''
      ${driver}/bin/llm2fpga-calyx-translate ${calyx}/model.mlir \
        --export-calyx -o "$out/model.futil"
    '';

    core-rtl = stage "core-rtl" (
      ''
        library=${backend}/share/calyx
        program=${futil}/model.futil
      ''
      + lib.optionalString board ''
        # Only registered, stable results may survive the loss of their operands.
        # In particular, intToFp is combinational and cannot be shared this way.
        cp -r "$library" library
        library="$PWD/library"
        chmod -R u+w "$library/primitives/float"
        sed -i -E 's/(primitive std_[[:alnum:]]+)\[/\1<"state_share"=1>[/; s/^( +)(out|exceptionFlags):/\1@stable \2:/' \
          "$library"/primitives/float/{addFN,mulFN,divSqrtFN,fpToInt}.futil
        sed 's/primitive std_float_fma_32(/primitive std_float_fma_32<"state_share"=1>(/; s/ -> (out: 32,/ -> (@stable out: 32,/' \
          "$program" > shared.futil
        program=shared.futil
      ''
      + ''
        ${backend}/bin/calyx "$program" \
          -l "$library" -p external --synthesis --disable-verify \
          -x cell-share:bounds=1,-1,-1 \
          -b verilog -o "$out/core.sv"
      ''
    );

    rtl =
      pythonStage "${variant}rtl"
        (lib.optionalAttrs board {
          PYTHONPATH = source [
            ../tools/bind_memories.py
            ../tools/bind_board.py
          ];
        })
        (
          (
            if board then
              ''
                python -m tools.bind_board ${futil}/model.futil \
                  ${calyx}/memories.json ${quantized}/params.pt "$out"
              ''
            else
              ''
                python ${../tools/bind_memories.py} ${futil}/model.futil \
                  ${calyx}/memories.json "$out"
              ''
          )
          + ''
            ln -s ${core-rtl}/core.sv "$out/core.sv"
            cp ${../rtl/model_memory.sv} "$out/memory.sv"
          ''
        );
  };
in
{
  inherit python;
  pythonModel = source scripts;
  stages =
    stages
    // lib.optionalAttrs board {
      # An independent report remains available when the mapped design
      # exceeds the target device. The bitstream uses the normal stages.
      memory =
        runCommand "tinystories-board-memory.json"
          {
            PYTHONPATH = source [
              ../tools/bind_memories.py
              ../tools/board_fit.py
              ../tools/board_memory.py
            ];
          }
          ''
            ${python}/bin/python -m tools.board_memory ${snapshot}/config.json \
              ${stages.futil}/model.futil > "$out"
          '';
    }
    // lib.optionalAttrs (!board) (
      import ./synthesis.nix {
        inherit runCommand;
        inherit (stages) rtl;
        yosys = tools.graph-yosys;
      }
    );
  checks = import ./checks.nix {
    inherit
      pkgs
      tools
      python
      source
      scripts
      calibration
      torchao
      variant
      torchPath
      backend
      snapshot
      ;
    inherit (stages) quantized rtl;
  };
}
