{
  pkgs,
  inputs,
  tools,
  torchao,
}:
let
  inherit (pkgs) lib runCommand;
  python = pkgs.python311.withPackages (
    ps:
    [
      ps.torch
      ps.transformers
    ]
    ++ lib.optional torchao (ps.callPackage ./torchao.nix { })
  );
  snapshot = tools.model-snapshot;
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
  scripts = [ ../model/quantize.py ] ++ lib.optional torchao ../model/quantize_torchao.py;
  quantizer = if torchao then "${source scripts}/model/quantize_torchao.py" else ../model/quantize.py;
  variant = lib.optionalString torchao "torchao-";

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
    quantized = pythonStage "${variant}quantized" (lib.optionalAttrs torchao {
      PYTHONPATH = source scripts;
    }) ''python ${quantizer} ${snapshot} ${calibration} "$out/model.pt2"'';

    torch-ir = pythonStage "torch-ir" {
      PYTHONPATH = torchPath;
    } ''python ${../model/import_torch.py} ${quantized}/model.pt2 "$out/model.mlir"'';

    linalg = stage "linalg" ''
      ${torchMlir}/bin/torch-mlir-opt ${torch-ir}/model.mlir \
        --torchdynamo-export-to-torch-backend-pipeline \
        --torch-backend-to-linalg-on-tensors-backend-pipeline \
        --canonicalize -o "$out/model.mlir"
    '';

    loops = stage "loops" ''
      ${mlir}/bin/mlir-opt ${linalg}/model.mlir \
        --empty-tensor-to-alloc-tensor \
        --one-shot-bufferize="bufferize-function-boundaries \
          function-boundary-type-conversion=identity-layout-map" \
        --buffer-results-to-out-params="modify-public-functions hoist-static-allocs" \
        --convert-bufferization-to-memref \
        --convert-linalg-to-loops --fold-memref-alias-ops --lower-affine \
        --canonicalize --cse -o "$out/model.mlir"
    '';

    # TorchAO's final logits view can only be folded after expanding memref.copy.
    arithmetic = stage "${variant}arithmetic" (
      ''
        ${driver}/bin/llm2fpga-calyx-opt ${loops}/model.mlir \
          --prepare-calyx-math --prepare-calyx-arithmetic -o prepared.mlir
        ${mlir}/bin/mlir-opt prepared.mlir \
          --arith-expand --canonicalize --cse -o "$out/model.mlir"
      ''
      + lib.optionalString torchao ''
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

    core-rtl = stage "core-rtl" ''
      ${backend}/bin/calyx ${futil}/model.futil \
        -l ${backend}/share/calyx -p external --synthesis --disable-verify \
        -x cell-share:bounds=1,-1,-1 \
        -b verilog -o "$out/core.sv"
    '';

    rtl = runCommand "tinystories-rtl" { nativeBuildInputs = [ python ]; } ''
      python ${../tools/bind_memories.py} ${futil}/model.futil \
        ${calyx}/memories.json "$out"
      ln -s ${core-rtl}/core.sv "$out/core.sv"
      cp ${../rtl/model_memory.sv} "$out/memory.sv"
    '';
  };
in
{
  stages =
    stages
    // import ./synthesis.nix {
      inherit runCommand;
      inherit (stages) rtl;
      yosys = tools.graph-yosys;
    };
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
      ;
    inherit (stages) quantized;
  };
}
