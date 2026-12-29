# Lower a single torch.export archive or generate an MLIR caller for
# independently exported kernels. The caller defines the application's ABI.
{
  pkgs,
  tools,
  kernels,
  caller ? null,
  compact ? true,
}:
let
  inherit (pkgs) lib runCommand;
  python = pkgs.python311.withPackages (ps: [ ps.torch ]);
  torchMlir = tools.graph-torch-mlir;
  mlir = tools.graph-torch-mlir-sdk;
  driver = tools.graph-calyx-opt;
  backend = tools.graph-calyx-backend;
  site = "${torchMlir}/${pkgs.python311.sitePackages}";
  torchPath = "${site}:${site}/torch_mlir";
  lower = "python ${../../custom_toolchain/torch-mlir/passes}/lower.py";
  compile = command: lib.concatStringsSep "\n" (lib.mapAttrsToList command kernels);
  stage =
    name: commands:
    runCommand "llm2fpga-${name}" { } ''
      mkdir "$out"
      ${commands}
    '';
  pythonStage =
    name: command:
    stage name ''
      export HOME="$TMPDIR" OMP_NUM_THREADS=1
      export PATH=${python}/bin:$PATH PYTHONPATH=${torchPath}
      ${compile command}
    '';

  # The caller generator needs the bufferized kernels' memref signatures.
  # MLIR verifies the calls before folding the argument views.
  emitAndInlineCaller = ''
    PYTHONPATH=${torchPath} ${python}/bin/python ${caller.program} ${caller.config} \
      "$out/model.mlir" "$out/projection.mlir" linked.mlir
    ${mlir}/bin/mlir-opt linked.mlir --pass-pipeline='builtin.module(inline,symbol-dce,func.func(affine-loop-unroll{unroll-full-threshold=4}))' \
      -o inlined.mlir
    ${mlir}/bin/mlir-opt inlined.mlir --canonicalize --fold-memref-alias-ops --lower-affine \
      --canonicalize --cse -o "$out/model.mlir"
  '';

  emitCalyx =
    model:
    stage "calyx" ''
      export PYTHONPATH=${torchPath}:${backend.src}/calyx-py
      ${python}/bin/python ${../../custom_toolchain/calyx/mlir_to_calyx.py} \
        ${model} ${../../custom_toolchain/calyx/primitives} "$out"
    '';

  emitCore =
    program:
    stage "core-rtl" ''
      # Morty recursively parses the remaining priority chains.
      ulimit -s 262144
      ${backend}/bin/calyx ${program}/model.futil \
        -p external --synthesis --disable-verify \
        -x cell-share:bounds=1,-1,-1 \
        -b verilog -o "$out/core.sv"
    '';

  stages = rec {
    torch-ir = pythonStage "torch-ir" (
      name: kernel: ''
        python ${../../custom_toolchain/torch-mlir/import_torch.py} ${kernel.file} "$out/${name}.mlir"
      ''
    );

    linalg = pythonStage "linalg" (
      name: _: ''
        ${lower} linalg ${torch-ir}/${name}.mlir "$out/${name}.mlir"
      ''
    );

    loops = pythonStage "loops" (
      name: kernel: ''
        ${lower} loops ${linalg}/${name}.mlir "$out/${name}.mlir" \
          ${lib.optionalString compact "--fuse"} ${lib.optionalString (kernel.strided or false) "--strided"}
      ''
    );

    arithmetic = stage "arithmetic" (
      compile (
        name: _: ''
          ${driver}/bin/llm2fpga-calyx-opt ${loops}/${name}.mlir \
            --prepare-calyx-math --prepare-calyx-arithmetic -o prepared.mlir
          ${mlir}/bin/mlir-opt prepared.mlir --arith-expand \
            ${lib.optionalString compact "--int-range-optimizations"} \
            --canonicalize --cse -o "$out/${name}.mlir"
        ''
      )
      + lib.optionalString (caller != null) emitAndInlineCaller
    );

    # Calyx requires while loops for loop-carried reduction results.
    flat = stage "flat" ''
      # Calyx external memories must belong to the entry point. Hoist
      # static scratch buffers before turning loops into components.
      # Share the unsigned divider for provably nonnegative indices.
      ${mlir}/bin/mlir-opt ${arithmetic}/model.mlir \
        --buffer-loop-hoisting --loop-invariant-code-motion --canonicalize --cse \
        --arith-unsigned-when-equivalent \
        --scf-for-to-while -o loops.mlir
      # MLIR 23.1 can fold comparisons and selects back into integer min/max.
      # Expand them after the last canonicalization for the Calyx emitter.
      ${mlir}/bin/mlir-opt loops.mlir --flatten-memref --lower-affine \
        --canonicalize --cse --arith-expand -o "$out/model.mlir"
    '';

    calyx = emitCalyx "${flat}/model.mlir";
    futil = calyx;
    interface = runCommand "llm2fpga-interface.json" { } ''
      ${backend}/bin/yxi -l ${backend}/share/calyx ${futil}/model.futil > "$out"
    '';

    core-rtl = emitCore calyx;
  };
in
{
  inherit stages torchPath;
  compileFlat = model: emitCore (emitCalyx model);
}
