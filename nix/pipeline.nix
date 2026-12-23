# A single torch.export archive, or a set of independently exported functions
# with a caller supplied as MLIR. The caller defines the application's ABI.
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
  backend = pkgs.callPackage ./float-calyx.nix { calyx = tools.graph-calyx-backend; };
  site = "${torchMlir}/${pkgs.python311.sitePackages}";
  torchPath = "${site}:${site}/torch_mlir";
  lower = "python ${../source/toolchain/compiler/passes/torch}/lower.py";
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

  # Link the supplied caller only after the exports have acquired memref
  # signatures. MLIR verifies the calls before folding the argument views.
  link = ''
    {
      ${compile (
        name: kernel: ''
          sed -e '/^module {/d; /^}$/d; s/func.func @main(/func.func private @${kernel.symbol}(/' "$out/${name}.mlir"
        ''
      )}
      cat ${caller}
    } > linked.mlir
    ${mlir}/bin/mlir-opt linked.mlir --pass-pipeline='builtin.module(inline,func.func(affine-loop-unroll{unroll-full-threshold=4}))' \
      -o inlined.mlir
    ${mlir}/bin/mlir-opt inlined.mlir --canonicalize --fold-memref-alias-ops --lower-affine \
      --canonicalize --cse -o "$out/model.mlir"
  '';

  emitCore =
    verify:
    stage "core-rtl" (
      ''
        library=${backend}/share/calyx
        program=${stages.futil}/model.futil
      ''
      + lib.optionalString compact ''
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
      + lib.optionalString (!compact) ''
        # Give loops their own Calyx state machines. This bounds
        # the size of the controller for large unrolled programs.
        sed -E 's/^([ ]*)(while|repeat) /\1@new_fsm \2 /' "$program" > loops.futil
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
    torch-ir = pythonStage "torch-ir" (
      name: kernel: ''
        python ${../model/import_torch.py} ${kernel.file} "$out/${name}.mlir"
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
      + lib.optionalString (caller != null) link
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
    interface = runCommand "llm2fpga-interface.json" { } ''
      ${tools.graph-calyx-backend}/bin/yxi -l ${backend}/share/calyx ${futil}/model.futil > "$out"
    '';

    core-rtl = emitCore false;

  };
in
{
  inherit stages backend torchPath;
  checkedCore = emitCore true;
}
