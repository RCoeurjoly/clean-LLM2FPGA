{
  pkgs,
  jq,
  tools,
  python,
  source,
  scripts,
  calibration,
  compileFlat,
  stages,
  snapshot,
}:
let
  check =
    name: test: files: env:
    let
      src = source (files ++ [ ./${test}.py ]);
    in
    pkgs.runCommand name
      (
        {
          nativeBuildInputs = [ python ];
          PYTHONPATH = src;
          PYTHONDONTWRITEBYTECODE = "1";
        }
        // env src
      )
      ''
        export HOME="$TMPDIR" OMP_NUM_THREADS=1
        python -m unittest discover -s ${src}/tests -p ${test}.py -v
        touch "$out"
      '';
  host = [
    ./infer.py
    ./verify_board.py
  ];
  vectors = scripts ++ [ ./board_vectors.py ];
  modelEnv = {
    MODEL_SNAPSHOT = snapshot;
    CALIBRATION = calibration;
  };
  reference =
    let
      src = source vectors;
    in
    pkgs.runCommand "tinystories-board-reference.json"
      (
        modelEnv
        // {
          PYTHONPATH = src;
          ATEN_CPU_CAPABILITY = "avx2";
        }
      )
      ''
        export HOME="$TMPDIR" OMP_NUM_THREADS=1
        ${python}/bin/python ${src}/tests/board_vectors.py > "$out"
      '';
  # Compile each replay once. The exporter and MLIR bindings use different Pythons.
  kernel =
    read:
    pkgs.runCommandCC "test-kernel.so"
      {
        nativeBuildInputs = [
          tools.graph-torch-mlir-sdk
          tools.graph-llvm
        ];
      }
      ''
        set -o pipefail
        (${read}) | mlir-opt --promote-buffers-to-stack=max-alloc-size-in-bytes=4096 \
          --expand-strided-metadata --lower-affine --convert-scf-to-cf \
          --llvm-request-c-wrappers --convert-to-llvm --reconcile-unrealized-casts \
          | mlir-translate --mlir-to-llvmir | opt -O2 \
          | llc -relocation-model=pic -filetype=obj -o kernel.o
        "$CC" -shared kernel.o -lm -o "$out"
      '';
  replay =
    extra:
    check "tinystories-board-replay" "test_mlir_replay" vectors (
      src:
      modelEnv
      // {
        ATEN_CPU_CAPABILITY = "avx2";
        BOARD_MODEL = stages.quantized;
        # torch_mlir.runtime supplies the pure Python NumPy descriptor helpers.
        PYTHONPATH = "${src}:${tools.graph-torch-mlir}/${tools.graph-compiler-python.sitePackages}";
        BOARD_LOOPS = kernel "cat ${stages.loops}/model.mlir";
        BOARD_FLAT = kernel "${tools.graph-compiler-python}/bin/python ${./mlir_runner.py} ${stages.flat}/model.mlir";
      }
      // extra
    );
in
{
  inherit reference;
  board-host = check "tinystories-board-host" "test_infer" host (_: { });
  verify = pkgs.writeShellScriptBin "board-verify" ''
    export PYTHONPATH=${source host}/tests BOARD_REFERENCE=${reference}
    export BOARD_OPENOCD=${tools.openocd}/bin/openocd
    exec ${pkgs.python311.withPackages (ps: [ ps.tokenizers ])}/bin/python -P -m verify_board "$@"
  '';
  frames = check "tinystories-frame-check" "test_frames" [ ./verify_frames.py ] (_: { });
  finite = kernel ''
    cat ${../custom_toolchain/torch-mlir/passes/sleef.mlir} ${./cases/board-math.mlir} \
      | ${tools.graph-torch-mlir-sdk}/bin/mlir-opt --load-pass-plugin=${tools.graph-calyx-opt} \
          --pass-pipeline='builtin.module(inline,canonicalize,cse,prepare-calyx,
            arith-expand,int-range-optimizations,canonicalize,cse,
            arith-unsigned-when-equivalent,scf-for-to-while)'
  '';

  board = check "tinystories-board-check" "test_board_export" vectors (
    _:
    modelEnv
    // {
      ATEN_CPU_CAPABILITY = "avx2";
      BOARD_MODEL = stages.quantized;
      BOARD_IMAGES = "${stages.rtl}/images";
    }
  );

  calyx-arithmetic =
    pkgs.runCommand "calyx-arithmetic"
      {
        nativeBuildInputs = [
          tools.graph-yosys
          tools.graph-four-state-verifier
        ];
      }
      ''
        # Simulate the synthesized design. Yosys accepts HardFloat's redundant
        # net declaration in divSqrtRecFN_small, which Icarus rejects directly.
        yosys -q -p 'read_verilog -defer -sv ${compileFlat ./arithmetic.mlir}/core.sv; hierarchy -check -top main; proc; opt; write_verilog -noattr core.v'
        iverilog -g2012 -s test -o test core.v ${../custom_toolchain/calyx/model_memory.sv} ${./arithmetic.sv}
        vvp test > "$out"
      '';

  # Prove the generated kernel's side of the memory protocol. Address and
  # data ports may be undefined when the corresponding bank is disabled.
  ports = pkgs.runCommand "tinystories-board-ports" { nativeBuildInputs = [ jq.bin ]; } ''
    # The final LayerNorm and causal mask are constants in the exported block.
    readonly_ports=$(jq -er --slurpfile constants ${stages.rtl}/constants.json 'keys + $constants[0] |
      map("-prove \(.)_write_en 0") | join(" ")' \
      ${stages.quantized}/weights.json)
    clocks=$(jq -er '.memories | map("-prove \(.name)_clk clk -prove \(.name)_reset reset") | join(" ")' \
      ${stages.interface})
    idle_ports=$(jq -er '.memories | map("-prove \(.name)_content_en 0") | join(" ")' \
      ${stages.interface})
    cat > ports.ys <<EOF
      read_verilog -defer -sv ${stages.core-rtl}/core.sv
      hierarchy -check -top main
      proc; flatten -noscopeinfo; opt_clean -purge; opt; check -assert
      select -module main
      select w:mem_*_clk w:mem_*_reset w:mem_*_write_en %u %u %cie*
      sat -verify -enable_undef -prove mem_0_write_en 0 $readonly_ports $clocks
      select -module main
      select w:mem_1_write_en w:mem_1_content_en %u %cie*
      sat -verify -enable_undef -set-def-inputs -set mem_1_content_en 1 -prove mem_1_write_en 1
      select -module main
      select w:mem_*_content_en %cie*
      sat -verify -enable_undef -set-def-inputs -set go 0 $idle_ports
    EOF
    jq -r '.memories[] | select(.total_size == 1) | .name |
      "select -module main",
      "select w:\(.)_addr0 w:\(.)_content_en %u %cie*",
      "sat -verify -enable_undef -set-def-inputs -set \(.)_content_en 1 -prove \(.)_addr0 0"
    ' ${stages.interface} >> ports.ys

    ulimit -s 262144
    ${tools.graph-yosys}/bin/yosys -Q -q -l "$out" -s ports.ys
  '';
  numerics = replay { };
  exact = replay {
    BOARD_IMAGES = "${stages.rtl}/images";
    BOARD_REFERENCE = reference;
  };

}
