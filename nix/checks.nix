{
  pkgs,
  jq,
  tools,
  python,
  source,
  scripts,
  memoryScripts,
  calibration,
  torchao,
  variant,
  torchPath,
  backend,
  checkedCore,
  stages,
  snapshot,
}:
let
  check =
    name: test: files: env:
    let
      src = source (files ++ [ (../tests + "/${test}.py") ]);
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
  simulator = {
    YOSYS = "${tools.graph-yosys}/bin/yosys";
    IVERILOG = "${tools.graph-four-state-verifier}/bin/iverilog";
    VVP = "${tools.graph-four-state-verifier}/bin/vvp";
  };
  host = [
    ../tools/infer.py
    ../tools/verify_board.py
  ];
  vectors = scripts ++ [ ../tests/board_vectors.py ];
  modelEnv = {
    MODEL_SNAPSHOT = snapshot;
    CALIBRATION = calibration;
  };
  boardEnv = modelEnv // {
    ATEN_CPU_CAPABILITY = "avx2";
    BOARD_MODEL = stages.quantized;
    BOARD_IMAGES = "${stages.rtl}/images";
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
  replay =
    extra:
    check "tinystories-board-replay" "test_board_exact" (vectors ++ [ ../tests/mlir_runner.py ]) (
      src:
      modelEnv
      // {
        ATEN_CPU_CAPABILITY = "avx2";
        BOARD_MODEL = stages.quantized;
        PYTHONPATH = "${src}:${torchPath}";
        BOARD_LOOPS = "${stages.loops}/model.mlir";
        BOARD_FLAT = "${stages.flat}/model.mlir";
        MLIR_OPT = "${tools.graph-torch-mlir-sdk}/bin/mlir-opt";
      }
      // extra
    );
in
{
  inherit reference;
  # Exercise the public compiler with exports unrelated to any application.
  pipeline =
    compile: name:
    let
      src = source [
        ../tests/test_pipeline.py
        ../tests/mlir_runner.py
      ];
      env = {
        nativeBuildInputs = [ python ];
        ATEN_CPU_CAPABILITY = "avx2";
        PYTHONPATH = torchPath;
        MLIR_OPT = "${tools.graph-torch-mlir-sdk}/bin/mlir-opt";
      };
      archive = pkgs.runCommand "${name}.pt2" env ''
        export HOME="$TMPDIR"
        python ${src}/tests/test_pipeline.py ${name} "$out"
      '';
      result = compile archive;
    in
    pkgs.runCommand "pipeline-${name}" env ''
      export HOME="$TMPDIR"
      python ${src}/tests/test_pipeline.py ${name} ${result.flat}/model.mlir
      test -s ${result.core-rtl}/core.sv
      touch "$out"
    '';

  verify = pkgs.writeShellScriptBin "board-verify" ''
    export PYTHONPATH=${source host} BOARD_REFERENCE=${reference}
    exec ${pkgs.python311.withPackages (ps: [ ps.tokenizers ])}/bin/python -P -m tools.verify_board "$@"
  '';
  frames = check "tinystories-frame-check" "test_frames" [ ../tools/verify_frames.py ] (_: { });
  infer =
    tokenizer:
    check "tinystories-host-check" "test_infer" host (_: {
      BOARD_TOKENIZER = tokenizer;
    });
  board = check "tinystories-board-check" "test_board" (vectors ++ memoryScripts) (
    _:
    boardEnv
    // {
      BOARD_INTERFACE = stages.interface;
    }
  );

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
    # Keep Calyx's $onehot0 conditions. Slang needs a formal assertion
    # instead of the simulation-only $fatal on the failure branch.
    sed '/\$fatal(2, "Multiple assignment to port/c\    assert (0);' ${checkedCore}/core.sv > checked.sv
    cat >> ports.ys <<'EOF'
      design -reset
      read_slang --threads 1 --max-parse-depth 65536 --keep-hierarchy --top main checked.sv
      hierarchy -check -top main
      proc; flatten -noscopeinfo; chformal -lower; memory_collect; opt_clean -purge; check -assert
      # Prove the guards for arbitrary current state and Boolean inputs.
      select -module main
      select t:$assert %ci1 %cie*
      submod -name checks
      select -clear
      hierarchy -top checks
      opt -fast
    EOF
    # Check that every guard from the verified Calyx output reached SAT.
    guards=$(grep -c '\$fatal(2, "Multiple assignment to port' ${checkedCore}/core.sv)
    test "$guards" -gt 0
    printf 'wreduce; opt_clean\n%.0s' {1..12} >> ports.ys
    echo "select -assert-count $guards"' t:$assert; sat -verify -prove-asserts' >> ports.ys
    ulimit -s 65536
    ${simulator.YOSYS} -Q -q -l "$out" -s ports.ys
  '';

  # No synthesis or RTL dependency. Even oversized inputs must agree with PyTorch.
  numerics = replay { };
  exact = replay {
    BOARD_IMAGES = "${stages.rtl}/images";
    BOARD_REFERENCE = reference;
  };

  finite = pkgs.runCommand "tinystories-board-math.mlir" { } ''
    set -o pipefail
    opt=${tools.graph-torch-mlir-sdk}/bin/mlir-opt
    cat ${../source/toolchain/compiler/passes/torch/sleef.mlir} ${../tests/cases/board-math.mlir} \
      | "$opt" --inline --canonicalize --cse \
      | ${tools.graph-calyx-opt}/bin/llm2fpga-calyx-opt --prepare-calyx-arithmetic \
      | "$opt" --arith-expand --int-range-optimizations --canonicalize --cse \
          --arith-unsigned-when-equivalent --scf-for-to-while -o "$out"
  '';

  quantization =
    check "tinystories-${variant}quantization-check"
      (if torchao then "test_quantize_torchao" else "test_quantize")
      (scripts ++ [ ../model/import_torch.py ] ++ pkgs.lib.optional torchao ../tests/test_quantize.py)
      (
        _:
        modelEnv
        // {
          QUANTIZED_MODEL = "${stages.quantized}/model.pt2";
        }
      );

  qparams =
    check "model-qparams-equivalence" "test_qparams"
      [ ../model/import_torch.py ../tests/extract_operation.py ../tests/mlir_runner.py ]
      (src: {
        PYTHONPATH = "${src}:${src}/tests:${torchPath}";
        QUANTIZED_MODEL = "${stages.quantized}/model.pt2";
        TORCH_OPT = "${tools.graph-torch-mlir}/bin/torch-mlir-opt";
        MLIR_OPT = "${tools.graph-torch-mlir-sdk}/bin/mlir-opt";
      });

  model-memory = check "model-memory-check" "test_model_memory" [ ../rtl/model_memory.sv ] (
    src:
    simulator
    // {
      MODEL_MEMORY = "${src}/rtl/model_memory.sv";
      CIDER_DATA = "${tools.graph-calyx-backend}/bin/cider-data-converter";
    }
  );

  calyx-arithmetic = check "calyx-arithmetic-equivalence" "test_calyx_arithmetic" [ ../tests/cases ] (
    _:
    simulator
    // {
      ATEN_CPU_CAPABILITY = "avx2";
      SLEEF_MLIR = ../source/toolchain/compiler/passes/torch/sleef.mlir;
      TORCH_OPT = "${tools.graph-torch-mlir}/bin/torch-mlir-opt";
      MLIR_OPT = "${tools.graph-torch-mlir-sdk}/bin/mlir-opt";
      CALYX_OPT = "${tools.graph-calyx-opt}/bin/llm2fpga-calyx-opt";
      CALYX_TRANSLATE = "${tools.graph-circt}/bin/circt-translate";
      CALYX = "${backend}/bin/calyx";
      CALYX_LIBRARY = "${backend}/share/calyx";
    }
  );
}
