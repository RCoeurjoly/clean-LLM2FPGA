{
  pkgs,
  tools,
  python,
  source,
  scripts,
  calibration,
  torchao,
  variant,
  torchPath,
  backend,
  quantized,
  rtl,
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
in
{
  frames = check "tinystories-frame-check" "test_frames" [ ../tools/verify_frames.py ] (_: { });
  infer =
    tokenizer:
    check "tinystories-host-check" "test_infer" [ ../tools/infer.py ] (_: {
      BOARD_TOKENIZER = tokenizer;
    });
  board =
    check "tinystories-board-check" "test_board"
      (
        scripts
        ++ [
          ../tools/bind_board.py
          ../tools/bind_memories.py
          ../tools/board_fit.py
          ../tools/board_memory.py
        ]
      )
      (_: {
        MODEL_SNAPSHOT = snapshot;
        CALIBRATION = calibration;
        BOARD_MODEL = quantized;
        BOARD_IMAGES = "${rtl}/images";
      });

  quantization =
    check "tinystories-${variant}quantization-check"
      (if torchao then "test_quantize_torchao" else "test_quantize")
      (scripts ++ [ ../model/import_torch.py ])
      (_: {
        MODEL_SNAPSHOT = tools.model-snapshot;
        CALIBRATION = calibration;
      });

  qparams =
    check "model-qparams-equivalence" "test_qparams"
      [ ../model/import_torch.py ../tests/extract_operation.py ]
      (src: {
        PYTHONPATH = "${src}:${src}/tests:${torchPath}";
        QUANTIZED_MODEL = "${quantized}/model.pt2";
        TORCH_OPT = "${tools.graph-torch-mlir}/bin/torch-mlir-opt";
        MLIR_OPT = "${tools.graph-torch-mlir-sdk}/bin/mlir-opt";
      });

  model-memory =
    check "model-memory-check" "test_model_memory" [ ../tools/bind_memories.py ../rtl/model_memory.sv ]
      (
        src:
        simulator
        // {
          MODEL_MEMORY = "${src}/rtl/model_memory.sv";
        }
      );

  calyx-arithmetic = check "calyx-arithmetic-equivalence" "test_calyx_arithmetic" [ ../tests/cases ] (
    _:
    simulator
    // {
      MLIR_OPT = "${tools.graph-torch-mlir-sdk}/bin/mlir-opt";
      CALYX_OPT = "${tools.graph-calyx-opt}/bin/llm2fpga-calyx-opt";
      CALYX_TRANSLATE = "${tools.graph-calyx-opt}/bin/llm2fpga-calyx-translate";
      CALYX = "${backend}/bin/calyx";
      CALYX_LIBRARY = "${backend}/share/calyx";
      FLOAT_CAST = "${backend}/share/calyx/primitives/float/float_cast.sv";
    }
  );
}
