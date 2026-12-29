{
  pkgs,
  jq,
  tools,
  profile,
  snapshot,
}:
let
  inherit (pkgs) lib;
  board = profile == "board";
  torchao = board || profile == "torchao";
  variant = lib.optionalString torchao "${profile}-";
  source =
    files:
    lib.fileset.toSource {
      root = ../.;
      fileset = lib.fileset.unions files;
    };
  model = import ./pytorch {
    inherit
      pkgs
      board
      torchao
      variant
      snapshot
      source
      ;
  };
  inherit (model) quantized;
  compiler = import ./mlir {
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
    compact = board;
    caller =
      if board then
        {
          program = ./mlir/link.py;
          config = "${snapshot}/config.json";
        }
      else
        null;
  };
  hardware = import ./rtl {
    inherit pkgs board variant;
    inherit snapshot quantized;
    inherit (compiler.stages) core-rtl interface calyx;
    yosys = tools.graph-yosys;
  };
  stages = compiler.stages // hardware // { inherit quantized; };
in
{
  inherit stages;
  checks = import ../tests/checks.nix {
    inherit (model) python scripts calibration;
    inherit (compiler) torchPath compileFlat;
    inherit
      pkgs
      jq
      tools
      source
      snapshot
      stages
      ;
  };
}
