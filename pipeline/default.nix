{
  pkgs,
  tools,
  snapshot,
}:
let
  inherit (pkgs) lib;
  source =
    files:
    lib.fileset.toSource {
      root = ../.;
      fileset = lib.fileset.unions files;
    };
  model = import ./pytorch {
    inherit pkgs snapshot source;
  };
  inherit (model) quantized;
  compiler = import ./mlir {
    inherit pkgs tools;
    kernels = {
      model = {
        file = "${quantized}/model.pt2";
        strided = true;
      };
      projection = {
        file = "${quantized}/projection.pt2";
      };
    };
    caller = {
      program = ../custom_toolchain/torch-mlir/emit_token_step.py;
      config = "${snapshot}/config.json";
    };
  };
  hardware = import ./rtl {
    inherit pkgs snapshot quantized;
    inherit (compiler.stages) core-rtl interface calyx;
    inherit (tools) yosys;
  };
  stages = compiler.stages // hardware // { inherit quantized; };
in
{
  inherit stages source;
  inherit (model) python scripts calibration;
  inherit (compiler) compileFlat;
}
