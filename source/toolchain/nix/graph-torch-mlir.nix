{
  python,
  fetchurl,
  autoPatchelfHook,
  stdenv,
  zlib,
}:
python.pkgs.buildPythonPackage rec {
  pname = "torch-mlir";
  version = "20260401.769";
  format = "wheel";
  src = fetchurl {
    url = "https://github.com/llvm/torch-mlir-release/releases/download/dev-wheels/torch_mlir-${version}-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
    hash = "sha256-kHJ9qrMmik3VrK46IjI9dKBF2mnDPYSVvBv/i8NO/t4=";
  };
  nativeBuildInputs = [ autoPatchelfHook ];
  buildInputs = [
    stdenv.cc.cc.lib
    zlib
  ];
  dependencies = with python.pkgs; [
    numpy
    packaging
  ];
  pythonImportsCheck = [
    "torch_mlir.ir"
    "torch_mlir.execution_engine"
  ];
}
