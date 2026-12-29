{
  python,
  wheel,
  runCommand,
  autoPatchelfHook,
  stdenv,
  zlib,
}:
# The MLIR Python bindings and execution engine must come from the same
# build. Keep the upstream release artifact locked with the compiler inputs.
python.pkgs.buildPythonPackage rec {
  pname = "torch-mlir";
  version = "20260401.769";
  format = "wheel";
  src = runCommand "torch_mlir-${version}-cp311-cp311-manylinux_2_27_x86_64.whl" { } ''
    cp ${wheel} "$out"
  '';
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
