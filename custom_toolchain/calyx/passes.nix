{
  lib,
  stdenv,
  cmake,
  ninja,
  zlib,
  mlir,
  libllvm,
}:
stdenv.mkDerivation {
  pname = "llm2fpga-typed-calyx-driver";
  version = "0.1.0";
  src = lib.cleanSource ./passes;
  nativeBuildInputs = [
    cmake
    ninja
  ];
  buildInputs = [
    mlir
    libllvm
    zlib
  ];
  cmakeFlags = [
    "-GNinja"
    (lib.cmakeFeature "MLIR_DIR" "${mlir.dev}/lib/cmake/mlir")
    (lib.cmakeFeature "LLVM_DIR" "${libllvm.dev}/lib/cmake/llvm")
  ];
}
