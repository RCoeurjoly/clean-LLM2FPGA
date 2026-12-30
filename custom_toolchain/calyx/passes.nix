{
  runCommandCC,
  mlir,
  libllvm,
}:
runCommandCC "llm2fpga-calyx-passes.so"
  {
    buildInputs = [
      mlir
      libllvm
    ];
  }
  ''
    "$CXX" -std=c++17 -fno-rtti -fPIC -shared ${./passes/PrepareArithmetic.cpp} \
      -lMLIR -lLLVM -o "$out"
  ''
