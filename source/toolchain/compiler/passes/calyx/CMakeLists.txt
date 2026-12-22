cmake_minimum_required(VERSION 3.20)
project(LLM2FPGACalyxPasses LANGUAGES C CXX)
find_package(MLIR REQUIRED CONFIG)
find_package(CIRCT REQUIRED CONFIG)
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)
add_executable(
    llm2fpga-calyx-opt
    Driver.cpp
    PrepareArithmetic.cpp
    PrepareMath.cpp
    SCFToCalyx.cpp
    FlattenMemRefs.cpp
)
target_compile_options(llm2fpga-calyx-opt PRIVATE -fno-rtti)
target_link_libraries(
    llm2fpga-calyx-opt
    PRIVATE
        CIRCTSupport
        CIRCTPipelineOps
        CIRCTCalyx
        CIRCTCalyxTransforms
        CIRCTHW
        CIRCTComb
        MLIROptLib
        MLIRAffineToStandard
        MLIRTransforms
        MLIRArithDialect
        MLIRFuncDialect
        MLIRMemRefDialect
        MLIRSCFDialect
        MLIRMathDialect
        MLIRMathTransforms
        MLIRControlFlowDialect
        MLIRControlFlowTransforms
)
target_compile_features(llm2fpga-calyx-opt PRIVATE cxx_std_17)
target_include_directories(
    llm2fpga-calyx-opt
    PRIVATE ${MLIR_INCLUDE_DIRS} ${LLVM_INCLUDE_DIRS} ${CIRCT_INCLUDE_DIRS}
)
install(TARGETS llm2fpga-calyx-opt RUNTIME DESTINATION bin)
