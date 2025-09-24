add_triton_library(TritonToTXE
  ConvertTTIRToTXEPass.cpp

  DEPENDS
  TritonToTXEPassIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRArithDialect
  MLIRFuncDialect
  MLIRMathDialect
  MLIRMemRefDialect
  MLIRPass
  MLIRSupport
  MLIRTransforms
  TritonIR
)