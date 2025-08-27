# Build TXE to LLVM conversion library
add_triton_library(TritonTXEToLLVM
  TritonTXEToLLVMPass.cpp
  ConvertLayoutPass.cpp
  
  DEPENDS
    TritonTXEConversionPassIncGen
    
  LINK_LIBS PUBLIC
    TritonTXEIR
    TritonGPUIR
    TritonIR
    TritonAnalysis
    MLIRPass
    MLIRTransforms
    MLIRLLVMDialect
    MLIRLLVMToLLVMIRTranslation
    MLIRGPUOps
    MLIRSCFDialect
    MLIRControlFlowDialect
)