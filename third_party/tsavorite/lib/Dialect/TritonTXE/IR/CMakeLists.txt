# Build TXE dialect implementation library
add_triton_library(TritonTXEIR
  Dialect.cpp
  Ops.cpp
  
  DEPENDS
    TritonTXETableGen
    
  LINK_LIBS PUBLIC
    MLIRIR
    MLIRSupport
    MLIRSideEffectInterfaces
    MLIRInferTypeOpInterface
    TritonIR
)