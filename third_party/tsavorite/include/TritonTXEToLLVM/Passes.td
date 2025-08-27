//===----------------------------------------------------------------------===//
// TXE Conversion Passes TableGen Definitions
//===----------------------------------------------------------------------===//

#ifndef TRITON_TXE_CONVERSION_PASSES
#define TRITON_TXE_CONVERSION_PASSES

include "mlir/Pass/PassBase.td"

def ConvertTritonGPUToTXE : Pass<"convert-tritongpu-to-txe", "mlir::ModuleOp"> {
  let summary = "Convert TritonGPU dialect to TXE dialect";
  let description = [{
    This pass converts operations from the TritonGPU dialect to the TXE
    dialect, preparing for device-specific code generation.
    
    MOCK: Currently provides basic conversion stubs.
  }];
  
  let dependentDialects = [
    "mlir::triton::TritonDialect",
    "mlir::triton::gpu::TritonGPUDialect", 
    "mlir::triton::txe::TritonTXEDialect",
    "mlir::LLVM::LLVMDialect"
  ];
  
  let options = [
    Option<"computeCapability", "compute-capability", "unsigned", "80",
           "TXE compute capability (mock value)">,
    Option<"enableFastMath", "enable-fast-math", "bool", "false",
           "Enable fast math optimizations">
  ];
}

def ConvertTXEToLLVM : Pass<"convert-txe-to-llvm", "mlir::ModuleOp"> {
  let summary = "Convert TXE dialect to LLVM dialect";
  let description = [{
    Final conversion pass that lowers TXE operations to LLVM IR for
    code generation.
    
    MOCK: Currently generates placeholder LLVM IR.
  }];
  
  let dependentDialects = [
    "mlir::triton::txe::TritonTXEDialect",
    "mlir::LLVM::LLVMDialect",
    "mlir::gpu::GPUDialect"
  ];
  
  let options = [
    Option<"targetTriple", "target-triple", "std::string",
           "\"txe-unknown-unknown\"",
           "Target triple for code generation">
  ];
}

def OptimizeTXE : Pass<"optimize-txe", "mlir::ModuleOp"> {
  let summary = "Optimize TXE operations";
  let description = [{
    Performs TXE-specific optimizations including:
    - Memory access coalescing
    - Instruction scheduling
    - Register allocation hints
    
    MOCK: Currently a no-op pass.
  }];
  
  let dependentDialects = [
    "mlir::triton::txe::TritonTXEDialect"
  ];
  
  let options = [
    Option<"optimizationLevel", "opt-level", "unsigned", "2",
           "Optimization level (0-3)">
  ];
}

#endif // TRITON_TXE_CONVERSION_PASSES