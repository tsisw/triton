//===----------------------------------------------------------------------===//
// TXE Conversion Passes Header
//===----------------------------------------------------------------------===//

#ifndef TRITON_CONVERSION_TRITONTXETOLLVM_PASSES_H
#define TRITON_CONVERSION_TRITONTXETOLLVM_PASSES_H

#include "mlir/Pass/Pass.h"
#include <memory>

namespace mlir {
class ModuleOp;
class MLIRContext;
class Pass;

namespace triton {
namespace txe {

// Generate pass declarations
#define GEN_PASS_DECL
#include "triton/third_party/tsavorite/include/TritonTXEToLLVM/Passes.h.inc"

// Create pass functions
std::unique_ptr<Pass> createConvertTritonGPUToTXEPass(unsigned computeCapability = 80,
                                                       bool enableFastMath = false);
std::unique_ptr<Pass> createConvertTXEToLLVMPass(const std::string &targetTriple = "txe-unknown-unknown");
std::unique_ptr<Pass> createOptimizeTXEPass(unsigned optimizationLevel = 2);

// Register all TXE passes
void registerTXEPasses();

// Generate pass registration
#define GEN_PASS_REGISTRATION
#include "triton/third_party/tsavorite/include/TritonTXEToLLVM/Passes.h.inc"

} // namespace txe
} // namespace triton
} // namespace mlir

#endif // TRITON_CONVERSION_TRITONTXETOLLVM_PASSES_H