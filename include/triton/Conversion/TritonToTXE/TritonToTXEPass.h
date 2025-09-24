#ifndef TRITON_CONVERSION_TRITONTOTXE_TRITONTOTXEPASS_H
#define TRITON_CONVERSION_TRITONTOTXE_TRITONTOTXEPASS_H

#include <memory>

namespace mlir {

class ModuleOp;
template <typename T> class OperationPass;

namespace triton {

// Create the TritonToTXE conversion pass
std::unique_ptr<OperationPass<ModuleOp>> createConvertTritonToTXEPass();

} // namespace triton
} // namespace mlir

#endif
