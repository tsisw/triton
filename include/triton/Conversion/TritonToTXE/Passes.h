#ifndef TRITON_CONVERSION_TRITONTOTXE_PASSES_H
#define TRITON_CONVERSION_TRITONTOTXE_PASSES_H

#include "triton/Conversion/TritonToTXE/TritonToTXEPass.h"

namespace mlir {
namespace triton {

#define GEN_PASS_REGISTRATION
#include "triton/Conversion/TritonToTXE/Passes.h.inc"

} // namespace triton
} // namespace mlir

#endif
