//===----------------------------------------------------------------------===//
// TXE Operations Header
//===----------------------------------------------------------------------===//

#ifndef TRITON_DIALECT_TRITONTXE_IR_OPS_H
#define TRITON_DIALECT_TRITONTXE_IR_OPS_H

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/TypeSwitch.h"

// Include dialect
#include "triton/third_party/tsavorite/include/Dialect/TritonTXE/IR/TritonTXEDialect.h"

// Include generated enums
#include "triton/third_party/tsavorite/include/Dialect/TritonTXE/IR/OpsEnums.h.inc"

// Include generated attributes
#define GET_ATTRDEF_CLASSES
#include "triton/third_party/tsavorite/include/Dialect/TritonTXE/IR/OpsAttributes.h.inc"

// Include generated operation declarations
#define GET_OP_CLASSES
#include "triton/third_party/tsavorite/include/Dialect/TritonTXE/IR/Ops.h.inc"

#endif // TRITON_DIALECT_TRITONTXE_IR_OPS_H