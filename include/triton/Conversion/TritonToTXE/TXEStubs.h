#ifndef TRITON_CONVERSION_TRITONTOTXE_TXESTUBS_H
#define TRITON_CONVERSION_TRITONTOTXE_TXESTUBS_H

// Stub declarations for TXE dialect to allow compilation
// The actual TXE dialect will be loaded at runtime via plugin

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Types.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"

namespace mlir {
namespace txe {

// Stub TXE dialect declaration
class TXEDialect : public Dialect {
public:
  explicit TXEDialect(MLIRContext *context);
  static StringRef getDialectNamespace() { return "txe"; }
  
  // Stub method for getting comparison codes
  static std::optional<int> getTVUCMPCode(arith::CmpFPredicate predicate);
};

// Stub enum declarations
enum class MathOpCode {
  tvu_fadd,
  tvu_fsub,
  tvu_fmul,
  tvu_fabs,
  tvu_fmax,
  tvu_fmin,
  tvu_fneg,
  tvu_add,
  tvu_sub,
  tvu_mul,
  tvu_tr_sqrt,
  tvu_tr_exp2,
  tvu_tr_log2,
  tvu_tr_sin,
  tvu_tr_inv,
  tvu_bw_and,
  tvu_bw_or,
  tvu_bw_xor,
  tvu_bw_not,
  tvu_cmp_float
};

enum class MemOpCode {
  tvu_ld,
  tvu_st
};

enum class RegisterType {
  tvu_vrf
};

enum class TVUPreOpCode {
  // Comparison predicate codes
  tvu_cmp_gt,
  tvu_cmp_eq,
  tvu_cmp_lt,
  tvu_cmp_ge,
  tvu_cmp_ne
};

// Stub attribute classes
class MathOpCodeAttr : public Attribute {
public:
  static MathOpCodeAttr get(MLIRContext *context, MathOpCode opcode);
};

class TVUOpModeAttr : public Attribute {
public:
  static TVUOpModeAttr get(MLIRContext *context, bool = false, bool = false, bool = false, TVUPreOpCode = TVUPreOpCode::tvu_cmp_eq);
};

// Stub type classes  
class TVUVectorType : public Type {
public:
  static TVUVectorType get(MLIRContext *context, Type elementType, RegisterType regType);
};

// Stub operation declarations
class BlobOp;
class TDUMemoryOp;
class TVUBroadcastScalarOp;
class TVUMathOp;
class YieldOp;

} // namespace txe
} // namespace mlir

#endif
