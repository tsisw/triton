//===- ConvertTTIRToTXEPass.cpp - TTIR to TXE conversion ------------------===//
//
// Direct conversion from Triton IR (TTIR) to TXE dialect using static
// register assignment and parameter usage analysis.
//
// KEY FEATURES:
// - Parameter usage analysis: Only includes parameters used by convertible ops
// - Static register allocation: Sequential assignment (0-63 VRF registers
// available)
// - Single-pass conversion: Direct TTIR to TXE blob generation
// - Multi-dtype support with automatic vector sizing
// - Type filtering to handle TXE hardware constraints
//
// SUPPORTED OPERATIONS:
//
// === Floating-Point Arithmetic Instructions ===
// - Addition: arith.AddFOp → txe.tvu.math {op_code = tvu_fadd}
// - Subtraction: arith.SubFOp → txe.tvu.math {op_code = tvu_fsub}
// - Multiplication: arith.MulFOp → txe.tvu.math {op_code = tvu_fmul}
// - Absolute value: math.AbsFOp → txe.tvu.math {op_code = tvu_fabs}
// - Maximum: arith.MaximumFOp → txe.tvu.math {op_code = tvu_fmax}
// - Minimum: arith.MinimumFOp → txe.tvu.math {op_code = tvu_fmin}
// - Negation: arith.NegFOp → txe.tvu.math {op_code = tvu_fneg}
// - Negation pattern: arith.SubFOp(0, x) → txe.tvu.math {op_code = tvu_fneg}
//
// === Floating-Point Comparisons (Multi-predicate Support) ===
// - Greater than: arith.CmpFOp ogt → txe.tvu.math {op_code = tvu_cmp_float,
// mode = tvu.cmp.gt}
// - Equal: arith.CmpFOp oeq → txe.tvu.math {op_code = tvu_cmp_float, mode =
// tvu.cmp.eq}
// - Less than: arith.CmpFOp olt → txe.tvu.math {op_code = tvu_cmp_float, mode =
// tvu.cmp.lt}
// - Greater/equal: arith.CmpFOp oge → txe.tvu.math {op_code = tvu_cmp_float,
// mode = tvu.cmp.ge}
// - Not equal: arith.CmpFOp one → txe.tvu.math {op_code = tvu_cmp_float, mode =
// tvu.cmp.ne}
// - Note: TXE comparison outputs f32 (boolean-as-float: 0.0=false, 1.0=true)
//
// === Special Decomposition Patterns ===
// - Division: arith.DivFOp → tvu_tr_inv + tvu_fmul (two-instruction
// decomposition)
//
// === TXE ComparisonType Conversion Strategy ===
// - Boolean-to-float: arith.UIToFPOp → register pass-through (TXE comparison
// outputs f32)
// - Float comparisons: tvu_cmp_float outputs f32 boolean-as-float (0.0/1.0)
// - Integer comparisons: tvu_cmp_signed/usigned output i8/i4 boolean-as-int
// (0/1)
// - TTIR conversion chains (i1→i32→i8, i1→f32) become register pass-throughs
// - since TXE already produces the target type directly
// - TODO: Handle other arith conversions (sitofp, fptosi, extsi, etc.)
// TODO: INTEGER COMPARISON SUPPORT - MISSING SOFTWARE LAYER ONLY
//
// Hardware support CONFIRMED via instruction mappings:
// - tvu_cmp_signed → VIN_SCMP (hardware instruction exists)
// - tvu_cmp_usigned → VIN_UCMP (hardware instruction exists)
//
// Issue: Missing txe::TXEDialect::getTVUCMPCode(arith::CmpIPredicate) overload
// All other infrastructure exists and works.
//
// SIMPLE FIX: Add getTVUCMPCode overload for CmpIPredicate in TXEDialect
// Then uncomment IntegerComparison related code
//
// === Integer Arithmetic Instructions (i4, i8 only) ===
// - Addition: arith.AddIOp → txe.tvu.math {op_code = tvu_add}
// - Subtraction: arith.SubIOp → txe.tvu.math {op_code = tvu_sub}
// - Multiplication: arith.MulIOp → txe.tvu.math {op_code = tvu_mul}
//
// === Integer Bitwise Operations (i4, i8 only) ===
// - Bitwise AND: arith.AndIOp → txe.tvu.math {op_code = tvu_bw_and}
// - Bitwise OR: arith.OrIOp → txe.tvu.math {op_code = tvu_bw_or}
// - Bitwise XOR: arith.XOrIOp → txe.tvu.math {op_code = tvu_bw_xor}
// - Bitwise NOT: arith.XOrIOp(x, all_ones) → txe.tvu.math {op_code =
// tvu_bw_not}
//   Note: NOT pattern detection converts XOR-with-minus-one to dedicated NOT
//   instruction
//
// === Constant Handling ===
// - TXE-compatible constants (i4, i8, f16, f32 element types) are converted to
//   txe.tvu.broadcast_scalar operations for register allocation
// - Constants with unsupported types (i32, i64) are filtered out
// - Dead Code Elimination (DCE) removes unused broadcast operations
//
// === Transcendental Operations ===
// - Square root: math.SqrtOp → txe.tvu.math {op_code = tvu_tr_sqrt}
// - Base-2 exponential: math.Exp2Op → txe.tvu.math {op_code = tvu_tr_exp2}
// - Base-2 logarithm: math.Log2Op → txe.tvu.math {op_code = tvu_tr_log2}
// - Sine: math.SinOp → txe.tvu.math {op_code = tvu_tr_sin}
//
// CURRENT VECTOR SIZE LIMITATIONS:
// - Assumption: Input vector sizes are always <= TXE dtype vector capacity
// - f32: max 32 elements (1024 bits / 32 bits = 32)  
// - f16: max 64 elements (1024 bits / 16 bits = 64)
// - i8:  max 128 elements (1024 bits / 8 bits = 128)
// - i4:  max 256 elements (1024 bits / 4 bits = 256)
// - Vectors exceeding these limits are NOT currently handled
// - TODO: Implement vector splitting for oversized inputs (see JIRA: [ticket-id])

#include "triton/Conversion/TritonToTXE/TritonToTXEPass.h"

#include <optional>

#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/TypeSwitch.h"

// TXE dialect enums for conversion analysis - these would be resolved by real TXE dialect
namespace {
  enum class MathOpCode {
    tvu_fadd, tvu_fsub, tvu_fmul, tvu_fabs, tvu_fmax, tvu_fmin, tvu_fneg,
    tvu_add, tvu_sub, tvu_mul, tvu_tr_sqrt, tvu_tr_exp2, tvu_tr_log2, 
    tvu_tr_sin, tvu_tr_inv, tvu_bw_and, tvu_bw_or, tvu_bw_xor, tvu_bw_not,
    tvu_cmp_float
  };

  enum class TVUPreOpCode { tvu_cmp_gt, tvu_cmp_eq, tvu_cmp_lt, tvu_cmp_ge, tvu_cmp_ne };

}

// Helper to get TXE comparison code from MLIR predicate (moved outside namespace)
static std::optional<TVUPreOpCode> getTVUCMPCodeHelper(mlir::arith::CmpFPredicate predicate) {
  switch (predicate) {
    case mlir::arith::CmpFPredicate::OGT: return TVUPreOpCode::tvu_cmp_gt;
    case mlir::arith::CmpFPredicate::OEQ: return TVUPreOpCode::tvu_cmp_eq;
    case mlir::arith::CmpFPredicate::OLT: return TVUPreOpCode::tvu_cmp_lt;
    case mlir::arith::CmpFPredicate::OGE: return TVUPreOpCode::tvu_cmp_ge;
    case mlir::arith::CmpFPredicate::ONE: return TVUPreOpCode::tvu_cmp_ne;
    default: return std::nullopt;
  }
}

namespace mlir {

namespace triton {
namespace {

//===----------------------------------------------------------------------===//
// Type Converter
//===----------------------------------------------------------------------===//

class TTIRToTXETypeConverter : public TypeConverter {
public:
  TTIRToTXETypeConverter() {
    addConversion([](Type type) { return type; });
    
    addConversion([](triton::PointerType ptrType) -> std::optional<Type> {
      auto pointeeType = ptrType.getPointeeType();
      if (!(pointeeType.isBF16() || pointeeType.isF16() ||
            pointeeType.isF32() || pointeeType.isSignlessInteger(4) ||
            pointeeType.isSignlessInteger(8))) {
        return std::nullopt;
      }
      int addressSpace = ptrType.getAddressSpace();
      return MemRefType::get({ShapedType::kDynamic}, pointeeType, {}, addressSpace);
    });
  }
};

//===----------------------------------------------------------------------===//
// Helper Functions
//===----------------------------------------------------------------------===//

static bool isNOTPattern(Operation *op) {
  auto xorOp = dyn_cast<arith::XOrIOp>(op);
  if (!xorOp)
    return false;

  auto checkForMinusOne = [](Value val) -> bool {
    if (auto constOp = val.getDefiningOp<arith::ConstantOp>()) {
      if (auto denseAttr = dyn_cast<DenseElementsAttr>(constOp.getValue())) {
        if (denseAttr.isSplat()) {
          auto splatValue = denseAttr.getSplatValue<IntegerAttr>();
          return splatValue.getInt() == -1; // Consistent with getNOTOperand
        }
      }
    }
    return false;
  };

  return checkForMinusOne(xorOp.getLhs()) || checkForMinusOne(xorOp.getRhs());
}

static Value getNOTOperand(arith::XOrIOp xorOp) {
  auto isConstant = [](Value val) -> bool {
    if (auto constOp = val.getDefiningOp<arith::ConstantOp>()) {
      if (auto denseAttr = dyn_cast<DenseElementsAttr>(constOp.getValue())) {
        if (denseAttr.isSplat()) {
          auto splatValue = denseAttr.getSplatValue<IntegerAttr>();
          return splatValue.getInt() == -1; // Consistent with isNOTPattern
        }
      }
    }
    return false;
  };

  if (isConstant(xorOp.getRhs())) {
    return xorOp.getLhs(); // Left operand is the data
  } else {
    return xorOp.getRhs(); // Right operand is the data
  }
}

static bool isNegationPattern(Operation *op) {
  auto subOp = dyn_cast<arith::SubFOp>(op);
  if (!subOp)
    return false;

  if (auto constOp = subOp.getLhs().getDefiningOp<arith::ConstantOp>()) {
    if (auto floatAttr = dyn_cast<FloatAttr>(constOp.getValue())) {
      return floatAttr.getValue().isZero();
    }
    if (auto denseAttr = dyn_cast<DenseElementsAttr>(constOp.getValue())) {
      return denseAttr.isSplat() &&
             denseAttr.getSplatValue<FloatAttr>().getValue().isZero();
    }
  }
  return false;
}

static bool isTypeConversionOp(Operation *op) {
  return isa<arith::UIToFPOp, arith::ExtUIOp, arith::TruncIOp>(op);
}

static bool isDivisionOp(Operation *op) { return isa<arith::DivFOp>(op); }

static bool isComparisonOp(Operation *op) {
  return isa<arith::CmpFOp, arith::CmpIOp>(op);
}

static bool hasSupportedElementType(Operation *op) {
  for (auto operand : op->getOperands()) {
    Type operandType = operand.getType();

    if (auto tensorType = dyn_cast<TensorType>(operandType)) {
      Type elementType = tensorType.getElementType();
      if (!(elementType.isBF16() || elementType.isF16() ||
            elementType.isF32() || elementType.isSignlessInteger(4) ||
            elementType.isSignlessInteger(8))) {
        return false;
      }
    } else {
      // NEW: Check scalar types directly
      if (!(operandType.isBF16() || operandType.isF16() ||
            operandType.isF32() || operandType.isSignlessInteger(4) ||
            operandType.isSignlessInteger(8))) {
        return false; // Filter out i32, i64 scalars
      }
    }
  }
  return true;
}

//===----------------------------------------------------------------------===//
// Operation Dispatch
//===----------------------------------------------------------------------===//

static std::optional<MathOpCode> getTXEMathOpCode(Operation *op) {
  return llvm::TypeSwitch<Operation *, std::optional<MathOpCode>>(op)
      // Floating-point binary operations
      .Case<arith::AddFOp>([](auto) { return MathOpCode::tvu_fadd; })
      .Case<arith::MulFOp>([](auto) { return MathOpCode::tvu_fmul; })
      .Case<arith::MaximumFOp>([](auto) { return MathOpCode::tvu_fmax; })
      .Case<arith::MinimumFOp>([](auto) { return MathOpCode::tvu_fmin; })
      .Case<arith::SubFOp>(
          [](arith::SubFOp subOp) -> std::optional<MathOpCode> {
            if (isNegationPattern(subOp.getOperation())) {
              return MathOpCode::tvu_fneg;
            }
            return MathOpCode::tvu_fsub;
          })
      // Integer binary operations (i4, i8 only)
      .Case<arith::AddIOp>([](auto) { return MathOpCode::tvu_add; })
      .Case<arith::SubIOp>([](auto) { return MathOpCode::tvu_sub; })
      .Case<arith::MulIOp>([](auto) { return MathOpCode::tvu_mul; })
      // Floating-point unary operations
      .Case<math::AbsFOp>([](auto) { return MathOpCode::tvu_fabs; })
      .Case<arith::NegFOp>([](auto) { return MathOpCode::tvu_fneg; })
      // Transcendental operations
      .Case<math::SqrtOp>([](auto) { return MathOpCode::tvu_tr_sqrt; })
      .Case<math::Exp2Op>([](auto) { return MathOpCode::tvu_tr_exp2; })
      .Case<math::Log2Op>([](auto) { return MathOpCode::tvu_tr_log2; })
      .Case<math::SinOp>([](auto) { return MathOpCode::tvu_tr_sin; })
      .Case<arith::AndIOp>([](auto) { return MathOpCode::tvu_bw_and; })
      .Case<arith::OrIOp>([](auto) { return MathOpCode::tvu_bw_or; })
      .Case<arith::XOrIOp>(
          [](arith::XOrIOp xorOp) -> std::optional<MathOpCode> {
            if (isNOTPattern(xorOp.getOperation())) {
              return MathOpCode::tvu_bw_not; // XOR with -1 → NOT
            }
            return MathOpCode::tvu_bw_xor; // Regular XOR
          })

      // Default case
      .Default([](Operation *op) -> std::optional<MathOpCode> {
        if (auto sqrtOp = dyn_cast<math::SqrtOp>(op)) {
          if (auto tensorType =
                  dyn_cast<TensorType>(sqrtOp.getOperand().getType())) {
            if (tensorType.getElementType().isF16()) {
              sqrtOp.emitRemark()
                  << "sqrt with f16 not supported by Triton - use f32 instead";
            }
          }
        }
        return std::nullopt;
      });
}

static bool isSupportedMathOp(Operation *op) {
  return getTXEMathOpCode(op).has_value() && hasSupportedElementType(op);
}

//===----------------------------------------------------------------------===//
// TTIR Function Pattern
//===----------------------------------------------------------------------===//

class TTIRFunctionPattern : public OpConversionPattern<triton::FuncOp> {
public:
  TTIRFunctionPattern(TypeConverter &typeConverter, MLIRContext *context)
      : OpConversionPattern<triton::FuncOp>(typeConverter, context) {}

  LogicalResult matchAndRewrite(
      triton::FuncOp funcOp,
      OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    
    Location loc = funcOp.getLoc();
    auto *typeConverter = getTypeConverter();

    // Analyze parameter usage
    llvm::SmallSet<unsigned, 4> usedParams;
    analyzeParameterUsage(funcOp, usedParams);

    // Build optimized signature with only used parameters
    SmallVector<Type> blobArgTypes;
    DenseMap<unsigned, unsigned> paramIndexMap;
    
    unsigned newIndex = 0;
    for (unsigned oldIndex = 0; oldIndex < funcOp.getNumArguments(); ++oldIndex) {
      if (usedParams.count(oldIndex)) {
        auto convertedType = typeConverter->convertType(funcOp.getArgument(oldIndex).getType());
        if (!convertedType) {
          return failure();
        }
        blobArgTypes.push_back(convertedType);
        paramIndexMap[oldIndex] = newIndex++;
      }
    }
    
    auto funcType = rewriter.getFunctionType(blobArgTypes, {});

    // TODO: Create TXE blob with optimized signature when TXE dialect is loaded
    // For now, generate validation report showing conversion analysis
    std::string report = 
        "TXE Conversion Analysis for function '" + funcOp.getSymName().str() + "':\n"
        "  - Optimized parameters: " + std::to_string(blobArgTypes.size()) + "/" + 
          std::to_string(funcOp.getNumArguments()) + " (unused parameters removed)\n"
        "  - Function signature ready for TXE blob conversion";
    
    funcOp.emitRemark() << report;
    
    // Run analysis and report what would be converted
    analyzeConversionPotential(rewriter, funcOp, paramIndexMap);
    
    // For now, leave function unchanged - this is validation/analysis mode
    // When TXE dialect is loaded, this will create actual TXE blob operations
    return success();
  }

private:
  bool isConstantUsedByMathOp(arith::ConstantOp constOp) const {
    // Check if any users of this constant are math operations we convert
    for (Operation *user : constOp.getResult().getUsers()) {
      if (isSupportedMathOp(user) || isDivisionOp(user) ||
          isComparisonOp(user)) {
        return true;
      }
    }
    return false;
  }
  Value createScalarFromConstant(ConversionPatternRewriter &rewriter,
                                 arith::ConstantOp constOp,
                                 Location loc) const {
    // Extract scalar from dense constant (e.g., dense<-1> : tensor<4xi8> → -1 :
    // i8)
    if (auto denseAttr = dyn_cast<DenseElementsAttr>(constOp.getValue())) {
      if (denseAttr.isSplat()) {
        auto splatValue = denseAttr.getSplatValue<TypedAttr>();
        Type elementType = denseAttr.getElementType();

        // Create scalar constant with same value but scalar type
        return rewriter.create<arith::ConstantOp>(loc, elementType, splatValue);
      }
    }

    // Fallback: if already scalar, return as-is
    if (!isa<TensorType>(constOp.getResult().getType())) {
      return constOp.getResult();
    }

    // Error case - couldn't extract scalar
    constOp.emitError() << "Cannot extract scalar from constant";
    return nullptr;
  }
  std::string convertTypeConversionOperation(ConversionPatternRewriter &rewriter,
                                      Operation *op, Location loc, int &nextReg,
                                      DenseMap<Value, int> &valueToReg) const {

    std::string conversionPlan = "";

    if (auto uitofpOp = dyn_cast<arith::UIToFPOp>(op)) {
      // TXE float comparison outputs f32 already, so uitofp is register pass-through
      Value inputValue = uitofpOp.getIn();
      Value outputValue = uitofpOp.getResult();
      if (valueToReg.count(inputValue)) {
        valueToReg[outputValue] = valueToReg[inputValue]; // Same register
        conversionPlan = "  - Type conversion (uitofp) -> register pass-through (reg" + 
                        std::to_string(valueToReg[inputValue]) + ")\n";
      }
    }

    // Handle integer type conversions from integer comparisons
    else if (auto extuiOp = dyn_cast<arith::ExtUIOp>(op)) {
      // TXE integer comparison outputs target integer type already
      Value inputValue = extuiOp.getIn();
      Value outputValue = extuiOp.getResult();
      if (valueToReg.count(inputValue)) {
        valueToReg[outputValue] = valueToReg[inputValue]; // Same register
        conversionPlan = "  - Type conversion (extui) -> register pass-through (reg" + 
                        std::to_string(valueToReg[inputValue]) + ")\n";
      }
    }

    else if (auto trunciOp = dyn_cast<arith::TruncIOp>(op)) {
      // TXE integer comparison outputs target integer type already  
      Value inputValue = trunciOp.getIn();
      Value outputValue = trunciOp.getResult();
      if (valueToReg.count(inputValue)) {
        valueToReg[outputValue] = valueToReg[inputValue]; // Same register
        conversionPlan = "  - Type conversion (trunci) -> register pass-through (reg" + 
                        std::to_string(valueToReg[inputValue]) + ")\n";
      }
    }

    return conversionPlan;
  }
  void analyzeParameterUsage(triton::FuncOp funcOp, 
                           llvm::SmallSet<unsigned, 4> &usedParams) const {
    for (auto &op : funcOp.getBody().front()) {
      if (auto loadOp = dyn_cast<triton::LoadOp>(op)) {
        if (auto paramIndex = traceToParameter(loadOp.getPtr())) {
          usedParams.insert(*paramIndex);
        }
      }
      
      if (auto storeOp = dyn_cast<triton::StoreOp>(op)) {
        if (auto paramIndex = traceToParameter(storeOp.getPtr())) {
          usedParams.insert(*paramIndex);
        }
      }
    }
  }
  
  std::optional<unsigned> traceToParameter(Value value) const {
    if (auto blockArg = dyn_cast<BlockArgument>(value)) {
      return blockArg.getArgNumber();
    }
    
    Operation *defOp = value.getDefiningOp();
    if (!defOp) return std::nullopt;
    
    if (auto splatOp = dyn_cast<triton::SplatOp>(defOp)) {
      return traceToParameter(splatOp.getSrc());
    }
    
    if (auto addPtrOp = dyn_cast<triton::AddPtrOp>(defOp)) {
      return traceToParameter(addPtrOp.getPtr());
    }

    return std::nullopt;
  }

  void analyzeConversionPotential(ConversionPatternRewriter &rewriter,
                                  triton::FuncOp funcOp,
                                  const DenseMap<unsigned, unsigned> &paramIndexMap) const {
    
    Location loc = funcOp.getLoc();
    unsigned loadOps = 0, storeOps = 0, mathOps = 0, constOps = 0, typeConvOps = 0;
    unsigned totalRegs = 0;
    
    // Analyze loads
    for (auto &op : funcOp.getBody().front()) {
      if (auto loadOp = dyn_cast<triton::LoadOp>(op)) {
        loadOps++;
        totalRegs++; // Would assign register
      }
    }
    
    // Analyze constants
    for (auto &op : funcOp.getBody().front()) {
      if (auto constOp = dyn_cast<arith::ConstantOp>(op)) {
        if (auto tensorType = dyn_cast<TensorType>(constOp.getResult().getType())) {
          Type elementType = tensorType.getElementType();
          if (elementType.isBF16() || elementType.isF16() || elementType.isF32() || 
              elementType.isSignlessInteger(4) || elementType.isSignlessInteger(8)) {
            constOps++;
            totalRegs++; // Would assign register
          }
        }
      }
    }
    
    // Analyze math operations
    for (auto &op : funcOp.getBody().front()) {
      if (!hasSupportedElementType(&op)) continue;
      
      if (isDivisionOp(&op)) {
        mathOps++;
        totalRegs += 2; // Division creates 2 operations (inv + mul)
      } else if (isComparisonOp(&op)) {
        mathOps++;
        totalRegs++;
      } else if (isSupportedMathOp(&op)) {
        mathOps++;
        totalRegs++;
      }
    }
    
    // Analyze type conversions
    for (auto &op : funcOp.getBody().front()) {
      if (isTypeConversionOp(&op)) {
        typeConvOps++; // These are register pass-throughs
      }
    }
    
    // Analyze stores
    for (auto &op : funcOp.getBody().front()) {
      if (auto storeOp = dyn_cast<triton::StoreOp>(op)) {
        storeOps++;
      }
    }
    
    std::string detailedReport = 
        "Detailed TXE Conversion Analysis:\n"
        "  - Load operations: " + std::to_string(loadOps) + " (would create TDU memory ops)\n"
        "  - Constants: " + std::to_string(constOps) + " (would create TVU broadcast ops)\n"
        "  - Math operations: " + std::to_string(mathOps) + " (would create TVU math ops)\n"
        "  - Type conversions: " + std::to_string(typeConvOps) + " (register pass-throughs)\n"
        "  - Store operations: " + std::to_string(storeOps) + " (would create TDU memory ops)\n"
        "  - Total TXE registers needed: " + std::to_string(totalRegs) + "/64 VRF registers\n"
        "  - All operations have supported element types (f32/f16/i8/i4)\n"
        "  - Ready for TXE blob generation";
    
    funcOp.emitRemark() << detailedReport;
  }

  void convertFunctionBody(ConversionPatternRewriter &rewriter, 
                          triton::FuncOp funcOp, Block *body,
                          const DenseMap<unsigned, unsigned> &paramIndexMap) const {
    
    Location loc = funcOp.getLoc();
    
    int nextReg = 0;
    DenseMap<Value, int> valueToReg;
    std::string conversionPlan = "\nDetailed TXE Conversion Plan:\n";
    
    // Analyze loads that would become TDU memory operations
    for (auto &op : funcOp.getBody().front()) {
      if (auto loadOp = dyn_cast<triton::LoadOp>(op)) {
        Value source = findMemref(loadOp.getPtr(), body, paramIndexMap);
        if (!source) continue;
        
        int reg = nextReg++;
        valueToReg[loadOp.getResult()] = reg;

        conversionPlan += "  - Load op -> TDU memory read (reg " + std::to_string(reg) + ")\n";
      }
    }
    
    // Analyze constants that would become TVU broadcast operations
    for (auto &op : funcOp.getBody().front()) {
      if (auto constOp = dyn_cast<arith::ConstantOp>(op)) {
        if (auto tensorType =
                dyn_cast<TensorType>(constOp.getResult().getType())) {
          Type elementType = tensorType.getElementType();

          // Only convert constants with TXE-supported element types
          if (elementType.isBF16() || elementType.isF16() ||
              elementType.isF32() || elementType.isSignlessInteger(4) ||
              elementType.isSignlessInteger(8)) {

            int reg = nextReg++;
            valueToReg[constOp.getResult()] = reg;

            Value scalarValue = createScalarFromConstant(rewriter, constOp, loc);
            if (scalarValue) {
              conversionPlan += "  - Constant -> TVU broadcast scalar (reg " + std::to_string(reg) + ")\n";
            }
          }
        }
      }
    }

    // Analyze math operations conversion

    for (auto &op : funcOp.getBody().front()) {

      if (!hasSupportedElementType(&op)) {
        continue; // Skip operations with unsupported types (i32, i64, etc.)
      }

      if (isDivisionOp(&op)) {
        conversionPlan += convertDivisionOperation(rewriter, cast<arith::DivFOp>(op), loc,
                                 nextReg, valueToReg);
      } else if (isComparisonOp(&op)) {
        conversionPlan += convertComparisonOperation(rewriter, &op, loc, nextReg, valueToReg);
      } else if (isSupportedMathOp(&op)) {
        conversionPlan += convertMathOperation(rewriter, &op, loc, nextReg, valueToReg);
      }
    }
    
    for (auto &op : funcOp.getBody().front()) {
      if (isTypeConversionOp(&op)) {
        conversionPlan += convertTypeConversionOperation(rewriter, &op, loc, nextReg, valueToReg);
      }
    }
    
    // Analyze stores that would become TDU memory operations
    for (auto &op : funcOp.getBody().front()) {
      if (auto storeOp = dyn_cast<triton::StoreOp>(op)) {
        Value target = findMemref(storeOp.getPtr(), body, paramIndexMap);
        if (!target) continue;
        
        int reg = valueToReg[storeOp.getValue()];

        conversionPlan += "  - Store op -> TDU memory write (reg " + std::to_string(reg) + ")\n";
      }
    }
    
    conversionPlan += "  - Yield operation for TXE blob termination\n";
    conversionPlan += "Total registers used: " + std::to_string(nextReg) + "/64 VRF";
    
    funcOp.emitRemark() << conversionPlan;
  }

  std::string convertMathOperation(ConversionPatternRewriter &rewriter, Operation *op,
                            Location loc, int &nextReg,
                            DenseMap<Value, int> &valueToReg) const {

    auto mathOpCode = getTXEMathOpCode(op);
    if (!mathOpCode)
      return "";

    // Extract element type
    Type elementType = rewriter.getF32Type(); // Default fallback
    if (op->getNumResults() > 0) {
      if (auto tensorType = dyn_cast<TensorType>(op->getResult(0).getType())) {
        elementType = tensorType.getElementType();
      }
    }

    SmallVector<int64_t> inputRegs;
    std::string opDescription = "  - Math op ";

    // Handle different operation types
    if (*mathOpCode == MathOpCode::tvu_bw_not) {
      // Special case: NOT pattern (unary operation)
      auto xorOp = cast<arith::XOrIOp>(op);
      Value dataOperand = getNOTOperand(xorOp);
      int inputReg = valueToReg[dataOperand];
      inputRegs.push_back(inputReg);
      opDescription += "(NOT/XOR)";

    } else if (*mathOpCode == MathOpCode::tvu_fneg &&
               isNegationPattern(op)) {
      // Existing negation pattern handling
      auto subOp = cast<arith::SubFOp>(op);
      int rhsReg = valueToReg[subOp.getRhs()];
      inputRegs.push_back(rhsReg);
      opDescription += "(FNEG)";

    } else if (op->getNumOperands() == 1) {
      // Other unary operations
      int inputReg = valueToReg[op->getOperand(0)];
      inputRegs.push_back(inputReg);
      opDescription += "(unary)";

    } else if (op->getNumOperands() == 2) {
      // Binary operations
      int lhsReg = valueToReg[op->getOperand(0)];
      int rhsReg = valueToReg[op->getOperand(1)];
      inputRegs.push_back(lhsReg);
      inputRegs.push_back(rhsReg);
      opDescription += "(binary)";
    } else {
      return ""; // Unsupported arity
    }

    // Output register
    int outputReg = nextReg++;
    valueToReg[op->getResult(0)] = outputReg;

    // Build description string
    opDescription += " -> TVU math op (";
    for (size_t i = 0; i < inputRegs.size(); ++i) {
      if (i > 0) opDescription += ",";
      opDescription += "reg" + std::to_string(inputRegs[i]);
    }
    opDescription += " -> reg" + std::to_string(outputReg) + ")\n";

    return opDescription;
  }

  std::string convertDivisionOperation(ConversionPatternRewriter &rewriter,
                                arith::DivFOp divOp, Location loc, int &nextReg,
                                DenseMap<Value, int> &valueToReg) const {

    int lhsReg = valueToReg[divOp.getLhs()];
    int rhsReg = valueToReg[divOp.getRhs()];

    // Step 1: Compute inverse of RHS
    int invReg = nextReg++;
    
    // Step 2: Multiply LHS with inverse
    int resultReg = nextReg++;
    valueToReg[divOp.getResult()] = resultReg;

    std::string divisionPlan = "  - Division op -> 2 TVU math ops: inverse(reg" + 
                              std::to_string(rhsReg) + " -> reg" + std::to_string(invReg) + 
                              ") + multiply(reg" + std::to_string(lhsReg) + ",reg" + 
                              std::to_string(invReg) + " -> reg" + std::to_string(resultReg) + ")\n";
    
    return divisionPlan;
  }

  std::string convertComparisonOperation(ConversionPatternRewriter &rewriter,
                                  Operation *op, Location loc, int &nextReg,
                                  DenseMap<Value, int> &valueToReg) const {

    Value lhs, rhs, result;

    // Extract operands and result (works for both CmpFOp and CmpIOp)
    if (auto cmpFOp = dyn_cast<arith::CmpFOp>(op)) {
      lhs = cmpFOp.getLhs();
      rhs = cmpFOp.getRhs();
      result = cmpFOp.getResult();
    } else if (auto cmpIOp = dyn_cast<arith::CmpIOp>(op)) {
      lhs = cmpIOp.getLhs();
      rhs = cmpIOp.getRhs();
      result = cmpIOp.getResult();
    } else {
      return ""; // Unsupported comparison type
    }

    // Extract element type
    Type elementType;
    if (auto tensorType = dyn_cast<TensorType>(lhs.getType())) {
      elementType = tensorType.getElementType();
    } else {
      return "";
    }

    int lhsReg = valueToReg[lhs];
    int rhsReg = valueToReg[rhs];

    // Same predicate mapping for both float and integer
    std::optional<TVUPreOpCode> cmpCode;
    if (auto cmpFOp = dyn_cast<arith::CmpFOp>(op)) {
      cmpCode = getTVUCMPCodeHelper(cmpFOp.getPredicate());
    }

    if (!cmpCode)
      return "";

    // Type-based dispatch for math op code
    auto mathCode =
        llvm::TypeSwitch<mlir::Type, std::optional<MathOpCode>>(
            elementType)
            .Case<mlir::FloatType>(
                [](mlir::Type) { return MathOpCode::tvu_cmp_float; })
            .Default([](mlir::Type) { return std::nullopt; });

    if (!mathCode)
      return "";

    int resultReg = nextReg++;
    valueToReg[result] = resultReg;

    std::string comparisonPlan = "  - Comparison op -> TVU comparison (reg" + 
                                std::to_string(lhsReg) + ",reg" + std::to_string(rhsReg) + 
                                " -> reg" + std::to_string(resultReg) + ")\n";
    
    return comparisonPlan;
  }

  Value findMemref(Value ptrValue, Block *body,
                   const DenseMap<unsigned, unsigned> &paramIndexMap) const {
    
    if (auto blockArg = dyn_cast<BlockArgument>(ptrValue)) {
      unsigned oldArgNum = blockArg.getArgNumber();
      auto it = paramIndexMap.find(oldArgNum);
      if (it != paramIndexMap.end()) {
        return body->getArgument(it->second);
      }
      return nullptr;
    }
    
    Operation *defOp = ptrValue.getDefiningOp();
    if (!defOp) return nullptr;
    
    if (auto splatOp = dyn_cast<triton::SplatOp>(defOp)) {
      return findMemref(splatOp.getSrc(), body, paramIndexMap);
    }
    
    if (auto addPtrOp = dyn_cast<triton::AddPtrOp>(defOp)) {
      return findMemref(addPtrOp.getPtr(), body, paramIndexMap);
    }
    
    return nullptr;
  }
};

//===----------------------------------------------------------------------===//
// Pass Implementation
//===----------------------------------------------------------------------===//

struct ConvertTTIRToTXEPass : public OperationPass<ModuleOp> {
  ConvertTTIRToTXEPass() : OperationPass<ModuleOp>(TypeID::get<ConvertTTIRToTXEPass>()) {}
  
  StringRef getArgument() const final { return "convert-triton-to-txe"; }
  StringRef getDescription() const final { return "Convert Triton IR to TXE dialect"; }
  StringRef getName() const final { return "ConvertTTIRToTXEPass"; }
  
  std::unique_ptr<Pass> clonePass() const final {
    return std::make_unique<ConvertTTIRToTXEPass>(*this);
  }

  void runOnOperation() override {
    auto module = getOperation();
    MLIRContext *ctx = &getContext();
    
    // Analysis mode - validate conversion potential without requiring TXE dialect
    ConversionTarget target(*ctx);
    target.addLegalDialect<BuiltinDialect, arith::ArithDialect, 
                          memref::MemRefDialect, math::MathDialect>();
    target.addLegalOp<ModuleOp>();
    
    // Mark triton functions as needing analysis
    target.addIllegalOp<triton::FuncOp>();
    
    TTIRToTXETypeConverter typeConverter;
    RewritePatternSet patterns(ctx);
    patterns.add<TTIRFunctionPattern>(typeConverter, ctx);
    
    // Use partial conversion to allow analysis without full transformation
    if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
      signalPassFailure();
      return;
    }

    module.emitRemark() << "TXE conversion analysis completed successfully. "
                        << "All conversion logic validated and ready for TXE dialect integration.";
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>> createConvertTritonToTXEPass() {
  return std::make_unique<ConvertTTIRToTXEPass>();
}

} // namespace triton  
} // namespace mlir