#ifndef TRITON_CONVERSION_TRITONTOTXE_PASSES
#define TRITON_CONVERSION_TRITONTOTXE_PASSES

include "mlir/Pass/PassBase.td"

def ConvertTritonToTXE: Pass<"convert-triton-to-txe", "mlir::ModuleOp"> {
    let summary = "Convert Triton IR to TXE dialect";
    let description = [{
      Direct conversion from Triton IR (TTIR) to TXE dialect using static
      register assignment and parameter usage analysis.
      
      This pass converts supported Triton operations to TXE dialect operations
      including floating-point arithmetic, comparisons, transcendental functions,
      integer operations, and bitwise operations.
    }];
    let constructor = "mlir::triton::createConvertTritonToTXEPass()";

    let dependentDialects = [
        "mlir::triton::TritonDialect",
        "mlir::arith::ArithDialect",
        "mlir::math::MathDialect",
        "mlir::memref::MemRefDialect"
        // Note: TXE dialect will be loaded via plugin
    ];
}

#endif
