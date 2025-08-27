# Generate MLIR TableGen files for TXE dialect
set(LLVM_TARGET_DEFINITIONS Dialect/TritonTXE/IR/TritonTXEOps.td)

# Generate dialect declarations
mlir_tablegen(Dialect/TritonTXE/IR/Dialect.h.inc -gen-dialect-decls -dialect=ttxe)
mlir_tablegen(Dialect/TritonTXE/IR/Dialect.cpp.inc -gen-dialect-defs -dialect=ttxe)

# Generate operation declarations
mlir_tablegen(Dialect/TritonTXE/IR/Ops.h.inc -gen-op-decls)
mlir_tablegen(Dialect/TritonTXE/IR/Ops.cpp.inc -gen-op-defs)

# Generate enum declarations
mlir_tablegen(Dialect/TritonTXE/IR/OpsEnums.h.inc -gen-enum-decls)
mlir_tablegen(Dialect/TritonTXE/IR/OpsEnums.cpp.inc -gen-enum-defs)

# Generate attribute declarations
mlir_tablegen(Dialect/TritonTXE/IR/OpsAttributes.h.inc -gen-attrdef-decls -attrdefs-dialect=ttxe)
mlir_tablegen(Dialect/TritonTXE/IR/OpsAttributes.cpp.inc -gen-attrdef-defs -attrdefs-dialect=ttxe)

# Add public TableGen target
add_public_tablegen_target(TritonTXETableGen)

# Generate conversion pass declarations
set(LLVM_TARGET_DEFINITIONS TritonTXEToLLVM/Passes.td)
mlir_tablegen(TritonTXEToLLVM/Passes.h.inc -gen-pass-decls -name TritonTXE)
add_public_tablegen_target(TritonTXEConversionPassIncGen)