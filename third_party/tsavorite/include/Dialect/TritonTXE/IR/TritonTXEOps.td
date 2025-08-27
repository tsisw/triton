//===----------------------------------------------------------------------===//
// TXE Dialect TableGen Definitions
//===----------------------------------------------------------------------===//

#ifndef TRITON_TXE_OPS
#define TRITON_TXE_OPS

include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/PatternBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "triton/Dialect/Triton/IR/TritonTypes.td"
include "triton/Dialect/Triton/IR/TritonAttrDefs.td"

//===----------------------------------------------------------------------===//
// TXE Dialect Definition
//===----------------------------------------------------------------------===//

def TritonTXE_Dialect : Dialect {
  let name = "ttxe";
  let cppNamespace = "::mlir::triton::txe";
  let description = [{
    The TXE (Tsavorite Execution Engine) dialect provides operations and
    abstractions for the TXE backend accelerator. This dialect bridges between
    TritonGPU dialect and device-specific LLVM IR.
    
    This is a mock implementation for demonstration purposes.
  }];
  
  let dependentDialects = [
    "triton::TritonDialect",
    "mlir::gpu::GPUDialect",
    "mlir::LLVM::LLVMDialect"
  ];
  
  let useDefaultAttributePrinterParser = 1;
  let useDefaultTypePrinterParser = 1;
}

//===----------------------------------------------------------------------===//
// TXE Operation Base Classes
//===----------------------------------------------------------------------===//

class TXE_Op<string mnemonic, list<Trait> traits = []> :
    Op<TritonTXE_Dialect, mnemonic, traits>;

//===----------------------------------------------------------------------===//
// TXE Attributes
//===----------------------------------------------------------------------===//

def TXE_MemorySpaceAttr : I32EnumAttr<"MemorySpace",
    "TXE memory space specifier", [
  I32EnumAttrCase<"Global", 0, "global">,
  I32EnumAttrCase<"Shared", 1, "shared">,
  I32EnumAttrCase<"Local", 2, "local">,
  I32EnumAttrCase<"Constant", 3, "constant">
]> {
  let cppNamespace = "::mlir::triton::txe";
  let genSpecializedAttr = 1;
}

def TXE_LaunchConfigAttr : AttrDef<TritonTXE_Dialect, "LaunchConfig"> {
  let mnemonic = "launch_config";
  let summary = "TXE kernel launch configuration";
  let description = [{
    Specifies the launch configuration for a TXE kernel including
    grid dimensions, block dimensions, and shared memory size.
  }];
  
  let parameters = (ins
    "int32_t":$gridX,
    "int32_t":$gridY,
    "int32_t":$gridZ,
    "int32_t":$blockX,
    "int32_t":$blockY,
    "int32_t":$blockZ,
    "int32_t":$sharedMemSize
  );
  
  let assemblyFormat = [{
    `<` $gridX `,` $gridY `,` $gridZ `,`
        $blockX `,` $blockY `,` $blockZ `,`
        $sharedMemSize `>`
  }];
}

//===----------------------------------------------------------------------===//
// TXE Operations
//===----------------------------------------------------------------------===//

def TXE_AllocSharedOp : TXE_Op<"alloc_shared", [Pure]> {
  let summary = "Allocate shared memory on TXE device";
  let description = [{
    Allocates a block of shared memory accessible by all threads in a
    thread block. Returns a memref-like descriptor.
    
    MOCK: Currently returns a dummy allocation.
  }];
  
  let arguments = (ins I64Attr:$size, I32Attr:$alignment);
  let results = (outs LLVM_AnyPointer:$result);
  
  let assemblyFormat = [{
    `size` `(` $size `)` `alignment` `(` $alignment `)` attr-dict `:` type($result)
  }];
}

def TXE_BarrierOp : TXE_Op<"barrier"> {
  let summary = "Thread synchronization barrier";
  let description = [{
    Synchronizes all threads in a thread block. All threads must reach
    this barrier before any can proceed.
    
    MOCK: Currently a no-op.
  }];
  
  let assemblyFormat = "attr-dict";
}

def TXE_AsyncCopyGlobalToSharedOp : TXE_Op<"async_copy_global_to_shared"> {
  let summary = "Asynchronous copy from global to shared memory";
  let description = [{
    Initiates an asynchronous copy from global memory to shared memory.
    Returns a token that can be used to wait for completion.
    
    MOCK: Currently performs synchronous copy.
  }];
  
  let arguments = (ins 
    LLVM_AnyPointer:$src,
    LLVM_AnyPointer:$dst,
    I64:$size,
    I32:$srcStride,
    I32:$dstStride
  );
  let results = (outs LLVM_Type:$token);
  
  let assemblyFormat = [{
    $src `,` $dst `,` $size `,` $srcStride `,` $dstStride attr-dict `:` 
    type($src) `,` type($dst) `->` type($token)
  }];
}

def TXE_AsyncWaitOp : TXE_Op<"async_wait"> {
  let summary = "Wait for asynchronous operations";
  let description = [{
    Waits for a specific number of outstanding async operations to complete.
    
    MOCK: Currently a no-op.
  }];
  
  let arguments = (ins I32Attr:$numGroups);
  
  let assemblyFormat = [{
    `{` $numGroups `}` attr-dict
  }];
}

def TXE_MatmulOp : TXE_Op<"matmul", [Pure]> {
  let summary = "Matrix multiplication on TXE accelerator";
  let description = [{
    Performs matrix multiplication using TXE's tensor cores or similar
    acceleration units. Supports various precision modes.
    
    MOCK: Currently forwards to standard multiplication.
  }];
  
  let arguments = (ins
    TT_Tensor:$a,
    TT_Tensor:$b,
    TT_Tensor:$c,
    I32Attr:$allowTF32
  );
  let results = (outs TT_Tensor:$d);
  
  let assemblyFormat = [{
    $a `,` $b `,` $c attr-dict `:` type($a) `*` type($b) `->` type($d)
  }];
}

def TXE_WarpShuffleOp : TXE_Op<"warp_shuffle", [Pure]> {
  let summary = "Shuffle data within a warp";
  let description = [{
    Exchanges data between threads within the same warp using TXE's
    warp-level primitives.
    
    MOCK: Currently returns input unchanged.
  }];
  
  let arguments = (ins
    LLVM_Type:$value,
    I32:$srcLane,
    I32:$mask
  );
  let results = (outs LLVM_Type:$result);
  
  let assemblyFormat = [{
    $value `,` $srcLane `,` $mask attr-dict `:` type($value) `->` type($result)
  }];
}

def TXE_GetThreadIdOp : TXE_Op<"get_thread_id", [Pure]> {
  let summary = "Get current thread ID";
  let description = [{
    Returns the thread ID for the specified dimension (x, y, or z).
    
    MOCK: Returns a dummy thread ID.
  }];
  
  let arguments = (ins I32Attr:$dimension);
  let results = (outs I32:$threadId);
  
  let assemblyFormat = [{
    $dimension attr-dict `:` type($threadId)
  }];
}

def TXE_GetBlockIdOp : TXE_Op<"get_block_id", [Pure]> {
  let summary = "Get current block ID";
  let description = [{
    Returns the block ID for the specified dimension (x, y, or z).
    
    MOCK: Returns a dummy block ID.
  }];
  
  let arguments = (ins I32Attr:$dimension);
  let results = (outs I32:$blockId);
  
  let assemblyFormat = [{
    $dimension attr-dict `:` type($blockId)
  }];
}

def TXE_AtomicRMWOp : TXE_Op<"atomic_rmw"> {
  let summary = "Atomic read-modify-write operation";
  let description = [{
    Performs an atomic read-modify-write operation on TXE device memory.
    
    MOCK: Currently non-atomic.
  }];
  
  let arguments = (ins
    LLVM_AnyPointer:$ptr,
    LLVM_Type:$value,
    I32Attr:$operation  // 0=add, 1=max, 2=min, etc.
  );
  let results = (outs LLVM_Type:$result);
  
  let assemblyFormat = [{
    $operation $ptr `,` $value attr-dict `:` 
    `(` type($ptr) `,` type($value) `)` `->` type($result)
  }];
}

def TXE_PrefetchOp : TXE_Op<"prefetch"> {
  let summary = "Prefetch data into cache";
  let description = [{
    Hints the TXE device to prefetch data into the specified cache level.
    
    MOCK: Currently a no-op.
  }];
  
  let arguments = (ins
    LLVM_AnyPointer:$ptr,
    I64:$size,
    I32Attr:$cacheLevel  // 0=L1, 1=L2, etc.
  );
  
  let assemblyFormat = [{
    $ptr `,` $size `,` `level` `=` $cacheLevel attr-dict `:` type($ptr)
  }];
}

#endif // TRITON_TXE_OPS