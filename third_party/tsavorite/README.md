# TXE (Tsavorite Execution Engine) Backend for Triton

## Overview

This is a **mock implementation** of a new Triton backend called TXE (Tsavorite Execution Engine). The backend demonstrates the structure and integration points needed for a real Triton backend while providing placeholder implementations for actual device-specific functionality.

## Architecture

The TXE backend follows Triton's standard backend architecture with the following components:

### 1. MLIR Dialect (`include/Dialect/TritonTXE/`)
- **TritonTXE Dialect**: Custom MLIR dialect with TXE-specific operations
- **Mock Operations**:
  - `ttxe.alloc_shared`: Shared memory allocation (mock returns dummy pointer)
  - `ttxe.barrier`: Thread synchronization (mock no-op)
  - `ttxe.async_copy_global_to_shared`: Async memory copy (mock synchronous)
  - `ttxe.matmul`: Matrix multiplication (mock forwards to standard mul)
  - `ttxe.warp_shuffle`: Warp-level data exchange (mock returns input)
  - `ttxe.atomic_rmw`: Atomic operations (mock non-atomic)
  - `ttxe.prefetch`: Cache prefetch hints (mock no-op)

### 2. Conversion Passes (`lib/TritonTXEToLLVM/`)
- **ConvertTritonGPUToTXE**: Converts TritonGPU → TXE dialect (mock marks ops as processed)
- **ConvertTXEToLLVM**: Lowers TXE → LLVM IR (mock generates placeholder IR)
- **OptimizeTXE**: TXE-specific optimizations (mock logging only)
- **ConvertLayoutPass**: Memory layout optimization (mock analysis only)

### 3. Python Backend (`backend/`)
- **compiler.py**: `TXEBackend` class implementing compilation pipeline
  - Mock binary generation (hex-encoded placeholder)
  - Mock metadata generation (JSON with fake parameters)
  - Mock launch configuration
- **driver.py**: `TXEDriver` class for runtime execution
  - Mock device management (fake devices via env var)
  - Mock memory allocation (returns random pointers)
  - Mock kernel execution (1ms sleep simulation)

### 4. Python Bindings (`triton_txe.cc`)
- Exposes dialect registration
- Pass creation functions
- Mock runtime functions (device management, memory ops, kernel launch)

## Mocked Functionality

### Device Simulation
- **Mock Devices**: Controlled by `TXE_NUM_DEVICES` environment variable (default: 1)
- **Mock Properties**:
  - Compute capability: 1.0 (TXE v1.0)
  - Memory: 16GB per device
  - SMs: 80 multiprocessors
  - Threads: 1024 max per block
  - Shared memory: 64KB per block
  - Warp size: 32

### Compilation Pipeline
- **Mock Stages**:
  1. TritonGPU → TXE conversion (adds `txe.processed` attribute)
  2. TXE optimization (logs optimization level)
  3. Layout optimization (adds `txe.optimized` attribute)
  4. TXE → LLVM lowering (adds `llvm.lowered` attribute)

### Runtime Execution
- **Mock Kernel Launch**: Prints launch parameters, sleeps 1ms
- **Mock Memory Ops**: Logs allocations with fake pointers
- **Mock Synchronization**: Prints sync message

### Binary Format
The mock generates a text-based "binary" with the following structure:
```
# TXE Mock Binary
.version 1.0
.target txe_v1
.entry_point kernel_main
.shared_memory [calculated]
.registers [calculated]

kernel_main:
    txe.load.global %r0, [%ptr]
    txe.compute %r1, %r0
    txe.store.global [%ptr], %r1
    txe.exit
```

## Building and Integration

### Prerequisites
- Triton development environment
- CMake 3.20+
- C++17 compiler
- Python 3.8+

### Build Steps

1. **Add to Triton's backend list** (if not using TRITON_PLUGIN_DIRS):
   ```bash
   # In setup.py or build configuration
   TRITON_CODEGEN_BACKENDS="nvidia;amd;tsavorite"
   ```

2. **Build Triton with the backend**:
   ```bash
   make dev-install
   ```

3. **Or use as external plugin**:
   ```bash
   export TRITON_PLUGIN_DIRS=/path/to/triton/third_party
   ```

### Testing the Mock

```python
import os
os.environ["TXE_NUM_DEVICES"] = "2"  # Create 2 mock devices

from triton.backends.tsavorite import compiler, driver

# Check if backend is available
if driver.TXEDriver.is_active():
    drv = driver.TXEDriver()
    print(f"Device count: {driver.get_device_count()}")
    print(f"Device 0 name: {driver.get_device_name(0)}")
    
    # Get mock target
    target = drv.get_current_target()
    print(f"Target: {target.arch}")
    
    # Mock kernel compilation
    backend = compiler.TXEBackend(target)
    print(backend.get_codegen_implementation())
```

## Real Implementation Requirements

To convert this mock into a real backend, you would need to:

### 1. Device Runtime
- Replace mock device enumeration with actual hardware detection
- Implement real memory allocation/deallocation
- Add actual kernel launch mechanism
- Implement real synchronization primitives

### 2. Code Generation
- Replace mock binary generation with actual ISA emission
- Implement real instruction selection
- Add register allocation
- Implement memory coalescing optimization

### 3. MLIR Passes
- Implement actual TritonGPU → TXE lowering patterns
- Add real layout conversion logic
- Implement device-specific optimizations
- Add proper TXE → LLVM conversion

### 4. Runtime Driver
- Implement actual device driver interface
- Add real memory management
- Implement stream/event handling
- Add profiling support

### 5. Testing
- Add lit tests for MLIR transformations
- Add unit tests for Python interface
- Add integration tests for end-to-end compilation
- Add performance benchmarks

## File Structure

```
third_party/tsavorite/
├── backend/                      # Python backend implementation
│   ├── __init__.py
│   ├── compiler.py              # TXEBackend (MOCK)
│   ├── driver.py                # TXEDriver (MOCK)
│   └── tsavorite.conf           # Backend name config
├── include/                     # C++ headers
│   ├── Dialect/TritonTXE/IR/   # Dialect definitions
│   │   ├── TritonTXEOps.td     # TableGen operations
│   │   ├── TritonTXEDialect.h
│   │   └── TritonTXEOps.h
│   └── TritonTXEToLLVM/         # Conversion passes
│       ├── Passes.td            # Pass definitions
│       └── Passes.h
├── lib/                         # C++ implementation
│   ├── Dialect/TritonTXE/IR/   # Dialect implementation
│   │   ├── Dialect.cpp
│   │   └── Ops.cpp
│   └── TritonTXEToLLVM/         # Pass implementation
│       ├── TritonTXEToLLVMPass.cpp
│       └── ConvertLayoutPass.cpp
├── language/                    # Language extensions (empty)
├── tools/                       # Backend tools (empty)
├── test/                        # Tests (empty)
├── CMakeLists.txt              # Build configuration
├── triton_txe.cc               # Python bindings
└── README.md                   # This file
```

## Environment Variables

- `TXE_NUM_DEVICES`: Number of mock devices to create (default: 1)
- `TRITON_TXE_DISABLE`: Disable TXE backend if set

## Limitations

This is a **mock implementation** for demonstration purposes:
- No actual code execution on hardware
- Memory operations are simulated
- Kernel launches are fake (1ms sleep)
- Binary format is text-based placeholder
- No real optimizations performed
- No actual parallelism or concurrency

## Next Steps

1. **Hardware Integration**: Connect to actual TXE hardware/simulator
2. **ISA Implementation**: Define and implement TXE instruction set
3. **Memory Model**: Implement proper memory hierarchy and management
4. **Optimization Passes**: Add real device-specific optimizations
5. **Testing Framework**: Comprehensive test suite
6. **Performance Tuning**: Auto-tuning and profiling support
7. **Documentation**: Detailed API and architecture documentation

## Contributing

This mock serves as a template for implementing new Triton backends. Key integration points:

1. **Dialect Registration**: Via `triton_txe.cc` Python bindings
2. **Pass Pipeline**: Via `TXEBackend.add_stages()`
3. **Runtime Interface**: Via `TXEDriver` class
4. **Build Integration**: Via CMake and setup.py

## License

This mock implementation follows Triton's licensing terms.