#!/usr/bin/env python3
"""
Comprehensive test suite for the TXE backend implementation
Tests the actual backend modules we created
"""

import os
import sys
import json
import traceback
from typing import Dict, Any, List, Tuple

# Configure environment before imports
os.environ["TXE_NUM_DEVICES"] = "2"

# Add the backend directory to Python path
backend_path = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, backend_path)

def test_driver_module():
    """Test the TXE driver module"""
    print("\n" + "=" * 60)
    print("Testing TXE Driver Module")
    print("=" * 60)
    
    try:
        # Try standalone version first (for testing without Triton)
        try:
            from backend import driver_standalone as driver
        except ImportError:
            from backend import driver
        print("✓ Driver module imported successfully")
        
        # Test TXEDevice class
        print("\n--- Testing TXEDevice ---")
        device = driver.TXEDevice(0)
        assert device.device_id == 0
        assert device.name == "TXE Device 0"
        assert device.compute_capability == (1, 0)
        assert device.total_memory == 16 * 1024 * 1024 * 1024
        assert device.multiprocessor_count == 80
        assert device.max_threads_per_block == 1024
        assert device.max_shared_memory_per_block == 64 * 1024
        assert device.warp_size == 32
        print(f"✓ TXEDevice created: {device}")
        
        # Test TXEDriver class
        print("\n--- Testing TXEDriver ---")
        
        # Check if driver is active
        assert driver.TXEDriver.is_active() == True
        print("✓ TXE driver is active")
        
        # Initialize driver
        drv = driver.TXEDriver()
        print(f"✓ Driver initialized")
        
        # Test device management
        assert drv.get_current_device() == 0
        print(f"✓ Current device: {drv.get_current_device()}")
        
        drv.set_current_device(1)
        assert drv.get_current_device() == 1
        print("✓ Device switching works")
        
        drv.set_current_device(0)
        
        # Test device properties
        props = drv.get_device_properties(0)
        assert props["name"] == "TXE Device 0"
        assert props["compute_capability"] == (1, 0)
        assert props["total_memory"] == 16 * 1024 * 1024 * 1024
        assert props["multiprocessor_count"] == 80
        assert props["warp_size"] == 32
        print("✓ Device properties retrieved")
        
        # Test memory operations
        print("\n--- Testing Memory Operations ---")
        
        # Allocate memory
        size = 1024 * 1024  # 1MB
        ptr = drv.allocate(size)
        assert isinstance(ptr, int)
        assert ptr > 0
        print(f"✓ Allocated {size} bytes at 0x{ptr:x}")
        
        # Memory copy operations (mock)
        drv.memcpy_host_to_device(ptr, [1, 2, 3], 12)
        print("✓ Host to device copy (mock)")
        
        drv.memcpy_device_to_host([0, 0, 0], ptr, 12)
        print("✓ Device to host copy (mock)")
        
        # Free memory
        drv.free(ptr)
        print(f"✓ Freed memory at 0x{ptr:x}")
        
        # Get memory info
        free_mem, total_mem = drv.get_memory_info()
        assert free_mem > 0
        assert total_mem == 16 * 1024 * 1024 * 1024
        print(f"✓ Memory info: {free_mem / 1e9:.1f}GB free / {total_mem / 1e9:.1f}GB total")
        
        # Test kernel operations
        print("\n--- Testing Kernel Operations ---")
        
        # Create TXEKernel
        kernel_src = "mock kernel source"
        kernel_metadata = {
            "name": "test_kernel",
            "num_args": 3,
            "shared_mem": 2048
        }
        
        kernel = drv.compile_kernel(kernel_src, kernel_metadata)
        assert isinstance(kernel, driver.TXEKernel)
        assert kernel.name == "test_kernel"
        assert kernel.get_hash() != ""
        print(f"✓ Kernel compiled: {kernel}")
        
        # Launch kernel
        grid = (32, 1, 1)
        block = (256, 1, 1)
        args = [ptr, ptr + 1024, ptr + 2048, 1024]
        shared_mem = 2048
        
        drv.launch_kernel(kernel, grid, block, args, shared_mem)
        print("✓ Kernel launched (mock execution)")
        
        # Synchronize
        drv.synchronize()
        print("✓ Device synchronized")
        
        # Test TXEModule
        print("\n--- Testing TXEModule ---")
        
        kernels = {
            "kernel1": driver.TXEKernel("src1", {"name": "kernel1"}),
            "kernel2": driver.TXEKernel("src2", {"name": "kernel2"})
        }
        
        module = driver.TXEModule(kernels)
        assert module.get_kernel("kernel1") is not None
        assert module.get_kernel("kernel1").name == "kernel1"
        assert module.get_kernel("nonexistent") is None
        print(f"✓ TXEModule created: {module}")
        
        # Test utility functions
        print("\n--- Testing Utility Functions ---")
        
        device_count = driver.get_device_count()
        assert device_count == 2  # Based on TXE_NUM_DEVICES
        print(f"✓ Device count: {device_count}")
        
        device_name = driver.get_device_name(0)
        assert device_name == "TXE Device 0"
        print(f"✓ Device 0 name: {device_name}")
        
        capability = driver.get_compute_capability(0)
        assert capability == (1, 0)
        print(f"✓ Device 0 capability: {capability}")
        
        print("\n✓ All driver tests passed!")
        return True
        
    except Exception as e:
        print(f"\n✗ Driver test failed: {e}")
        traceback.print_exc()
        return False


def test_compiler_module():
    """Test the TXE compiler module"""
    print("\n" + "=" * 60)
    print("Testing TXE Compiler Module")
    print("=" * 60)
    
    try:
        # Try standalone versions first (for testing without Triton)
        try:
            from backend import compiler_standalone as compiler
            from backend import driver_standalone as driver
        except ImportError:
            from backend import compiler, driver
        print("✓ Compiler module imported successfully")
        
        # Test TXEOptions
        print("\n--- Testing TXEOptions ---")
        
        opts = compiler.TXEOptions(
            num_warps=8,
            num_stages=4,
            num_ctas=2,
            enable_fp_fusion=True,
            enable_fast_math=True,
            debug=True
        )
        
        assert opts.num_warps == 8
        assert opts.num_stages == 4
        assert opts.num_ctas == 2
        assert opts.enable_fp_fusion == True
        assert opts.enable_fast_math == True
        assert opts.debug == True
        
        hash_val = opts.hash()
        assert isinstance(hash_val, str)
        assert len(hash_val) == 32  # MD5 hash length
        print(f"✓ TXEOptions created with hash: {hash_val}")
        
        # Test TXETarget
        print("\n--- Testing TXETarget ---")
        
        target = compiler.TXETarget(arch="txe_v2", num_sms=100)
        assert target.backend == "txe"
        assert target.arch == "txe_v2"
        assert target.num_sms == 100
        assert target.num_warps == 32  # From GPUTarget base
        print(f"✓ TXETarget created: arch={target.arch}, sms={target.num_sms}")
        
        # Test from_capability
        target_v1 = compiler.TXETarget.from_capability(10)
        assert target_v1.arch == "txe_v1"
        assert target_v1.capability == 10
        
        target_v2 = compiler.TXETarget.from_capability(20)
        assert target_v2.arch == "txe_v2"
        assert target_v2.capability == 20
        
        target_v3 = compiler.TXETarget.from_capability(30)
        assert target_v3.arch == "txe_v3"
        assert target_v3.capability == 30
        
        print("✓ TXETarget.from_capability() works correctly")
        
        # Test TXEBackend
        print("\n--- Testing TXEBackend ---")
        
        backend = compiler.TXEBackend(target)
        assert backend.target == target
        print(f"✓ TXEBackend created with target: {target.arch}")
        
        # Test supports_target
        assert compiler.TXEBackend.supports_target(target) == True
        
        # Create a non-TXE target to test
        class FakeTarget:
            backend = "cuda"
        assert compiler.TXEBackend.supports_target(FakeTarget()) == False
        print("✓ supports_target() works correctly")
        
        # Test parse_options
        parsed_opts = backend.parse_options({
            "num_warps": 16,
            "num_stages": 5,
            "enable_fast_math": True
        })
        assert isinstance(parsed_opts, compiler.TXEOptions)
        assert parsed_opts.num_warps == 16
        assert parsed_opts.num_stages == 5
        assert parsed_opts.enable_fast_math == True
        print("✓ parse_options() works correctly")
        
        # Test get_codegen_implementation
        impl = backend.get_codegen_implementation()
        assert impl["name"] == "txe"
        assert impl["version"] == "0.1.0"
        assert impl["supports_fp16"] == True
        assert impl["supports_fp32"] == True
        assert impl["supports_fp64"] == False
        assert impl["supports_tensor_cores"] == True
        assert impl["max_shared_memory"] == 64 * 1024
        assert impl["max_threads_per_block"] == 1024
        assert impl["warp_size"] == 32
        print("✓ get_codegen_implementation() returns correct info")
        
        # Test add_stages (mock)
        print("\n--- Testing Compilation Pipeline ---")
        
        stages = {"pm": None, "module": None}  # Mock stages
        backend.add_stages(stages, opts)
        print("✓ add_stages() executed (mock pipeline)")
        
        # Test compile_module
        mock_module = None  # Would be actual IR module
        metadata = {"name": "test_kernel"}
        
        binary, meta_str = backend.compile_module(mock_module, metadata, opts)
        
        assert isinstance(binary, str)
        assert len(binary) > 0
        
        # Decode and verify binary format
        binary_text = bytes.fromhex(binary).decode('utf-8')
        assert "# TXE Mock Binary" in binary_text
        assert ".version 1.0" in binary_text
        assert f".target {target.arch}" in binary_text
        assert "kernel_main:" in binary_text
        assert "txe.load.global" in binary_text
        assert "txe.compute" in binary_text
        assert "txe.store.global" in binary_text
        assert "txe.exit" in binary_text
        print("✓ compile_module() generates correct mock binary")
        
        # Verify metadata
        meta_dict = json.loads(meta_str)
        assert meta_dict["target"] == target.arch
        assert meta_dict["num_warps"] == opts.num_warps
        assert meta_dict["num_stages"] == opts.num_stages
        assert meta_dict["num_ctas"] == opts.num_ctas
        assert meta_dict["kernel_name"] == "test_kernel"
        assert meta_dict["mock"] == True
        assert meta_dict["version"] == "0.1.0"
        print("✓ Metadata generated correctly")
        
        # Test get_launch_config
        grid = (256, 1, 1)
        config = backend.get_launch_config(metadata, grid, 8, 3)
        assert config["grid"] == grid
        assert config["block"] == (256, 1, 1)  # 8 warps * 32 threads
        assert config["shared_memory"] == 2048  # 8 warps * 256
        assert config["stream"] is None
        print("✓ get_launch_config() works correctly")
        
        # Test architecture defaults
        assert backend.get_arch_default_num_warps("txe_v1") == 4
        assert backend.get_arch_default_num_warps("txe_v2") == 8
        assert backend.get_arch_default_num_warps("txe_v3") == 16
        assert backend.get_arch_default_num_warps("unknown") == 4  # Default
        print("✓ get_arch_default_num_warps() works correctly")
        
        assert backend.get_arch_default_num_stages("txe_v1") == 2
        assert backend.get_arch_default_num_stages("txe_v2") == 3
        assert backend.get_arch_default_num_stages("txe_v3") == 4
        assert backend.get_arch_default_num_stages("unknown") == 2  # Default
        print("✓ get_arch_default_num_stages() works correctly")
        
        print("\n✓ All compiler tests passed!")
        return True
        
    except Exception as e:
        print(f"\n✗ Compiler test failed: {e}")
        traceback.print_exc()
        return False


def test_integration():
    """Test end-to-end integration of compiler and driver"""
    print("\n" + "=" * 60)
    print("Testing TXE Backend Integration")
    print("=" * 60)
    
    try:
        # Try standalone versions first (for testing without Triton)
        try:
            from backend import compiler_standalone as compiler
            from backend import driver_standalone as driver
        except ImportError:
            from backend import compiler, driver
        
        # Initialize driver
        drv = driver.TXEDriver()
        print("✓ Driver initialized")
        
        # Get target from driver
        target = drv.get_current_target()
        assert isinstance(target, compiler.TXETarget)
        assert target.arch == "txe_v1"  # Based on compute capability (1, 0)
        print(f"✓ Got target from driver: {target.arch}")
        
        # Create backend with driver's target
        backend = compiler.TXEBackend(target)
        assert compiler.TXEBackend.supports_target(target)
        print("✓ Backend created for driver's target")
        
        # Parse compilation options
        opts = backend.parse_options({
            "num_warps": 4,
            "num_stages": 2,
            "enable_fp_fusion": True,
            "debug": False
        })
        print(f"✓ Options parsed: warps={opts.num_warps}, stages={opts.num_stages}")
        
        # Compile a mock kernel
        mock_module = None
        kernel_metadata = {
            "name": "vector_add",
            "num_args": 4,
            "arg_types": ["ptr", "ptr", "ptr", "int"]
        }
        
        binary, metadata = backend.compile_module(mock_module, kernel_metadata, opts)
        print(f"✓ Kernel compiled: {len(binary)} bytes (hex encoded)")
        
        # Create kernel object
        kernel = driver.TXEKernel(binary, json.loads(metadata))
        print(f"✓ Kernel object created: {kernel}")
        
        # Allocate device memory
        sizeof_float = 4
        size = 1024 * sizeof_float  # 4096 bytes
        d_a = drv.allocate(size)
        d_b = drv.allocate(size)
        d_c = drv.allocate(size)
        print(f"✓ Allocated device memory: a=0x{d_a:x}, b=0x{d_b:x}, c=0x{d_c:x}")
        
        # Get launch configuration
        n_elements = 1024
        grid = (n_elements // (opts.num_warps * 32), 1, 1)
        config = backend.get_launch_config(kernel_metadata, grid, opts.num_warps, opts.num_stages)
        print(f"✓ Launch config: grid={config['grid']}, block={config['block']}")
        
        # Launch kernel
        args = [d_a, d_b, d_c, n_elements]
        drv.launch_kernel(
            kernel,
            config["grid"],
            config["block"],
            args,
            config["shared_memory"]
        )
        print("✓ Kernel launched")
        
        # Synchronize
        drv.synchronize()
        print("✓ Execution synchronized")
        
        # Free memory
        drv.free(d_a)
        drv.free(d_b)
        drv.free(d_c)
        print("✓ Device memory freed")
        
        print("\n✓ Integration test passed!")
        return True
        
    except Exception as e:
        print(f"\n✗ Integration test failed: {e}")
        traceback.print_exc()
        return False


def test_backend_configuration():
    """Test backend configuration and discovery"""
    print("\n" + "=" * 60)
    print("Testing Backend Configuration")
    print("=" * 60)
    
    try:
        # Check tsavorite.conf exists
        conf_path = os.path.join(backend_path, "backend", "tsavorite.conf")
        assert os.path.exists(conf_path)
        
        with open(conf_path, 'r') as f:
            backend_name = f.read().strip()
        
        assert backend_name == "tsavorite"
        print(f"✓ Backend configuration found: {backend_name}")
        
        # Check directory structure
        required_dirs = [
            "backend",
            "include",
            "include/Dialect",
            "include/Dialect/TritonTXE",
            "include/Dialect/TritonTXE/IR",
            "include/TritonTXEToLLVM",
            "lib",
            "lib/Dialect",
            "lib/Dialect/TritonTXE",
            "lib/Dialect/TritonTXE/IR",
            "lib/TritonTXEToLLVM"
        ]
        
        for dir_name in required_dirs:
            dir_path = os.path.join(backend_path, dir_name)
            assert os.path.exists(dir_path), f"Missing directory: {dir_name}"
            print(f"  ✓ {dir_name}/")
        
        # Check key files
        required_files = [
            "CMakeLists.txt",
            "triton_txe.cc",
            "README.md",
            "ARCHITECTURE_EXPLANATION.md",
            "backend/__init__.py",
            "backend/compiler.py",
            "backend/driver.py",
            "include/Dialect/TritonTXE/IR/TritonTXEOps.td",
            "include/Dialect/TritonTXE/IR/TritonTXEDialect.h",
            "include/Dialect/TritonTXE/IR/TritonTXEOps.h",
            "include/TritonTXEToLLVM/Passes.td",
            "include/TritonTXEToLLVM/Passes.h",
            "lib/Dialect/TritonTXE/IR/Dialect.cpp",
            "lib/Dialect/TritonTXE/IR/Ops.cpp",
            "lib/TritonTXEToLLVM/TritonTXEToLLVMPass.cpp",
            "lib/TritonTXEToLLVM/ConvertLayoutPass.cpp"
        ]
        
        print("\nChecking required files:")
        for file_name in required_files:
            file_path = os.path.join(backend_path, file_name)
            assert os.path.exists(file_path), f"Missing file: {file_name}"
            print(f"  ✓ {file_name}")
        
        print("\n✓ Backend configuration test passed!")
        return True
        
    except Exception as e:
        print(f"\n✗ Backend configuration test failed: {e}")
        traceback.print_exc()
        return False


def main():
    """Run all tests"""
    print("=" * 60)
    print("TXE Backend Complete Test Suite")
    print("=" * 60)
    
    results = []
    
    # Run tests
    results.append(("Driver Module", test_driver_module()))
    results.append(("Compiler Module", test_compiler_module()))
    results.append(("Integration", test_integration()))
    results.append(("Backend Configuration", test_backend_configuration()))
    
    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    
    all_passed = True
    for test_name, passed in results:
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{test_name:30s} {status}")
        if not passed:
            all_passed = False
    
    print("=" * 60)
    if all_passed:
        print("✅ All tests passed!")
    else:
        print("❌ Some tests failed!")
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)