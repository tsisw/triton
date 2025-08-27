# TXE Backend CMake Configuration
cmake_minimum_required(VERSION 3.20)
project(TritonTXE LANGUAGES CXX C)

# Include directories
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# Add subdirectories for dialect and conversion passes
add_subdirectory(include)
add_subdirectory(lib)

# Build Python module if requested
if(TRITON_BUILD_PYTHON_MODULE)
  # Register the TXE backend as a Triton plugin
  add_triton_plugin(
    TritonTXE
    ${CMAKE_CURRENT_SOURCE_DIR}/triton_txe.cc
    LINK_LIBS
      TritonTXEIR
      TritonTXEToLLVM
      TritonLLVMIR
  )
  
  # Link against Python and pybind11
  target_link_libraries(TritonTXE PRIVATE
    Python3::Module
    pybind11::headers
  )
  
  # Set properties
  set_target_properties(TritonTXE PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED YES
    POSITION_INDEPENDENT_CODE ON
  )
endif()

# Add tests if requested
if(TRITON_BUILD_TESTS)
  add_subdirectory(test)
endif()