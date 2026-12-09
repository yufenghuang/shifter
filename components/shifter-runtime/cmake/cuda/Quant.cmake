# A native CUDA build compiles shared quantization primitives with the same
# architecture flags as engine fusions. Host-only builds have no SDK dependency.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
execute_process(
  COMMAND "${Python3_EXECUTABLE}" -c
    "from importlib.util import find_spec; from pathlib import Path; s = find_spec('shifter_quant'); print(Path(s.origin).parent / 'include' if s and s.origin else '')"
  OUTPUT_VARIABLE _shifter_quant_python_include
  OUTPUT_STRIP_TRAILING_WHITESPACE)
find_path(SHIFTER_QUANT_CUDA_INCLUDE_DIR shifter_quant/cuda/packed_blas.cuh
  HINTS "${SHIFTER_SOURCE_ROOT}/../shifter-quant/include" "${_shifter_quant_python_include}"
  DOC "Include directory for the Shifter Quant CUDA source SDK")
if(NOT EXISTS "${SHIFTER_QUANT_CUDA_INCLUDE_DIR}/shifter_quant/cuda/packed_blas.cuh")
  message(FATAL_ERROR
    "Shifter Quant's CUDA source SDK is required. Set SHIFTER_QUANT_CUDA_INCLUDE_DIR to the Shifter Quant include directory.")
endif()
include_directories("${SHIFTER_QUANT_CUDA_INCLUDE_DIR}")
add_compile_definitions(
  SHQ_CUDA_ENABLE_E0M3=${SHIFTER_NATIVE_HAS_E0M3})
