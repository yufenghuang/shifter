# The HIP backend compiles Shifter Quant's HIP source SDK (shifter_quant/hip) with the same
# flags as the engine kernels. Every HIP translation unit force-includes its CUDA-semantics
# compatibility header.
find_path(SHIFTER_QUANT_CUDA_INCLUDE_DIR shifter_quant/hip/cuda_compat.cuh
  HINTS "${SHIFTER_SOURCE_ROOT}/../shifter-quant/include"
  DOC "Include directory for the Shifter Quant source SDK")
if(NOT EXISTS "${SHIFTER_QUANT_CUDA_INCLUDE_DIR}/shifter_quant/hip/cuda_compat.cuh")
  message(FATAL_ERROR "Shifter Quant's HIP source SDK is required. Set SHIFTER_QUANT_CUDA_INCLUDE_DIR.")
endif()
include_directories("${SHIFTER_QUANT_CUDA_INCLUDE_DIR}")
add_compile_definitions(SHQ_CUDA_ENABLE_E0M3=0 SHQ_CUDA_ENABLE_PDL=0)
add_compile_options(
  "$<$<COMPILE_LANGUAGE:HIP>:SHELL:-include ${SHIFTER_QUANT_CUDA_INCLUDE_DIR}/shifter_quant/hip/cuda_compat.cuh>")
# Contract a*b+c only within one expression, never across statements. HIP clang defaults to
# -ffp-contract=fast, which narrows float(bf16(a*b)) + c to BF16 arithmetic and then fuses it into one
# FMA, dropping the explicit BF16 roundings the kernels use to reproduce separate passes; nvcc keeps them.
add_compile_options("$<$<COMPILE_LANGUAGE:HIP>:-ffp-contract=on>")
