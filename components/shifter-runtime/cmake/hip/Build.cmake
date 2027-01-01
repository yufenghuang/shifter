# One HIP backend for the Qwen4 recipe. gfx12 parts run wave32, matching CUDA's warp width,
# which the mirrored kernels assume.
if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
  set(CMAKE_HIP_ARCHITECTURES "gfx1201" CACHE STRING "HIP architectures for the native backend")
endif()
foreach(architecture IN LISTS CMAKE_HIP_ARCHITECTURES)
  if(NOT architecture MATCHES "^gfx12[0-9][0-9]$")
    message(FATAL_ERROR "The HIP backend supports gfx12 (RDNA4, wave32) targets only (got ${architecture})")
  endif()
endforeach()
set(SHIFTER_HIP_ARCHITECTURES "${CMAKE_HIP_ARCHITECTURES}")
list(JOIN SHIFTER_HIP_ARCHITECTURES ";" SHIFTER_NATIVE_ARCHITECTURE_DESCRIPTION)
set(_architectures)
foreach(architecture IN LISTS SHIFTER_HIP_ARCHITECTURES)
  list(APPEND _architectures "\"${architecture}\"")
endforeach()
list(JOIN _architectures ", " SHIFTER_NATIVE_ARCHITECTURES_JSON)
function(shifter_native_configure_platform)
  configure_file(
    ${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/core/platform.h.in
    ${PROJECT_BINARY_DIR}/generated/shifter/recipes/types/hip/native/core/platform.h @ONLY)
  configure_file(${SHIFTER_SOURCE_ROOT}/cmake/hip/component.json.in
    ${PROJECT_BINARY_DIR}/component.json @ONLY)
  message(STATUS "Native HIP architectures: ${SHIFTER_HIP_ARCHITECTURES}")
endfunction()
