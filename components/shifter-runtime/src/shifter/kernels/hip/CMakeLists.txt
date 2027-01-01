# Compile policy is owned here; each semantic family explicitly contributes sources.
add_library(shifter_native_ops SHARED)
shifter_native_internal_includes(shifter_native_ops)
shifter_hip_library(shifter_native_ops)
target_link_libraries(shifter_native_ops PUBLIC shifter_native_core PRIVATE shifter_native_ops_non_rdc)

# Non-RDC kernels keep instruction and register-allocation choices within one translation unit.
# This private PIC archive joins the shared library through host launchers.
add_library(shifter_native_ops_non_rdc STATIC)
shifter_native_internal_includes(shifter_native_ops_non_rdc)
shifter_hip_archive(shifter_native_ops_non_rdc)
target_link_libraries(shifter_native_ops_non_rdc PRIVATE shifter_native_core hip::host hip::host)

target_sources(shifter_native_ops PRIVATE weight_input.cpp)
include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/collective/sources.cmake")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/elementwise/sources.cmake")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/indexing/sources.cmake")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/embedding/sources.cmake")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/reduction/sources.cmake")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/sampling/sources.cmake")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/sequence/sources.cmake")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/gated_residual/sources.cmake")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/mhc/sources.cmake")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/kv_cache/sources.cmake")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/sources.cmake")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear_attention/sources.cmake")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/ple/sources.cmake")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/normalization/sources.cmake")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/rope/sources.cmake")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/softmax_attention/sources.cmake")
target_sources(shifter_native_ops PRIVATE "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/block_drafter/block_drafter.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/block_drafter/draft_head.cpp")
target_sources(shifter_native_ops PRIVATE "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/residual_mix/residual_mix.cu")
target_sources(shifter_native_ops PRIVATE "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/sigmoid_topk/sigmoid_topk.cu")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/hip/moe/sources.cmake")
target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/narrow/mixer.cu")
set(hip_pass "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/pass")
set(hip_pass_sources "${hip_pass}/experts.hip" "${hip_pass}/experts-row-scale.hip" "${hip_pass}/experts-any.hip" "${hip_pass}/gdn.hip" "${hip_pass}/gdn-row-scale.hip" "${hip_pass}/attention.hip" "${hip_pass}/attention-row-scale.hip" "${hip_pass}/stream-ahead.hip" "${hip_pass}/window-links.hip" "${hip_pass}/mixer.hip" "${hip_pass}/drafter.hip" "${hip_pass}/drafter-i8.hip" "${hip_pass}/round.hip" "${hip_pass}/settle.hip" "${hip_pass}/screened_head.hip")
target_sources(shifter_native_ops PRIVATE ${hip_pass_sources} "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/idle/stay_awake.hip")
set_source_files_properties("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/idle/stay_awake.hip" PROPERTIES LANGUAGE HIP)
set_source_files_properties(${hip_pass_sources} PROPERTIES LANGUAGE HIP
  INCLUDE_DIRECTORIES "${hip_pass};${hip_pass}/abi;${hip_pass}/r4d;${hip_pass}/kernelcommon")
# Native Qwen4-specific residual and engram operations.
set(qwen4_pointwise "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shifter/qwen4_moe/hip/pointwise.cu")
target_sources(shifter_native_ops PRIVATE "${qwen4_pointwise}")
target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shifter/qwen4_moe/hip/qsa.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/hip/expert_slots.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/hip/kv_blocks.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/largest_score.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/float_gemm.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shifter/qwen4_moe/hip/rows.cu")
# These launch some of their kernels as links of the pass's chain (pass/link.h).
set_source_files_properties("${qwen4_pointwise}" "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shifter/qwen4_moe/hip/rows.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/pquant/materialize.cu"
  PROPERTIES INCLUDE_DIRECTORIES "${hip_pass}/abi;${hip_pass}/r4d")
target_sources(shifter_native_ops PRIVATE "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/hip/vision/encoder.cpp")
target_sources(shifter_native_ops_non_rdc PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/hip/vision/kernels.cu")
