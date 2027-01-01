include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear_attention/gated_delta_net/control/sources.cmake")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/hip/gdn_input/sources.cmake")
target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear_attention/gated_delta_net/recurrence/chunked/gdn64_prepare.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear_attention/gated_delta_net/recurrence/chunked/gdn64_scan.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear_attention/gated_delta_net/recurrence/chunked/gdn64_solve.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear_attention/gated_delta_net/recurrence/chunked/prepare.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear_attention/gated_delta_net/recurrence/chunked/recurrence.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear_attention/gated_delta_net/recurrence/gated_delta_net.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear_attention/gated_delta_net/recurrence/generic.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear_attention/gated_delta_net/recurrence/plan.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear_attention/gated_delta_net/recurrence/rtx5090/plan.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear_attention/gated_delta_net/recurrence/rtx5090/recurrent.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear_attention/gated_delta_net/replay/fold.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear_attention/gated_delta_net/replay/rtx5090/fold.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear_attention/gated_delta_net/replay/record.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear_attention/gated_delta_net/replay/rtx5090/record.cu"
)


# These scan kernels rely on the arithmetic and CU scheduling used by their
# reference implementation. Keep these flags scoped to the 64-token path.
set_source_files_properties(
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear_attention/gated_delta_net/recurrence/chunked/gdn64_scan.cu"
  PROPERTIES COMPILE_OPTIONS "-mcumode;-ffp-contract=off")
set_source_files_properties(
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear_attention/gated_delta_net/recurrence/chunked/gdn64_solve.cu"
  PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
