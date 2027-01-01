target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/sampling/vocabulary/selection.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/sampling/vocabulary/decision.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/sampling/sample/entry.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/sampling/sample/launch.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/sampling/full_vocabulary/launch.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/sampling/acceptance/greedy_drafts/entry.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/sampling/acceptance/greedy_drafts/launch.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/sampling/acceptance/sparse_drafts/entry.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/sampling/acceptance/sparse_drafts/launch.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/sampling/token_counts.cu"
)
