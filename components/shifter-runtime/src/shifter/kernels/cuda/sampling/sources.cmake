target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/sampling/vocabulary/selection.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/sampling/vocabulary/decision.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/sampling/sample/entry.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/sampling/sample/launch.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/sampling/full_vocabulary/launch.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/sampling/acceptance/greedy_drafts/entry.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/sampling/acceptance/greedy_drafts/launch.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/sampling/acceptance/sparse_drafts/entry.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/sampling/acceptance/sparse_drafts/launch.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/sampling/token_counts.cu"
)
