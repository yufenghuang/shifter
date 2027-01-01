add_library(shifter_native_artifact STATIC
  "${SHIFTER_SOURCE_ROOT}/src/shifter/weights/hip/schema.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/weights/hip/formats.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/weights/hip/layouts.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/weights/hip/reader.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/weights/hip/backing.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/weights/hip/binder.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/weights/hip/materialization.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/weights/hip/encoded_slice.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/weights/hip/materializer.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/weights/hip/sq_repack.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/weights/hip/views.cpp"
)
shifter_native_internal_includes(shifter_native_artifact)
target_link_libraries(shifter_native_artifact PUBLIC shifter_native_core shifter_native::json)
