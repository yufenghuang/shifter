add_library(shifter_native_artifact STATIC
  "${SHIFTER_SOURCE_ROOT}/src/shifter/weights/native/schema.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/weights/native/formats.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/weights/native/layouts.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/weights/native/reader.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/weights/native/backing.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/weights/native/binder.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/weights/native/materialization.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/weights/native/encoded_slice.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/weights/native/materializer.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/weights/native/sq_repack.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/weights/native/views.cpp"
)
shifter_native_internal_includes(shifter_native_artifact)
target_link_libraries(shifter_native_artifact PUBLIC shifter_native_core shifter_native::json)
