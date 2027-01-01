# Command submission through HSA queues of our own (aql.h). Its HIP definitions must be found ahead of the HIP runtime's, so every library
# of this backend names it first (cmake/hip/Targets.cmake).
set(aql "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/aql")
if(NOT SHIFTER_HIP_OWN_QUEUES)
  add_library(shifter_native_aql SHARED "${aql}/none.cpp")
  target_include_directories(shifter_native_aql PRIVATE "${aql}")
  target_link_libraries(shifter_native_aql PRIVATE hip::host)
  return()
endif()
set_source_files_properties("${aql}/radiance/device/aql_blit.hip" PROPERTIES LANGUAGE HIP)
add_library(shifter_native_aql SHARED
  "${aql}/entry.cpp" "${aql}/support.cpp" "${aql}/radiance/device/aql.cpp" "${aql}/radiance/device/aql_code.cpp"
  "${aql}/radiance/device/aql_blit.hip")
target_include_directories(shifter_native_aql PRIVATE "${SHIFTER_SOURCE_ROOT}/src" "${aql}" "${aql}/radiance" "${aql}/radiance/device" "${aql}/radiance/abi")
target_compile_definitions(shifter_native_aql PRIVATE RAD_HAVE_HIP=1)
target_compile_options(shifter_native_aql PRIVATE -w $<$<COMPILE_LANGUAGE:HIP>:-fno-gpu-rdc>)
find_library(SHIFTER_HSA_RUNTIME hsa-runtime64 REQUIRED HINTS /opt/rocm/lib)
target_link_libraries(shifter_native_aql PRIVATE hip::host "${SHIFTER_HSA_RUNTIME}" ${CMAKE_DL_LIBS} Threads::Threads)
