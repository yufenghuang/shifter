function(shifter_native_internal_includes target)
  target_include_directories(${target} PRIVATE
    ${SHIFTER_SOURCE_ROOT}/src
    ${SHIFTER_SOURCE_ROOT}/third_party
    ${PROJECT_BINARY_DIR}/generated)
endfunction()

set_property(GLOBAL PROPERTY SHIFTER_HIP_TARGETS "")
# Device code is compiled per translation unit (no relocatable device code), like the
# CUDA backend's non-RDC kernels.
function(shifter_hip_library target)
  set_property(GLOBAL APPEND PROPERTY SHIFTER_HIP_TARGETS ${target})
endfunction()
function(shifter_hip_archive target)
  shifter_hip_library(${target})
  set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endfunction()

# Calls that put work on a stream announce it to the stream's chain of launches (core/chain_announce.cpp).
set(SHIFTER_HIP_ANNOUNCED __hipPushCallConfiguration hipMemcpyAsync hipMemcpy2DAsync hipMemsetAsync hipStreamWaitEvent
    hipLaunchHostFunc hipLaunchKernel hipGraphLaunch)
list(TRANSFORM SHIFTER_HIP_ANNOUNCED PREPEND "LINKER:--wrap=")

# Command submission through our own queues (native/aql) defines HIP calls, so the library stands in front of the HIP runtime.
function(shifter_hip_submission target)
  target_link_options(${target} BEFORE PRIVATE "LINKER:--no-as-needed" "$<TARGET_FILE:shifter_native_aql>")
  target_link_libraries(${target} PRIVATE shifter_native_aql)
endfunction()

# Every native target links the HIP runtime; .cu sources compile as HIP. Called once all
# targets have their sources.
function(shifter_hip_finalize_sources)
  get_property(registered GLOBAL PROPERTY SHIFTER_HIP_TARGETS)
  set(targets ${registered} shifter_native_cpu shifter_native_artifact shifter_native_deployment
      shifter_native_text shifter_native_model_loading shifter_native_model_execution
      shifter_native_runtime_support shifter_native_pquant_e0)
  list(REMOVE_DUPLICATES targets)
  foreach(target IN LISTS targets)
    if(NOT TARGET ${target})
      continue()
    endif()
    target_link_libraries(${target} PUBLIC hip::host)
    get_target_property(type ${target} TYPE)
    if(type MATCHES "SHARED_LIBRARY|MODULE_LIBRARY")
      # A process may load the CUDA module too, and the loader takes a library whose name it already knows for the same one.
      string(REPLACE shifter_native_ shifter_hip_ library ${target})
      set_target_properties(${target} PROPERTIES OUTPUT_NAME ${library})
      if(SHIFTER_HIP_OWN_QUEUES)
        shifter_hip_submission(${target})
        target_link_options(${target} PRIVATE ${SHIFTER_HIP_ANNOUNCED})
      else()      # nothing chains (core/no_launch_fences.cpp), so nothing is announced
        target_link_libraries(${target} PRIVATE shifter_native_aql)
      endif()
    endif()
    get_target_property(sources ${target} SOURCES)
    foreach(source IN LISTS sources)
      if(source MATCHES "\\.cu$")
        set_source_files_properties(${source} TARGET_DIRECTORY ${target} PROPERTIES LANGUAGE HIP)
      endif()
    endforeach()
    target_compile_options(${target} PRIVATE
      $<$<COMPILE_LANGUAGE:HIP>:-Wno-unused-result -Wno-unused-value -Wno-pass-failed -Wno-c++11-narrowing -fno-gpu-rdc>)
  endforeach()
endfunction()
