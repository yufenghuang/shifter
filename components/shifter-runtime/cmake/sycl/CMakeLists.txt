if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
  message(FATAL_ERROR "The SYCL operations require Intel oneAPI DPC++ (configure with -DCMAKE_CXX_COMPILER=icpx)")
endif()

add_library(shifter_sycl_ops STATIC
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/sycl/linear/pquant/packed_rows.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/sycl/linear/pquant/planar_rows.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/sycl/linear/pquant/sq8_fixed.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/sycl/linear/pquant/expert_decode.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/sycl/linear/pquant/expert_lanes_decode.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/sycl/linear/pquant/moe_prefill.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/sycl/linear/pquant/moe_prefill_esimd.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/sycl/linear/pquant/dense_a8_esimd.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/sycl/linear/pquant/prepare_a8_esimd.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/sycl/linear_attention/gated_delta.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/sycl/linear_attention/gated_delta_chunked.cpp")
target_include_directories(shifter_sycl_ops PUBLIC "${SHIFTER_SOURCE_ROOT}/src")
target_compile_features(shifter_sycl_ops PUBLIC cxx_std_20)
target_compile_options(shifter_sycl_ops PUBLIC -fsycl
  PRIVATE -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt)
target_link_options(shifter_sycl_ops PUBLIC -fsycl)

# Compiling the kernels ahead of time removes the just-in-time compile stall at the first launch of every kernel
# variant (tens to hundreds of milliseconds each, about two seconds before the first token).
set(SHIFTER_SYCL_AOT_DEVICE "" CACHE STRING
  "Intel device to compile the SYCL kernels for ahead of time (for example bmg-g31); empty keeps just-in-time compilation")
if(SHIFTER_SYCL_AOT_DEVICE)
  target_compile_options(shifter_sycl_ops PUBLIC -fsycl-targets=spir64_gen)
  target_link_options(shifter_sycl_ops PUBLIC -fsycl-targets=spir64_gen
    "SHELL:-Xsycl-target-backend=spir64_gen \"-device ${SHIFTER_SYCL_AOT_DEVICE}\"")
endif()

# The chunked gated delta kernels and the lane-layout MoE GEMM are ESIMD, which ignores the kernel-level register file property: that translation unit
# is compiled ahead of time on its own with the large register mode.
if(SHIFTER_SYCL_AOT_DEVICE)
  set_source_files_properties(
    "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/sycl/linear_attention/gated_delta_chunked.cpp"
    "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/sycl/linear/pquant/dense_a8_esimd.cpp"
    "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/sycl/linear/pquant/prepare_a8_esimd.cpp"
    PROPERTIES COMPILE_FLAGS
    "-fno-sycl-rdc -Xsycl-target-backend=spir64_gen \"-device ${SHIFTER_SYCL_AOT_DEVICE} -options -doubleGRF\"")
  # The lane-layout MoE GEMM must round exactly like the reference kernel: the default floating point model lets the
  # compiler reassociate the scale products of the epilogue differently in every specialization, which flips BF16 ties
  # and makes results depend on where a token lands in a tile.
  set_source_files_properties(
    "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/sycl/linear/pquant/moe_prefill_esimd.cpp"
    PROPERTIES COMPILE_FLAGS
    "-ffp-model=precise -ffp-contract=off -fno-sycl-rdc -Xsycl-target-backend=spir64_gen \"-device ${SHIFTER_SYCL_AOT_DEVICE} -options -doubleGRF\"")
endif()

# The lane-layout decode kernels give a token the same result in every window size: precise floating point keeps the
# compiler from reassociating the scale products (and from contracting multiply-adds) differently per specialization.
set_source_files_properties(
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/sycl/linear/pquant/expert_lanes_decode.cpp"
  PROPERTIES COMPILE_FLAGS "-ffp-model=precise -ffp-contract=off")

add_library(shifter_sycl_qwen4_regions STATIC
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shifter/qwen4_moe/sycl/streams.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shifter/qwen4_moe/sycl/mixer_prefill.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shifter/qwen4_moe/sycl/mixer_prefill_up.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shifter/qwen4_moe/sycl/mixer_prefill_prepare_esimd.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shifter/qwen4_moe/sycl/attention.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shifter/qwen4_moe/sycl/attention_xmx.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shifter/qwen4_moe/sycl/attention_sparse_xmx.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shifter/qwen4_moe/sycl/qsa_index.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shifter/qwen4_moe/sycl/qsa_gpu.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shifter/qwen4_moe/sycl/qsa_scores_esimd.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shifter/qwen4_moe/sycl/qsa_lists_esimd.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shifter/qwen4_moe/sycl/experts.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shifter/qwen4_moe/sycl/gdn.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shifter/qwen4_moe/sycl/engram.cpp")
# The sparse attention kernel is ESIMD and needs the 256-register file; the kernel property is not applied to ESIMD kernels,
# so that translation unit is compiled ahead of time on its own with the large register mode.
if(SHIFTER_SYCL_AOT_DEVICE)
  set_source_files_properties(
    "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shifter/qwen4_moe/sycl/attention_sparse_xmx.cpp"
    "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shifter/qwen4_moe/sycl/mixer_prefill_up.cpp"
    "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shifter/qwen4_moe/sycl/mixer_prefill_prepare_esimd.cpp"
    "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shifter/qwen4_moe/sycl/qsa_scores_esimd.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shifter/qwen4_moe/sycl/qsa_lists_esimd.cpp"
    PROPERTIES COMPILE_FLAGS
    "-fno-sycl-rdc -Xsycl-target-backend=spir64_gen \"-device ${SHIFTER_SYCL_AOT_DEVICE} -options -doubleGRF\"")
endif()
target_link_libraries(shifter_sycl_qwen4_regions PUBLIC shifter_sycl_ops)
target_compile_options(shifter_sycl_qwen4_regions PRIVATE
  -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt)

add_library(shifter_sycl_qwen4 STATIC
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shifter/qwen4_moe/sycl_native/token_forward.cpp")
target_include_directories(shifter_sycl_qwen4 PUBLIC "${SHIFTER_SOURCE_ROOT}/third_party")
target_link_libraries(shifter_sycl_qwen4 PUBLIC shifter_sycl_qwen4_regions PRIVATE shifter_native_host)
target_compile_options(shifter_sycl_qwen4 PRIVATE
  -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt)

add_executable(shifter_sycl_qwen4_token
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shifter/qwen4_moe/sycl_native/main.cpp")
target_link_libraries(shifter_sycl_qwen4_token PRIVATE shifter_sycl_qwen4)

# In-process B70 prefill over the weights of the Intel engine, loaded by the Intel recipe when present.
find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(_sycl_intel_prefill MODULE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shifter/qwen4_moe/sycl_native/inprocess_module.cpp")
target_link_libraries(_sycl_intel_prefill PRIVATE shifter_sycl_qwen4)
# Recipe-independent host transfers (runtime/transfer.py).
pybind11_add_module(_transfer_sycl MODULE "${SHIFTER_SOURCE_ROOT}/src/shifter/native/transfer/sycl.cpp")
target_compile_features(_transfer_sycl PRIVATE cxx_std_20)
target_compile_options(_transfer_sycl PRIVATE -fsycl)
target_link_options(_transfer_sycl PRIVATE -fsycl)

# The SYCL engine of the Intel cards: its host code (types/sycl/intel/engine), the card behind it (gpu, native) and its kernels.
# SHIFTER_SYCL_INTEL_EXCLUDE lists kernel sources (file names) to leave out, e.g. while their ports do not compile yet.
set(SHIFTER_SYCL_INTEL_EXCLUDE "" CACHE STRING "Kernel sources (file names) left out of _sycl_intel")
# Every kernel registers itself by its name, so the sources go into the module directly (a static library would drop the registrations).
file(GLOB intel_kernels CONFIGURE_DEPENDS "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/sycl/intel/kernels/*.cpp")
foreach(excluded IN LISTS SHIFTER_SYCL_INTEL_EXCLUDE)
  list(FILTER intel_kernels EXCLUDE REGEX "/${excluded}$")
endforeach()
set(intel_host
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/sycl/intel/engine/weights.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/sycl/intel/engine/device.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/sycl/intel/kernel_table.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core/cpu/task_pool.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core/cpu/system.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/native/host/file.cpp")
# The native execution path: queues, chain and passes over the same kernels.
file(GLOB_RECURSE intel_native CONFIGURE_DEPENDS "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/sycl/intel/native/*.cpp")
file(GLOB intel_gpu CONFIGURE_DEPENDS "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/sycl/intel/gpu/*.cpp")
set(intel_backend ${intel_gpu} ${intel_native} ${intel_kernels})
pybind11_add_module(_sycl_intel MODULE NO_EXTRAS ${intel_host} ${intel_backend})
target_compile_features(_sycl_intel PRIVATE cxx_std_20)
target_compile_definitions(_sycl_intel PRIVATE SHIFTER_SYCL_ENGINE)
target_include_directories(_sycl_intel PRIVATE "${SHIFTER_SOURCE_ROOT}/src")
# The host code is plain C++: no SYCL, no reassociation or contraction, no vector math library. In the backend and the kernels
# multiply-adds may contract, nothing is reassociated.
set_source_files_properties(${intel_host} TARGET_DIRECTORY _sycl_intel PROPERTIES
  COMPILE_OPTIONS "-O3;-ffp-model=precise;-ffp-contract=off;-fveclib=none")
# Ahead of time for the B70: a just-in-time compile of the matrix kernels at first launch takes minutes.
set(intel_targets "")
if(SHIFTER_SYCL_AOT_DEVICE)
  # denormals are flushed: the kernels were verified that way
  set(intel_targets ";-fsycl-targets=spir64_gen;-fno-sycl-rdc;-Xsycl-target-backend=spir64_gen;-device ${SHIFTER_SYCL_AOT_DEVICE} -options -cl-denorms-are-zero")
  target_link_options(_sycl_intel PRIVATE -fsycl-targets=spir64_gen -fno-sycl-rdc
    "SHELL:-Xsycl-target-backend=spir64_gen \"-device ${SHIFTER_SYCL_AOT_DEVICE}\"")
endif()
# -O2: at -O3
# the compiler breaks the shared-memory exchange of moe_rotate_wide (results vary run to run, 11 of 50 runs).
set_source_files_properties(${intel_backend} TARGET_DIRECTORY _sycl_intel PROPERTIES
  COMPILE_OPTIONS "-O2;-fsycl;-ffp-model=precise;-ffp-contract=fast${intel_targets}")
# The ESIMD kernels of the vision tower hold their tiles in 256 registers. The ahead-of-time compiler does not take that
# from a kernel's grf_size property, and spilled about 10 KB a thread without this.
string(REPLACE "-options -cl-denorms-are-zero" "-options \"-cl-denorms-are-zero -doubleGRF\"" vision_targets "${intel_targets}")
# ... and the XMX down projection of the experts (kernels/moefuse_down_xmx.cpp)
set_source_files_properties("${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/sycl/intel/kernels/vision.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/sycl/intel/kernels/moefuse_down_xmx.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/sycl/intel/kernels/moefuse_down_int8.cpp"
  TARGET_DIRECTORY _sycl_intel PROPERTIES
  COMPILE_OPTIONS "-O2;-fsycl;-ffp-model=precise;-ffp-contract=fast${vision_targets}")
find_package(Threads REQUIRED)
target_link_libraries(_sycl_intel PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
# glibc's libm for the host math, not the Intel math library
target_link_options(_sycl_intel PRIVATE -fsycl -no-intel-lib=libimf)
