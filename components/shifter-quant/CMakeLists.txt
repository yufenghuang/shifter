cmake_minimum_required(VERSION 3.20)
project(ShifterQuant VERSION 0.3.0 LANGUAGES C CXX)
set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
include(GNUInstallDirs)
include(CTest)
include(CMakePackageConfigHelpers)

option(BUILD_SHARED_LIBS "Build shared libraries" ON)
option(SHIFTER_QUANT_BUILD_EXAMPLES "Build examples" ON)
option(SHIFTER_QUANT_SANITIZE "Enable address and undefined-behavior sanitizers" OFF)

add_library(shifter_quant src/core.cpp)
add_library(ShifterQuant::shifter_quant ALIAS shifter_quant)
option(SHIFTER_QUANT_ENABLE_CUDA "Build CUDA compute" OFF)
option(SHIFTER_QUANT_ENABLE_E0M3 "Build qualified SM120 E0M3 specialization" ON)
option(SHIFTER_QUANT_PYTHON_WHEEL "Use the Python wheel runtime layout" OFF)
set(shifter_e0_built OFF)
if(SHIFTER_QUANT_ENABLE_CUDA)
    find_package(CUDAToolkit 11.0 REQUIRED)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 75-real 75-virtual 80-real)
        if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "11.1")
            list(APPEND CMAKE_CUDA_ARCHITECTURES 86-real)
        endif()
        if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "11.8")
            list(APPEND CMAKE_CUDA_ARCHITECTURES 89-real 90-real)
        endif()
        if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
            # Prefer the specialized image on devices that support it.
            list(APPEND CMAKE_CUDA_ARCHITECTURES 120a-real 120-real)
        endif()
    endif()
    enable_language(CUDA)
    target_sources(shifter_quant PRIVATE src/cuda.cu src/cuda_fit.cu)
    target_link_libraries(shifter_quant PRIVATE CUDA::cublas CUDA::cudart ${CMAKE_DL_LIBS})
    set_target_properties(shifter_quant PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
        CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
    if(SHIFTER_QUANT_PYTHON_WHEEL AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set_target_properties(shifter_quant PROPERTIES BUILD_WITH_INSTALL_RPATH ON
            INSTALL_RPATH "$ORIGIN;$ORIGIN/../nvidia/cu${CUDAToolkit_VERSION_MAJOR}/lib;$ORIGIN/../nvidia/cuda_runtime/lib;$ORIGIN/../nvidia/cublas/lib")
    endif()
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND SHIFTER_QUANT_ENABLE_E0M3
        AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
        set(shifter_e0_built ON)
        find_package(Python3 COMPONENTS Interpreter REQUIRED)
        find_program(SHIFTER_QUANT_CUOBJDUMP NAMES cuobjdump HINTS "${CUDAToolkit_BIN_DIR}" REQUIRED)
        find_program(SHIFTER_QUANT_NVDISASM NAMES nvdisasm HINTS "${CUDAToolkit_BIN_DIR}" REQUIRED)     # started by cuobjdump
        set(e0_original ${CMAKE_CURRENT_BINARY_DIR}/e0m3-original.so)
        set(e0_library ${CMAKE_CURRENT_BINARY_DIR}/libshifter_quant_e0m3.so)
        add_custom_command(OUTPUT ${e0_library}
            COMMAND ${CMAKE_CUDA_COMPILER} $<$<BOOL:${CMAKE_CUDA_HOST_COMPILER}>:-ccbin=${CMAKE_CUDA_HOST_COMPILER}> -O3 -std=c++17 --no-compress -shared
                -Xcompiler=-fPIC -gencode arch=compute_120a,code=sm_120a
                ${CMAKE_CURRENT_SOURCE_DIR}/src/e0m3.cu -o ${e0_original}
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/include/shifter_quant/cuda/tools/specialize_e0m3.py"
                ${e0_original} ${e0_library} --cuobjdump "${SHIFTER_QUANT_CUOBJDUMP}"
            DEPENDS src/e0m3.cu src/e0m3_internal.cuh include/shifter_quant/cuda/tools/specialize_e0m3.py VERBATIM COMMAND_EXPAND_LISTS)
        add_custom_target(shifter_quant_e0m3 ALL DEPENDS ${e0_library})
    endif()
else()
    target_sources(shifter_quant PRIVATE src/cuda_stub.cpp)
endif()

target_compile_features(shifter_quant PRIVATE cxx_std_17)
target_include_directories(shifter_quant PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_definitions(shifter_quant PRIVATE SHIFTER_QUANT_BUILDING)
if(BUILD_SHARED_LIBS)
    target_compile_definitions(shifter_quant PUBLIC SHIFTER_QUANT_SHARED)
endif()
set_target_properties(shifter_quant PROPERTIES
    VERSION ${PROJECT_VERSION} SOVERSION 0
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(shifter_quant PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wconversion>)
endif()
if(SHIFTER_QUANT_SANITIZE)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR "Sanitizers require GCC or Clang")
    endif()
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
    target_compile_options(shifter_quant PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(shifter_quant PRIVATE -fsanitize=address,undefined)
endif()

if(BUILD_TESTING)
    add_executable(test_core tests/test_core.cpp)
    target_compile_features(test_core PRIVATE cxx_std_17)
    target_compile_definitions(test_core PRIVATE SHQ_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")
    target_link_libraries(test_core PRIVATE ShifterQuant::shifter_quant)
    add_test(NAME portable_core COMMAND test_core)
    add_executable(test_c_api tests/test_c_api.c)
    target_link_libraries(test_c_api PRIVATE ShifterQuant::shifter_quant)
    # The installed C API is usable from a C translation unit; static builds
    # still need the C++ runtime that implements the library.
    set_target_properties(test_c_api PROPERTIES LINKER_LANGUAGE CXX)
    add_test(NAME c_api COMMAND test_c_api)
endif()
if(SHIFTER_QUANT_BUILD_EXAMPLES)
    add_executable(codec_example examples/codec.c)
    target_link_libraries(codec_example PRIVATE ShifterQuant::shifter_quant)
    set_target_properties(codec_example PROPERTIES LINKER_LANGUAGE CXX)
    if(BUILD_TESTING)
        add_test(NAME codec_example COMMAND codec_example)
    endif()
endif()

if(SHIFTER_QUANT_PYTHON_WHEEL)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))"
        OUTPUT_VARIABLE python_extension_suffix OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY)
    install(FILES "$<TARGET_FILE:shifter_quant>" DESTINATION shifter_quant
        RENAME "_shifter_quant${python_extension_suffix}")
    install(DIRECTORY include/ DESTINATION shifter_quant/include
        PATTERN "__pycache__" EXCLUDE)
    if(shifter_e0_built)
        install(FILES "${e0_library}" DESTINATION shifter_quant)
    endif()
else()
    if(shifter_e0_built)
        install(FILES "${e0_library}" DESTINATION ${CMAKE_INSTALL_LIBDIR})
    endif()
    install(TARGETS shifter_quant EXPORT ShifterQuantTargets
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        PATTERN "__pycache__" EXCLUDE)
    set(config_dir ${CMAKE_INSTALL_LIBDIR}/cmake/ShifterQuant)
    configure_package_config_file(cmake/ShifterQuantConfig.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/ShifterQuantConfig.cmake
        INSTALL_DESTINATION ${config_dir})
    write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/ShifterQuantConfigVersion.cmake
        VERSION ${PROJECT_VERSION} COMPATIBILITY SameMinorVersion)
    install(EXPORT ShifterQuantTargets NAMESPACE ShifterQuant:: DESTINATION ${config_dir})
    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/ShifterQuantConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/ShifterQuantConfigVersion.cmake DESTINATION ${config_dir})
    install(FILES LICENSE NOTICE DESTINATION ${CMAKE_INSTALL_DATADIR}/shifter_quant)
endif()

file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/shifter_quant_features.txt" "cuda=${SHIFTER_QUANT_ENABLE_CUDA}\ne0m3=${shifter_e0_built}\n")

file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shifter_quant_library-$<CONFIG>.txt"
    CONTENT "$<TARGET_FILE:shifter_quant>\n")
