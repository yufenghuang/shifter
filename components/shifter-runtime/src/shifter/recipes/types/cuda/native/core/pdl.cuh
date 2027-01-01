#pragma once

#include <cuda_runtime.h>
#include "shifter/recipes/types/cuda/native/core/platform.h"

#include <cstddef>
#include <utility>

namespace shifter_native::pdl {

inline bool supported(int compute_capability) noexcept {
    return SHIFTER_NATIVE_HAS_PROGRAMMATIC_DEPENDENT_LAUNCH && compute_capability >= 90;
}

struct LaunchConfig {
    dim3 grid;
    dim3 block;
    std::size_t dynamic_smem_bytes = 0;
    cudaStream_t stream            = nullptr;
};

// Launches a consumer kernel as a programmatic dependent of the immediately preceding producer
// kernel in the same stream. Every consumer control path that reads producer output must first call
// wait_for_dependencies().
template <class... KernelArgs, class... CallArgs>
[[nodiscard]] inline cudaError_t
launch_dependent(const LaunchConfig& launch, void (*kernel)(KernelArgs...), CallArgs&&... args) {
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t config{};
    config.gridDim          = launch.grid;
    config.blockDim         = launch.block;
    config.dynamicSmemBytes = launch.dynamic_smem_bytes;
    config.stream           = launch.stream;
#if SHIFTER_NATIVE_HAS_PROGRAMMATIC_DEPENDENT_LAUNCH
    config.attrs            = &attribute;
    config.numAttrs         = 1;
#endif
    // Without PDL, ordinary stream ordering waits for the producer to complete.

    return cudaLaunchKernelEx(&config, kernel, std::forward<CallArgs>(args)...);
}

// The same where the current device supports it, an ordinary launch elsewhere: for kernels that every card runs.
template <class... KernelArgs, class... CallArgs>
[[nodiscard]] inline cudaError_t launch_overlapped(const LaunchConfig& launch, void (*kernel)(KernelArgs...), CallArgs&&... args) {
    int device = 0, major = 0;
    auto status = cudaGetDevice(&device);
    if (status == cudaSuccess) status = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    if (status != cudaSuccess) return status;
    if (supported(major * 10)) return launch_dependent(launch, kernel, std::forward<CallArgs>(args)...);
    kernel<<<launch.grid, launch.block, launch.dynamic_smem_bytes, launch.stream>>>(std::forward<CallArgs>(args)...);
    return cudaGetLastError();
}

// Every producer CTA must call this at least once or exit. This enables dependent scheduling but
// does not make producer writes visible to the consumer.
__device__ __forceinline__ void trigger_dependents() {
#if SHIFTER_NATIVE_HAS_PROGRAMMATIC_DEPENDENT_LAUNCH && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Call on every consumer control path before its first access to producer-dependent data.
__device__ __forceinline__ void wait_for_dependencies() {
#if SHIFTER_NATIVE_HAS_PROGRAMMATIC_DEPENDENT_LAUNCH && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
}

// The compiler moves a grid-dependency wait above plain loads that come before it (a load may sink below an acquire),
// which leaves loads meant to run ahead of the producer behind it.  This wait is reached only through a branch on
// `loaded`, the words those loads returned in any combination, so they have returned before it.  `positive` is a
// run-time count of at least one (tokens, columns) that the compiler cannot know: the branch is always taken.
__device__ __forceinline__ void wait_for_dependencies_after(unsigned loaded, int positive) {
    if (loaded | unsigned(positive)) wait_for_dependencies();
}

} // namespace shifter_native::pdl
