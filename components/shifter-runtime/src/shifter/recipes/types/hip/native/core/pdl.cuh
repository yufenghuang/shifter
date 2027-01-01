#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_ext.h>
#include "shifter/recipes/types/hip/native/core/chain.h"
#include "shifter/recipes/types/hip/native/core/platform.h"

#include <cstddef>
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <utility>

namespace shifter_native::pdl {

inline bool supported(int compute_capability) noexcept {
    return SHIFTER_NATIVE_HAS_PROGRAMMATIC_DEPENDENT_LAUNCH && compute_capability >= 90;
}

struct LaunchConfig {
    dim3 grid;
    dim3 block;
    std::size_t dynamic_smem_bytes = 0;
    hipStream_t stream            = nullptr;
};


namespace detail {

template <class... Ts> struct chained_pack : std::false_type {};
template <class T, class... Ts> struct chained_pack<T, Ts...>
    : std::is_same<std::remove_cv_t<std::tuple_element_t<sizeof...(Ts), std::tuple<T, Ts...>>>, ChainToken> {};

template <class... KernelArgs, class... CallArgs, std::size_t... I>
inline hipError_t launch_chained(const LaunchConfig& launch, void (*kernel)(KernelArgs...), bool any_order,
                                 const ChainToken& token, std::index_sequence<I...>, CallArgs&&... args) {
    constexpr std::size_t n = sizeof...(KernelArgs);
    std::tuple<std::remove_cv_t<std::remove_reference_t<KernelArgs>>...> values{
        static_cast<std::tuple_element_t<I, std::tuple<KernelArgs...>>>(std::forward<CallArgs>(args))..., token};
    if (!token.control) {
        std::apply([&](auto&... a) { kernel<<<launch.grid, launch.block, launch.dynamic_smem_bytes, launch.stream>>>(a...); },
                   values);
        return hipGetLastError();
    }
    void* pointers[n] = {static_cast<void*>(&std::get<I>(values))..., static_cast<void*>(&std::get<n - 1>(values))};
    chain::acquires_itself(any_order);
    const auto status = hipExtLaunchKernel(reinterpret_cast<const void*>(kernel), launch.grid, launch.block, pointers,
                                           launch.dynamic_smem_bytes, launch.stream, nullptr, nullptr,
                                           any_order ? hipExtAnyOrderLaunch : 0);
    chain::acquires_itself(false);
    return status;
}

} // namespace detail

// Launches a consumer kernel as a programmatic dependent of the immediately preceding producer
// kernel in the same stream. Every consumer control path that reads producer output must first call
// wait_for_dependencies().
template <class... KernelArgs, class... CallArgs>
[[nodiscard]] inline hipError_t
launch_dependent(const LaunchConfig& launch, void (*kernel)(KernelArgs...), CallArgs&&... args) {
    if constexpr (detail::chained_pack<KernelArgs...>::value) {
        static_assert(sizeof...(CallArgs) + 1 == sizeof...(KernelArgs), "the chain token is the last kernel parameter");
        bool any_order = false;
        const ChainToken token = chain::acquire(
            launch.stream, launch.grid.x * launch.grid.y * launch.grid.z, any_order, reinterpret_cast<const void*>(kernel));
        return detail::launch_chained(launch, kernel, any_order, token,
                                      std::make_index_sequence<sizeof...(CallArgs)>{}, std::forward<CallArgs>(args)...);
    } else {
        // Not a link: stream order waits for the producer, and the next link waits for this kernel.
        chain::begin(launch.stream);
        kernel<<<launch.grid, launch.block, launch.dynamic_smem_bytes, launch.stream>>>(
            static_cast<KernelArgs>(std::forward<CallArgs>(args))...);
        return hipGetLastError();
    }
}

// The same where the current device supports it, an ordinary launch elsewhere: for kernels that every card runs.
template <class... KernelArgs, class... CallArgs>
[[nodiscard]] inline hipError_t launch_overlapped(const LaunchConfig& launch, void (*kernel)(KernelArgs...), CallArgs&&... args) {
    int device = 0, major = 0;
    auto status = hipGetDevice(&device);
    if (status == hipSuccess) status = hipDeviceGetAttribute(&major, hipDeviceAttributeComputeCapabilityMajor, device);
    if (status != hipSuccess) return status;
    if (supported(major * 10)) return launch_dependent(launch, kernel, std::forward<CallArgs>(args)...);
    kernel<<<launch.grid, launch.block, launch.dynamic_smem_bytes, launch.stream>>>(std::forward<CallArgs>(args)...);
    return hipGetLastError();
}

// Every producer CTA must call this at least once or exit. This enables dependent scheduling but
// does not make producer writes visible to the consumer.
__device__ __forceinline__ void trigger_dependents() {

}

// Call on every consumer control path before its first access to producer-dependent data.
__device__ __forceinline__ void wait_for_dependencies() {

}

// ---- device side of the chain ----

// Spins: ~1 us a turn, so about a second.
inline constexpr unsigned kChainSpinLimit = 1u << 20;

namespace detail {

__device__ __forceinline__ unsigned chain_queue_size() {
    return ((const unsigned*)__builtin_amdgcn_queue_ptr())[6];
}

// The thread that speaks for its CTA (blocks may be two- or three-dimensional).
__device__ __forceinline__ bool chain_leader() {
    return (threadIdx.x | threadIdx.y | threadIdx.z) == 0;
}

// The packet slot of the running dispatch: the queue's size is a power of two.
__device__ __forceinline__ unsigned chain_queue_slot() {
    // hsa_queue_t: type, features, base_address (8 bytes), doorbell_signal (8), size (4), reserved (4), id (8).
    const auto* queue = (const unsigned long long*)__builtin_amdgcn_queue_ptr();
    const unsigned long long base = queue[1];
    return unsigned(((unsigned long long)__builtin_amdgcn_dispatch_ptr() - base) >> 6) & (chain_queue_size() - 1);
}

} // namespace detail

// Blocks every thread of the CTA until the link `level + 1` places back, and every link before it, has
// finished and its writes are visible. Called by all threads of the CTA, uniformly. Level 0 is the
// immediate predecessor: the wait of an ordinary consumer. A higher level releases earlier, for a
// consumer that needs only what an older link produced (the routes, for the down projection) and
// reads its weights while the links in between run.
__device__ __forceinline__ void chain_wait(const ChainToken& token, int level = 0) {
    if (!token.control) return;
    if (detail::chain_leader()) {
        const unsigned long long target = token.target[level];
        unsigned spins = 0;
        // Timeline mode: the first and the last CTA of the grid (blocks dispatch in order) stamp the clock; the spread
        // between them is how long the grid took to become resident.
        const unsigned blocks = gridDim.x * gridDim.y * gridDim.z;
        const unsigned linear = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
        const bool first_cta = linear == 0, last_cta = linear + 1 == blocks;
        const bool timer = (token.flags & kChainTime) && (first_cta || last_cta);
        ChainControl::Times* const times = timer ? &token.control->times[token.sequence & 255] : nullptr;
        if (timer) {
            const unsigned long long now = wall_clock64();
            if (first_cta && times->sequence != token.sequence + 1) {
                times->sequence = token.sequence + 1;
                times->enter = now;
            }
            if (last_cta && times->sequence_last != token.sequence + 1) {
                times->sequence_last = token.sequence + 1;
                times->enter_last = now;
            }
        }
        while (__hip_atomic_load(&token.control->done, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) {
            __builtin_amdgcn_s_sleep(1);
            if (++spins > kChainSpinLimit) {
                __hip_atomic_fetch_add(&token.control->errors, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                break;
            }
        }
        if (timer) {
            const unsigned long long now = wall_clock64();
            if (first_cta) times->wake = now;
            if (last_cta) times->wake_last = now;
        }
        if ((token.flags & kChainMark) && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0)
            token.control->header[token.sequence & 255] = *(const volatile unsigned*)(unsigned long long)__builtin_amdgcn_dispatch_ptr();
        if (level == 0 && (token.flags & kChainVerify)) {
            // Launched without the barrier: the packet in front of this one must be the last link's.
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            const unsigned previous = (detail::chain_queue_slot() - 1) & (detail::chain_queue_size() - 1);
            if (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 &&
                __hip_atomic_load(&token.control->marker[previous & 63], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != unsigned(token.target[0])) {
                __hip_atomic_fetch_add(&token.control->errors, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                const unsigned at = __hip_atomic_fetch_add(&token.control->log_count, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                if (at < 32) {
                    token.control->log[at][0] = token.sequence;
                    token.control->log[at][1] = unsigned(detail::chain_queue_slot());
                    token.control->log[at][2] = gridDim.x * gridDim.y * gridDim.z;
                    token.control->log[at][3] = blockDim.x * blockDim.y * blockDim.z;
                }
            }
        }
    }
    // Thread 0 has seen the counter: the barrier carries that to the other waves, and each wave then
    // drops what its cache holds of memory a predecessor may have written.
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    // The fence leaves the scalar cache, and the link's packet no longer empties it either (launch_fences.cpp).
    asm volatile("s_dcache_inv\n\ts_wait_kmcnt 0x0" ::: "memory");
    if (token.flags & kChainDelay) {
        for (int i = 0; i < 8; ++i) __builtin_amdgcn_s_sleep(127);
    }
}

// Every CTA of a link calls this once, on every path, after its last write. Called by all threads of
// the CTA, uniformly (the `__global__` wrapper of the kernel, after the body returns).
__device__ __forceinline__ void chain_signal(const ChainToken& token) {
    if (!token.control) return;
    // Each wave waits for its own writes to reach the cache every CTA shares (the release), the barrier
    // collects the waves, and one thread counts the CTA.
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __builtin_amdgcn_s_barrier();
    if (detail::chain_leader()) {
        if (token.flags & kChainTime)
            __hip_atomic_fetch_max(&token.control->times[token.sequence & 255].last, wall_clock64(), __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT);
        if (token.flags & kChainMark)
            __hip_atomic_store(&token.control->marker[detail::chain_queue_slot() & 63], unsigned(token.own), __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_fetch_add(&token.control->done, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}

} // namespace shifter_native::pdl
