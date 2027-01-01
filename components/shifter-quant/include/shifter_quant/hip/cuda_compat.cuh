// CUDA-semantics compatibility layer for the HIP backend (gfx12, wave32).
//
// The HIP tree is a mechanical mirror of the CUDA sources (hipify), so device code keeps
// CUDA's warp-level contracts: 32-lane warps, 32-bit lane masks and the SM86 code path.
// This header is force-included into every HIP translation unit before any other header.
// It provides
//   - warp intrinsics with CUDA's 32-bit masks (HIP's own *_sync builtins require 64-bit
//     masks and are disabled here),
//   - SHIFTER_HIP_CUDA_ARCH, the CUDA architecture whose code path HIP device passes compile
//     (it replaces __CUDA_ARCH__ in the mirrored sources and is undefined in host passes),
//   - small CUDA intrinsics missing from HIP.
// PTX instruction equivalents (mma.sync, ldmatrix, cp.async, ...) live next to their CUDA
// counterparts in shifter_quant/hip/{mma,pipeline,memory}.cuh.
#pragma once

#ifndef HIP_DISABLE_WARP_SYNC_BUILTINS
#define HIP_DISABLE_WARP_SYNC_BUILTINS 1
#endif

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

#include <cstdint>
#include <tuple>
#include <type_traits>
#include <utility>

#if defined(__HIP_DEVICE_COMPILE__)
#if !defined(__GFX12__) && !defined(__gfx1200__) && !defined(__gfx1201__)
#error "The HIP backend targets gfx12 (wave32); other targets need their own review"
#endif
#define SHIFTER_HIP_CUDA_ARCH 860
#endif

// --- BF16 conversions named as in cuda_bf16.h (HIP's conversions round to nearest even) --
__host__ __device__ inline __hip_bfloat16 __float2bfloat16_rn(float value) { return __float2bfloat16(value); }
__host__ __device__ inline __hip_bfloat162 __float2bfloat162_rn(float value) {
    return __hip_bfloat162{__float2bfloat16(value), __float2bfloat16(value)};
}
__host__ __device__ inline __hip_bfloat162 __floats2bfloat162_rn(float lo, float hi) {
    return __hip_bfloat162{__float2bfloat16(lo), __float2bfloat16(hi)};
}

// Tensor-map descriptors only exist on SM90+ CUDA builds. HIP compiles the SM86 path, where
// TMA code is compiled out by SHIFTER_NATIVE_HAS_TMA=0; this opaque type keeps descriptor
// structures that are still declared layout-compatible.
struct alignas(64) CUtensorMap {
    unsigned long long opaque[16];
};

enum CUtensorMapDataType { CU_TENSOR_MAP_DATA_TYPE_UINT8 = 0, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 = 9 };
enum CUtensorMapInterleave { CU_TENSOR_MAP_INTERLEAVE_NONE = 0 };
enum CUtensorMapSwizzle {
    CU_TENSOR_MAP_SWIZZLE_NONE = 0, CU_TENSOR_MAP_SWIZZLE_32B, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_SWIZZLE_128B
};
enum CUtensorMapL2promotion {
    CU_TENSOR_MAP_L2_PROMOTION_NONE = 0, CU_TENSOR_MAP_L2_PROMOTION_L2_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
    CU_TENSOR_MAP_L2_PROMOTION_L2_256B
};
enum CUtensorMapFloatOOBfill { CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE = 0 };
inline hipError_t cuTensorMapEncodeTiled(CUtensorMap*, CUtensorMapDataType, unsigned, void*, const std::uint64_t*,
                                         const std::uint64_t*, const std::uint32_t*, const std::uint32_t*,
                                         CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion,
                                         CUtensorMapFloatOOBfill) {
    return hipErrorNotSupported;
}

// cudaLaunchKernelEx with the cooperative attribute: HIP launches cooperative grids through
// hipLaunchCooperativeKernel with an argument-pointer array.
template <class... KernelArgs, class... CallArgs>
inline hipError_t shifter_launch_cooperative(const hipLaunchConfig_t* config, void (*kernel)(KernelArgs...),
                                             CallArgs&&... args) {
    std::tuple<std::decay_t<KernelArgs>...> values(static_cast<std::decay_t<KernelArgs>>(std::forward<CallArgs>(args))...);
    void* pointers[sizeof...(KernelArgs) > 0 ? sizeof...(KernelArgs) : 1];
    std::apply([&](auto&... value) { std::size_t i = 0; ((pointers[i++] = static_cast<void*>(&value)), ...); }, values);
    return hipLaunchCooperativeKernel(reinterpret_cast<const void*>(kernel), config->gridDim, config->blockDim,
                                      pointers, static_cast<unsigned>(config->dynamicSmemBytes), config->stream);
}

// Per-kernel register caps (__maxnreg__) have no HIP equivalent; __launch_bounds__ still applies.
#ifndef __maxnreg__
#define __maxnreg__(registers)
#endif
#define cudaEventWaitExternal 0

#ifndef __grid_constant__
#define __grid_constant__
#endif

namespace shifter_hip_compat {

template <class T>
__device__ __forceinline__ T shuffle_by_index(T value, int source) {
    static_assert(sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 8, "shuffle of unsupported size");
    if constexpr (sizeof(T) == 4) {
        int bits = __builtin_bit_cast(int, value);
        return __builtin_bit_cast(T, __builtin_amdgcn_ds_bpermute(source << 2, bits));
    } else if constexpr (sizeof(T) == 2) {
        unsigned short half = __builtin_bit_cast(unsigned short, value);
        int out = __builtin_amdgcn_ds_bpermute(source << 2, static_cast<int>(half));
        return __builtin_bit_cast(T, static_cast<unsigned short>(out));
    } else {
        unsigned long long bits = __builtin_bit_cast(unsigned long long, value);
        int lo = __builtin_amdgcn_ds_bpermute(source << 2, static_cast<int>(bits));
        int hi = __builtin_amdgcn_ds_bpermute(source << 2, static_cast<int>(bits >> 32));
        return __builtin_bit_cast(T, (static_cast<unsigned long long>(static_cast<unsigned>(hi)) << 32) |
                                         static_cast<unsigned>(lo));
    }
}

__device__ __forceinline__ int lane_id() { return static_cast<int>(__lane_id()); }

} // namespace shifter_hip_compat

// --- Warp intrinsics with CUDA semantics (32 lanes, 32-bit masks) -----------------------
// Lanes of a wave execute in lockstep and every mirrored call site passes a mask covering
// the participating lanes, so the mask only restricts ballot results.

template <class T>
__device__ __forceinline__ T __shfl_sync(unsigned, T value, int source, int width = 32) {
    const int lane = shifter_hip_compat::lane_id();
    const int base = lane & ~(width - 1);
    return shifter_hip_compat::shuffle_by_index(value, base + (source & (width - 1)));
}

template <class T>
__device__ __forceinline__ T __shfl_xor_sync(unsigned, T value, int mask, int width = 32) {
    const int lane = shifter_hip_compat::lane_id();
    int source = lane ^ mask;
    source = source < ((lane & ~(width - 1)) + width) ? source : lane;
    return shifter_hip_compat::shuffle_by_index(value, source);
}

template <class T>
__device__ __forceinline__ T __shfl_down_sync(unsigned, T value, unsigned delta, int width = 32) {
    const int lane = shifter_hip_compat::lane_id();
    const int source = lane + static_cast<int>(delta);
    const int limit  = (lane & ~(width - 1)) + width;
    return shifter_hip_compat::shuffle_by_index(value, source < limit ? source : lane);
}

template <class T>
__device__ __forceinline__ T __shfl_up_sync(unsigned, T value, unsigned delta, int width = 32) {
    const int lane = shifter_hip_compat::lane_id();
    const int source = lane - static_cast<int>(delta);
    const int base   = lane & ~(width - 1);
    return shifter_hip_compat::shuffle_by_index(value, source >= base ? source : lane);
}

__device__ __forceinline__ unsigned __ballot_sync(unsigned mask, int predicate) {
    return static_cast<unsigned>(__builtin_amdgcn_ballot_w32(predicate != 0)) & mask;
}
__device__ __forceinline__ int __any_sync(unsigned mask, int predicate) {
    return __ballot_sync(mask, predicate) != 0;
}
__device__ __forceinline__ int __all_sync(unsigned mask, int predicate) {
    return __ballot_sync(mask, predicate) == (mask & static_cast<unsigned>(__builtin_amdgcn_ballot_w32(true)));
}
__device__ __forceinline__ unsigned __activemask() {
    return static_cast<unsigned>(__builtin_amdgcn_ballot_w32(true));
}
__device__ __forceinline__ void __syncwarp(unsigned = 0xffffffffu) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}

template <class T>
__device__ __forceinline__ unsigned __match_any_sync(unsigned mask, T value) {
    unsigned result = 0;
    for (int lane = 0; lane < 32; ++lane) {
        const T other = shifter_hip_compat::shuffle_by_index(value, lane);
        result |= (other == value ? 1u : 0u) << lane;
    }
    return result & mask;
}

#define SHIFTER_HIP_WARP_REDUCE(name, op)                                                  \
    template <class T>                                                                     \
    __device__ __forceinline__ T name(unsigned, T value) {                                 \
        for (int offset = 16; offset > 0; offset >>= 1) {                                  \
            const T other = __shfl_xor_sync(0xffffffffu, value, offset);                   \
            value = op;                                                                    \
        }                                                                                  \
        return value;                                                                      \
    }
SHIFTER_HIP_WARP_REDUCE(__reduce_add_sync, value + other)
SHIFTER_HIP_WARP_REDUCE(__reduce_min_sync, other < value ? other : value)
SHIFTER_HIP_WARP_REDUCE(__reduce_max_sync, other > value ? other : value)
SHIFTER_HIP_WARP_REDUCE(__reduce_or_sync, value | other)
SHIFTER_HIP_WARP_REDUCE(__reduce_and_sync, value & other)
SHIFTER_HIP_WARP_REDUCE(__reduce_xor_sync, value ^ other)
#undef SHIFTER_HIP_WARP_REDUCE

// --- Missing CUDA intrinsics ------------------------------------------------------------

// bar.sync <id>, <threads>: gfx12 has only the work-group barrier. Kernels whose named
// barriers cover the whole work-group are equivalent; warp-specialized subsets (SM90
// producer/consumer schedules) are not part of the SM86 path and trap if reached.
__device__ __forceinline__ void shifter_named_barrier(unsigned, unsigned threads) {
    if (threads != blockDim.x * blockDim.y * blockDim.z) __builtin_trap();
    __syncthreads();
}

// prmt.b32 d, a, 0, 0xba98: replicate each byte's sign bit across the byte.
__device__ __forceinline__ unsigned shifter_byte_signs(unsigned x) {
    return ((x >> 7) & 0x01010101u) * 0xffu;
}

__device__ __forceinline__ int __dp4a(int a, int b, int c) {
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}
__device__ __forceinline__ unsigned __dp4a(unsigned a, unsigned b, unsigned c) {
    return static_cast<unsigned>(__builtin_amdgcn_sudot4(false, static_cast<int>(a), false,
                                                         static_cast<int>(b), static_cast<int>(c), false));
}

// Programmatic dependent launch does not exist on HIP: kernels in a stream run in order, so
// the trigger and the dependency wait are no-ops.
__device__ __forceinline__ void cudaTriggerProgrammaticLaunchCompletion() {}
__device__ __forceinline__ void cudaGridDependencySynchronize() {}

// SIMD-in-a-word video intrinsics (wrapping per-byte / per-halfword arithmetic).
__device__ __forceinline__ unsigned __vadd4(unsigned a, unsigned b) {
    return ((a & 0x7f7f7f7fu) + (b & 0x7f7f7f7fu)) ^ ((a ^ b) & 0x80808080u);
}
__device__ __forceinline__ unsigned __vsub4(unsigned a, unsigned b) {
    return ((a | 0x80808080u) - (b & 0x7f7f7f7fu)) ^ ((a ^ ~b) & 0x80808080u);
}
__device__ __forceinline__ unsigned __vadd2(unsigned a, unsigned b) {
    return ((a & 0x7fff7fffu) + (b & 0x7fff7fffu)) ^ ((a ^ b) & 0x80008000u);
}
__device__ __forceinline__ unsigned __vsub2(unsigned a, unsigned b) {
    return ((a | 0x80008000u) - (b & 0x7fff7fffu)) ^ ((a ^ ~b) & 0x80008000u);
}
__device__ __forceinline__ unsigned __vmaxu4(unsigned a, unsigned b) {
    unsigned result = 0;
#pragma unroll
    for (int i = 0; i < 32; i += 8) {
        const unsigned x = (a >> i) & 0xffu, y = (b >> i) & 0xffu;
        result |= (x > y ? x : y) << i;
    }
    return result;
}

__device__ __forceinline__ void __nanosleep(unsigned ns) {
    // s_sleep counts units of 64 clocks (about 27 ns at 2.35 GHz).
    if (ns > 1000) __builtin_amdgcn_s_sleep(127);
    else __builtin_amdgcn_s_sleep(1);
}

namespace shifter_hip_compat {
template <std::size_t Bytes> struct native_bits;
template <> struct native_bits<4> { using type = unsigned; };
template <> struct native_bits<8> { using type = unsigned __attribute__((ext_vector_type(2))); };
template <> struct native_bits<16> { using type = unsigned __attribute__((ext_vector_type(4))); };
} // namespace shifter_hip_compat

// Streaming (evict-first) accesses map to nontemporal loads and stores.
template <class T>
__device__ __forceinline__ void __stcs(T* address, T value) {
    if constexpr (sizeof(T) == 4 || sizeof(T) == 8 || sizeof(T) == 16) {
        using bits = typename shifter_hip_compat::native_bits<sizeof(T)>::type;
        __builtin_nontemporal_store(__builtin_bit_cast(bits, value), reinterpret_cast<bits*>(address));
    } else {
        *address = value;
    }
}
template <class T>
__device__ __forceinline__ T shifter_streaming_load(const T* address);
template <class T>
__device__ __forceinline__ T __ldcs(const T* address) { return shifter_streaming_load(address); }
template <class T>
__device__ __forceinline__ T __ldcg(const T* address) { return *address; }
template <class T>
__device__ __forceinline__ T shifter_streaming_load(const T* address) {
    if constexpr (sizeof(T) == 4 || sizeof(T) == 8 || sizeof(T) == 16) {
        using bits = typename shifter_hip_compat::native_bits<sizeof(T)>::type;
        return __builtin_bit_cast(T, __builtin_nontemporal_load(reinterpret_cast<const bits*>(address)));
    } else {
        return *address;
    }
}

__device__ __forceinline__ std::size_t __cvta_generic_to_shared(const void* pointer) {
    return static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(
        (__attribute__((address_space(3))) const char*)(pointer)));
}

namespace shifter_hip_compat {
// Generic pointer to the LDS location with the given 32-bit shared address.
template <class T = void>
__device__ __forceinline__ T* shared_pointer(unsigned address) {
    auto* local = (__attribute__((address_space(3))) char*)(static_cast<std::uintptr_t>(address));
    return reinterpret_cast<T*>((char*)local);
}
template <class T>
__device__ __forceinline__ T shared_load(unsigned address) {
    return *reinterpret_cast<const __attribute__((address_space(3))) T*>(
        (__attribute__((address_space(3))) const char*)(static_cast<std::uintptr_t>(address)));
}
} // namespace shifter_hip_compat

// --- Replacements for inline PTX in mirrored kernels (tools/hip/port_ptx.py) -------------
namespace shifter_hip_compat {

// cp.async.{ca,cg}.shared.global [shared], [global], bytes, valid: synchronous copy with
// zero fill of the bytes past `valid`.
__device__ __forceinline__ void cp_async(unsigned shared_address, const void* global, int bytes, int valid) {
    char* destination = shared_pointer<char>(shared_address);
    const char* source = static_cast<const char*>(global);
    if (valid >= bytes) {
        if (bytes == 16) *reinterpret_cast<uint4*>(destination) = *reinterpret_cast<const uint4*>(source);
        else if (bytes == 8) *reinterpret_cast<uint2*>(destination) = *reinterpret_cast<const uint2*>(source);
        else *reinterpret_cast<unsigned*>(destination) = *reinterpret_cast<const unsigned*>(source);
        return;
    }
    for (int i = 0; i < bytes; ++i) destination[i] = i < valid ? source[i] : 0;
}

template <class V>
__device__ __forceinline__ V load(const void* address, bool streaming) {
    return streaming ? shifter_streaming_load(static_cast<const V*>(address)) : *static_cast<const V*>(address);
}

// cvt.rn.bf16x2.f32 d, hi, lo
__device__ __forceinline__ unsigned cvt_rn_bf16x2(float hi, float lo) {
    auto round = [](unsigned bits) -> unsigned {
        if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fffu;
        return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
    };
    return round(__float_as_uint(lo)) | (round(__float_as_uint(hi)) << 16);
}

// prmt.b32 d, a, b, c in the default mode (selector bit 3 replicates the selected byte's sign).
__device__ __forceinline__ unsigned prmt(unsigned a, unsigned b, unsigned c) {
    const unsigned long long bytes = (static_cast<unsigned long long>(b) << 32) | a;
    unsigned result = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned selector = (c >> (4 * i)) & 15u;
        unsigned byte = static_cast<unsigned>(bytes >> (8 * (selector & 7u))) & 0xffu;
        if (selector & 8u) byte = (byte & 0x80u) ? 0xffu : 0u;
        result |= byte << (8 * i);
    }
    return result;
}

// mbarrier objects (64-bit, in LDS) without transaction counts: word 0 holds the arrivals
// still pending in the current phase, word 1 the expected count (bits 31..1) and the phase
// parity (bit 0). The last arrival resets the count and flips the parity with release
// ordering; waiters observe the flip with acquire ordering.
__device__ __forceinline__ void mbarrier_init(unsigned address, unsigned count) {
    unsigned* words = shared_pointer<unsigned>(address);
    words[0] = count;
    words[1] = count << 1;
}

__device__ __forceinline__ void mbarrier_arrive(unsigned address) {
    unsigned* words = shared_pointer<unsigned>(address);
    const unsigned previous =
        __hip_atomic_fetch_add(&words[0], 0xffffffffu, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_WORKGROUP);
    if (previous == 1) {
        const unsigned config = __hip_atomic_load(&words[1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
        __hip_atomic_store(&words[0], config >> 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
        __hip_atomic_fetch_xor(&words[1], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_WORKGROUP);
    }
}

__device__ __forceinline__ bool mbarrier_test_wait(unsigned address, unsigned parity) {
    unsigned* words = shared_pointer<unsigned>(address);
    return (__hip_atomic_load(&words[1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_WORKGROUP) & 1u) != (parity & 1u);
}

__device__ __forceinline__ void mbarrier_wait(unsigned address, unsigned parity) {
    while (!mbarrier_test_wait(address, parity)) __builtin_amdgcn_s_sleep(1);
}

} // namespace shifter_hip_compat

// Kernels mirrored from the SM86 path may request up to 99 KiB of dynamic LDS; gfx12 work-groups
// address 64 KiB. Name the size in the failure instead of returning a bare invalid-value error.
#ifndef __HIP_DEVICE_COMPILE__
#include <cstdio>
inline hipError_t shifter_hip_func_set_attribute(const void* kernel, hipFuncAttribute attribute, int value) {
    if (attribute == hipFuncAttributeMaxDynamicSharedMemorySize && value > 64 * 1024) {
        std::fprintf(stderr, "shifter HIP: a kernel requests %d bytes of dynamic LDS; gfx12 allows 65536\n", value);
        return hipErrorInvalidValue;
    }
    return (hipFuncSetAttribute)(kernel, attribute, value);
}
#define hipFuncSetAttribute(kernel, attribute, value) shifter_hip_func_set_attribute(kernel, attribute, value)
#endif
