#include "hip/hip_runtime.h"
#pragma once

#include "shifter/recipes/types/hip/native/core/pdl.cuh"
#include "shifter/kernels/hip/common/cuda/reduce.cuh"
#include "shifter/kernels/hip/linear_attention/gated_delta_net/kernels/transition.cuh"

namespace shifter_native::ops::detail::gated_delta_net {
struct DirectAccess {
    const __hip_bfloat16* q;
    const __hip_bfloat16* k;
    const __hip_bfloat16* v;
    const float* g;
    const float* beta;
    const float* state_read;
    float* state_write;
    __hip_bfloat16* out;
    HeadMap heads;
    std::int32_t width;
    float scale;

    __device__ __forceinline__ RecurrentCoordinates coordinates() const {
        return make_coordinates(0, 0, static_cast<std::int32_t>(blockIdx.z), heads);
    }

    __device__ __forceinline__ std::int64_t column(const RecurrentCoordinates& coord,
                                                   std::int32_t token) const {
        (void)coord;
        return token;
    }

    __device__ __forceinline__ const float*
    state_read_base(const RecurrentCoordinates& coord) const {
        return state_read + static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ float* state_write_base(const RecurrentCoordinates& coord) const {
        return state_write + static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ const __hip_bfloat16* key_ptr(const RecurrentCoordinates& coord,
                                                            std::int32_t token) const {
        return k + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ const __hip_bfloat16* value_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return v + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
    }

    __device__ __forceinline__ RawGatePair load_gate(const RecurrentCoordinates& coord,
                                                     std::int32_t token) const {
        return load_source_gate(g, beta, column(coord, token) * heads.H_v + coord.value_head);
    }

    __device__ __forceinline__ const __hip_bfloat16* query_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return q + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ __hip_bfloat16* output_ptr(const RecurrentCoordinates& coord,
                                                         std::int32_t token) const {
        return out + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
    }
};

struct BatchUpdateAccess {
    const __hip_bfloat16* q;
    const __hip_bfloat16* k;
    const __hip_bfloat16* v;
    const float* g;
    const float* beta;
    const float* states_read;
    float* states_write;
    const std::int64_t* source_offsets;
    const std::int64_t* destination_offsets;
    __hip_bfloat16* out;
    HeadMap heads;
    float scale;

    __device__ __forceinline__ RecurrentCoordinates coordinates() const {
        return make_coordinates(static_cast<std::int32_t>(blockIdx.y), 0,
                                static_cast<std::int32_t>(blockIdx.z), heads);
    }

    __device__ __forceinline__ std::int64_t column(const RecurrentCoordinates& coord,
                                                   std::int32_t token) const {
        (void)token;
        return coord.batch;
    }

    __device__ __forceinline__ const float*
    state_read_base(const RecurrentCoordinates& coord) const {
        return states_read + source_offsets[coord.batch] / sizeof(float) +
               static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ float* state_write_base(const RecurrentCoordinates& coord) const {
        return states_write + destination_offsets[coord.batch] / sizeof(float) +
               static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ const __hip_bfloat16* key_ptr(const RecurrentCoordinates& coord,
                                                            std::int32_t token) const {
        return k + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ const __hip_bfloat16* value_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return v + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
    }

    __device__ __forceinline__ RawGatePair load_gate(const RecurrentCoordinates& coord,
                                                     std::int32_t token) const {
        return load_source_gate(g, beta, column(coord, token) * heads.H_v + coord.value_head);
    }

    __device__ __forceinline__ const __hip_bfloat16* query_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return q + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ __hip_bfloat16* output_ptr(const RecurrentCoordinates& coord,
                                                         std::int32_t token) const {
        return out + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
    }
};

// Checkpoint each transition while keeping the live tile in registers.
struct PrefixOutputs : OutputEffects {
    template<bool NormalizeInputs>
    __device__ static void publish_output(float (&state)[kDvPerWarp][kQkPerLane],
                                          const DirectAccess& access,
                                          const RecurrentCoordinates& coord, int token) {
        OutputEffects::publish_output<NormalizeInputs>(state, access, coord, token);
        auto* dest = access.state_write_base(coord) +
                     std::int64_t(token) * access.heads.H_v * kStateDim * kStateDim;
        store_state_tile(state, dest, coord);
    }
};

template <bool NormalizeInputs, bool SavePrefixes = false>
__global__ void __launch_bounds__(common::kWarpSize* kNumWarps, 2)
    recurrent_bf16_direct_kernel(const __hip_bfloat16* __restrict__ q,
                                 const __hip_bfloat16* __restrict__ k,
                                 const __hip_bfloat16* __restrict__ v, const float* __restrict__ g,
                                 const float* __restrict__ beta,
                                 const float* __restrict__ state_read,
                                 float* __restrict__ state_write, __hip_bfloat16* __restrict__ out,
                                 std::int32_t width, HeadMap heads, float scale,
                                 pdl::ChainToken chain) {
    const DirectAccess access{q, k, v, g, beta, state_read, state_write, out, heads, width, scale};
    const RecurrentCoordinates coord = access.coordinates();
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    // A link of a chain. The state is the one the last window left (a copy or reset that changes it
    // is not a link: it ends the chain, so this launch has waited for it); the window's own
    // inputs come from the links before this one. Read the state, then wait.
    load_state_tile(state, access.state_read_base(coord), coord);
    pdl::chain_wait(chain);
    if constexpr (SavePrefixes) {
        run_recurrent_sequence<NormalizeInputs, PrefixOutputs>(state, access, coord, width);
    } else {
        run_recurrent_sequence<NormalizeInputs, OutputEffects>(state, access, coord, width);
        store_state_tile(state, access.state_write_base(coord), coord);
    }
    pdl::chain_signal(chain);
}

template <bool NormalizeInputs>
__global__ void __launch_bounds__(common::kWarpSize* kNumWarps, 2)
    recurrent_batch_update_kernel(BatchUpdateAccess access) {
    const RecurrentCoordinates coord = access.coordinates();
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, access.state_read_base(coord), coord);
    run_recurrent_sequence<NormalizeInputs, OutputEffects>(state, access, coord, 1);
    store_state_tile(state, access.state_write_base(coord), coord);
}

} // namespace shifter_native::ops::detail::gated_delta_net
