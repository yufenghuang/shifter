#pragma once

#include "shifter/kernels/cuda/common/cuda/reduce.cuh"
#include "shifter/kernels/cuda/common/cuda/memory.cuh"
#include "shifter/kernels/cuda/linear_attention/gated_delta_net/kernels/transition.cuh"
#include "shifter/recipes/types/cuda/native/core/pdl.cuh"
#include "shifter/recipes/types/cuda/native/core/platform.h"
#include "shifter/recipes/types/cuda/native/core/window_tree_rows.h"

namespace shifter_native::ops::detail::gated_delta_net {
struct RecordEffects {
    template <class Access>
    __device__ __forceinline__ static void observe_key(const Access& access,
                                                       const RecurrentCoordinates& coord,
                                                       std::int32_t token, const RawQkLane& key) {
        access.store_key(coord, token, key);
    }

    template <class Access>
    __device__ __forceinline__ static void
    observe_value_gate(const Access& access, const RecurrentCoordinates& coord, std::int32_t token,
                       const RawValueLane& value, const RawGatePair& gate) {
        access.store_value(coord, token, value);
        access.store_gate(coord, token, gate);
    }

    template <bool NormalizeInputs, class Access>
    __device__ __forceinline__ static void
    publish_output(float (&state)[kDvPerWarp][kQkPerLane], const Access& access,
                   const RecurrentCoordinates& coord, std::int32_t token) {
        OutputEffects::publish_output<NormalizeInputs>(state, access, coord, token);
    }
};

template <bool Masked>
struct RecordAccess {
    const __nv_bfloat16* q;
    const __nv_bfloat16* k;
    const __nv_bfloat16* v;
    const float* g;
    const float* beta;
    const float* states;
    const std::int32_t* valid_columns;
    const std::int64_t* initial_offsets;
    __nv_bfloat16* key_record;
    __nv_bfloat16* value_record;
    uint2* gate_record;
    __nv_bfloat16* out;
    HeadMap heads;
    std::int32_t width;
    float scale;

    __device__ __forceinline__ RecurrentCoordinates coordinates() const {
        return make_coordinates(static_cast<std::int32_t>(blockIdx.y), 0,
                                static_cast<std::int32_t>(blockIdx.z), heads);
    }

    __device__ __forceinline__ std::int32_t
    active_columns(const RecurrentCoordinates& coord) const {
        if constexpr (Masked) { return valid_columns[coord.batch]; }
        return width;
    }

    __device__ __forceinline__ std::int64_t column(const RecurrentCoordinates& coord,
                                                   std::int32_t token) const {
        return static_cast<std::int64_t>(coord.batch) * width + token;
    }

    __device__ __forceinline__ const float*
    state_read_base(const RecurrentCoordinates& coord) const {
        return states + initial_offsets[coord.batch] / sizeof(float) +
               static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* key_ptr(const RecurrentCoordinates& coord,
                                                            std::int32_t token) const {
        return k + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* value_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return v + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
    }

    __device__ __forceinline__ RawGatePair load_gate(const RecurrentCoordinates& coord,
                                                     std::int32_t token) const {
        return load_source_gate(g, beta, column(coord, token) * heads.H_v + coord.value_head);
    }

    __device__ __forceinline__ const __nv_bfloat16* query_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return q + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ __nv_bfloat16* output_ptr(const RecurrentCoordinates& coord,
                                                         std::int32_t token) const {
        return out + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
    }

    __device__ __forceinline__ void store_key(const RecurrentCoordinates& coord, std::int32_t token,
                                              const RawQkLane& raw) const {
        store_key_chunk(coord, token, coord.dqk_base, raw);
    }

    __device__ __forceinline__ void store_key_chunk(const RecurrentCoordinates& coord,
                                                    std::int32_t token, int key_column,
                                                    const RawQkLane& raw) const {
        if (coord.state_tile == 0 && coord.warp == 0 &&
            static_cast<int>(coord.value_head) % heads.group_size() == 0) {
            __nv_bfloat16* destination =
                key_record + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
            common::store_vec(destination + key_column, raw.bits);
        }
    }

    __device__ __forceinline__ void store_value(const RecurrentCoordinates& coord,
                                                std::int32_t token, const RawValueLane& raw) const {
        if (coord.lane < kDvPerWarp) {
            store_value_element(coord, token, coord.dv_base + coord.lane, raw.bits);
        }
    }

    __device__ __forceinline__ void store_value_element(const RecurrentCoordinates& coord,
                                                        std::int32_t token, int row,
                                                        __nv_bfloat16 bits) const {
        value_record[(column(coord, token) * heads.H_v + coord.value_head) * kStateDim + row] =
            bits;
    }

    __device__ __forceinline__ void store_gate(const RecurrentCoordinates& coord,
                                               std::int32_t token, const RawGatePair& raw) const {
        if (coord.state_tile == 0 && coord.warp == 0 && coord.lane == 0) {
            gate_record[column(coord, token) * heads.H_v + coord.value_head] = raw.bits;
        }
    }
};

// Share the original FP32 query and key normalization among the state
// warps. Each warp prepares one token before traversing its state rows.
template <bool Masked>
__device__ __forceinline__ void record_four_columns(
    float (&state)[kDvPerWarp][kQkPerLane], const RecordAccess<Masked>& access,
    const RecurrentCoordinates& coord, float (&keys)[4][kStateDim],
    float (&queries)[4][kStateDim]) {
    static_assert(kNumWarps == 4);
    const int column = coord.warp;
    auto key = load_raw_qk_lane(access.key_ptr(coord, column), coord.dqk_base);
    auto query = load_raw_qk_lane(access.query_ptr(coord, column), coord.dqk_base);
    auto publisher = coord;
    publisher.warp = 0;
    access.store_key(publisher, column, key);
    normalize_qk_lane<true>(key.value, coord.lane);
    normalize_qk_lane<true>(query.value, coord.lane);
    store_qk_lane(key.value, keys[column], coord.dqk_base);
    store_qk_lane(query.value, queries[column], coord.dqk_base);
    __syncthreads();

#pragma unroll
    for (int token = 0; token < 4; ++token) {
        const auto gate = access.load_gate(coord, token);
        const auto value =
            load_value_lane(access.value_ptr(coord, token), coord.lane, coord.dv_base);
        RecordEffects::observe_value_gate(access, coord, token, value, gate);
        __align__(16) float norm_key[kQkPerLane], norm_query[kQkPerLane];
        load_qk_lane(norm_key, keys[token], coord.dqk_base);
        load_qk_lane(norm_query, queries[token], coord.dqk_base);
        apply_gdn_transition(state, norm_key, value.value, gate.g, gate.beta);
        readout_normalized_query(state, norm_query, access.output_ptr(coord, token),
                                coord.dv_base, coord.lane, access.scale);
    }
}

template <bool Masked, bool SharedQk = false>
__global__ void __launch_bounds__(common::kWarpSize* kNumWarps, 2)
    recurrent_record_kernel(RecordAccess<Masked> access) {
    const RecurrentCoordinates coord = access.coordinates();
    const std::int32_t valid         = access.active_columns(coord);
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    if (!threadIdx.x && !threadIdx.y) pdl::trigger_dependents();
    // The state at the window's start: written by a commit before this pass, not by the kernel before this one.
    load_state_tile(state, access.state_read_base(coord), coord);
    pdl::wait_for_dependencies();
    if constexpr (SharedQk || !SHIFTER_NATIVE_HAS_PROGRAMMATIC_DEPENDENT_LAUNCH) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
        constexpr unsigned max_batch = 8;
#else
        constexpr unsigned max_batch = 2;
#endif
        if (gridDim.y <= max_batch && access.width == 4 && valid == 4) {
            __shared__ __align__(16) float keys[4][kStateDim];
            __shared__ __align__(16) float queries[4][kStateDim];
            access.width = 4;
            record_four_columns(state, access, coord, keys, queries);
            return;
        }
    }
    if (access.width == 4 && valid == 4 &&
        access.heads.H_qk == 16 && access.heads.H_v == 32) {
        // A full four-column verification has fixed strides and no padded tail.
        // Retain the same transitions, readout and replay records.
        access.width = 4;
        access.heads.H_qk = 16;
        access.heads.H_v = 32;
        run_recurrent_sequence<true, RecordEffects>(state, access, coord, 4);
        return;
    }
    run_recurrent_sequence<true, RecordEffects>(state, access, coord, valid);
    zero_output_suffix(access, coord, valid, access.width);
}

// Windows that are draft trees: a row's state follows its parent's. The rows go in the order of window_tree::Walk with one state at hand; a row with nothing
// behind it is computed beside it, and one more copy waits for the branches to come.
__global__ void __launch_bounds__(common::kWarpSize* kNumWarps, 2)
    recurrent_record_tree_kernel(RecordAccess<false> access, const WindowTreeRows* __restrict__ trees) {
    const RecurrentCoordinates coord = access.coordinates();
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    float kept[kDvPerWarp][kQkPerLane] = {}, before[kDvPerWarp][kQkPerLane];
    if (!threadIdx.x && !threadIdx.y) pdl::trigger_dependents();
    load_state_tile(state, access.state_read_base(coord), coord);
    pdl::wait_for_dependencies();
    const unsigned order = trees[coord.batch].order, save = trees[coord.batch].save, restore = trees[coord.batch].restore;
    const auto copy = [](float (&to)[kDvPerWarp][kQkPerLane], const float (&from)[kDvPerWarp][kQkPerLane]) {
#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r)
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) to[r][c] = from[r][c];
    };
    for (int step = 0; step < access.width; ++step) {
        const unsigned entry = (order >> (4 * step)) & 15u;
        const int token = int(entry & 7u);
        const bool beside = entry & 8u;
        if ((restore >> token) & 1u) copy(state, kept);
        if (beside) copy(before, state);
        RawQkLane key = load_raw_qk_lane(access.key_ptr(coord, token), coord.dqk_base);
        RecordEffects::observe_key(access, coord, token, key);
        normalize_qk_lane<true>(key.value, coord.lane);
        const RawGatePair gate = access.load_gate(coord, token);
        const RawValueLane value = load_value_lane(access.value_ptr(coord, token), coord.lane, coord.dv_base);
        RecordEffects::observe_value_gate(access, coord, token, value, gate);
        apply_gdn_transition(state, key.value, value.value, gate.g, gate.beta);
        RecordEffects::template publish_output<true>(state, access, coord, token);
        if (beside) copy(state, before);
        if ((save >> token) & 1u) copy(kept, state);
    }
}

} // namespace shifter_native::ops::detail::gated_delta_net
