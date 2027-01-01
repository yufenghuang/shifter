#pragma once

#include "shifter/kernels/sycl/common/dependency.h"
#include "shifter/kernels/sycl/common/bf16.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <sycl/sycl.hpp>

namespace shifter_native::ops::sycl_backend {

inline void protected_hadamard_256(float (&values)[8], sycl::sub_group subgroup, int lane) {
    for (int stride = 1; stride <= 16; stride *= 2)
        for (int i = 0; i < 8; ++i) {
            const float peer = sycl::permute_group_by_xor(subgroup, values[i], stride);
            values[i] = (lane & stride) ? peer - values[i] : values[i] + peer;
        }
    for (int span = 1; span < 8; span *= 2)
        for (int base = 0; base < 8; base += 2 * span)
            for (int j = 0; j < span; ++j) {
                const float lo = values[base + j], hi = values[base + j + span];
                values[base + j] = lo + hi; values[base + j + span] = lo - hi;
            }
    for (auto& value : values) value *= 0x1p-4f;
}

// Contiguous [position, head, 256] codes and [position, head] FP16 scales.
// Each stored vector uses the HIP protected-KV H256 basis and the reciprocal
// of the represented FP16 scale for quantization.
struct ProtectedVectorKv {
    std::int8_t* key;
    std::int8_t* value;
    sycl::half* key_scale;
    sycl::half* value_scale;
    int capacity;
    // Optional second copy of the key codes for the sparse prefill attention: [position / 2][head][8 chunks of 32 channels]
    // [position & 1][32 channels]. The two positions of a pair share every 64-byte line of a chunk, so one gather message over
    // the 16 positions of a tile touches 8 lines instead of 16 half lines.
    std::int8_t* key_pair = nullptr;
    // Optional: the owner's cache rows, [position * heads + head][key 256 | value 256 | key scale 2 | value scale 2], in place of `key`
    // and `value` (both null then). The codes are written where they stay, so a prompt needs no second cache; the scales keep their
    // dense planes, which the readers gather from.
    static constexpr std::size_t owner_row = 516;
    std::int8_t* rows = nullptr;

    std::int8_t* key_row(std::size_t row) const { return rows ? rows + row * owner_row : key + row * 256; }
    std::int8_t* value_row(std::size_t row) const { return rows ? rows + row * owner_row + 256 : value + row * 256; }
    bool complete() const { return ((key && value) || rows) && key_scale && value_scale; }
};

inline void encode_protected_kv_row(const std::uint16_t* key, const std::uint16_t* value,
    int heads, int frontier, ProtectedVectorKv cache, std::size_t row, int lane, sycl::sub_group sg) {
    constexpr int lanes = 32, columns = 8, width = 256;
    float k[columns], v[columns];
    for (int i = 0; i < columns; ++i) {
        k[i] = bf16_value(key[row * width + lane + lanes * i]);
        v[i] = bf16_value(value[row * width + lane + lanes * i]);
    }
    protected_hadamard_256(k, sg, lane);
    protected_hadamard_256(v, sg, lane);
    float kmax = 0.0f, vmax = 0.0f;
    for (int i = 0; i < columns; ++i) {
        kmax = sycl::fmax(kmax, sycl::fabs(k[i]));
        vmax = sycl::fmax(vmax, sycl::fabs(v[i]));
    }
    kmax = sycl::reduce_over_group(sg, kmax, sycl::maximum<float>());
    vmax = sycl::reduce_over_group(sg, vmax, sycl::maximum<float>());
    const sycl::half ks(kmax > 0.0f ? kmax / 127.0f : 0.0f);
    const sycl::half vs(vmax > 0.0f ? vmax / 127.0f : 0.0f);
    const float ki = float(ks) > 0.0f ? 1.0f / float(ks) : 0.0f;
    const float vi = float(vs) > 0.0f ? 1.0f / float(vs) : 0.0f;
    const auto dst_row = (std::size_t(frontier) * heads) + row;
    const auto position = dst_row / heads, head = dst_row % heads;
    const auto pair_dst = ((position >> 1) * heads + head) * 512 + (position & 1) * 32;
    auto* const key_codes = cache.key_row(dst_row);
    auto* const value_codes = cache.value_row(dst_row);
    for (int i = 0; i < columns; ++i) {
        const auto dst = lane + lanes * i;
        const auto code = std::int8_t(sycl::clamp(sycl::rint(k[i] * ki), -127.0f, 127.0f));
        key_codes[dst] = code;
        if (cache.key_pair) cache.key_pair[pair_dst + 64 * i + lane] = code;
        value_codes[dst] = std::int8_t(sycl::clamp(sycl::rint(v[i] * vi), -127.0f, 127.0f));
    }
    if (!lane) { cache.key_scale[dst_row] = ks; cache.value_scale[dst_row] = vs; }
}

inline sycl::event append_protected_vector_kv(sycl::queue& queue, const std::uint16_t* key,
    const std::uint16_t* value, int tokens, int heads, int frontier, ProtectedVectorKv cache,
    const sycl::event& dependency = {}) {
    if (!key || !value || !cache.complete() ||
        tokens <= 0 || heads <= 0 || frontier < 0 || cache.capacity < tokens || frontier > cache.capacity - tokens)
        throw std::invalid_argument("Invalid protected vector KV append");
    const auto sizes = queue.get_device().get_info<sycl::info::device::sub_group_sizes>();
    if (std::find(sizes.begin(), sizes.end(), std::size_t{32}) == sizes.end())
        throw std::invalid_argument("Protected vector KV requires 32-lane subgroups");
    constexpr int lanes = 32;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{{std::size_t(tokens) * heads * lanes}, {lanes}},
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
            const auto row = item.get_group_linear_id();
            const int lane = item.get_local_linear_id();
            const auto sg = item.get_sub_group();
            encode_protected_kv_row(key, value, heads, frontier, cache, row, lane, sg);
        });
    });
}

inline void encode_protected_query_row(const std::uint16_t* input, std::int8_t* codes, float* scales,
    int* peak_indices, float* residuals, std::size_t row, int lane, sycl::sub_group subgroup) {
    constexpr int lanes = 32, columns = 8, width = 256;
    float values[columns];
    for (int i = 0; i < columns; ++i)
        values[i] = bf16_value(input[row * width + lane + lanes * i]);
    protected_hadamard_256(values, subgroup, lane);
    int slot = 0;
    for (int i = 1; i < columns; ++i)
        if (sycl::fabs(values[i]) > sycl::fabs(values[slot])) slot = i;
    const float local_max = sycl::fabs(values[slot]);
    const float maximum = sycl::reduce_over_group(subgroup, local_max, sycl::maximum<float>());
    const int owner = sycl::reduce_over_group(subgroup, local_max == maximum ? lane : lanes,
                                               sycl::minimum<int>());
    const int owner_slot = sycl::select_from_group(subgroup, slot, owner);
    const float peak = sycl::select_from_group(subgroup, values[owner_slot], owner);
    float remaining = 0.0f;
    for (int i = 0; i < columns; ++i)
        if (lane != owner || i != owner_slot) remaining = sycl::fmax(remaining, sycl::fabs(values[i]));
    remaining = sycl::reduce_over_group(subgroup, remaining, sycl::maximum<float>());
    const float scale = remaining > 0.0f ? remaining / 127.0f : 0.0f;
    const float inverse = scale > 0.0f ? 1.0f / scale : 0.0f;
    for (int i = 0; i < columns; ++i) {
        const auto code = sycl::clamp(sycl::rint(values[i] * inverse), -127.0f, 127.0f);
        codes[row * width + lane + lanes * i] = std::int8_t(code);
    }
    if (!lane) {
        const auto peak_code = sycl::clamp(sycl::rint(peak * inverse), -127.0f, 127.0f);
        scales[row] = scale;
        peak_indices[row] = owner + lanes * owner_slot;
        residuals[row] = peak - peak_code * scale;
    }
}

// Quantize H256 queries with the HIP protected-query peak correction.
// Outputs are [row, 256] codes and one scale, peak index, and residual per row.
inline sycl::event prepare_protected_vector_query(sycl::queue& queue, const std::uint16_t* input, int rows,
    std::int8_t* codes, float* scales, int* peak_indices, float* residuals, const sycl::event& dependency = {}) {
    if (!input || !codes || !scales || !peak_indices || !residuals || rows <= 0)
        throw std::invalid_argument("Invalid protected vector query");
    const auto sizes = queue.get_device().get_info<sycl::info::device::sub_group_sizes>();
    if (std::find(sizes.begin(), sizes.end(), std::size_t{32}) == sizes.end())
        throw std::invalid_argument("Protected vector query requires 32-lane subgroups");
    constexpr int lanes = 32;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{{std::size_t(rows) * lanes}, {lanes}},
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
            const auto row = item.get_group_linear_id();
            const int lane = item.get_local_linear_id();
            const auto subgroup = item.get_sub_group();
            encode_protected_query_row(input, codes, scales, peak_indices, residuals, row, lane, subgroup);
        });
    });
}

// Combine short-window query preparation and KV append in one dispatch.
inline sycl::event prepare_protected_query_and_kv(sycl::queue& queue, const std::uint16_t* query,
    const std::uint16_t* key, const std::uint16_t* value, int tokens, int query_heads, int kv_heads,
    int frontier, ProtectedVectorKv cache, std::int8_t* codes, float* scales, int* peaks, float* residuals,
    const sycl::event& dependency = {}) {
    if (!query || !key || !value || !cache.complete() ||
        !codes || !scales || !peaks || !residuals || tokens <= 0 || query_heads <= 0 || kv_heads <= 0 ||
        frontier < 0 || cache.capacity < tokens || frontier > cache.capacity - tokens)
        throw std::invalid_argument("Invalid combined protected attention inputs");
    const auto sizes = queue.get_device().get_info<sycl::info::device::sub_group_sizes>();
    if (std::find(sizes.begin(), sizes.end(), std::size_t{32}) == sizes.end())
        throw std::invalid_argument("Protected attention requires 32-lane subgroups");
    constexpr int lanes = 32;
    const auto query_rows = std::size_t(tokens) * query_heads, kv_rows = std::size_t(tokens) * kv_heads;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{{(query_rows + kv_rows) * lanes}, {lanes}},
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
            const auto row = item.get_group_linear_id();
            const int lane = item.get_local_linear_id();
            const auto subgroup = item.get_sub_group();
            if (row < query_rows)
                encode_protected_query_row(query, codes, scales, peaks, residuals, row, lane, subgroup);
            else
                encode_protected_kv_row(key, value, kv_heads, frontier, cache, row - query_rows, lane, subgroup);
        });
    });
}

}  // namespace shifter_native::ops::sycl_backend
