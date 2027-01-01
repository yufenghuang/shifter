#include "shifter/regions/shared/cuda/gdn_input/projected_conv.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/pdl.cuh"
#include "shifter/recipes/types/cuda/native/core/platform.h"
#include "shifter/regions/shared/cuda/gdn_input/kernels/conv.cuh"
#include <cuda_bf16.h>
#include <cstdint>
#include <stdexcept>

namespace shifter_native::ops::detail {
namespace {

template <int Channels, int QueryRows, int KeyRows, int ValueRows, int StaticWidth, class Publish>
__global__ void gdn_projected_conv_kernel(
    const __nv_bfloat16* __restrict__ projected, const __nv_bfloat16* __restrict__ conv_weight,
    const __nv_bfloat16* state_read, const std::int32_t* __restrict__ valid_columns,
    const std::int64_t* __restrict__ source_offsets, __nv_bfloat16* __restrict__ query,
    __nv_bfloat16* __restrict__ key, __nv_bfloat16* __restrict__ value, std::int32_t width,
    Publish publish, int channels, int query_rows, int key_rows, int value_rows) {
    static_assert(Channels == QueryRows + KeyRows + ValueRows);
    if constexpr (Channels != 0) {
        channels = Channels;
        query_rows = QueryRows;
        key_rows = KeyRows;
        value_rows = ValueRows;
    }
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (!threadIdx.x) pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    if (row >= channels) { return; }
    const std::int32_t batch = static_cast<std::int32_t>(blockIdx.y);
    if constexpr (StaticWidth != 0) { width = StaticWidth; }

    std::int32_t valid              = valid_columns == nullptr ? width : valid_columns[batch];
    valid                           = valid < 0 ? 0 : (valid > width ? width : valid);
    const std::int64_t initial_base = source_offsets[batch] / 2;
    float s0                        = __bfloat162float(state_read[initial_base + row]);
    float s1                        = __bfloat162float(state_read[initial_base + channels + row]);
    float s2       = __bfloat162float(state_read[initial_base + 2LL * channels + row]);
    const float w0 = __bfloat162float(conv_weight[row]);
    const float w1 = __bfloat162float(conv_weight[channels + row]);
    const float w2 = __bfloat162float(conv_weight[2LL * channels + row]);
    const float w3 = __bfloat162float(conv_weight[3LL * channels + row]);

    for (std::int32_t token = 0; token < width; ++token) {
        const std::int64_t column = static_cast<std::int64_t>(batch) * width + token;
        if (token >= valid) {
            if (row < query_rows) {
                query[column * query_rows + row] = __float2bfloat16_rn(0.0F);
            } else if (row < query_rows + key_rows) {
                key[column * key_rows + row - query_rows] = __float2bfloat16_rn(0.0F);
            } else {
                value[column * value_rows + row - query_rows - key_rows] = __float2bfloat16_rn(0.0F);
            }
            continue;
        }

        const float p              = __bfloat162float(projected[column * channels + row]);
        const __nv_bfloat16 output = causal_conv4_silu(w0, w1, w2, w3, s0, s1, s2, p);
        if (row < query_rows) {
            query[column * query_rows + row] = output;
        } else if (row < query_rows + key_rows) {
            key[column * key_rows + row - query_rows] = output;
        } else {
            value[column * value_rows + row - query_rows - key_rows] = output;
        }
        publish.publish(token, batch, row, s1, s2, p);
        s0 = s1;
        s1 = s2;
        s2 = p;
    }
}

// The same for windows that are draft trees: the three inputs in front of a column are its ancestors', then the text's.
__global__ void gdn_projected_conv_tree(const __nv_bfloat16* __restrict__ projected, const __nv_bfloat16* __restrict__ conv_weight,
                                        const __nv_bfloat16* __restrict__ state_read, const std::int64_t* __restrict__ source_offsets,
                                        __nv_bfloat16* __restrict__ query, __nv_bfloat16* __restrict__ key, __nv_bfloat16* __restrict__ value,
                                        int width, int query_rows, int key_rows, int value_rows, const WindowTreeRows* __restrict__ trees) {
    if (!threadIdx.x) pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int channels = query_rows + key_rows + value_rows, row = int(blockIdx.x * blockDim.x + threadIdx.x), window = int(blockIdx.y);
    if (row >= channels) return;
    const auto* state = state_read + source_offsets[window] / 2;
    const auto* rows = projected + std::int64_t(window) * width * channels;
    float w[4], line[3 + window_tree::kRows];
#pragma unroll
    for (int j = 0; j < 4; ++j) w[j] = __bfloat162float(conv_weight[std::int64_t(j) * channels + row]);
#pragma unroll
    for (int j = 0; j < 3; ++j) line[j] = __bfloat162float(state[std::int64_t(j) * channels + row]);
    for (int t = 0; t < width; ++t) line[3 + t] = __bfloat162float(rows[std::int64_t(t) * channels + row]);
    const auto& tree = trees[window];
    for (int t = 0; t < width; ++t) {
        const int depth = tree.position[t] - tree.slot[0];
        const unsigned path = tree.path[t];
        const auto at_back = [&](int back) { return line[3 + (back <= depth ? int(window_tree::on_path(path, depth - back)) : depth - back)]; };
        const __nv_bfloat16 output = causal_conv4_silu(w[0], w[1], w[2], w[3], at_back(3), at_back(2), at_back(1), line[3 + t]);
        const std::int64_t column = std::int64_t(window) * width + t;
        if (row < query_rows) query[column * query_rows + row] = output;
        else if (row < query_rows + key_rows) key[column * key_rows + row - query_rows] = output;
        else value[column * value_rows + row - query_rows - key_rows] = output;
    }
}

template <int Channels, int QueryRows, int KeyRows, int ValueRows, class Publish>
void launch(const Tensor& projected, const Tensor& conv_weight,
            const ConstStateFieldView& state_read, const Tensor& valid_columns, Tensor& query,
            Tensor& key, Tensor& value, Publish publish, cudaStream_t stream) {
    constexpr int kDefaultThreads = 256;
    const std::int32_t width      = projected.ne[1];
    const std::int32_t batch      = projected.ne[2];
    if constexpr (Channels == 10240) {
        if (width == 4 && batch == 1) {
            constexpr int kT4Threads = 64;
            gdn_projected_conv_kernel<Channels, QueryRows, KeyRows, ValueRows, 4>
                <<<(Channels + kT4Threads - 1) / kT4Threads, kT4Threads, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(projected.data),
                    static_cast<const __nv_bfloat16*>(conv_weight.data),
                    reinterpret_cast<const __nv_bfloat16*>(
                        (static_cast<const std::byte*>(state_read.records.storage.data) +
                         state_read.field.tensor.region.offset)),
                    valid_columns.data == nullptr
                        ? nullptr
                        : static_cast<const std::int32_t*>(valid_columns.data),
                    static_cast<const std::int64_t*>(state_read.records.byte_offsets.data),
                    static_cast<__nv_bfloat16*>(query.data), static_cast<__nv_bfloat16*>(key.data),
                    static_cast<__nv_bfloat16*>(value.data), width, publish,
                    Channels, QueryRows, KeyRows, ValueRows);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    const int channels = Channels ? Channels : projected.ne[0];
    const dim3 grid((channels + kDefaultThreads - 1) / kDefaultThreads,
                    static_cast<unsigned>(batch));
    CUDA_CHECK(pdl::launch_overlapped({grid, dim3(kDefaultThreads), 0, stream},
            gdn_projected_conv_kernel<Channels, QueryRows, KeyRows, ValueRows, 0, Publish>,
            static_cast<const __nv_bfloat16*>(projected.data),
            static_cast<const __nv_bfloat16*>(conv_weight.data),
            reinterpret_cast<const __nv_bfloat16*>(
                (static_cast<const std::byte*>(state_read.records.storage.data) +
                 state_read.field.tensor.region.offset)),
            valid_columns.data == nullptr ? nullptr
                                          : static_cast<const std::int32_t*>(valid_columns.data),
            static_cast<const std::int64_t*>(state_read.records.byte_offsets.data),
            static_cast<__nv_bfloat16*>(query.data), static_cast<__nv_bfloat16*>(key.data),
            static_cast<__nv_bfloat16*>(value.data), width, publish, channels,
            query.ne[0], key.ne[0], value.ne[0]));
}

template <class Publish>
void dispatch(const Tensor& projected, const Tensor& conv_weight,
              const ConstStateFieldView& state_read, const Tensor& valid_columns, Tensor& query,
              Tensor& key, Tensor& value, Publish publish, cudaStream_t stream) {
    if (projected.ne[0] == 10240 && query.ne[0] == 2048 && key.ne[0] == 2048 &&
        value.ne[0] == 6144) {
        launch<10240, 2048, 2048, 6144>(projected, conv_weight, state_read, valid_columns, query,
                                        key, value, publish, stream);
        return;
    }
    if (projected.ne[0] == 8192 && query.ne[0] == 2048 && key.ne[0] == 2048 &&
        value.ne[0] == 4096) {
        launch<8192, 2048, 2048, 4096>(projected, conv_weight, state_read, valid_columns, query,
                                       key, value, publish, stream);
        return;
    }
#if SHIFTER_NATIVE_TARGET_SPARK
    if (projected.ne[0] == 5120 && query.ne[0] == 1024 && key.ne[0] == 1024 &&
        value.ne[0] == 3072) {
        launch<5120, 1024, 1024, 3072>(projected, conv_weight, state_read, valid_columns, query,
                                       key, value, publish, stream);
        return;
    }
#endif
    if (query.ne[0] <= 0 || key.ne[0] <= 0 || value.ne[0] <= 0 ||
        std::int64_t(query.ne[0]) + key.ne[0] + value.ne[0] != projected.ne[0])
        throw std::invalid_argument("GDN projected-conv split rows must partition the input");
    launch<0, 0, 0, 0>(projected, conv_weight, state_read, valid_columns, query,
                       key, value, publish, stream);
}

} // namespace

void launch_gdn_projected_conv_snapshot(const Tensor& projected, const Tensor& conv_weight,
                                        const ConstStateFieldView& conv_states,
                                        const Tensor& valid_columns,
                                        const gdn_input::HistoryDestination& destination,
                                        Tensor& query, Tensor& key, Tensor& value,
                                        cudaStream_t stream) {
    dispatch(projected, conv_weight, conv_states, valid_columns, query, key, value,
             make_snapshot_history_publish(destination, projected.ne[0]), stream);
}

void launch_gdn_projected_conv_record(const Tensor& conv_record, const Tensor& conv_weight,
                                      const ConstStateFieldView& conv_states,
                                      const Tensor& valid_columns, Tensor& query, Tensor& key,
                                      Tensor& value, cudaStream_t stream, const WindowTreeRows* trees) {
    if (trees) {
        const int width = conv_record.ne[1], channels = conv_record.ne[0];
        if (valid_columns.data || width > int(window_tree::kRows) || query.ne[0] + key.ne[0] + value.ne[0] != channels)
            throw std::invalid_argument("invalid draft trees of a GDN convolution");
        CUDA_CHECK(pdl::launch_overlapped({dim3((channels + 255) / 256, unsigned(conv_record.ne[2])), dim3(256), 0, stream}, gdn_projected_conv_tree,
            static_cast<const __nv_bfloat16*>(conv_record.data), static_cast<const __nv_bfloat16*>(conv_weight.data),
            reinterpret_cast<const __nv_bfloat16*>(static_cast<const std::byte*>(conv_states.records.storage.data) + conv_states.field.tensor.region.offset),
            static_cast<const std::int64_t*>(conv_states.records.byte_offsets.data), static_cast<__nv_bfloat16*>(query.data),
            static_cast<__nv_bfloat16*>(key.data), static_cast<__nv_bfloat16*>(value.data), width, int(query.ne[0]), int(key.ne[0]), int(value.ne[0]), trees));
        return;
    }
    dispatch(conv_record, conv_weight, conv_states, valid_columns, query, key, value,
             NoHistoryPublish{}, stream);
}

} // namespace shifter_native::ops::detail
