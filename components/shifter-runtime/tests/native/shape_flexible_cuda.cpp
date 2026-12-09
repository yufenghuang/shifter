// SPDX-License-Identifier: Apache-2.0
#include "shifter/kernels/cuda/softmax_attention/paged_attention.h"
#include "shifter/native/include/shifter_native/ops/causal_conv1d_silu.h"
#include "shifter/native/include/shifter_native/ops/gated_delta_net.h"
#include "shifter/native/include/shifter_native/ops/kv_cache_append.h"
#include "shifter/native/include/shifter_native/ops/rope.h"
#include "shifter/recipes/types/cuda/native/core/arena.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/recipes/types/cuda/native/core/state_image.h"

#include <algorithm>
#include <cmath>
#include <cuda_bf16.h>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace shifter_native;

namespace {

using BF16 = __nv_bfloat16;

template <class T>
DeviceBuffer upload(Device device, const std::vector<T>& values) {
    DeviceBuffer buffer(device, values.size() * sizeof(T));
    buffer.copy_from_host(values.data(), buffer.size());
    return buffer;
}

template <class T>
std::vector<T> download(const DeviceBuffer& buffer) {
    std::vector<T> values(buffer.size() / sizeof(T));
    buffer.copy_to_host(values.data(), buffer.size());
    return values;
}

std::vector<BF16> sample(int n, int seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<BF16> result(n);
    for (auto& v : result) v = __float2bfloat16(dist(rng));
    return result;
}

void near(float actual, float expected, float atol = 2e-3f) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > atol)
        throw std::runtime_error("numerical mismatch: " + std::to_string(actual) + " vs. " +
                                 std::to_string(expected));
}

void recurrence(DeviceContext& context, bool normalized, bool batched) {
    constexpr int key_dim = 67, value_dim = 35, key_heads = 2, value_heads = 6;
    const int tokens = batched ? 1 : 5, batch = batched ? 2 : 1;
    constexpr int state_elements = key_dim * value_dim * value_heads;
    const auto device = context.device();
    const auto q = sample(batch * tokens * key_heads * key_dim, 1);
    const auto k = sample(q.size(), 2);
    const auto v = sample(batch * tokens * value_heads * value_dim, 3);
    const auto state_sample = sample(batch * state_elements, 4);
    std::vector<float> state(state_sample.begin(), state_sample.end());
    std::vector<float> g(batch * tokens * value_heads), beta(g.size());
    for (std::size_t i = 0; i < g.size(); ++i) {
        g[i] = -.1f * (1 + i % 5);
        beta[i] = .1f * (1 + i % 4);
    }
    auto dq = upload(device, q), dk = upload(device, k), dv = upload(device, v);
    auto dg = upload(device, g), db = upload(device, beta);
    DeviceBuffer output(device, v.size() * sizeof(BF16)), arena(device, 256);
    MemoryArena workspace(arena.span());
    Tensor tq(dq.span(), DType::BF16, {key_dim, key_heads, tokens, batch});
    Tensor tk(dk.span(), DType::BF16, {key_dim, key_heads, tokens, batch});
    Tensor tv(dv.span(), DType::BF16, {value_dim, value_heads, tokens, batch});
    Tensor tg(dg.span(), DType::FP32, {value_heads, tokens, batch});
    Tensor tb(db.span(), DType::FP32, {value_heads, tokens, batch});
    Tensor out(output.span(), DType::BF16, {value_dim, value_heads, tokens, batch});
    constexpr float scale = 0.125f;
    std::vector<float> states;
    if (batched) {
        StateImageBuilder builder;
        const auto field = builder.add(DType::FP32, {key_dim, value_dim, value_heads}, 1, "recurrence");
        const auto layout = builder.finish();
        DeviceBuffer records(device, 4 * layout.image_bytes);
        StateImageStorage storage(records.span(), layout);
        const std::vector<std::int64_t> source{std::int64_t(layout.image_bytes), 0};
        const std::vector<std::int64_t> destination{
            std::int64_t(3 * layout.image_bytes), std::int64_t(2 * layout.image_bytes)};
        auto ds = upload(device, source), dd = upload(device, destination);
        for (int i = 0; i < batch; ++i)
            CUDA_CHECK(cudaMemcpy(storage.tensor(field, source[i]).data,
                                  state.data() + i * state_elements, state_elements * sizeof(float),
                                  cudaMemcpyHostToDevice));
        ops::gated_delta_net_batch_update(tq, tk, tv, tg, tb, scale, normalized,
            storage.field(field, Tensor(ds.span(), DType::I64, {batch})),
            storage.field(field, Tensor(dd.span(), DType::I64, {batch})), out,
            context.execution_view());
        context.synchronize();
        states.resize(batch * state_elements);
        for (int i = 0; i < batch; ++i)
            CUDA_CHECK(cudaMemcpy(states.data() + i * state_elements,
                                  storage.tensor(field, destination[i]).data, state_elements * sizeof(float),
                                  cudaMemcpyDeviceToHost));
    } else {
        auto initial = upload(device, state);
        DeviceBuffer recorded(device, tokens * state_elements * sizeof(float));
        Tensor source(initial.span(), DType::FP32, {key_dim, value_dim, value_heads});
        Tensor prefixes(recorded.span(), DType::FP32, {key_dim, value_dim, value_heads, tokens});
        ops::gated_delta_net(tq, tk, tv, tg, tb, scale, normalized, workspace, source, prefixes,
                             out, context.execution_view());
        context.synchronize();
        states = download<float>(recorded);
        ops::gated_delta_net(tq, tk, tv, tg, tb, scale, normalized, workspace, source, out,
                             context.execution_view());
        context.synchronize();
        const auto final = download<float>(initial);
        for (int i = 0; i < state_elements; ++i)
            near(final[i], states[(tokens - 1) * state_elements + i], 1e-6f);
    }

    const auto got = download<BF16>(output);
    for (int b = 0; b < batch; ++b) for (int t = 0; t < tokens; ++t) {
        const int token = b * tokens + t;
        for (int h = 0; h < value_heads; ++h) {
            const int kv_index = (token * key_heads + h / (value_heads / key_heads)) * key_dim;
            float q_l2 = 1e-6f, k_l2 = 1e-6f;
            for (int d = 0; d < key_dim; ++d) {
                q_l2 += float(q[kv_index + d]) * float(q[kv_index + d]);
                k_l2 += float(k[kv_index + d]) * float(k[kv_index + d]);
            }
            q_l2 = normalized ? std::sqrt(q_l2) : 1.f;
            k_l2 = normalized ? std::sqrt(k_l2) : 1.f;
            const int control = token * value_heads + h;
            const float decay = std::exp(g[control]);
            for (int row = 0; row < value_dim; ++row) {
                const int index = (h * value_dim + row) * key_dim;
                auto* prior = state.data() + b * state_elements + index;
                float pred = 0.f, sum = 0.f;
                for (int d = 0; d < key_dim; ++d) pred += prior[d] * float(k[kv_index + d]) / k_l2;
                const auto out_index = control * value_dim + row;
                const float delta = beta[control] * (float(v[out_index]) - decay * pred);
                for (int d = 0; d < key_dim; ++d) {
                    prior[d] = decay * prior[d] + delta * float(k[kv_index + d]) / k_l2;
                    sum += prior[d] * float(q[kv_index + d]) / q_l2;
                    near(states[token * state_elements + index + d], prior[d], 3e-5f);
                }
                near(float(got[out_index]), float(__float2bfloat16(sum * scale)));
            }
        }
    }
}

void convolution(DeviceContext& context, int tokens, bool save_prefixes) {
    constexpr int qrows = 3, krows = 7, vrows = 5, channels = qrows + krows + vrows;
    const auto device = context.device();
    const auto x = sample(channels * tokens, 8);
    const auto w = sample(channels * 4, 9);
    const auto initial = sample(channels * 3, 10);
    auto dx = upload(device, x), dw = upload(device, w), source = upload(device, initial);
    DeviceBuffer q(device, qrows * tokens * sizeof(BF16));
    DeviceBuffer k(device, krows * tokens * sizeof(BF16));
    DeviceBuffer v(device, vrows * tokens * sizeof(BF16));
    DeviceBuffer state(device, source.size() * (save_prefixes ? tokens : 1));
    Tensor tx(dx.span(), DType::BF16, {channels, tokens});
    Tensor tw(dw.span(), DType::BF16, {channels, 4});
    Tensor ts(source.span(), DType::BF16, {channels, 3});
    Tensor next(state.span(), DType::BF16, {channels, 3, save_prefixes ? tokens : 1});
    Tensor tq(q.span(), DType::BF16, {qrows, tokens}), tk(k.span(), DType::BF16, {krows, tokens});
    Tensor tv(v.span(), DType::BF16, {vrows, tokens});
    ops::causal_conv1d_silu_split(tx, tw, ts, next, tq, tk, tv, context.execution_view());
    context.synchronize();
    const auto aq = download<BF16>(q), ak = download<BF16>(k), av = download<BF16>(v);
    const auto history = download<BF16>(state);
    const auto at = [&](int t, int c) { return float(t < 0 ? initial[(t + 3) * channels + c]
                                                          : x[t * channels + c]); };
    for (int t = 0; t < tokens; ++t) for (int c = 0; c < channels; ++c) {
        float d = 0.f;
        for (int j = 0; j < 4; ++j) d += at(t - 3 + j, c) * float(w[j * channels + c]);
        const auto actual = c < qrows ? aq[t * qrows + c]
            : c < qrows + krows ? ak[t * krows + c - qrows] : av[t * vrows + c - qrows - krows];
        near(float(actual), float(__float2bfloat16(d / (1 + std::exp(-d)))));
        if (save_prefixes || t == tokens - 1) {
            const int offset = save_prefixes ? t * 3 * channels : 0;
            for (int j = 0; j < 3; ++j)
                near(float(history[offset + j * channels + c]), at(t - 2 + j, c), 0.f);
        }
    }
}

void attention(DeviceContext& context, int dim) {
    constexpr int heads = 6, kv_heads = 3, tokens = 4, stride = 5;
    constexpr int page_tokens = kPagedKVPageSize;
    const std::vector<int> positions{page_tokens - 1, page_tokens, 3 * page_tokens, 3 * page_tokens + 1};
    // Inverted physical order, holes in the page table, and partially filled pages.
    const std::vector<int> shortlist{positions[0], positions[1], -1, -1, 2,
                                     positions[1], 2 * page_tokens, positions[0], -1, 3,
                                     positions[3], -1, -1, -1, 1,
                                     positions[3], positions[1], positions[2], -1, 3};
    const auto device = context.device();
    const auto q = sample(tokens * heads * dim, 5);
    const auto k = sample(tokens * kv_heads * dim, 6);
    const auto v = sample(k.size(), 7);
    KVPageGeometry geometry;
    geometry.planes = {{DType::BF16, dim, kv_heads}, {DType::FP16, dim, kv_heads}};
    const auto layout = plan_kv_page_layout(geometry);
    const auto bytes = layout.page_bytes;
    const std::vector<std::int64_t> offsets{std::int64_t(2 * bytes), 0, -1, std::int64_t(bytes)};
    DeviceBuffer cache_bytes(device, bytes * 3);
    cache_bytes.fill(0);
    auto table = upload(device, offsets);
    PagedRecordView pages{cache_bytes.span(), Tensor(table.span(), DType::I64, {4}), page_tokens};
    PagedKVLayerView cache{{pages, layout.planes[0]}, {pages, layout.planes[1]}, {}, {},
                           dim, kv_heads, KvCacheStorage::BFloat16};
    auto dq = upload(device, q), dk = upload(device, k), dv = upload(device, v);
    auto dp = upload(device, positions), ds = upload(device, shortlist);
    DeviceBuffer output(device, q.size() * sizeof(BF16));
    Tensor tq(dq.span(), DType::BF16, {dim, heads, tokens});
    Tensor tk(dk.span(), DType::BF16, {dim, kv_heads, tokens});
    Tensor tv(dv.span(), DType::BF16, {dim, kv_heads, tokens});
    Tensor pos(dp.span(), DType::I32, {tokens}), selection(ds.span(), DType::I32, {stride, tokens});
    Tensor out(output.span(), DType::BF16, {dim, heads, tokens});
    const float scale = 1.f / std::sqrt(float(dim));
    ops::kv_cache_append(tk, tv, pos, cache, context.execution_view());
    for (bool sparse : {false, true}) {
        ops::paged_attention(tq, pos, sparse ? &selection : nullptr, scale, cache,
                             out, context.execution_view());
        context.synchronize();
        const auto values = download<BF16>(output);
        for (int t = 0; t < tokens; ++t) for (int h = 0; h < heads; ++h) {
            const int kvh = h / (heads / kv_heads);
            std::vector<float> expected(dim);
            double sum = 0.;
            const auto accumulate = [&](int pos) {
                if (pos < 0 || pos > positions[t] || offsets[pos / page_tokens] < 0) return;
                const auto it = std::find(positions.begin(), positions.end(), pos);
                const bool present = it != positions.end();
                const int tk = it - positions.begin();
                double dot = 0.;
                if (present) for (int d = 0; d < dim; ++d)
                    dot += float(q[(t * heads + h) * dim + d]) * float(k[(tk * kv_heads + kvh) * dim + d]);
                const double weight = std::exp(dot * scale);
                sum += weight;
                if (present) for (int d = 0; d < dim; ++d)
                    expected[d] += weight * float(v[(tk * kv_heads + kvh) * dim + d]);
            };
            if (sparse) for (int i = 0; i < shortlist[t * stride + stride - 1]; ++i)
                accumulate(shortlist[t * stride + i]);
            else for (int i = 0; i <= positions[t]; ++i) accumulate(i);
            for (int d = 0; d < dim; ++d)
                near(float(values[(t * heads + h) * dim + d]),
                     sum ? float(__float2bfloat16(expected[d] / sum)) : 0.f);
        }
    }
    ops::rope(pos, 64, 1.0e7f, tq, tk, context.execution_view());
    context.synchronize();
    const auto rotated = download<BF16>(dq);
    for (int t = 0; t < tokens; ++t) for (int h = 0; h < heads; ++h)
        for (int d = 0; d < dim; ++d) {
            const auto i = (t * heads + h) * dim + d;
            const double angle = positions[t] * std::pow(1.e7, -double(d % 32) / 32);
            double expected = float(q[i]);
            if (d < 64)
                expected = expected * std::cos(angle) +
                           (d < 32 ? -1. : 1.) * float(q[d < 32 ? i + 32 : i - 32]) * std::sin(angle);
            near(float(rotated[i]), float(__float2bfloat16(expected)), 4e-3f);
        }
}

} // namespace

int main() {
    try {
        DeviceContext context(0);
        for (bool b : {false, true}) for (bool n : {false, true}) recurrence(context, n, b);
        convolution(context, 9, true);
        convolution(context, 35, false);
        for (int dim : {73, 288}) attention(context, dim);
        std::cout << "GDN and attention match the CPU reference\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
