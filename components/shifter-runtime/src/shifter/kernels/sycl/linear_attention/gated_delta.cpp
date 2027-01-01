#include "shifter/kernels/sycl/common/dependency.h"
#include "shifter/kernels/sycl/linear_attention/gated_delta.h"

#include "shifter/kernels/sycl/common/bf16.h"
#include "shifter/kernels/sycl/common/ordered_sum.h"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace shifter_native::ops::sycl_backend {
namespace {

// Prefill recurrence for 128 x 128 heads. One 16-lane sub-group owns `Rows` value rows of a head and keeps their
// state in registers for the whole window: lane l holds keys 4l..4l+3 and 64+4l..64+4l+3 of every row. The
// per-row dot products are reduced across the lanes with a halving exchange, so each lane ends up owning the
// complete sum of one row (`lane / (16 / Rows)`), and the update factors are broadcast back.
template<int Rows>
sycl::event gated_delta_prefill_registers(sycl::queue& queue, const GatedDeltaInput& input, float* state,
                                          std::uint16_t* output, const float* normalized_query,
                                          const float* normalized_key, const sycl::event& dependency) {
    constexpr int keys = 128, per_lane = 8, lanes = 16, owners = lanes / Rows;
    const int groups_per_head = keys / Rows;
    const int heads_per_key = input.value_heads / input.qk_heads;
    const std::size_t rows = std::size_t(input.value_heads) * 128;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{std::size_t(input.value_heads) * groups_per_head * lanes, std::size_t(groups_per_head) * lanes},
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = item.get_sub_group();
            const int lane = int(sg.get_local_linear_id());
            const int head = int(item.get_group_linear_id());
            const int key_head = head / heads_per_key;
            const int row0 = int(sg.get_group_linear_id()) * Rows;
            float* base = state + (std::size_t(head) * 128 + row0) * 128;
            float s[Rows][per_lane];
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const auto* row = reinterpret_cast<const sycl::float4*>(base + r * 128);
                const sycl::float4 a = row[lane], b = row[16 + lane];
                s[r][0] = a.x(); s[r][1] = a.y(); s[r][2] = a.z(); s[r][3] = a.w();
                s[r][4] = b.x(); s[r][5] = b.y(); s[r][6] = b.z(); s[r][7] = b.w();
            }
            const int owner_row = lane / owners;
            const auto reduce = [&](float (&partial)[Rows]) {
                // Halving exchange: after log2(Rows) steps a lane holds one row's partial sum over `owners`... lanes.
                float work[Rows];
                #pragma unroll
                for (int r = 0; r < Rows; ++r) work[r] = partial[r];
                #pragma unroll
                for (int count = Rows, mask = 8; count > 1; count /= 2, mask /= 2) {
                    const bool upper = (lane & mask) != 0;
                    #pragma unroll
                    for (int i = 0; i < count / 2; ++i) {
                        const float send = upper ? work[i] : work[i + count / 2];
                        const float keep = upper ? work[i + count / 2] : work[i];
                        work[i] = keep + sycl::permute_group_by_xor(sg, send, mask);
                    }
                }
                float total = work[0];
                #pragma unroll
                for (int mask = owners / 2; mask >= 1; mask /= 2) total += sycl::permute_group_by_xor(sg, total, mask);
                return total;
            };
            const auto load_key = [&](int token, sycl::float4 (&k)[2], sycl::float4 (&q)[2]) {
                const auto at = (std::size_t(token) * input.qk_heads + key_head) * keys;
                k[0] = *reinterpret_cast<const sycl::float4*>(normalized_key + at + lane * 4);
                k[1] = *reinterpret_cast<const sycl::float4*>(normalized_key + at + 64 + lane * 4);
                q[0] = *reinterpret_cast<const sycl::float4*>(normalized_query + at + lane * 4);
                q[1] = *reinterpret_cast<const sycl::float4*>(normalized_query + at + 64 + lane * 4);
            };
            sycl::float4 k[2], q[2], next_k[2], next_q[2];
            load_key(0, next_k, next_q);
            for (int token = 0; token < input.tokens; ++token) {
                k[0] = next_k[0]; k[1] = next_k[1]; q[0] = next_q[0]; q[1] = next_q[1];
                if (token + 1 < input.tokens) load_key(token + 1, next_k, next_q);
                const auto control = std::size_t(token) * input.value_heads + head;
                const float alpha = sycl::exp(input.log_decay[control]);
                const float beta = input.beta[control];
                const float value = bf16_value(input.value[control * 128 + row0 + owner_row]);
                const float kk[per_lane] = {k[0].x(), k[0].y(), k[0].z(), k[0].w(), k[1].x(), k[1].y(), k[1].z(), k[1].w()};
                const float qq[per_lane] = {q[0].x(), q[0].y(), q[0].z(), q[0].w(), q[1].x(), q[1].y(), q[1].z(), q[1].w()};
                float partial[Rows];
                #pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    float p0 = s[r][0] * kk[0], p1 = s[r][4] * kk[4];
                    #pragma unroll
                    for (int j = 1; j < 4; ++j) { p0 = sycl::fma(s[r][j], kk[j], p0); p1 = sycl::fma(s[r][4 + j], kk[4 + j], p1); }
                    partial[r] = p0 + p1;
                }
                const float prediction = reduce(partial);
                const float own_delta = beta * sycl::fma(-alpha, prediction, value);
                float readout_partial[Rows];
                #pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    const float delta = sycl::select_from_group(sg, own_delta, r * owners);
                    float r0 = 0.0f, r1 = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float x = sycl::fma(delta, kk[j], alpha * s[r][j]);
                        const float y = sycl::fma(delta, kk[4 + j], alpha * s[r][4 + j]);
                        s[r][j] = x; s[r][4 + j] = y;
                        r0 = sycl::fma(x, qq[j], r0);
                        r1 = sycl::fma(y, qq[4 + j], r1);
                    }
                    readout_partial[r] = r0 + r1;
                }
                const float readout = reduce(readout_partial);
                if ((lane % owners) == 0)
                    output[std::size_t(token) * rows + std::size_t(head) * 128 + row0 + owner_row] = bf16_bits(input.output_scale * readout);
            }
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                auto* row = reinterpret_cast<sycl::float4*>(base + r * 128);
                row[lane] = sycl::float4(s[r][0], s[r][1], s[r][2], s[r][3]);
                row[16 + lane] = sycl::float4(s[r][4], s[r][5], s[r][6], s[r][7]);
            }
        });
    });
}

}  // namespace

sycl::event gated_delta_recurrence(sycl::queue& queue, GatedDeltaInput input, float* state,
                                   std::uint16_t* output, const sycl::event& dependency, GatedDeltaWorkspace work) {
    if (!input.query || !input.key || !input.value || !input.log_decay || !input.beta ||
        !state || !output || input.tokens <= 0 || input.qk_heads <= 0 ||
        input.value_heads <= 0 || input.value_heads % input.qk_heads != 0 ||
        input.key_width <= 0 || input.value_width <= 0)
        throw std::invalid_argument("Invalid gated delta recurrence operands");

    if (bool(work.normalized_query) != bool(work.normalized_key) || (work.normalized_query && !input.normalize_qk))
        throw std::invalid_argument("Invalid gated delta normalization workspace");

    // Value rows have independent state. One work-group keeps ownership of its
    // row for the complete input window, including the transition between tokens.
    constexpr int lanes = 32;
    const int per_lane = (input.key_width - 1) / lanes + 1;
    auto inputs_ready = dependency;
    if (work.normalized_query) {
        const auto heads = std::size_t(input.tokens) * input.qk_heads;
        inputs_ready = queue.submit([&](sycl::handler& h) {
            shifter_native::ops::sycl_backend::depends(h, dependency);
            sycl::local_accessor<float> partials(sycl::range<1>{lanes}, h);
            h.parallel_for(sycl::nd_range<1>{{heads * lanes}, {lanes}}, [=](sycl::nd_item<1> item) {
                const int begin = int(item.get_local_linear_id()) * per_lane;
                const int end = sycl::min(input.key_width, begin + per_lane);
                const auto row = item.get_group_linear_id() * input.key_width;
                float q_sum = 0.0f, k_sum = 0.0f;
                for (int col = begin; col < end; ++col) {
                    const float q = bf16_value(input.query[row + col]), k = bf16_value(input.key[row + col]);
                    q_sum = sycl::fma(q, q, q_sum);
                    k_sum = sycl::fma(k, k, k_sum);
                }
                const float q_norm = 1.0f / sycl::sqrt(ordered_sum<lanes>(item, partials, q_sum) + 1.0e-6f);
                const float k_norm = 1.0f / sycl::sqrt(ordered_sum<lanes>(item, partials, k_sum) + 1.0e-6f);
                for (int col = begin; col < end; ++col) {
                    work.normalized_query[row + col] = bf16_value(input.query[row + col]) * q_norm;
                    work.normalized_key[row + col] = bf16_value(input.key[row + col]) * k_norm;
                }
            });
        });
    }
    const auto rows = std::size_t(input.value_heads) * input.value_width;
    const auto heads_per_key = input.value_heads / input.qk_heads;
    const auto sizes = queue.get_device().get_info<sycl::info::device::sub_group_sizes>();
    static const bool old_prefill = std::getenv("SHIFTER_B70_OLD_GDN_PREFILL") != nullptr;
    static const int prefill_rows = std::getenv("SHIFTER_B70_GDN_PREFILL_ROWS") ? std::atoi(std::getenv("SHIFTER_B70_GDN_PREFILL_ROWS")) : 2;
    if (!old_prefill && input.tokens >= 16 && input.key_width == 128 && input.value_width == 128 && work.normalized_query &&
        !work.state_prefixes && std::find(sizes.begin(), sizes.end(), std::size_t{16}) != sizes.end()) {
        if (prefill_rows == 4)
            return gated_delta_prefill_registers<4>(queue, input, state, output, work.normalized_query, work.normalized_key, inputs_ready);
        if (prefill_rows == 8)
            return gated_delta_prefill_registers<8>(queue, input, state, output, work.normalized_query, work.normalized_key, inputs_ready);
        return gated_delta_prefill_registers<2>(queue, input, state, output, work.normalized_query, work.normalized_key, inputs_ready);
    }
    if (input.tokens >= 128 && input.key_width == 128 && work.normalized_query &&
        std::find(sizes.begin(), sizes.end(), std::size_t{16}) != sizes.end()) {
        return queue.submit([&](sycl::handler& h) {
            shifter_native::ops::sycl_backend::depends(h, inputs_ready);
            h.parallel_for(sycl::nd_range<1>{{rows * 16}, {16}}, [=](sycl::nd_item<1> item)
                           [[sycl::reqd_sub_group_size(16)]] {
                const auto row = item.get_group_linear_id();
                const int lane = item.get_local_linear_id();
                const auto value_head = row / input.value_width, key_head = value_head / heads_per_key;
                auto* row_state = state + row * 128;
                const auto subgroup = item.get_sub_group();
                for (int token = 0; token < input.tokens; ++token) {
                    const auto qk = (std::size_t(token) * input.qk_heads + key_head) * 128;
                    const auto control = std::size_t(token) * input.value_heads + value_head;
                    const auto result = std::size_t(token) * rows + row;
                    float p0 = 0.0f, p1 = 0.0f;
                    for (int j = 0; j < 4; ++j) {
                        const int a = lane * 4 + j, b = a + 64;
                        p0 = sycl::fma(row_state[a], work.normalized_key[qk + a], p0);
                        p1 = sycl::fma(row_state[b], work.normalized_key[qk + b], p1);
                    }
                    float prediction = p0 + p1;
                    for (int shift = 8; shift; shift /= 2)
                        prediction += sycl::permute_group_by_xor(subgroup, prediction, shift);
                    const float alpha = sycl::exp(input.log_decay[control]);
                    const float delta = input.beta[control] * sycl::fma(-alpha, prediction, bf16_value(input.value[result]));
                    float r0 = 0.0f, r1 = 0.0f;
                    for (int j = 0; j < 4; ++j) {
                        const int a = lane * 4 + j, b = a + 64;
                        const float x = sycl::fma(delta, work.normalized_key[qk + a], alpha * row_state[a]);
                        const float y = sycl::fma(delta, work.normalized_key[qk + b], alpha * row_state[b]);
                        row_state[a] = x; row_state[b] = y;
                        if (work.state_prefixes) {
                            work.state_prefixes[(std::size_t(token) * rows + row) * 128 + a] = x;
                            work.state_prefixes[(std::size_t(token) * rows + row) * 128 + b] = y;
                        }
                        r0 = sycl::fma(x, work.normalized_query[qk + a], r0);
                        r1 = sycl::fma(y, work.normalized_query[qk + b], r1);
                    }
                    float readout = r0 + r1;
                    for (int shift = 8; shift; shift /= 2)
                        readout += sycl::permute_group_by_xor(subgroup, readout, shift);
                    if (!lane) output[result] = bf16_bits(input.output_scale * readout);
                }
            });
        });
    }
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, inputs_ready);
        sycl::local_accessor<float> partials(sycl::range<1>{lanes}, h);
        h.parallel_for(sycl::nd_range<1>{{rows * lanes}, {lanes}}, [=](sycl::nd_item<1> item) {
            const auto row = item.get_group_linear_id();
            const int lane = item.get_local_linear_id();
            const auto value_head = row / input.value_width;
            const auto key_head = value_head / heads_per_key;
            auto* row_state = state + row * input.key_width;
            const int begin = lane * per_lane;
            const int end = sycl::min(input.key_width, begin + per_lane);

            for (int token = 0; token < input.tokens; ++token) {
                const auto qk = (std::size_t(token) * input.qk_heads + key_head) * input.key_width;
                const auto control = std::size_t(token) * input.value_heads + value_head;
                const auto result = std::size_t(token) * rows + row;
                float q_norm = 1.0f, k_norm = 1.0f;
                if (input.normalize_qk && !work.normalized_query) {
                    float q_sum = 0.0f, k_sum = 0.0f;
                    for (int key = begin; key < end; ++key) {
                        const float q = bf16_value(input.query[qk + key]);
                        const float k = bf16_value(input.key[qk + key]);
                        q_sum = sycl::fma(q, q, q_sum);
                        k_sum = sycl::fma(k, k, k_sum);
                    }
                    const float q_energy = ordered_sum<lanes>(item, partials, q_sum);
                    const float k_energy = ordered_sum<lanes>(item, partials, k_sum);
                    q_norm = 1.0f / sycl::sqrt(q_energy + 1.0e-6f);
                    k_norm = 1.0f / sycl::sqrt(k_energy + 1.0e-6f);
                }

                const auto key_value = [&](int col) {
                    return work.normalized_key ? work.normalized_key[qk + col] : bf16_value(input.key[qk + col]) * k_norm;
                };
                float prediction = 0.0f;
                for (int key = begin; key < end; ++key)
                    prediction = sycl::fma(row_state[key], key_value(key), prediction);
                prediction = ordered_sum<lanes>(item, partials, prediction);
                const float alpha = sycl::exp(input.log_decay[control]);
                const float delta = input.beta[control] * sycl::fma(-alpha, prediction, bf16_value(input.value[result]));

                float readout = 0.0f;
                for (int key = begin; key < end; ++key) {
                    const float k = key_value(key);
                    const float q = work.normalized_query ? work.normalized_query[qk + key]
                                                           : bf16_value(input.query[qk + key]) * q_norm;
                    const float updated = sycl::fma(delta, k, alpha * row_state[key]);
                    row_state[key] = updated;
                    if (work.state_prefixes)
                        work.state_prefixes[(std::size_t(token) * rows + row) * input.key_width + key] = updated;
                    readout = sycl::fma(updated, q, readout);
                }
                readout = ordered_sum<lanes>(item, partials, readout);
                if (lane == 0) output[result] = bf16_bits(input.output_scale * readout);
            }
        });
    });
}


bool gated_delta_decode_supported(const sycl::queue& queue, int tokens, int qk_heads, int value_heads,
                                  int key_width, int value_width) {
    const auto sizes = queue.get_device().get_info<sycl::info::device::sub_group_sizes>();
    return tokens >= 1 && tokens <= 8 && key_width == 128 && value_width == 128 && qk_heads > 0 && value_heads > 0 &&
           value_heads % qk_heads == 0 &&
           queue.get_device().get_info<sycl::info::device::max_work_group_size>() >= 1024 &&
           std::find(sizes.begin(), sizes.end(), std::size_t{16}) != sizes.end();
}

sycl::event gated_delta_decode(sycl::queue& queue, const GatedDeltaDecodeInput& input, const GatedDeltaDecodeIo& io,
                               const sycl::event& dependency) {
    if (!gated_delta_decode_supported(queue, input.tokens, input.qk_heads, input.value_heads, 128, 128) ||
        !input.query || !input.key || !input.value || !input.log_decay || !input.beta || !input.gate || !input.norm ||
        !io.state_in || !io.state_out || !io.output || !(input.epsilon > 0.0f))
        throw std::invalid_argument("Invalid gated delta decode operands");
    constexpr int workgroup = 1024, subgroups = workgroup / 16, rows_per_subgroup = 128 / subgroups;  // 2
    const int tokens = input.tokens, qk_heads = input.qk_heads, value_heads = input.value_heads;
    const int heads_per_key = value_heads / qk_heads;
    const std::size_t rows = std::size_t(value_heads) * 128;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        sycl::local_accessor<float, 1> readouts(sycl::range<1>(8 * 128), h);
        h.parallel_for(sycl::nd_range<1>{{std::size_t(value_heads) * workgroup}, {workgroup}},
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int linear = int(item.get_local_linear_id());
            const int lane = linear % 16, subgroup_index = linear / 16;
            const int head = int(item.get_group_linear_id());
            const int key_head = head / heads_per_key;
            const auto subgroup = item.get_sub_group();
            // State rows [head * 128 + row]; each lane owns columns lane * 4 + {0..3} and 64 + lane * 4 + {0..3}.
            float state[rows_per_subgroup][8];
            #pragma unroll
            for (int r = 0; r < rows_per_subgroup; ++r) {
                const auto* row = io.state_in + (std::size_t(head) * 128 + subgroup_index * rows_per_subgroup + r) * 128;
                const sycl::float4 a = reinterpret_cast<const sycl::float4*>(row)[lane];
                const sycl::float4 b = reinterpret_cast<const sycl::float4*>(row + 64)[lane];
                state[r][0] = a.x(); state[r][1] = a.y(); state[r][2] = a.z(); state[r][3] = a.w();
                state[r][4] = b.x(); state[r][5] = b.y(); state[r][6] = b.z(); state[r][7] = b.w();
            }
            for (int token = 0; token < tokens; ++token) {
                const auto qk = (std::size_t(token) * qk_heads + key_head) * 128;
                float q[8], k[8];
                {
                    const sycl::uint2 qa = reinterpret_cast<const sycl::uint2*>(input.query + qk)[lane];
                    const sycl::uint2 qb = reinterpret_cast<const sycl::uint2*>(input.query + qk + 64)[lane];
                    const sycl::uint2 ka = reinterpret_cast<const sycl::uint2*>(input.key + qk)[lane];
                    const sycl::uint2 kb = reinterpret_cast<const sycl::uint2*>(input.key + qk + 64)[lane];
                    const auto lo = [](std::uint32_t v) { return bf16_value(std::uint16_t(v & 0xffffu)); };
                    const auto hi = [](std::uint32_t v) { return bf16_value(std::uint16_t(v >> 16)); };
                    q[0] = lo(qa.x()); q[1] = hi(qa.x()); q[2] = lo(qa.y()); q[3] = hi(qa.y());
                    q[4] = lo(qb.x()); q[5] = hi(qb.x()); q[6] = lo(qb.y()); q[7] = hi(qb.y());
                    k[0] = lo(ka.x()); k[1] = hi(ka.x()); k[2] = lo(ka.y()); k[3] = hi(ka.y());
                    k[4] = lo(kb.x()); k[5] = hi(kb.x()); k[6] = lo(kb.y()); k[7] = hi(kb.y());
                }
                float q_sum = 0.0f, k_sum = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    q_sum = sycl::fma(q[j], q[j], q_sum);
                    k_sum = sycl::fma(k[j], k[j], k_sum);
                }
                #pragma unroll
                for (int shift = 8; shift; shift /= 2) {
                    q_sum += sycl::permute_group_by_xor(subgroup, q_sum, shift);
                    k_sum += sycl::permute_group_by_xor(subgroup, k_sum, shift);
                }
                const float q_norm = 1.0f / sycl::sqrt(q_sum + 1.0e-6f), k_norm = 1.0f / sycl::sqrt(k_sum + 1.0e-6f);
                #pragma unroll
                for (int j = 0; j < 8; ++j) { q[j] *= q_norm; k[j] *= k_norm; }
                const auto control = std::size_t(token) * value_heads + head;
                const float alpha = sycl::exp(input.log_decay[control]);
                const float beta = input.beta[control];
                if (io.prefix_alpha && subgroup_index == 0) {
                    if (lane == 0) io.prefix_alpha[control] = alpha;
                    if (io.prefix_key && head % heads_per_key == 0) {
                        auto* out = io.prefix_key + qk;
                        reinterpret_cast<sycl::float4*>(out)[lane] = sycl::float4(k[0], k[1], k[2], k[3]);
                        reinterpret_cast<sycl::float4*>(out + 64)[lane] = sycl::float4(k[4], k[5], k[6], k[7]);
                    }
                }
                #pragma unroll
                for (int r = 0; r < rows_per_subgroup; ++r) {
                    const int row = subgroup_index * rows_per_subgroup + r;
                    const auto result = std::size_t(token) * rows + std::size_t(head) * 128 + row;
                    float p0 = 0.0f, p1 = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        p0 = sycl::fma(state[r][j], k[j], p0);
                        p1 = sycl::fma(state[r][4 + j], k[4 + j], p1);
                    }
                    float prediction = p0 + p1;
                    #pragma unroll
                    for (int shift = 8; shift; shift /= 2)
                        prediction += sycl::permute_group_by_xor(subgroup, prediction, shift);
                    const float delta = beta * sycl::fma(-alpha, prediction, bf16_value(input.value[result]));
                    float r0 = 0.0f, r1 = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float x = sycl::fma(delta, k[j], alpha * state[r][j]);
                        const float y = sycl::fma(delta, k[4 + j], alpha * state[r][4 + j]);
                        state[r][j] = x; state[r][4 + j] = y;
                        r0 = sycl::fma(x, q[j], r0);
                        r1 = sycl::fma(y, q[4 + j], r1);
                    }
                    float readout = r0 + r1;
                    #pragma unroll
                    for (int shift = 8; shift; shift /= 2)
                        readout += sycl::permute_group_by_xor(subgroup, readout, shift);
                    if (lane == 0) {
                        readouts[token * 128 + row] = bf16_value(bf16_bits(input.output_scale * readout));
                        if (io.prefix_delta) io.prefix_delta[result] = delta;
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < rows_per_subgroup; ++r) {
                auto* row = io.state_out + (std::size_t(head) * 128 + subgroup_index * rows_per_subgroup + r) * 128;
                reinterpret_cast<sycl::float4*>(row)[lane] = sycl::float4(state[r][0], state[r][1], state[r][2], state[r][3]);
                reinterpret_cast<sycl::float4*>(row + 64)[lane] = sycl::float4(state[r][4], state[r][5], state[r][6], state[r][7]);
            }
            sycl::group_barrier(item.get_group());
            if (subgroup_index < tokens) {
                const int token = subgroup_index;
                float values[8];
                float sum = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    values[j] = readouts[token * 128 + lane * 8 + j];
                    sum = sycl::fma(values[j], values[j], sum);
                }
                #pragma unroll
                for (int shift = 8; shift; shift /= 2) sum += sycl::permute_group_by_xor(subgroup, sum, shift);
                const float inverse = 1.0f / sycl::sqrt(sum / 128.0f + input.epsilon);
                const auto base = std::size_t(token) * rows + std::size_t(head) * 128 + lane * 8;
                const sycl::uint4 gates = reinterpret_cast<const sycl::uint4*>(input.gate + base)[0];
                const sycl::uint4 gains = reinterpret_cast<const sycl::uint4*>(input.norm + lane * 8)[0];
                const std::uint32_t gate_words[4] = {gates.x(), gates.y(), gates.z(), gates.w()};
                const std::uint32_t gain_words[4] = {gains.x(), gains.y(), gains.z(), gains.w()};
                std::uint32_t packed[4];
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    std::uint32_t pair = 0;
                    #pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const int j = 2 * w + half;
                        const float gate = bf16_value(std::uint16_t((gate_words[w] >> (16 * half)) & 0xffffu));
                        const float gain = bf16_value(std::uint16_t((gain_words[w] >> (16 * half)) & 0xffffu));
                        const float value = values[j] * inverse * gain;
                        const float activated = value * (1.0f / (1.0f + sycl::exp(-gate)));
                        pair |= std::uint32_t(bf16_bits(activated)) << (16 * half);
                    }
                    packed[w] = pair;
                }
                reinterpret_cast<sycl::uint4*>(io.output + base)[0] = sycl::uint4(packed[0], packed[1], packed[2], packed[3]);
            }
        });
    });
}

sycl::event gated_delta_replay(sycl::queue& queue, const GatedDeltaReplay& table, int keep, int qk_heads,
                               int value_heads, std::size_t conv_count, const sycl::event& dependency) {
    if (table.count <= 0 || table.count > gated_delta_replay_capacity || keep <= 0 || keep > 8 || qk_heads <= 0 ||
        value_heads <= 0 || value_heads % qk_heads != 0 || conv_count % 2)
        throw std::invalid_argument("Invalid gated delta replay");
    const std::size_t rows = std::size_t(value_heads) * 128;
    const std::size_t state_items = rows * 16, conv_items = conv_count / 2, per_layer = state_items + conv_items;
    const int heads_per_key = value_heads / qk_heads;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::range<1>{per_layer * std::size_t(table.count)}, [=](sycl::id<1> id) {
            const std::size_t layer_index = id[0] / per_layer, item = id[0] % per_layer;
            const auto& layer = table.layers[layer_index];
            if (item >= state_items) {
                const auto i = item - state_items;
                reinterpret_cast<std::uint32_t*>(layer.conv_destination)[i] =
                    reinterpret_cast<const std::uint32_t*>(layer.conv_source)[i];
                return;
            }
            const std::size_t row = item / 16;
            const int lane = int(item % 16), head = int(row / 128), key_head = head / heads_per_key;
            const auto* source = layer.base + row * 128;
            auto* destination = layer.out + row * 128;
            sycl::float4 a = reinterpret_cast<const sycl::float4*>(source)[lane];
            sycl::float4 b = reinterpret_cast<const sycl::float4*>(source + 64)[lane];
            float state[8] = {a.x(), a.y(), a.z(), a.w(), b.x(), b.y(), b.z(), b.w()};
            for (int token = 0; token < keep; ++token) {
                const float alpha = layer.alpha[std::size_t(token) * value_heads + head];
                const float delta = layer.delta[std::size_t(token) * rows + row];
                const auto* key = layer.key + (std::size_t(token) * qk_heads + key_head) * 128;
                const sycl::float4 ka = reinterpret_cast<const sycl::float4*>(key)[lane];
                const sycl::float4 kb = reinterpret_cast<const sycl::float4*>(key + 64)[lane];
                const float k[8] = {ka.x(), ka.y(), ka.z(), ka.w(), kb.x(), kb.y(), kb.z(), kb.w()};
                #pragma unroll
                for (int j = 0; j < 8; ++j) state[j] = sycl::fma(delta, k[j], alpha * state[j]);
            }
            reinterpret_cast<sycl::float4*>(destination)[lane] = sycl::float4(state[0], state[1], state[2], state[3]);
            reinterpret_cast<sycl::float4*>(destination + 64)[lane] = sycl::float4(state[4], state[5], state[6], state[7]);
        });
    });
}

}  // namespace shifter_native::ops::sycl_backend
