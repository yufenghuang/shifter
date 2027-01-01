#include "shifter/kernels/sycl/common/dependency.h"
#include "shifter/regions/shifter/qwen4_moe/sycl/gdn.h"

#include "shifter/kernels/sycl/common/bf16.h"
#include "shifter/kernels/sycl/common/ordered_sum.h"
#include "shifter/kernels/sycl/linear_attention/gated_delta.h"
#include "shifter/kernels/sycl/linear_attention/gated_delta_chunked.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace shifter_native::models::qwen4_moe::sycl_backend {
namespace {
using ops::sycl_backend::bf16_bits;
using ops::sycl_backend::bf16_value;

float sigmoid(float value) {
    return 1.0f / (1.0f + sycl::exp(-value));
}
}  // namespace

sycl::event gdn_window(sycl::queue& queue, GdnProjections input, GdnWeights weights, GdnState state,
                       GdnWorkspace work, float epsilon, std::uint16_t* output,
                       const std::optional<sycl::event>& dependency, const std::function<void()>& after_core) {
    const bool fp32_controls = input.fp32_decay_input && input.fp32_beta_input;
    if (bool(input.fp32_decay_input) != bool(input.fp32_beta_input) ||
        !input.qkv || !input.gate || (!fp32_controls && (!input.decay_input || !input.beta_input)) ||
        !weights.conv || !weights.log_decay || !weights.decay_bias || !weights.norm ||
        !state.history || !state.recurrence || !work.query || !work.key || !work.value ||
        !work.decay || !work.beta || !work.readout || !output || !(epsilon > 0.0f) ||
        input.tokens <= 0 || input.qk_heads <= 0 || input.value_heads <= 0 ||
        input.value_heads % input.qk_heads != 0 || input.key_width <= 0 || input.value_width <= 0)
        throw std::invalid_argument("Invalid Qwen4 GDN window");

    const auto qk_width = std::size_t(input.qk_heads) * input.key_width;
    const auto v_width = std::size_t(input.value_heads) * input.value_width;
    const auto channels = 2 * qk_width + v_width;
    const auto control_count = std::size_t(input.tokens) * input.value_heads;
    const bool chunked = work.chunk_scratch && !work.recurrence_prefixes &&
        ops::sycl_backend::gated_delta_chunked_supported(queue, input.tokens, input.qk_heads, input.value_heads,
                                                         input.key_width, input.value_width);
    // Long windows evaluated in chunks convolve inside the chunked kernels (one pass over the projected rows instead of a
    // convolution kernel that writes the query, key and value and kernels that read them back).
    static const bool unfused = std::getenv("SHIFTER_B70_NO_FUSED_GDN_CONV") != nullptr;
    const bool fused_conv = chunked && input.tokens >= 128 && !work.convolution_prefixes && !unfused;
    auto convolved = queue.submit([&](sycl::handler& h) {
        if (dependency) shifter_native::ops::sycl_backend::depends(h, *dependency);
        // Each item owns one channel's convolution history across the window.
        h.parallel_for(sycl::range<1>{std::max(channels, control_count)}, [=](sycl::id<1> i) {
            const auto channel = i[0];
            if (channel < channels && input.tokens < 128) {
                auto oldest = state.history[channel];
                auto middle = state.history[channels + channel];
                auto latest = state.history[2 * channels + channel];
                for (int t = 0; t < input.tokens; ++t) {
                    const auto current = input.qkv[t * channels + channel];
                    float sum = bf16_value(weights.conv[channel]) * bf16_value(oldest);
                    sum = sycl::fma(bf16_value(weights.conv[channels + channel]), bf16_value(middle), sum);
                    sum = sycl::fma(bf16_value(weights.conv[2 * channels + channel]), bf16_value(latest), sum);
                    sum = sycl::fma(bf16_value(weights.conv[3 * channels + channel]), bf16_value(current), sum);
                    const auto value = bf16_bits(sum * sigmoid(sum));
                    if (channel < qk_width)
                        work.query[t * qk_width + channel] = value;
                    else if (channel < 2 * qk_width)
                        work.key[t * qk_width + channel - qk_width] = value;
                    else
                        work.value[t * v_width + channel - 2 * qk_width] = value;
                    oldest = middle;
                    middle = latest;
                    latest = current;
                    if (work.convolution_prefixes) {
                        const auto base = std::size_t(t) * 3 * channels + channel;
                        work.convolution_prefixes[base] = oldest;
                        work.convolution_prefixes[base + channels] = middle;
                        work.convolution_prefixes[base + 2 * channels] = latest;
                    }
                }
                state.history[channel] = oldest;
                state.history[channels + channel] = middle;
                state.history[2 * channels + channel] = latest;
            }
            if (i[0] < control_count) {
                const auto head = i[0] % input.value_heads;
                const float alpha_input = fp32_controls ? input.fp32_decay_input[i] : bf16_value(input.decay_input[i]);
                const float beta_input = fp32_controls ? input.fp32_beta_input[i] : bf16_value(input.beta_input[i]);
                const float x = alpha_input + weights.decay_bias[head];
                work.decay[i] = -sycl::exp(weights.log_decay[head]) * (x > 20.0f ? x : sycl::log1p(sycl::exp(x)));
                const float beta = sigmoid(beta_input);
                work.beta[i] = fp32_controls ? beta : bf16_value(bf16_bits(beta));
            }
        });
    });
    const sycl::event first_kernel = convolved;
    sycl::event conv_kernel = convolved;
    if (input.tokens >= 128 && !fused_conv) {
        convolved = queue.submit([&](sycl::handler& h) {
            shifter_native::ops::sycl_backend::depends(h, convolved);
            h.parallel_for(sycl::range<1>{std::size_t(input.tokens) * channels}, [=](sycl::id<1> index) {
                const auto i = index[0], t = i / channels, channel = i % channels;
                const auto previous = [=](int back) {
                    return int(t) >= back ? input.qkv[(t - back) * channels + channel]
                                          : state.history[(3 + int(t) - back) * channels + channel];
                };
                const auto oldest = previous(3), middle = previous(2), latest = previous(1);
                const auto current = input.qkv[i];
                float sum = bf16_value(weights.conv[channel]) * bf16_value(oldest);
                sum = sycl::fma(bf16_value(weights.conv[channels + channel]), bf16_value(middle), sum);
                sum = sycl::fma(bf16_value(weights.conv[2 * channels + channel]), bf16_value(latest), sum);
                sum = sycl::fma(bf16_value(weights.conv[3 * channels + channel]), bf16_value(current), sum);
                const auto value = bf16_bits(sum * sigmoid(sum));
                if (channel < qk_width) work.query[t * qk_width + channel] = value;
                else if (channel < 2 * qk_width) work.key[t * qk_width + channel - qk_width] = value;
                else work.value[t * v_width + channel - 2 * qk_width] = value;
                if (work.convolution_prefixes) {
                    const auto base = t * 3 * channels + channel;
                    work.convolution_prefixes[base] = middle;
                    work.convolution_prefixes[base + channels] = latest;
                    work.convolution_prefixes[base + 2 * channels] = current;
                }
            });
        });
        conv_kernel = convolved;
        convolved = queue.submit([&](sycl::handler& h) {
            shifter_native::ops::sycl_backend::depends(h, convolved);
            h.parallel_for(sycl::range<1>{3 * channels}, [=](sycl::id<1> index) {
                const auto i = index[0];
                state.history[i] = input.qkv[(std::size_t(input.tokens - 3) * channels) + i];
            });
        });
    }
    if (work.fused_decode && ops::sycl_backend::gated_delta_decode_supported(
            queue, input.tokens, input.qk_heads, input.value_heads, input.key_width, input.value_width)) {
        const ops::sycl_backend::GatedDeltaDecodeInput decode{
            work.query, work.key, work.value, work.decay, work.beta, input.gate, weights.norm, input.tokens,
            input.qk_heads, input.value_heads, 1.0f / std::sqrt(float(input.key_width)), epsilon};
        const ops::sycl_backend::GatedDeltaDecodeIo io{
            state.recurrence, work.next_recurrence ? work.next_recurrence : state.recurrence, output,
            work.prefix_delta, work.prefix_alpha, work.prefix_key};
        return ops::sycl_backend::gated_delta_decode(queue, decode, io, convolved);
    }
    const ops::sycl_backend::GatedDeltaInput recurrence{
        work.query, work.key, work.value, work.decay, work.beta, input.tokens, input.qk_heads,
        input.value_heads, input.key_width, input.value_width, 1.0f / std::sqrt(float(input.key_width)), true};
    ops::sycl_backend::GatedDeltaChunkedInput chunk_input{
        work.query, work.key, work.value, work.decay, work.beta, input.tokens, input.qk_heads,
        input.value_heads, 1.0f / std::sqrt(float(input.key_width))};
    if (fused_conv) {
        chunk_input.qkv = input.qkv;
        chunk_input.history = state.history;
        chunk_input.conv = weights.conv;
    }
    auto readout = chunked
        ? ops::sycl_backend::gated_delta_chunked(queue, chunk_input, state.recurrence, work.readout, work.chunk_scratch, convolved)
        : ops::sycl_backend::gated_delta_recurrence(
              queue, recurrence, state.recurrence, work.readout, convolved,
              {work.normalized_query, work.normalized_key, work.recurrence_prefixes});

    if (after_core) after_core();
    if (fused_conv) {
        // The chunked kernels have read the old rows; the last three projected rows become the history.
        readout = queue.submit([&](sycl::handler& h) {
            shifter_native::ops::sycl_backend::depends(h, readout);
            h.parallel_for(sycl::range<1>{3 * channels}, [=](sycl::id<1> index) {
                const auto i = index[0];
                state.history[i] = input.qkv[(std::size_t(input.tokens - 3) * channels) + i];
            });
        });
    }
    static const bool profile = std::getenv("SHIFTER_B70_GDN_PROFILE") != nullptr;
    if (work.defer_output_norm) {
        if (profile && chunked && input.tokens >= 128) {   // diagnostic: stage durations of the chunked kernels (the output norm is fused elsewhere)
            readout.wait();
            const auto start = [](const sycl::event& e) { return double(e.get_profiling_info<sycl::info::event_profiling::command_start>()); };
            const auto end = [](const sycl::event& e) { return double(e.get_profiling_info<sycl::info::event_profiling::command_end>()); };
            const auto& stages = ops::sycl_backend::submission().stage_events;
            std::fprintf(stderr, "GDNPROF2 tokens %d | inputs %.1f | gap %.1f prepare %.1f | gap %.1f walk %.1f | total %.1f us\n",
                         input.tokens, (end(stages[0]) - start(stages[0])) / 1e3,
                         (start(stages[2]) - end(stages[0])) / 1e3, (end(stages[2]) - start(stages[2])) / 1e3,
                         (start(stages[3]) - end(stages[2])) / 1e3, (end(stages[3]) - start(stages[3])) / 1e3,
                         (end(stages[3]) - start(stages[0])) / 1e3);
        }
        return readout;
    }
    constexpr int lanes = 32;
    const auto rows = std::size_t(input.tokens) * input.value_heads;
    auto done = queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, readout);
        sycl::local_accessor<float> partials(sycl::range<1>{lanes}, h);
        h.parallel_for(sycl::nd_range<1>{{rows * lanes}, {lanes}}, [=](sycl::nd_item<1> item) {
            const auto lane = item.get_local_linear_id();
            const auto base = item.get_group_linear_id() * input.value_width;
            float sum = 0.0f;
            for (auto col = lane; col < std::size_t(input.value_width); col += lanes) {
                const float value = bf16_value(work.readout[base + col]);
                sum = sycl::fma(value, value, sum);
            }
            const float total = ops::sycl_backend::ordered_sum<lanes>(item, partials, sum);
            const float inverse = 1.0f / sycl::sqrt(total / input.value_width + epsilon);
            for (auto col = lane; col < std::size_t(input.value_width); col += lanes) {
                const auto i = base + col;
                const float value = bf16_value(work.readout[i]) * inverse * bf16_value(weights.norm[col]);
                output[i] = bf16_bits(value * sigmoid(bf16_value(input.gate[i])));
            }
        });
    });
    if (profile && chunked && input.tokens >= 128) {
        done.wait();
        const auto start = [](const sycl::event& e) { return double(e.get_profiling_info<sycl::info::event_profiling::command_start>()); };
        const auto end = [](const sycl::event& e) { return double(e.get_profiling_info<sycl::info::event_profiling::command_end>()); };
        const auto& stages = ops::sycl_backend::submission().stage_events;
        std::fprintf(stderr, "GDNPROF first %.1f conv %.1f (gap %.1f) hist %.1f\n", (end(first_kernel) - start(first_kernel)) / 1e3,
                     (end(conv_kernel) - start(conv_kernel)) / 1e3, (start(conv_kernel) - end(first_kernel)) / 1e3,
                     (end(convolved) - start(convolved)) / 1e3);
        std::fprintf(stderr, "GDNPROF tokens %d conv %.1f | gap %.1f norm %.1f | gap %.1f values %.1f | gap %.1f prepare %.1f | gap %.1f walk %.1f | gap %.1f gate %.1f | total %.1f us\n",
                     input.tokens, (end(convolved) - start(convolved)) / 1e3,
                     (start(stages[0]) - end(convolved)) / 1e3, (end(stages[0]) - start(stages[0])) / 1e3,
                     (start(stages[1]) - end(stages[0])) / 1e3, (end(stages[1]) - start(stages[1])) / 1e3,
                     (start(stages[2]) - end(stages[1])) / 1e3, (end(stages[2]) - start(stages[2])) / 1e3,
                     (start(stages[3]) - end(stages[2])) / 1e3, (end(stages[3]) - start(stages[3])) / 1e3,
                     (start(done) - end(stages[3])) / 1e3, (end(done) - start(done)) / 1e3,
                     (end(done) - start(convolved)) / 1e3);
    }
    return done;
}

}  // namespace shifter_native::models::qwen4_moe::sycl_backend
