#pragma once
#include "shifter/kernels/sycl/common/dependency.h"
#include "shifter/kernels/sycl/common/bf16.h"
#include <algorithm>
#include <stdexcept>

namespace shifter_native::ops::sycl_backend {
// Scratch arrays have min(32, ceil(count / 256)) elements. Outputs have one.
inline sycl::event argmax_confidence(sycl::queue& queue, const std::uint16_t* logits, int head_rows,
                                    std::uint64_t* keys, float* sums, int* invalid,
                                    int* winner, float* confidence) {
    if (!logits || !keys || !sums || !invalid || !winner || !confidence || head_rows <= 0)
        throw std::invalid_argument("Invalid confidence reduction operands");
    constexpr int lanes = 256;
    const int blocks = std::min(32, (head_rows + lanes - 1) / lanes);
            auto* key_data = keys; auto* sum_data = sums; auto* invalid_data = invalid;
            auto first = queue.parallel_for(sycl::nd_range<1>{{std::size_t(blocks) * lanes}, {lanes}}, [=](sycl::nd_item<1> item) {
                const int lane = item.get_local_linear_id(), block = item.get_group_linear_id();
                std::uint64_t best = 0; bool bad = false;
                for (int i = block * lanes + lane; i < head_rows; i += blocks * lanes) {
                    unsigned bits = logits[i];
                    bad |= (bits & 0x7f80u) == 0x7f80u;
                    if ((bits & 0x7fffu) == 0) bits = 0;
                    const unsigned order = bits & 0x8000u ? (~bits & 0xffffu) : (bits ^ 0x8000u);
                    best = sycl::max(best, (std::uint64_t(order) << 32) | (0xffffffffu - unsigned(i)));
                }
                const auto group = item.get_group();
                best = sycl::reduce_over_group(group, best, sycl::maximum<std::uint64_t>());
                bad = sycl::any_of_group(group, bad);
                const int index = int(0xffffffffu - std::uint32_t(best));
                const float top = bf16_value(logits[index]);
                float total = 0;
                for (int i = block * lanes + lane; i < head_rows; i += blocks * lanes)
                    total += sycl::exp(bf16_value(logits[i]) - top);
                total = sycl::reduce_over_group(group, total, sycl::plus<float>());
                if (lane == 0) { key_data[block] = best; sum_data[block] = total; invalid_data[block] = bad; }
            });
            auto* selected = winner; auto* probability = confidence;
            return queue.submit([&](sycl::handler& h) {
                shifter_native::ops::sycl_backend::depends(h, first);
                h.parallel_for(sycl::nd_range<1>{{std::size_t(lanes)}, {lanes}}, [=](sycl::nd_item<1> item) {
                    const int lane = item.get_local_linear_id(); const auto group = item.get_group();
                    const auto key = lane < blocks ? key_data[lane] : std::uint64_t{0};
                    const auto best = sycl::reduce_over_group(group, key, sycl::maximum<std::uint64_t>());
                    const bool bad = sycl::any_of_group(group, lane < blocks && invalid_data[lane]);
                    const int index = int(0xffffffffu - std::uint32_t(best));
                    const float top = bf16_value(logits[index]);
                    float part = 0;
                    if (lane < blocks) {
                        const int local = int(0xffffffffu - std::uint32_t(key_data[lane]));
                        part = sum_data[lane] * sycl::exp(bf16_value(logits[local]) - top);
                    }
                    const float total = sycl::reduce_over_group(group, part, sycl::plus<float>());
                    if (lane == 0) { selected[0] = bad ? -1 : index; probability[0] = 1.0f / total; }
                });
            });

}
} // namespace shifter_native::ops::sycl_backend
