#include "shifter/kernels/sycl/common/dependency.h"
#include "shifter/regions/shifter/qwen4_moe/sycl/experts.h"

#include "shifter/kernels/sycl/common/bf16.h"

#include <stdexcept>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

namespace shifter_native::models::qwen4_moe::sycl_backend {
namespace {

using ops::sycl_backend::bf16_bits;
using ops::sycl_backend::bf16_value;
constexpr int max_paths = 32;

float rounded(float value) {
    return bf16_value(bf16_bits(value));
}

float sigmoid(float value) {
    return 1.0f / (1.0f + sycl::exp(-value));
}

}  // namespace

sycl::event select_routes(sycl::queue& queue, const std::uint16_t* logits, int tokens, int stride,
                          int experts, int paths, int* ids, float* coefficients, float* shared,
                          const sycl::event& dependency) {
    if (!logits || !ids || !coefficients || !shared || tokens <= 0 ||
        paths <= 0 || paths > max_paths || paths > experts || stride <= experts)
        throw std::invalid_argument("Invalid Qwen4 expert routing operands");
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::range<1>{std::size_t(tokens)}, [=](sycl::id<1> i) {
            const auto token = i[0];
            const auto* row = logits + token * stride;
            int selected[max_paths];
            float scores[max_paths];
            for (int rank = 0; rank < paths; ++rank) {
                int best = -1;
                float highest = 0.0f;
                for (int expert = 0; expert < experts; ++expert) {
                    bool used = false;
                    for (int previous = 0; previous < rank; ++previous)
                        used |= selected[previous] == expert;
                    const float candidate = bf16_value(row[expert]);
                    if (!used && (best < 0 || candidate > highest)) {
                        best = expert;
                        highest = candidate;
                    }
                }
                selected[rank] = best;
                scores[rank] = highest;
            }
            const float peak = scores[0];
            float total = 0.0f;
            for (int rank = 0; rank < paths; ++rank) {
                scores[rank] = scores[rank] == peak ? 1.0f : sycl::exp(scores[rank] - peak);
                total += scores[rank];
            }
            for (int rank = 0; rank < paths; ++rank) {
                int sorted = 0;
                for (int other = 0; other < paths; ++other) sorted += selected[other] < selected[rank];
                const auto position = token * paths + sorted;
                ids[position] = selected[rank];
                coefficients[position] = scores[rank] / total;
            }
            shared[token] = sigmoid(bf16_value(row[experts]));
        });
    });
}

sycl::event project_and_select_routes(sycl::queue& queue, const std::uint16_t* input,
    const std::uint16_t* weights, const std::uint16_t* shared_weights, int tokens, int width,
    int experts, int paths, int* ids, float* coefficients, float* shared, const sycl::event& dependency, bool split_projection) {
    constexpr int base_lanes = 512;
    if (!input || !weights || !shared_weights || !ids || !coefficients || !shared ||
        tokens <= 0 || width <= 0 || experts <= 0 || experts >= base_lanes ||
        (split_projection && 3 * (experts + 1) > 1024) || paths <= 0 || paths > max_paths || paths > experts)
        throw std::invalid_argument("Invalid fused Qwen4 expert router operands");
    const auto submit = [&]<bool Split>() { constexpr int lanes = Split ? 1024 : 512; return queue.submit([&](sycl::handler& handler) {
        shifter_native::ops::sycl_backend::depends(handler, dependency);
        sycl::local_accessor<std::uint16_t> logits(sycl::range<1>{lanes}, handler);
        sycl::local_accessor<float> split_sums;
        if constexpr (Split) split_sums = sycl::local_accessor<float>(sycl::range<1>{lanes}, handler);
        sycl::local_accessor<std::uint32_t> candidates(sycl::range<1>{lanes}, handler);
        sycl::local_accessor<int> selected(sycl::range<1>{max_paths}, handler);
        handler.parallel_for(sycl::nd_range<1>{{std::size_t(tokens) * lanes}, {lanes}},
            [=](sycl::nd_item<1> item) {
                const int lane = item.get_local_linear_id();
                const auto token = item.get_group_linear_id();
                if constexpr (Split) {
                    if (lane < 3 * (experts + 1)) {
                        const int expert = lane / 3, part = lane % 3;
                        const auto* row = expert == experts ? shared_weights : weights + std::size_t(expert) * width;
                        float sum = 0.0f;
                        const int begin = width * part / 3, end = width * (part + 1) / 3;
                        for (int col = begin; col < end; ++col)
                            sum = sycl::fma(bf16_value(input[token * width + col]), bf16_value(row[col]), sum);
                        split_sums[lane] = sum;
                    }
                    sycl::group_barrier(item.get_group());
                    if (lane <= experts) logits[lane] = bf16_bits((split_sums[3 * lane] + split_sums[3 * lane + 1]) + split_sums[3 * lane + 2]);
                } else if (lane <= experts) {
                    const auto* row = lane == experts ? shared_weights : weights + std::size_t(lane) * width;
                    float sum = 0.0f;
                    for (int col = 0; col < width; ++col)
                        sum = sycl::fma(bf16_value(input[token * width + col]), bf16_value(row[col]), sum);
                    logits[lane] = bf16_bits(sum);
                }
                sycl::group_barrier(item.get_group());
                const bool has_nan = sycl::any_of_group(item.get_group(),
                    lane < experts && sycl::isnan(bf16_value(logits[lane])));
                if (has_nan) {
                    // Keep the original ordered comparison semantics for NaNs.
                    if (lane == 0) {
                        for (int rank = 0; rank < paths; ++rank) selected[rank] = -1;
                        for (int expert = 0; expert < experts; ++expert) {
                            const float candidate = bf16_value(logits[expert]);
                            for (int rank = 0; rank < paths; ++rank) {
                                if (selected[rank] >= 0 && !(candidate > bf16_value(logits[selected[rank]]))) continue;
                                for (int i = paths - 1; i > rank; --i) selected[i] = selected[i - 1];
                                selected[rank] = expert;
                                break;
                            }
                        }
                    }
                } else {
                    const auto subgroup = item.get_sub_group();
                    const auto subgroup_lane = subgroup.get_local_linear_id();
                    const auto subgroup_width = subgroup.get_local_linear_range();
                    const auto subgroup_id = subgroup.get_group_linear_id();
                    const auto subgroup_count = subgroup.get_group_linear_range();
                    for (int rank = 0; rank < paths; ++rank) {
                        bool used = false;
                        for (int previous = 0; previous < rank; ++previous) used |= selected[previous] == lane;
                        std::uint32_t key = 0;
                        if (lane < experts && !used) {
                            std::uint32_t bits = logits[lane];
                            if ((bits & 0x7fffu) == 0) bits = 0;  // Treat signed zero as a tie.
                            const auto ordered = (bits & 0x8000u) ? (~bits & 0xffffu) : (bits ^ 0x8000u);
                            key = (ordered << 16) | (0xffffu - std::uint32_t(lane));
                        }
                        const auto subgroup_best = sycl::reduce_over_group(subgroup, key, sycl::maximum<std::uint32_t>{});
                        if (subgroup_lane == 0) candidates[subgroup_id] = subgroup_best;
                        sycl::group_barrier(item.get_group());
                        if (subgroup_id == 0) {
                            std::uint32_t partial = 0;
                            for (auto i = subgroup_lane; i < subgroup_count; i += subgroup_width)
                                partial = sycl::max(partial, candidates[i]);
                            const auto best = sycl::reduce_over_group(subgroup, partial, sycl::maximum<std::uint32_t>{});
                            if (lane == 0) selected[rank] = int(0xffffu - (best & 0xffffu));
                        }
                        sycl::group_barrier(item.get_group());
                    }
                }
                if (lane != 0) return;
                float scores[max_paths];
                for (int rank = 0; rank < paths; ++rank) scores[rank] = bf16_value(logits[selected[rank]]);
                const float peak = scores[0];
                float total = 0.0f;
                for (int rank = 0; rank < paths; ++rank) {
                    scores[rank] = scores[rank] == peak ? 1.0f : sycl::exp(scores[rank] - peak);
                    total += scores[rank];
                }
                for (int rank = 0; rank < paths; ++rank) {
                    int sorted = 0;
                    for (int other = 0; other < paths; ++other) sorted += selected[other] < selected[rank];
                    const auto position = token * paths + sorted;
                    ids[position] = selected[rank];
                    coefficients[position] = scores[rank] / total;
                }
                shared[token] = sigmoid(bf16_value(logits[experts]));
            });
    }); };
    return split_projection ? submit.template operator()<true>() : submit.template operator()<false>();
}

sycl::event select_routes_parallel(sycl::queue& queue, const std::uint16_t* input_logits, int tokens, int stride,
    int experts, int paths, int* ids, float* coefficients, float* shared, const sycl::event& dependency) {
    constexpr int lanes = 512;
    if (!input_logits || !ids || !coefficients || !shared || tokens <= 0 || experts <= 0 || experts >= lanes ||
        stride <= experts || paths <= 0 || paths > max_paths || paths > experts)
        throw std::invalid_argument("Invalid parallel router selection");
    return queue.submit([&](sycl::handler& handler) {
        shifter_native::ops::sycl_backend::depends(handler, dependency);
        sycl::local_accessor<std::uint16_t> logits(sycl::range<1>{lanes}, handler);
        sycl::local_accessor<std::uint32_t> candidates(sycl::range<1>{lanes}, handler);
        sycl::local_accessor<int> selected(sycl::range<1>{max_paths}, handler);
        handler.parallel_for(sycl::nd_range<1>{{std::size_t(tokens) * lanes}, {lanes}}, [=](sycl::nd_item<1> item) {
                const int lane = item.get_local_linear_id();
                const auto token = item.get_group_linear_id();
                if (lane <= experts) logits[lane] = input_logits[token * stride + lane];
                sycl::group_barrier(item.get_group());
                const bool has_nan = sycl::any_of_group(item.get_group(),
                    lane < experts && sycl::isnan(bf16_value(logits[lane])));
                if (has_nan) {
                    // Keep the original ordered comparison semantics for NaNs.
                    if (lane == 0) {
                        for (int rank = 0; rank < paths; ++rank) selected[rank] = -1;
                        for (int expert = 0; expert < experts; ++expert) {
                            const float candidate = bf16_value(logits[expert]);
                            for (int rank = 0; rank < paths; ++rank) {
                                if (selected[rank] >= 0 && !(candidate > bf16_value(logits[selected[rank]]))) continue;
                                for (int i = paths - 1; i > rank; --i) selected[i] = selected[i - 1];
                                selected[rank] = expert;
                                break;
                            }
                        }
                    }
                } else {
                    const auto subgroup = item.get_sub_group();
                    const auto subgroup_lane = subgroup.get_local_linear_id();
                    const auto subgroup_width = subgroup.get_local_linear_range();
                    const auto subgroup_id = subgroup.get_group_linear_id();
                    const auto subgroup_count = subgroup.get_group_linear_range();
                    for (int rank = 0; rank < paths; ++rank) {
                        bool used = false;
                        for (int previous = 0; previous < rank; ++previous) used |= selected[previous] == lane;
                        std::uint32_t key = 0;
                        if (lane < experts && !used) {
                            std::uint32_t bits = logits[lane];
                            if ((bits & 0x7fffu) == 0) bits = 0;  // Treat signed zero as a tie.
                            const auto ordered = (bits & 0x8000u) ? (~bits & 0xffffu) : (bits ^ 0x8000u);
                            key = (ordered << 16) | (0xffffu - std::uint32_t(lane));
                        }
                        const auto subgroup_best = sycl::reduce_over_group(subgroup, key, sycl::maximum<std::uint32_t>{});
                        if (subgroup_lane == 0) candidates[subgroup_id] = subgroup_best;
                        sycl::group_barrier(item.get_group());
                        if (subgroup_id == 0) {
                            std::uint32_t partial = 0;
                            for (auto i = subgroup_lane; i < subgroup_count; i += subgroup_width)
                                partial = sycl::max(partial, candidates[i]);
                            const auto best = sycl::reduce_over_group(subgroup, partial, sycl::maximum<std::uint32_t>{});
                            if (lane == 0) selected[rank] = int(0xffffu - (best & 0xffffu));
                        }
                        sycl::group_barrier(item.get_group());
                    }
                }
                if (lane != 0) return;
                float scores[max_paths];
                for (int rank = 0; rank < paths; ++rank) scores[rank] = bf16_value(logits[selected[rank]]);
                const float peak = scores[0];
                float total = 0.0f;
                for (int rank = 0; rank < paths; ++rank) {
                    scores[rank] = scores[rank] == peak ? 1.0f : sycl::exp(scores[rank] - peak);
                    total += scores[rank];
                }
                for (int rank = 0; rank < paths; ++rank) {
                    int sorted = 0;
                    for (int other = 0; other < paths; ++other) sorted += selected[other] < selected[rank];
                    const auto position = token * paths + sorted;
                    ids[position] = selected[rank];
                    coefficients[position] = scores[rank] / total;
                }
                shared[token] = sigmoid(bf16_value(logits[experts]));
            });
    });
}

sycl::event select_routes_window(sycl::queue& queue, const std::uint16_t* input_logits, int tokens, int stride,
    int experts, int paths, int* ids, float* coefficients, float* shared, int* route_info,
    const sycl::event& dependency) {
    constexpr int lanes = 16, per_lane = 16, window_paths = 8, max_tokens = 4;
    if (!input_logits || !ids || !coefficients || !shared || !route_info || tokens <= 0 || tokens > max_tokens ||
        experts <= 0 || experts > lanes * per_lane || stride <= experts || paths != window_paths)
        throw std::invalid_argument("Invalid window router selection");
    return queue.submit([&](sycl::handler& handler) {
        shifter_native::ops::sycl_backend::depends(handler, dependency);
        sycl::local_accessor<int> staged(sycl::range<1>{max_tokens * window_paths}, handler);
        sycl::local_accessor<int> fallback(sycl::range<1>{max_tokens * window_paths}, handler);
        // One sub-group per token selects its paths with register-only reductions; one work-group keeps all
        // tokens together so the paths that share an expert can be matched afterwards.
        handler.parallel_for(sycl::nd_range<1>{{std::size_t(tokens) * lanes}, {std::size_t(tokens) * lanes}},
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
                const auto subgroup = item.get_sub_group();
                const int lane = int(subgroup.get_local_linear_id());
                const int token = int(subgroup.get_group_linear_id());
                const auto* row = input_logits + std::size_t(token) * stride;
                std::uint32_t key[per_lane];
                bool nan = false;
                #pragma unroll
                for (int j = 0; j < per_lane; ++j) {
                    const int expert = lane * per_lane + j;
                    key[j] = 0;
                    if (expert < experts) {
                        std::uint32_t bits = row[expert];
                        nan |= sycl::isnan(bf16_value(std::uint16_t(bits)));
                        if ((bits & 0x7fffu) == 0) bits = 0;  // Treat signed zero as a tie.
                        const auto ordered = (bits & 0x8000u) ? (~bits & 0xffffu) : (bits ^ 0x8000u);
                        key[j] = (ordered << 16) | (0xffffu - std::uint32_t(expert));
                    }
                }
                int selected[window_paths];
                if (!sycl::any_of_group(subgroup, nan)) {
                    #pragma unroll
                    for (int rank = 0; rank < window_paths; ++rank) {
                        std::uint32_t best = 0;
                        #pragma unroll
                        for (int j = 0; j < per_lane; ++j) best = sycl::max(best, key[j]);
                        best = sycl::reduce_over_group(subgroup, best, sycl::maximum<std::uint32_t>{});
                        selected[rank] = int(0xffffu - (best & 0xffffu));
                        #pragma unroll
                        for (int j = 0; j < per_lane; ++j) key[j] = key[j] == best ? 0u : key[j];
                    }
                } else {
                    // Keep the original ordered comparison semantics for NaNs.
                    if (lane == 0) {
                        int* slot = &fallback[token * window_paths];
                        for (int rank = 0; rank < window_paths; ++rank) slot[rank] = -1;
                        for (int expert = 0; expert < experts; ++expert) {
                            const float candidate = bf16_value(row[expert]);
                            for (int rank = 0; rank < window_paths; ++rank) {
                                if (slot[rank] >= 0 && !(candidate > bf16_value(row[slot[rank]]))) continue;
                                for (int i = window_paths - 1; i > rank; --i) slot[i] = slot[i - 1];
                                slot[rank] = expert;
                                break;
                            }
                        }
                    }
                    sycl::group_barrier(subgroup);
                    #pragma unroll
                    for (int rank = 0; rank < window_paths; ++rank) selected[rank] = fallback[token * window_paths + rank];
                }
                float scores[window_paths];
                #pragma unroll
                for (int rank = 0; rank < window_paths; ++rank) scores[rank] = bf16_value(row[selected[rank]]);
                const float peak = scores[0];
                float total = 0.0f;
                #pragma unroll
                for (int rank = 0; rank < window_paths; ++rank) {
                    scores[rank] = scores[rank] == peak ? 1.0f : sycl::exp(scores[rank] - peak);
                    total += scores[rank];
                }
                #pragma unroll
                for (int rank = 0; rank < window_paths; ++rank) {
                    int sorted = 0;
                    #pragma unroll
                    for (int other = 0; other < window_paths; ++other) sorted += selected[other] < selected[rank];
                    if (lane == rank) {
                        const int position = token * window_paths + sorted;
                        ids[position] = selected[rank];
                        coefficients[position] = scores[rank] / total;
                        staged[position] = selected[rank];
                    }
                }
                if (lane == 0) shared[token] = sigmoid(bf16_value(row[experts]));
                sycl::group_barrier(item.get_group());
                // Paths that picked the same expert share one read of its weights: duplicates are served in groups of
                // three by the first path of each group. Entry: -1 for a served path, otherwise the number of
                // followers (2 bits) and their path indices (5 bits each).
                const int linear = int(item.get_local_linear_id()), count = tokens * window_paths;
                if (linear < count) {
                    const int expert = staged[linear];
                    int earlier = 0, followers = 0, first = 0, second = 0;
                    for (int other = 0; other < count; ++other) {
                        if (other == linear || staged[other] != expert) continue;
                        if (other < linear) ++earlier;
                        else if (followers < 2) { (followers == 0 ? first : second) = other; ++followers; }
                    }
                    route_info[linear] = (earlier % 3) ? -1 : (followers | (first << 2) | (second << 7));
                }
            });
    });
}

sycl::event select_routes_subgroup(sycl::queue& queue, const std::uint16_t* input_logits, int tokens, int stride,
    int experts, int paths, int* ids, float* coefficients, float* shared, const sycl::event& dependency) {
    constexpr int lanes = 16, per_lane = 16, window_paths = 8;
    if (!input_logits || !ids || !coefficients || !shared || tokens <= 0 || experts <= 0 || experts > lanes * per_lane ||
        stride <= experts || paths != window_paths)
        throw std::invalid_argument("Invalid sub-group router selection");
    return queue.submit([&](sycl::handler& handler) {
        shifter_native::ops::sycl_backend::depends(handler, dependency);
        // One sub-group per token, register-only reductions (the decode-window selection without the cross-token matching).
        handler.parallel_for(sycl::nd_range<1>{{std::size_t(tokens) * lanes}, {lanes}},
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
                const auto subgroup = item.get_sub_group();
                const int lane = int(subgroup.get_local_linear_id());
                const std::size_t token = item.get_group_linear_id();
                const auto* row = input_logits + token * stride;
                std::uint32_t key[per_lane];
                bool nan = false;
                #pragma unroll
                for (int j = 0; j < per_lane; ++j) {
                    const int expert = lane * per_lane + j;
                    key[j] = 0;
                    if (expert < experts) {
                        std::uint32_t bits = row[expert];
                        nan |= sycl::isnan(bf16_value(std::uint16_t(bits)));
                        if ((bits & 0x7fffu) == 0) bits = 0;  // Treat signed zero as a tie.
                        const auto ordered = (bits & 0x8000u) ? (~bits & 0xffffu) : (bits ^ 0x8000u);
                        key[j] = (ordered << 16) | (0xffffu - std::uint32_t(expert));
                    }
                }
                int selected[window_paths];
                if (!sycl::any_of_group(subgroup, nan)) {
                    #pragma unroll
                    for (int rank = 0; rank < window_paths; ++rank) {
                        std::uint32_t best = 0;
                        #pragma unroll
                        for (int j = 0; j < per_lane; ++j) best = sycl::max(best, key[j]);
                        best = sycl::reduce_over_group(subgroup, best, sycl::maximum<std::uint32_t>{});
                        selected[rank] = int(0xffffu - (best & 0xffffu));
                        #pragma unroll
                        for (int j = 0; j < per_lane; ++j) key[j] = key[j] == best ? 0u : key[j];
                    }
                } else {
                    // Original sequential semantics for NaN logits (the first candidate wins ties and NaN never displaces it).
                    int picks[window_paths];
                    if (lane == 0) {
                        for (int rank = 0; rank < window_paths; ++rank) {
                            int best = -1;
                            float highest = 0.0f;
                            for (int expert = 0; expert < experts; ++expert) {
                                bool used = false;
                                for (int previous = 0; previous < rank; ++previous) used |= picks[previous] == expert;
                                const float candidate = bf16_value(row[expert]);
                                if (!used && (best < 0 || candidate > highest)) { best = expert; highest = candidate; }
                            }
                            picks[rank] = best;
                        }
                    }
                    #pragma unroll
                    for (int rank = 0; rank < window_paths; ++rank) selected[rank] = sycl::select_from_group(subgroup, picks[rank], 0);
                }
                float scores[window_paths];
                #pragma unroll
                for (int rank = 0; rank < window_paths; ++rank) scores[rank] = bf16_value(row[selected[rank]]);
                const float peak = scores[0];
                float total = 0.0f;
                #pragma unroll
                for (int rank = 0; rank < window_paths; ++rank) {
                    scores[rank] = scores[rank] == peak ? 1.0f : sycl::exp(scores[rank] - peak);
                    total += scores[rank];
                }
                #pragma unroll
                for (int rank = 0; rank < window_paths; ++rank) {
                    int sorted = 0;
                    #pragma unroll
                    for (int other = 0; other < window_paths; ++other) sorted += selected[other] < selected[rank];
                    if (lane == rank) {
                        const std::size_t position = token * window_paths + sorted;
                        ids[position] = selected[rank];
                        coefficients[position] = scores[rank] / total;
                    }
                }
                if (lane == 0) shared[token] = sigmoid(bf16_value(row[experts]));
            });
    });
}

sycl::event project_router_rows(sycl::queue& queue, const std::uint16_t* input,
    const std::uint16_t* weights, const std::uint16_t* shared_weights, int tokens, int width,
    int experts, std::uint16_t* logits, const sycl::event& dependency) {
    constexpr int lanes = 16, step = 8;
    if (!input || !weights || !shared_weights || !logits || tokens <= 0 || tokens > 4 || width <= 0 ||
        width % (lanes * step) || experts <= 0)
        throw std::invalid_argument("Invalid row-per-sub-group router projection");
    const int stride = experts + 1;
    const auto submit = [&]<int Tokens>() { return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        // One sub-group per router row; the row is read once and applied to every token.
        h.parallel_for(sycl::nd_range<1>{{std::size_t(stride) * lanes}, {lanes}},
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
                const int row = item.get_group_linear_id();
                const int lane = item.get_local_linear_id();
                const auto* w = row == experts ? shared_weights : weights + std::size_t(row) * width;
                float sum[Tokens]{};
                #pragma unroll 4
                for (int col = lane * step; col < width; col += lanes * step) {
                    const auto packed = *reinterpret_cast<const sycl::uint4*>(w + col);
                    float values[step];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        values[2 * i] = bf16_value(std::uint16_t(packed[i] & 0xFFFFu));
                        values[2 * i + 1] = bf16_value(std::uint16_t(packed[i] >> 16));
                    }
                    #pragma unroll
                    for (int token = 0; token < Tokens; ++token) {
                        const auto x = *reinterpret_cast<const sycl::uint4*>(input + std::size_t(token) * width + col);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            sum[token] = sycl::fma(bf16_value(std::uint16_t(x[i] & 0xFFFFu)), values[2 * i], sum[token]);
                            sum[token] = sycl::fma(bf16_value(std::uint16_t(x[i] >> 16)), values[2 * i + 1], sum[token]);
                        }
                    }
                }
                const auto sg = item.get_sub_group();
                #pragma unroll
                for (int token = 0; token < Tokens; ++token) {
                    float total = sum[token];
                    for (int shift = 8; shift > 0; shift /= 2) total += sycl::permute_group_by_xor(sg, total, shift);
                    if (lane == 0) logits[std::size_t(token) * stride + row] = bf16_bits(total);
                }
            });
    }); };
    if (tokens == 1) return submit.template operator()<1>();
    if (tokens == 2) return submit.template operator()<2>();
    if (tokens == 3) return submit.template operator()<3>();
    return submit.template operator()<4>();
}

sycl::event project_router_split4(sycl::queue& queue, const std::uint16_t* input,
    const std::uint16_t* weights, const std::uint16_t* shared_weights, int tokens, int width,
    int experts, std::uint16_t* logits, const sycl::event& dependency) {
    constexpr int lanes = 16, parts = 4;
    if (!input || !weights || !shared_weights || !logits || tokens <= 0 || width <= 0 || experts <= 0)
        throw std::invalid_argument("Invalid four-part router projection");
    const int stride = experts + 1, groups = (stride + 3) / 4;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{{std::size_t(tokens) * groups * lanes}, {lanes}},
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
                const auto group = item.get_group_linear_id(), token = group / groups;
                const int row = (group % groups) * 4 + item.get_local_linear_id() / parts;
                const int part = item.get_local_linear_id() % parts;
                float sum = 0.0f;
                if (row < stride) {
                    const auto* w = row == experts ? shared_weights : weights + std::size_t(row) * width;
                    for (int col = width * part / parts; col < width * (part + 1) / parts; ++col)
                        sum = sycl::fma(bf16_value(input[token * width + col]), bf16_value(w[col]), sum);
                }
                const auto sg = item.get_sub_group();
                sum += sycl::permute_group_by_xor(sg, sum, 2);
                sum += sycl::permute_group_by_xor(sg, sum, 1);
                if (!part && row < stride) logits[token * stride + row] = bf16_bits(sum);
            });
    });
}

sycl::event project_router_xmx(sycl::queue& queue, const std::uint16_t* input,
    const std::uint16_t* weights, const std::uint16_t* shared_weights, int tokens, int width,
    int experts, sycl::ext::oneapi::bfloat16* packed, std::uint16_t* logits, const sycl::event& dependency) {
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    using BF = sycl::ext::oneapi::bfloat16;
    constexpr int m = 8, n = 16, k = 16, lanes = 16;
    if (!input || !weights || !shared_weights || !packed || !logits || tokens <= 0 ||
        width <= 0 || width % k || experts <= 0) throw std::invalid_argument("Invalid XMX router geometry");
    const int stride = experts + 1, padded = (stride + n - 1) / n * n;
    const auto ready = queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::range<1>{std::size_t(width) * padded}, [=](sycl::id<1> id) {
            const auto index = id[0];
            const int depth = int(index / (padded * 2)) * 2 + int(index % 2);
            const int row = int((index / 2) % padded);
            const float value = row < experts ? bf16_value(weights[std::size_t(row) * width + depth]) :
                row == experts ? bf16_value(shared_weights[depth]) : 0.0f;
            packed[index] = BF(value);
        });
    });
    const auto submit = [&]<bool Tail>() { return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, ready);
        sycl::local_accessor<BF> a_storage(sycl::range<1>{m * k}, h);
        sycl::local_accessor<float> out_storage(sycl::range<1>{m * n}, h);
        h.parallel_for(sycl::nd_range<2>{{std::size_t((tokens + m - 1) / m), std::size_t(padded / n * lanes)}, {1, lanes}},
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(lanes)]] {
                const auto sg = item.get_sub_group();
                const int lane = item.get_local_linear_id(), t = item.get_group(0) * m, row = item.get_group(1) * n;
                mx::joint_matrix<sycl::sub_group, BF, mx::use::a, m, k, mx::layout::row_major> a;
                mx::joint_matrix<sycl::sub_group, BF, mx::use::b, k, n, mx::layout::ext_intel_packed> b;
                mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, m, n> acc;
                mx::joint_matrix_fill(sg, acc, 0.0f);
                for (int depth = 0; depth < width; depth += k) {
                    for (int i = lane; i < m * k; i += lanes) {
                        if constexpr (Tail)
                            a_storage[i] = t + i / k < tokens ? BF(bf16_value(input[std::size_t(t + i / k) * width + depth + i % k])) : BF(0.0f);
                        else a_storage[i] = BF(bf16_value(input[std::size_t(t + i / k) * width + depth + i % k]));
                    }
                    sycl::group_barrier(sg);
                    mx::joint_matrix_load(sg, a, a_storage.get_multi_ptr<sycl::access::decorated::no>(), k);
                    const auto* b_ptr = packed + std::size_t(depth) * padded + row * 2;
                    auto bp = sycl::address_space_cast<sycl::access::address_space::global_space,
                        sycl::access::decorated::no>(b_ptr);
                    mx::joint_matrix_load(sg, b, bp, padded * 2);
                    mx::joint_matrix_mad(sg, acc, a, b, acc);
                    sycl::group_barrier(sg);
                }
                mx::joint_matrix_store(sg, acc, out_storage.get_multi_ptr<sycl::access::decorated::no>(), n, mx::layout::row_major);
                sycl::group_barrier(sg);
                for (int i = lane; i < m * n; i += lanes) {
                    if (row + i % n < stride && (!Tail || t + i / n < tokens))
                        logits[std::size_t(t + i / n) * stride + row + i % n] = bf16_bits(out_storage[i]);
                }
            });
    }); };
    return tokens % m ? submit.template operator()<true>() : submit.template operator()<false>();
}

sycl::event expert_swiglu(sycl::queue& queue, const std::uint16_t* gate, const std::uint16_t* up,
                          std::uint16_t* output, std::size_t elements, const sycl::event& dependency) {
    if (!gate || !up || !output || !elements)
        throw std::invalid_argument("Invalid Qwen4 expert SwiGLU operands");
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::range<1>{elements}, [=](sycl::id<1> i) {
            const float value = bf16_value(gate[i]);
            output[i] = bf16_bits(rounded(value * sigmoid(value)) * bf16_value(up[i]));
        });
    });
}

sycl::event expert_swiglu_interleaved(sycl::queue& queue, const std::uint16_t* gate_up,
                                      std::uint16_t* output, int paths, int width,
                                      const sycl::event& dependency) {
    if (!gate_up || !output || paths <= 0 || width <= 0)
        throw std::invalid_argument("Invalid Qwen4 interleaved expert SwiGLU operands");
    return queue.submit([&](sycl::handler& handler) {
        shifter_native::ops::sycl_backend::depends(handler, dependency);
        handler.parallel_for(sycl::range<1>{std::size_t(paths) * width}, [=](sycl::id<1> i) {
            const auto path = i[0] / width;
            const auto column = i[0] % width;
            const auto offset = path * 2 * width + column;
            const float value = bf16_value(gate_up[offset]);
            output[i] = bf16_bits(rounded(value * sigmoid(value)) * bf16_value(gate_up[offset + width]));
        });
    });
}

sycl::event reduce_experts(sycl::queue& queue, const std::uint16_t* routed, const float* coefficients,
                           const std::uint16_t* shared, const float* shared_coefficients,
                           int tokens, int paths, int width, std::uint16_t* output,
                           const int* order, const sycl::event& dependency) {
    if (!routed || !coefficients || !shared || !shared_coefficients || !output ||
        tokens <= 0 || paths <= 0 || paths > max_paths || width <= 0)
        throw std::invalid_argument("Invalid Qwen4 expert reduction operands");
    if (width % 8 == 0 && paths == 8) {
        // Eight channels (one 16-byte vector) per work-item: the path loads are independent, so they overlap, and the
        // routed rows are read as whole cache-line fragments.
        const int vectors = width / 8;
        return queue.submit([&](sycl::handler& h) {
            shifter_native::ops::sycl_backend::depends(h, dependency);
            h.parallel_for(sycl::range<1>{std::size_t(tokens) * vectors}, [=](sycl::id<1> i) {
                const std::size_t token = i[0] / vectors;
                const std::size_t column = (i[0] % vectors) * 8;
                constexpr int P = 8;
                sycl::uint4 rows[P];
                float factors[P];
                #pragma unroll
                for (int path = 0; path < P; ++path) {
                    {
                        const auto logical = token * paths + path;
                        const auto physical = order ? std::size_t(order[logical]) : logical;
                        rows[path] = *reinterpret_cast<const sycl::uint4*>(routed + physical * width + column);
                        factors[path] = rounded(coefficients[logical]);
                    }
                }
                const sycl::uint4 shared_row = *reinterpret_cast<const sycl::uint4*>(shared + token * width + column);
                const float shared_factor = rounded(shared_coefficients[token]);
                float sum[8] = {};
                #pragma unroll
                for (int path = 0; path < P; ++path) {
                    {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float low = sycl::bit_cast<float>(std::uint32_t(rows[path][j]) << 16);
                            const float high = sycl::bit_cast<float>(std::uint32_t(rows[path][j]) & 0xffff0000u);
                            sum[2 * j] = rounded(sum[2 * j] + rounded(low * factors[path]));
                            sum[2 * j + 1] = rounded(sum[2 * j + 1] + rounded(high * factors[path]));
                        }
                    }
                }
                sycl::uint4 result;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float low = sycl::bit_cast<float>(std::uint32_t(shared_row[j]) << 16);
                    const float high = sycl::bit_cast<float>(std::uint32_t(shared_row[j]) & 0xffff0000u);
                    const std::uint32_t a = bf16_bits(sum[2 * j] + rounded(low * shared_factor));
                    const std::uint32_t b = bf16_bits(sum[2 * j + 1] + rounded(high * shared_factor));
                    result[j] = a | (b << 16);
                }
                *reinterpret_cast<sycl::uint4*>(output + token * width + column) = result;
            });
        });
    }
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::range<1>{std::size_t(tokens) * width}, [=](sycl::id<1> i) {
            const auto index = i[0];
            const auto token = index / width;
            const auto channel = index % width;
            float sum = 0.0f;
            for (int path = 0; path < paths; ++path) {
                const auto logical = token * paths + path;
                const auto physical = order ? std::size_t(order[logical]) : logical;
                const float value = bf16_value(routed[physical * width + channel]);
                sum = rounded(sum + rounded(value * rounded(coefficients[logical])));
            }
            const float shared_value = rounded(bf16_value(shared[index]) * rounded(shared_coefficients[token]));
            output[index] = bf16_bits(sum + shared_value);
        });
    });
}

sycl::event moe_scatter_finalize(sycl::queue& queue, float* accumulator, const std::uint16_t* shared,
                                 const float* shared_coefficients, int tokens, int width, std::uint16_t* output,
                                 const sycl::event& dependency) {
    if (!accumulator || !shared || !shared_coefficients || !output || tokens <= 0 || width <= 0 || width % 8 != 0)
        throw std::invalid_argument("Invalid Qwen4 scatter finalization operands");
    const int vectors = width / 8;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::range<1>{std::size_t(tokens) * vectors}, [=](sycl::id<1> i) {
            const std::size_t token = i[0] / vectors;
            const std::size_t column = (i[0] % vectors) * 8;
            float* sums = accumulator + token * width + column;
            const sycl::float4 low = *reinterpret_cast<const sycl::float4*>(sums);
            const sycl::float4 high = *reinterpret_cast<const sycl::float4*>(sums + 4);
            const sycl::uint4 shared_row = *reinterpret_cast<const sycl::uint4*>(shared + token * width + column);
            const float shared_factor = rounded(shared_coefficients[token]);
            float sum[8] = {low[0], low[1], low[2], low[3], high[0], high[1], high[2], high[3]};
            sycl::uint4 result;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float a = sycl::bit_cast<float>(std::uint32_t(shared_row[j]) << 16);
                const float b = sycl::bit_cast<float>(std::uint32_t(shared_row[j]) & 0xffff0000u);
                const std::uint32_t x = bf16_bits(sum[2 * j] + rounded(a * shared_factor));
                const std::uint32_t y = bf16_bits(sum[2 * j + 1] + rounded(b * shared_factor));
                result[j] = x | (y << 16);
            }
            *reinterpret_cast<sycl::uint4*>(output + token * width + column) = result;
            *reinterpret_cast<sycl::float4*>(sums) = sycl::float4(0.0f);
            *reinterpret_cast<sycl::float4*>(sums + 4) = sycl::float4(0.0f);
        });
    });
}

}  // namespace shifter_native::models::qwen4_moe::sycl_backend
