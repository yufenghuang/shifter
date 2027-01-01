#pragma once
// What the engine hands to its kernels: operands, geometries and the split attention launch that several states share.
#include "device.h"
#include "shifter/native/host/sycl_overrides.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <utility>

namespace shifter_sycl::engine {

inline const shifter::host::SyclOverrides sycl_options;

struct FloatOutput {
    std::vector<float> values;
    FloatOutput() = default;
    FloatOutput(std::vector<float> data) : values(std::move(data)) {}
    FloatOutput(const float* begin, const float* end) : values(begin, end) {}
};

using Extent = std::array<uint64_t, 2>;

struct Projection {
    uint32_t columns, rows, row_offset, bits, row_stride, block_stride, scale_stride, uses_signs, tokens, mapped_rows;
    uint32_t output_stride{}, output_offset{};  // sections of one projection may share an output row
    uint32_t code_layout{};  // activation codes: 0 = [token][columns], 1 = fragment order (see dense_a8_gemm16)
};

struct PackedOperand {
    size_t weights, scales;
    int64_t signs;
    uint32_t columns, first_row, rows, bits;
    int64_t book, second_book;
};

// Memory the native prefill reads or writes in place: its address and size.
using MemoryRange = std::pair<uint64_t, uint64_t>;
inline MemoryRange memory_of(const Buffer& buffer) { return {reinterpret_cast<std::uintptr_t>(buffer.handle), buffer.allocated}; }

struct IndexScore {
    uint32_t rows, blocks, stride;
};

struct IndexSelection {
    uint32_t rows, stride, blocks, ratio, budget, block_limit;
};


struct RecurrenceGeometry {
    uint32_t qk_heads, value_heads, value_width, tokens;
    float query_scale, epsilon;
};
struct IngressTreeGeometry {                    // of a window that may be a draft tree (kernels/gdn_ingress.cpp)
    RecurrenceGeometry shape;
    uint32_t pending = 0, back = 0, tree = 0;
};

// Slot-aware GDN kernels: consecutive tokens with the same slot form one sequential run.
struct SlotGeometry {
    uint32_t slots[16];
    uint32_t qk_heads, value_heads, value_width, tokens;
    float query_scale, epsilon;
    uint32_t history_stride, state_stride;
};

struct GdnNormGeometry {
    uint32_t value_heads, value_width, tokens, sigmoid_gate;
    float epsilon;
};

// Split-K decode attention (attn_split) for `rows` query rows that each have their own history (the rows of several
// sequences, or the verification rows of one): attn_split computes the partial softmax state of one chunk of positions per
// workgroup and attn_combine merges them. `views` are the bindings of the attention dispatch (0 queries, 3 cache, 4 pages,
// 5 shortlists, 6 gates, 7 output, 8 slot table {position, cacheBase, pageBase, listBase}); binding 1 receives the partials.
// `count_max` is the largest number of positions of a row. Returns false, with nothing recorded, when the kernels are missing.
// The split kernel discards empty groups and combine uses the live row count.
// Keep the single-split epilogue distinct. Padding only changes scratch stride.
static uint32_t graph_splits(uint32_t splits) {
    return splits == 1 ? 1 : (splits + 15u) & ~15u;
}

// The partition of a split-K dispatch; `ok` is false when record_split_attention would record nothing.
struct SplitPlan {
    bool ok{};
    uint32_t chunk{}, splits{};
};

// The chunk (positions per split) and the split count of `rows` rows whose longest history has `count_max` positions;
// `compact` pads the count to a multiple of 16 (the decode graph replays one partition for a range of positions).
static SplitPlan split_geometry(const Device& device, uint32_t rows, uint32_t count_max, bool compact) {
    // About `target` splits per row and KV head: one or two 32-position tiles per workgroup (latency bound) for a single
    // row, fewer splits when several rows already fill the GPU.
    const uint32_t target = rows == 1 ? 32 : rows == 2 ? 22 : rows <= 4 ? 16 : 9;
    // The partition sets the summation order, so rows computed at different widths agree bit for bit only with a fixed chunk:
    // consistent decoding has one. 128 positions are as fast
    // as the partition by row count on the B70; 256 cost 0.2-0.4 ms a pass. Dense histories end at 2,051 positions (17 splits).
    constexpr uint32_t consistent_chunk = 128;

    const uint32_t chunk = device.consistent_attention && count_max <= 64 * consistent_chunk ? consistent_chunk
                                        : 32 * std::max<uint32_t>(1, static_cast<uint32_t>(std::lround(count_max / (32.0 * target))));
    // Never one split in consistent decoding: a single split has a kernel path of its own, so every sequence that grew past the
    // first chunk had its verification graphs captured again (0.4 ms a round over the six short prompts).
    const uint32_t active = std::max((count_max + chunk - 1) / chunk, device.consistent_attention ? 2u : 1u);
    return {true, chunk, compact ? graph_splits(active) : active};
}

static SplitPlan plan_split_attention(const Device& device, const KernelSet& dispatch, uint32_t rows, uint32_t count_max,
                                      uint32_t heads, uint32_t kv_heads, const char* split_name = "attn_split") {
    const auto split = dispatch.find(split_name);
    const auto combine = dispatch.find("attn_combine");
    if (!split || !combine || !rows || rows > (device.wide_decode ? 32u : 16u) || !count_max || heads != 8 * kv_heads) return {};
    const auto plan = split_geometry(device, rows, count_max, device.capturing() && device.inventory.compact);
    constexpr uint32_t max_splits = 64;
    if (plan.splits > max_splits) return {};
    return plan;
}

// `split_name` selects the attn_split kernel: "attn_split_qcodes" reads the codes that prepare_append_qcodes stored in the query buffer.
bool record_split_attention(Device& device, KernelSet& dispatch, std::array<View, 9> views,
                            uint32_t rows, uint32_t count_max, uint32_t heads, uint32_t kv_heads, uint32_t list_stride,
                            uint32_t list_capacity, const char* split_name = "attn_split", uint32_t tree = 0, uint32_t start = 0) {
    const auto plan = plan_split_attention(device, dispatch, rows, count_max, heads, kv_heads, split_name);
    if (!plan.ok) return false;
    const auto split = dispatch.find(split_name);
    const auto combine = dispatch.find("attn_combine");
    const uint32_t chunk = plan.chunk, splits = plan.splits;
    constexpr uint32_t max_splits = 64;
    struct Push { uint32_t heads, kv_heads, tokens, frontier, shortlist_stride, shortlist_capacity, chunk, splits, tree, start; };
    const Push push{heads, kv_heads, tree == shifter::window_tree::kInTable ? rows : 0u, 0, list_stride, list_capacity, chunk, splits, tree, start};
    if (splits > 1) {
        const uint64_t need = uint64_t(16) * heads * max_splits * 260 * sizeof(float);     // or 32 rows of 32 splits
        if (!device.attention_partials) {
            device.attention_partials = std::shared_ptr<void>(storage_buffer(device, need, false).release(),
                                                              [](void* buffer) { delete static_cast<Buffer*>(buffer); });
            device.attention_partials_bytes = need;
        }
        if (device.attention_partials_bytes < uint64_t(rows) * heads * splits * 260 * sizeof(float)) return false;
        views[1] = {static_cast<Buffer*>(device.attention_partials.get())->handle, 0, device.attention_partials_bytes};
    }
    dispatch.bind(views);
    dispatch.record(device.commands, 0, split, push, splits, kv_heads, rows);
    if (splits > 1) {
        device.order();
        dispatch.record(device.commands, 0, combine, push, heads, rows);
    }
    return true;
}

// See GdnState::allow_repeat. The SYCL engine repeats windows unless SHIFTER_VERIFY_REPEAT=0.
bool verify_repeat_default() {
    const char* value = sycl_options.sycl_verify_repeat.get();
    return !value || !*value || std::atoi(value) != 0;
}

}  // namespace shifter_sycl::engine
