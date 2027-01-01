#pragma once
// Keys and values of the full attention layers in the protected INT8 format, resident or read back from RAM.
#include "operands.h"
#include "sparse_index.h"
#include "shifter/recipes/types/sycl/intel/native/pass/collect.h"

#include <algorithm>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace shifter_sycl::engine {

class ProtectedAttentionState {
public:
    // The states of the slots of one layer share an arena: ONE cache buffer (slot s at s * cache_bytes_), one identity page
    // table and one set of kernels, so a decode step can attend for all slots in a few dispatches.
    struct Arena {
        std::unique_ptr<Buffer> cache, pages;
        uint64_t cache_range{};
        std::shared_ptr<KernelSet> dispatch, prepare, flash;
    };

    ProtectedAttentionState(const std::string& uuid, uint32_t heads, uint32_t kv_heads, uint32_t capacity)
        : ProtectedAttentionState(uuid, heads, kv_heads, capacity, nullptr) {}

    ProtectedAttentionState(const std::string& uuid, uint32_t heads, uint32_t kv_heads, uint32_t capacity, Device* device,
                            std::shared_ptr<Arena> arena = nullptr, uint32_t slot = 0, uint32_t arena_slots = 1,
                            bool host_cache = false)
        : device_(device ? *device : owned_device_), shape_{heads, kv_heads, 0, 0, 0, 0}, capacity_(capacity),
          arena_(std::move(arena)), slot_(slot) {
        if (!heads || !kv_heads || heads % kv_heads || !capacity || capacity > 262144)
            throw std::invalid_argument("invalid protected attention geometry");
        if (!device) device_.open(uuid);
        if (uint64_t(heads) + kv_heads > max_groups_x)
            throw std::invalid_argument("protected attention head count exceeds device limits");
        const auto page_count = (capacity + 63) / 64;
        cache_bytes_ = uint64_t(page_count) * 64 * kv_heads * 129 * sizeof(uint32_t);
        page_bytes_ = uint64_t(page_count) * sizeof(uint32_t);
        if (arena_) {
            if (!arena_->cache) {
                arena_->cache = allocate(cache_bytes_ * arena_slots, host_cache, host_cache);
                arena_->cache_range = cache_bytes_ * arena_slots;
                arena_->pages = allocate(page_bytes_);
                auto* page_map = static_cast<uint32_t*>(arena_->pages->mapped);
                for (uint32_t page = 0; page < page_count; ++page) page_map[page] = page;
            }
        } else {
            cache_ = allocate(cache_bytes_, host_cache, host_cache);
            pages_ = allocate(page_bytes_);
            auto* page_map = static_cast<uint32_t*>(pages_->mapped);
            for (uint32_t page = 0; page < page_count; ++page) page_map[page] = page;
        }
        if (arena_ && arena_->dispatch) {
            dispatch_ = arena_->dispatch;
            prepare_ = arena_->prepare;
            flash_ = arena_->flash;
            return;
        }
        dispatch_ = std::make_shared<KernelSet>(device_);
        dispatch_->operand_slots(1);
        // the wave32-only decode kernels below (attn_split, the slot kernels) need 32-lane subgroups wherever the driver may
        // compile a 128/256-thread group as SIMD16 (Xe2): pin them
        const char* append = "protected_append_rdna4";
        const char* attention = "protected_attention_rdna4";
        dispatch_->prepare = dispatch_->build(std::string(append), append);
        const auto attention_file = "protected_attention_packed";
        dispatch_->project = dispatch_->build(attention_file, attention);
        if (heads == 8 * kv_heads) {
            const std::lock_guard lock(device_.execution);
            {
                auto sparse = dispatch_->build("protected_attention_m8", "protected_attention_m8");
                dispatch_->extra["protected_attention_m8"] = sparse;
            }
        }
        // Cooperative-matrix prefill attention: one wave per 2 query rows x the 8 query heads of one KV head.
        prepare_ = std::make_shared<KernelSet>(device_);
        prepare_->operand_slots(1);
        prepare_->project = prepare_->build("prepare_qkv", "prepare_qkv");
        // Decode steps and verification rows attend with the split-K kernels (a serial chain over the positions is latency bound).
        if (heads == 8 * kv_heads) {
            dispatch_->build_extra("attn_split", "attn_split");
            dispatch_->build_extra("attn_combine", "attn_combine");
            // reads the query codes written by the query-head groups of prepare_append_qcodes
            dispatch_->build_extra("attn_split_qcodes", "attn_split");
        }
        // The query, gate and RoPE preparation of a prefill chunk runs inside the wmma attention kernels (rotary 64); only the keys
        // are prepared separately.
        // Decode kernels for a whole step of rows (one token per sequence) in one dispatch each, addressed by a slot table.
        dispatch_->build_extra("protected_append_slots", "protected_append_slots");
        dispatch_->build_extra("protected_attention_slots_u3", "protected_attention_slots");
        dispatch_->build_extra("protected_attention_slots_u2", "protected_attention_slots");
        prepare_->build_extra("prepare_qkv_slots", "prepare_qkv_slots");
        prepare_->build_extra("prepare_append_slots", "prepare_qkv_slots");
        prepare_->build_extra("prepare_append_qcodes", "prepare_qkv_slots");
        open_flash();
        if (arena_) {
            arena_->dispatch = dispatch_;
            arena_->prepare = prepare_;
            arena_->flash = nullptr;
        }
    }

    // `slots` states of one layer on one arena (a standalone state each when the arena would exceed the buffer limit).
    static std::vector<std::unique_ptr<ProtectedAttentionState>> create_slots(
            Device& device, uint32_t heads, uint32_t kv_heads, uint32_t capacity, uint32_t slots,
            bool host_cache) {
        if (!slots || slots > 64) throw std::invalid_argument("invalid attention slot count");
        const auto page_count = (uint64_t(capacity) + 63) / 64;
        const auto cache_bytes = uint64_t(page_count) * 64 * kv_heads * 129 * sizeof(uint32_t);
        std::shared_ptr<Arena> arena;
        if (slots > 1 && cache_bytes * slots <= max_operand)
            arena = std::make_shared<Arena>();
        std::vector<std::unique_ptr<ProtectedAttentionState>> states;
        for (uint32_t slot = 0; slot < slots; ++slot)
            states.push_back(std::make_unique<ProtectedAttentionState>(device.uuid, heads, kv_heads, capacity,
                                                                       &device, arena, slot, slots, host_cache));
        return states;
    }

    FloatOutput advance(std::span<const float> q, std::span<const float> k, std::span<const float> v,
                               std::span<const float> gate, const std::vector<uint32_t>& shortlist) {
        return advance_impl(q, k, v, gate, shortlist, {}, {}, 0, 0, 0, nullptr);
    }

    void reset() {
        const std::lock_guard lock(device_.execution);
        shape_.frontier = 0;
        failed_ = false;
    }

    uint32_t position() {
        const std::lock_guard lock(device_.execution);
        return shape_.frontier;
    }

    // Speculative rollback (mtp): the cache entries of a position are self-contained, so rewinding is a frontier change.
    void set_frontier(uint32_t frontier) {
        const std::lock_guard lock(device_.execution);
        if (frontier > capacity_) throw std::invalid_argument("attention frontier exceeds the capacity");
        shape_.frontier = frontier;
        failed_ = false;
    }
    // The keys and values of `count` positions from `from` on take the places from `to` on: rows of an accepted path of a draft tree. Inside a region of the caller.
    void record_move(uint32_t from, uint32_t to, uint32_t count) {
        if (from + count > capacity_ || to + count > from) throw std::invalid_argument("invalid attention positions");
        const uint64_t bytes = uint64_t(shape_.kv_heads) * 129 * sizeof(uint32_t);      // the pages are in order (page_map)
        const auto cache = cache_view();
        record_history_copy(device_, cache.base, cache.offset + from * bytes, cache.base, cache.offset + to * bytes, count * bytes);
    }
    std::vector<uint64_t> test_digests(uint32_t spare) {      // the cache up to the frontier and `spare` rows after it
        const std::lock_guard lock(device_.execution);
        const auto cache = cache_view();
        const auto rows = uint64_t(shape_.frontier) + spare;
        return {shape_.frontier, digest_of(device_, cache.base, cache.offset, std::min(cache.range, rows * shape_.kv_heads * 516))};
    }

private:
    friend class WeightStore;

    struct Geometry { uint32_t heads, kv_heads, tokens, frontier, shortlist_stride, shortlist_capacity; };
    // Geometry plus the preparation constants of the attention kernels that prepare their own queries.
    struct FusedGeometry {
        uint32_t heads, kv_heads, tokens, frontier, shortlist_stride, shortlist_capacity, rotary;
        float theta, epsilon;
    };
    struct Preparation { uint32_t heads, kv_heads, frontier, rotary; float theta, epsilon; uint32_t tree = 0; };

    struct ProjectedBindings {
        View qg, k, v, q_gain, k_gain, output;
    };

    void open_flash() {
        return;
    }

    std::array<ScratchView, 7> record_projected(uint32_t tokens, uint32_t rotary, float theta, float epsilon,
                                               const ProjectedBindings& input, const QsaIndexState* index) {
        if (failed_) throw std::runtime_error("attention state requires reset after failure");
        if (!tokens || tokens > capacity_ - shape_.frontier ||
            tokens > max_groups)
            throw std::invalid_argument("attention chunk exceeds capacity");
        auto shape = shape_;
        shape.tokens = tokens;
        const auto query_bytes = uint64_t(tokens) * shape.heads * 256 * sizeof(float);
        const auto key_bytes = uint64_t(tokens) * shape.kv_heads * 256 * sizeof(float);
        const bool wmma = tokens >= 16 && !device_.wide_decode && dispatch_->find("protected_attention_wmma_dense");
        // Three-axis positions exist in the separate preparation only.
        const auto axes = device_.rope_axes;
        const bool fused = wmma && rotary == 64 && !axes.base && dispatch_->find("protected_attention_wmma_dense_fused");
        std::array<ScratchView, 7> work{fused ? ScratchView{} : scratch_view(device_, query_bytes),
                                      scratch_view(device_, key_bytes),
                                      fused ? ScratchView{} : scratch_view(device_, query_bytes), ScratchView{}};
        const auto q = work[0].view, k = work[1].view, gate = work[2].view, out = input.output;
        // A prompt chunk attends over a copy of the history in the card's memory where the cache is in RAM: its rows would read every position over
        // PCIe again and again. The new rows go back when they have been used. Without room for the copy the kernels read RAM.
        const auto home = cache_view();
        const uint64_t row_bytes = uint64_t(shape.kv_heads) * 129 * sizeof(uint32_t);       // the pages are in order (page_map)
        const uint64_t copied = row_bytes * (uint64_t(shape.frontier) + tokens);
        const bool visiting = in_ram() && tokens >= 64 && !device_.capturing() && copied <= max_operand && !over_budget(device_, copied);
        if (visiting) {
            work[4] = scratch_view(device_, copied);
            if (shape.frontier) record_history_copy(device_, home.base, home.offset, work[4].view.base, work[4].view.offset, row_bytes * shape.frontier);
        }
        const View cache = visiting ? work[4].view : home;
        const auto take_back = [&] {
            const uint64_t before = row_bytes * shape.frontier;
            if (visiting) record_history_copy(device_, work[4].view.base, work[4].view.offset + before, home.base, home.offset + before, row_bytes * tokens);
        };
        auto selection = index ? index->selection_view(device_, shape.frontier, tokens) : QsaIndexState::Selection{};
        shape.shortlist_stride = selection.stride;
        shape.shortlist_capacity = selection.capacity;
        if (wmma && shape.shortlist_capacity)   // merged shortlists of row pairs, 1032 words each
            work[3] = scratch_view(device_, uint64_t((tokens + 1) / 2) * 1032 * sizeof(uint32_t));
        if (fused) {
            // Keys are prepared here; the attention kernel normalizes, rotates and rounds the queries of its rows itself and reads the
            // gate from the projection (binding 0 = [row][head][query 256, gate 256]; binding 6 = the query norm weight).
            prepare_->bind({input.qg, input.k, input.q_gain, input.k_gain, out, k, out, out, out});
            dispatch_->bind({input.qg, k, input.v, cache, pages_view(),
                             selection.view.base ? selection.view : out, input.q_gain, out,
                             work[3].view.base ? work[3].view : out});
            const Preparation prep_shape{shape.heads, shape.kv_heads, shape.frontier, rotary, theta, epsilon};
            prepare_->record(device_.commands, 0, prepare_->find("prepare_k"), prep_shape, shape.kv_heads, tokens);
            compute_visibility();
            const FusedGeometry fused_shape{shape.heads, shape.kv_heads, shape.tokens, shape.frontier,
                                            shape.shortlist_stride, shape.shortlist_capacity, rotary, theta, epsilon};
            dispatch_->record(device_.commands, 0, dispatch_->prepare, fused_shape, shape.kv_heads, shape.tokens);
            compute_visibility();
            const uint32_t pairs = (shape.tokens + 1) / 2;
            if (shape.shortlist_capacity) {
                dispatch_->record(device_.commands, 0, dispatch_->find("qsa_union_build"), fused_shape, pairs, 1);
                compute_visibility();
                dispatch_->record(device_.commands, 0, dispatch_->find("protected_attention_wmma_sparse_fused"), fused_shape,
                                  pairs, shape.kv_heads);
            } else {
                dispatch_->record(device_.commands, 0, dispatch_->find("protected_attention_wmma_dense_fused"), fused_shape,
                                  pairs, shape.kv_heads);
            }
            take_back();
            return work;
        }
        // Temporary paired K and planar V for the first large chunk only.
        // The regular paged cache remains authoritative for later chunks and decode.
        const bool paired = !wmma && shape.frontier == 0 && tokens >= 2048 &&
                            tokens <= 8192 && dispatch_->find("protected_attention_pair");
        if (paired)
            work[3] = scratch_view(device_, uint64_t((tokens + 1) & ~1u) * shape.kv_heads * 129 * sizeof(uint32_t));
        if (axes.base && !prepare_->find("prepare_qkv_axes"))
            prepare_->build_alias("prepare_qkv_axes", "prepare_qkv");
        prepare_->bind({input.qg, input.k, input.q_gain, input.k_gain, q, k, gate, out, axes.base ? axes : out});
        dispatch_->bind({q, k, input.v, cache, pages_view(),
                         selection.view.base ? selection.view : out, gate, out, work[3].view.base ? work[3].view : out});
        const uint32_t tree = device_.window_tree;               // kernels/attn_common.h: window_position
        if (tree && (axes.base || wmma || tokens > 8 || !dispatch_->find("attn_split"))) throw std::logic_error("a draft tree needs the split attention");
        const Preparation prep_shape{shape.heads, shape.kv_heads, shape.frontier, rotary, theta, epsilon, tree};
        prepare_->record(device_.commands, 0, axes.base ? prepare_->find("prepare_qkv_axes") : prepare_->project, prep_shape,
                         shape.heads + shape.kv_heads, tokens);
        compute_visibility();
        if (!wmma && tokens <= (device_.wide_decode ? 32u : 16u) && dispatch_->find("attn_split")) {
            // Decode / verification rows: row r attends over the positions up to frontier + r.
            constexpr uint32_t dense_row = 0xffffffffu;
            work[3] = scratch_view(device_, uint64_t(tokens) * 16, true);
            auto* table = static_cast<uint32_t*>(work[3].buffer->mapped);
            uint32_t count_max = 0;
            for (uint32_t row = 0; row < tokens; ++row) {
                const bool sparse = selection.view.base && shape.shortlist_capacity;
                table[row * 4 + 0] = shape.frontier + shifter::window_tree::depth(tree, row);       // kernels/attn_split.cpp: RowInfo
                table[row * 4 + 1] = 0;
                table[row * 4 + 2] = 0;
                table[row * 4 + 3] = sparse ? row * shape.shortlist_stride : dense_row;
                count_max = std::max(count_max, sparse ? shape.shortlist_capacity : shape.frontier + row + 1);
            }
            dispatch_->record(device_.commands, 0, dispatch_->prepare, shape, shape.kv_heads, shape.tokens);
            compute_visibility();
            if (record_split_attention(device_, *dispatch_,
                    {q, k, input.v, cache, pages_view(), selection.view.base ? selection.view : out, gate, out,
                     work[3].view}, tokens, count_max, shape.heads, shape.kv_heads, shape.shortlist_stride,
                    shape.shortlist_capacity, "attn_split", tree, shape.frontier))
                return work;
            dispatch_->record(device_.commands, 0, dispatch_->project, shape, shape.heads, shape.tokens);
            return work;
        }
        if (paired) {
            dispatch_->record(device_.commands, 0, dispatch_->find("protected_append_pair"), shape, shape.kv_heads, tokens);
            compute_visibility();
            dispatch_->record(device_.commands, 0, dispatch_->find("protected_attention_pair"), shape,
                              shape.kv_heads, (tokens + 1) / 2);
        } else record_cache(shape, wmma);
        take_back();
        return work;
    }

    FloatOutput advance_impl(std::span<const float> q, std::span<const float> k, std::span<const float> v,
                                    std::span<const float> gate, const std::vector<uint32_t>& shortlist,
                                    std::span<const float> q_norm, std::span<const float> k_norm,
                                    uint32_t rotary, float theta, float epsilon, const QsaIndexState* qsa_index) {
        const std::lock_guard lock(device_.execution);
        if (failed_) throw std::runtime_error("attention state requires reset after failure");
        const auto query_width = size_t(shape_.heads) * 256;
        const auto source_width = rotary ? 2 * query_width : query_width;
        const auto tokens = q.size() / source_width;
        if (!tokens || tokens > capacity_ - shape_.frontier ||
            tokens > max_groups ||
            q.size() % source_width || (!rotary && q.size() != gate.size()) ||
            k.size() != tokens * shape_.kv_heads * 256 || v.size() != k.size() || shortlist.size() % tokens ||
            shortlist.size() / tokens > capacity_ || (qsa_index && !shortlist.empty()))
            throw std::invalid_argument("protected attention operands do not match the sequence");
        auto shape = shape_;
        shape.tokens = static_cast<uint32_t>(tokens);
        shape.shortlist_stride = static_cast<uint32_t>(shortlist.size() / tokens);
        shape.shortlist_capacity = shape.shortlist_stride;
        const std::array<std::span<const float>, 4> inputs{q, k, v, gate};
        std::array<ScratchPool::Lease, 4> storage;
        const auto query_bytes = uint64_t(tokens * query_width) * sizeof(float);
        const auto result = scratch_buffer(device_, query_bytes, true);
        const auto selection_bytes = uint64_t(shortlist.size()) * sizeof(uint32_t);
        auto selection = selection_bytes ? scratch_buffer(device_, selection_bytes, true) : ScratchPool::Lease{};
        if (selection) std::memcpy(selection->mapped, shortlist.data(), selection_bytes);
        const View out{result->handle, 0, query_bytes};
        std::array<View, 9> views{
            out, out, out, cache_view(), pages_view(),
            selection ? View{selection->handle, 0, selection_bytes} : out, out, out, out};
        if (qsa_index) {
            const auto direct = qsa_index->selection_view(device_, shape.frontier, shape.tokens);
            if (direct.view.base) {
                views[5] = direct.view;
                shape.shortlist_stride = direct.stride;
                shape.shortlist_capacity = direct.capacity;
            }
        }
        constexpr std::array<size_t, 4> binding{0, 1, 2, 6};
        for (size_t i = 0; i < inputs.size(); ++i) {
            const uint64_t bytes = inputs[i].size() * sizeof(float);
            if (!bytes) continue;
            storage[i] = scratch_buffer(device_, bytes, true);
            std::memcpy(storage[i]->mapped, inputs[i].data(), bytes);
            views[binding[i]] = {storage[i]->handle, 0, bytes};
        }
        std::array<ScratchPool::Lease, 5> prepared;
        if (rotary) {
            constexpr uint64_t norm_bytes = 256 * sizeof(float);
            const auto key_bytes = uint64_t(k.size()) * sizeof(float);
            prepared[0] = scratch_buffer(device_, norm_bytes, true);
            prepared[1] = scratch_buffer(device_, norm_bytes, true);
            prepared[2] = scratch_buffer(device_, query_bytes);
            prepared[3] = scratch_buffer(device_, key_bytes);
            prepared[4] = scratch_buffer(device_, query_bytes);
            std::memcpy(prepared[0]->mapped, q_norm.data(), norm_bytes);
            std::memcpy(prepared[1]->mapped, k_norm.data(), norm_bytes);
            const View q_in = views[0], k_in = views[1];
            views[0] = {prepared[2]->handle, 0, query_bytes};
            views[1] = {prepared[3]->handle, 0, key_bytes};
            views[6] = {prepared[4]->handle, 0, query_bytes};
            prepare_->bind({q_in, k_in, {prepared[0]->handle, 0, norm_bytes}, {prepared[1]->handle, 0, norm_bytes},
                            views[0], views[1], views[6], out, out});
        }
        dispatch_->bind(views);
        device_.begin();
        if (rotary) {
            const Preparation prep_shape{shape.heads, shape.kv_heads, shape.frontier, rotary, theta, epsilon};
            prepare_->record(device_.commands, 0, prepare_->project, prep_shape, shape.heads + shape.kv_heads, shape.tokens);
            compute_visibility();
        }
        record_cache(shape);
        finish(shape.tokens);
        const auto* output = static_cast<const float*>(result->mapped);
        return {output, output + tokens * query_width};
    }

    void compute_visibility() {
        device_.order();
    }

    void record_cache(const Geometry& shape, bool wmma = false) {
        dispatch_->record(device_.commands, 0, dispatch_->prepare, shape, shape.kv_heads, shape.tokens);
        compute_visibility();
        if (!wmma) {
            const auto m8 = shape.tokens >= 128 ? dispatch_->find("protected_attention_m8") : KernelRef{};
            dispatch_->record(device_.commands, 0, m8 ? m8 : dispatch_->project, shape,
                              m8 ? shape.kv_heads : shape.heads, m8 ? (shape.tokens + 1) / 2 : shape.tokens);
            return;
        }
        const uint32_t pairs = (shape.tokens + 1) / 2;
        if (shape.shortlist_capacity) {
            dispatch_->record(device_.commands, 0, dispatch_->find("qsa_union_build"), shape, pairs, 1);
            compute_visibility();
            dispatch_->record(device_.commands, 0, dispatch_->find("protected_attention_wmma_sparse"), shape, pairs,
                              shape.kv_heads);
        } else {
            dispatch_->record(device_.commands, 0, dispatch_->find("protected_attention_wmma_dense"), shape, pairs,
                              shape.kv_heads);
        }
    }

    void finish(uint32_t tokens, bool defer = false) {
        device_.order();
        failed_ = true;
        if (defer) device_.end_region();
        else device_.submit();
        shape_.frontier += tokens;
        failed_ = false;
    }

    // `system_only`: RAM the GPU reads over PCIe, for KV history that is not kept in VRAM.
    std::unique_ptr<Buffer> allocate(uint64_t bytes, bool host = true, bool system_only = false) const {
        if (bytes > max_operand)
            throw std::invalid_argument("protected attention cache or operand exceeds the storage-buffer limit");
        const shifter_native::RegionScope region(device_.regions.state.id());
        return storage_buffer(device_, bytes, host);
    }

public:
    // The cache a native prefill writes directly (kv516 rows: key 256 | value 256 | key scale 2 | value scale 2,
    // row = position * kv_heads + head): (address, bytes; for a part of a buffer also its offset and size).
    std::tuple<uint64_t, uint64_t, uint64_t, uint64_t> prefill_cache() const {
        const std::lock_guard lock(device_.execution);
        const auto& buffer = arena_ ? *arena_->cache : *cache_;
        const auto own = cache_view();
        return {uint64_t(reinterpret_cast<std::uintptr_t>(buffer.handle)), uint64_t(buffer.allocated), own.offset, own.range};
    }
    void adopt_prefill(uint32_t n) {
        const std::lock_guard lock(device_.execution);
        if (n > capacity_) throw std::invalid_argument("invalid SYCL attention state");
        shape_.frontier = n;
    }
    // The native attention half layer on this cache (native/pass/attention.h). The caller holds the device's lock. False: a cache that is not in device
    // memory, other heads, a failed state, or gains that no pass has uploaded yet.
    bool native_state(uint32_t rows, shifter_sycl::native::pass::CollectedAttention& a) const {
        const auto& cache = arena_ ? arena_->cache : cache_;
        if (failed_ || !cache || cache->mapped || !q_norm_ || !k_norm_ || shape_.heads != 16 || shape_.kv_heads != 2 || rows > capacity_ - shape_.frontier) return false;
        const auto at = [](const Buffer& buffer, uint64_t offset) { return reinterpret_cast<uint32_t*>(buffer.handle + offset); };
        a.cache = at(*cache, cache_view().offset);
        a.pages = at(arena_ ? *arena_->pages : *pages_, 0);
        a.q_gain = reinterpret_cast<const float*>(at(*q_norm_, 0));
        a.k_gain = reinterpret_cast<const float*>(at(*k_norm_, 0));
        a.capacity = capacity_;
        a.frontier = shape_.frontier;
        return true;
    }
private:

    bool in_ram() const { return (arena_ ? arena_->cache : cache_)->mapped; }
    View cache_view() const {
        return arena_ ? View{arena_->cache->handle, uint64_t(slot_) * cache_bytes_, cache_bytes_}
                      : View{cache_->handle, 0, cache_bytes_};
    }
    View pages_view() const {
        return {arena_ ? arena_->pages->handle : pages_->handle, 0, page_bytes_};
    }

    Device owned_device_;
    Device& device_;
    Geometry shape_;
    uint32_t capacity_;
    std::shared_ptr<Arena> arena_;
    uint32_t slot_{};
    uint64_t cache_bytes_{}, page_bytes_{};
    std::unique_ptr<Buffer> cache_, pages_, q_norm_, k_norm_;
    std::shared_ptr<KernelSet> dispatch_, prepare_, flash_;
    bool failed_{};
};

}  // namespace shifter_sycl::engine
