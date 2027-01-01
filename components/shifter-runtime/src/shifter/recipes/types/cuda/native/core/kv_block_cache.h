#pragma once

#include "shifter/recipes/shared/native/common/resize.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/recipes/shared/native/common/context/paged_kv.h"
#include "shifter/recipes/types/cuda/native/core/tiered.h"
#include "shifter/regions/shared/cuda/kv_blocks.h"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace shifter_native {

// A VRAM cache over KV history whose pages may live in RAM: blocks of four tokens, per sequence and layer. A recipe's
// attention selects blocks, `resolve` brings the missing ones in, and the selection then names slots of the cache. The
// recipe decides which pages stay in VRAM and tells the cache with `publish_resident`; those are read where they are.
class KvBlockCache {
public:
    static constexpr int kPageBlocks = cuda_kv::kPageBlocks;
    using Counters = std::array<unsigned long long, 5>;     // hits, fills, reads in place, calls, repeated evictions

    struct Setup {
        int sequences = 1, logical_pages = 0;               // of one sequence
        std::size_t page_bytes = 0, pool_pages = 0;
        int blocks = 0;                                     // per sequence and layer
        bool resizable = false;                             // reserve the address space for twice as many
        bool shared = false;                                // sequences read each other's blocks of a shared page
        int unshared_layer = -1;                            // a layer that never does
        bool count_page_misses = false;
    };
    void prepare(Device device, const models::context::PagedKVCache& cache, const void* arena, int layers, const Setup& setup, cudaStream_t stream);

    [[nodiscard]] int limit() const { return blocks_; }     // 0: there is no cache
    [[nodiscard]] int active() const { return active_; }
    [[nodiscard]] bool resizable() const { return quota_.size() != 0; }
    [[nodiscard]] bool shared() const { return shared_owner_.size() != 0; }
    [[nodiscard]] std::size_t bytes() const { return memory_.committed_bytes(); }
    [[nodiscard]] std::size_t bytes_for(int blocks) const { return memory_.mapped_bytes_for(rank_bytes_ * (blocks / kPageBlocks)); }
    [[nodiscard]] std::size_t growth(int blocks) const { return memory_.growth(rank_bytes_ * (blocks / kPageBlocks)); }

    // One layer's planes inside a page record: where they start and how far they reach.
    [[nodiscard]] std::size_t span(int layer) const { return std::size_t(spans_.at(std::size_t(layer))); }
    [[nodiscard]] std::int64_t low(int layer) const { return lows_.at(std::size_t(layer)); }
    [[nodiscard]] int table_stride() const { return table_stride_; }
    // The layer's page table with the cache's pages behind the real ones; `resolve` rewrites the real entries.
    [[nodiscard]] std::int64_t* table(int layer, int sequence) const { return layers_.at(std::size_t(layer)).ext + std::size_t(sequence) * table_stride_; }

    void resolve(int layer, int* selected, const int* positions, const int* row_slots, int rows, int width, cudaStream_t stream,
                 int sequence, int stride, int block_width) const;
    void publish_resident(std::span<const unsigned char> pages);
    void publish_shared(std::span<const int> owner, std::span<const int> logical);
    void clear(int sequence, cudaStream_t stream);          // its pages are released or rewritten
    // The device must be idle. Every block is dropped; an exception leaves `mark` set.
    void resize(int blocks, cudaStream_t stream, resize::ResizeMark& mark);

    [[nodiscard]] bool counting() const { return stats_.size() != 0; }
    [[nodiscard]] Counters counters() const;
    void reset_counters() { if (stats_.size()) stats_.fill(0); }
    [[nodiscard]] bool counts_page_misses() const { return page_misses_.size() != 0; }
    [[nodiscard]] std::vector<unsigned> take_page_misses();
    void reset_page_misses() { if (page_misses_.size()) page_misses_.fill(0); }

private:
    int sequences_ = 0, logical_pages_ = 0, blocks_ = 0, active_ = 0, table_stride_ = 0;
    std::size_t rank_bytes_ = 0;                            // one page of slots for every sequence and layer
    DemandDeviceBuffer memory_;
    DeviceBuffer tables_, slot_of_block_, block_of_slot_, stamp_, referenced_, clock_, resident_, work_, stats_, page_misses_;
    DeviceBuffer shared_owner_, shared_logical_, quota_;
    std::vector<std::int64_t> spans_, lows_;
    std::vector<cuda_kv::ResolveArgs> layers_;
};

} // namespace shifter_native
