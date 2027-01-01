#include "hip/hip_runtime.h"
#include "shifter/recipes/types/hip/native/core/kv_block_cache.h"
#include "shifter/recipes/types/hip/native/core/device.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace shifter_native {

void KvBlockCache::prepare(Device device, const models::context::PagedKVCache& cache, const void* base, int layers, const Setup& setup,
                           hipStream_t stream) {
    const int S = setup.sequences;
    if (layers < 0 || S < 1 || setup.logical_pages < 1 || setup.blocks < 0 || setup.blocks % kPageBlocks || !setup.page_bytes)
        throw std::invalid_argument("invalid KV block cache geometry");
    sequences_ = S;
    logical_pages_ = setup.logical_pages;
    blocks_ = active_ = setup.blocks;
    // Keep one additional quota doubling as virtual capacity. Every rank holds a
    // slot page for each layer and lane, so sizing does not move the page tables.
    if (setup.resizable) blocks_ = std::max(active_, std::min(2 * active_, logical_pages_ * kPageBlocks));
    const int slot_pages = blocks_ / kPageBlocks;
    const bool shared = setup.shared && S > 1;
    table_stride_ = logical_pages_ + slot_pages * (shared ? S : 1);
    const auto* arena = static_cast<const char*>(base);
    spans_.assign(layers, 0);
    lows_.assign(layers, 0);
    std::size_t total = 0;
    layers_.assign(layers, {});
    for (int l = 0; l < layers; ++l) {
        const auto view = cache.batch_layer_view(l);
        const PagedPlaneView* planes[4] = {&view.k_pages, &view.v_pages, &view.k_scale_pages, &view.v_scale_pages};
        std::int64_t lo = std::numeric_limits<std::int64_t>::max(), hi = 0;
        for (int p = 0; p < 4; ++p) {
            layers_[l].planes[p] = {};
            if (!planes[p]->data()) continue;       // BF16 rows have no scales
            const auto offset = static_cast<const char*>(planes[p]->data()) - arena;
            lo = std::min<std::int64_t>(lo, offset);
            hi = std::max<std::int64_t>(hi, offset + std::int64_t(planes[p]->head_stride_bytes()) * view.num_kv_heads);
            layers_[l].planes[p] = {static_cast<char*>(const_cast<void*>(planes[p]->data())),
                                    int(planes[p]->head_stride_bytes()), int(planes[p]->row_stride_bytes())};
        }
        lows_[l] = lo;
        spans_[l] = (hi - lo + 255) / 256 * 256;
        layers_[l].heads = view.num_kv_heads;
        total += std::size_t(spans_[l]) * S * slot_pages;
    }
    rank_bytes_ = slot_pages ? total / slot_pages : 0;
    memory_ = DemandDeviceBuffer(device, total);
    memory_.ensure(rank_bytes_ * (active_ / kPageBlocks), stream);
    if (setup.resizable) {
        quota_ = DeviceBuffer(device, sizeof(int));
        quota_.copy_from_host(&active_, sizeof(int));
    }
    tables_ = DeviceBuffer(device, std::size_t(layers) * S * table_stride_ * sizeof(std::int64_t));
    const std::size_t blocks = std::size_t(logical_pages_) * kPageBlocks;
    slot_of_block_ = DeviceBuffer(device, std::size_t(layers) * S * blocks * sizeof(int));
    block_of_slot_ = DeviceBuffer(device, std::size_t(layers) * S * blocks_ * sizeof(int));
    stamp_ = DeviceBuffer(device, std::size_t(layers) * S * blocks_ * sizeof(unsigned));
    referenced_ = DeviceBuffer(device, std::size_t(layers) * S * blocks_);
    clock_ = DeviceBuffer(device, std::size_t(layers) * S * 2 * sizeof(unsigned));
    // Per layer: a draft layer's catch-up may resolve it on a side stream while the trunk resolves others.
    work_ = DeviceBuffer(device, std::size_t(layers) * S * cuda_kv::kWorkWords * sizeof(int));
    stats_ = DeviceBuffer(device, sizeof(Counters));
    stats_.fill(0);
    if (shared) {
        shared_owner_ = DeviceBuffer(device, setup.pool_pages * sizeof(int));
        shared_logical_ = DeviceBuffer(device, setup.pool_pages * sizeof(int));
        shared_owner_.fill(0xff);
    }
    if (setup.count_page_misses) {
        page_misses_ = DeviceBuffer(device, setup.pool_pages * sizeof(unsigned));
        page_misses_.fill(0);
    }
    resident_ = DeviceBuffer(device, setup.pool_pages);
    resident_.fill(0);
    clock_.fill(0);
    // Slot pages: record offsets that land each layer's planes in its slot memory.
    std::vector<std::int64_t> tables(std::size_t(layers) * S * table_stride_, 0);
    auto* memory = static_cast<char*>(memory_.data());
    for (int l = 0; l < layers; ++l) {
        const bool share_layer = shared && l != setup.unshared_layer;
        for (int q = 0; q < S; ++q)
            for (int p = 0; p < slot_pages * (share_layer ? S : 1); ++p) {
                const auto sequence = share_layer ? p / slot_pages : q;
                const auto rank = p % slot_pages;
                tables[(std::size_t(l) * S + q) * table_stride_ + logical_pages_ + p] =
                    (memory + std::size_t(rank) * rank_bytes_ + sequence * spans_[l]) - arena - lows_[l];
            }
        memory += std::size_t(spans_[l]) * S;
        auto& a = layers_[l];
        a.tables = static_cast<const std::int64_t*>(cache.batch_layer_view(l).k_pages.records.page_offsets.data);
        a.ext = static_cast<std::int64_t*>(tables_.data()) + std::size_t(l) * S * table_stride_;
        a.resident = static_cast<const unsigned char*>(resident_.data());
        a.page_bytes = std::int64_t(setup.page_bytes);
        a.logical_pages = logical_pages_; a.stride_ext = table_stride_; a.slots = blocks_;
        a.slot_of_block = static_cast<int*>(slot_of_block_.data()) + std::size_t(l) * S * blocks;
        a.block_of_slot = static_cast<int*>(block_of_slot_.data()) + std::size_t(l) * S * blocks_;
        a.stamp = static_cast<unsigned*>(stamp_.data()) + std::size_t(l) * S * blocks_;
        a.referenced = static_cast<unsigned char*>(referenced_.data()) + std::size_t(l) * S * blocks_;
        a.clock = static_cast<unsigned*>(clock_.data()) + std::size_t(l) * S * 2;
        a.stats = static_cast<unsigned long long*>(stats_.data());
        a.quota = static_cast<const int*>(quota_.data());
        a.page_misses = static_cast<unsigned*>(page_misses_.data());
        a.shared_owner = share_layer ? static_cast<const int*>(shared_owner_.data()) : nullptr;
        a.shared_logical = share_layer ? static_cast<const int*>(shared_logical_.data()) : nullptr;
        a.work = static_cast<int*>(work_.data()) + std::size_t(l) * S * cuda_kv::kWorkWords;
    }
    CUDA_CHECK(hipMemcpy(tables_.data(), tables.data(), tables.size() * sizeof(std::int64_t), hipMemcpyHostToDevice));
}

void KvBlockCache::resolve(int layer, int* selected, const int* positions, const int* row_slots, int rows, int width,
                           hipStream_t stream, int sequence, int stride, int block_width) const {
    CUDA_CHECK(cuda_kv::resolve_blocks(layers_.at(std::size_t(layer)), selected, positions, row_slots, rows, width, stream, sequence,
                                       stride, block_width));
}

void KvBlockCache::publish_resident(std::span<const unsigned char> pages) {
    if (!resident_.size()) return;
    if (pages.size() != resident_.size()) throw std::invalid_argument("one flag per KV page");
    CUDA_CHECK(hipMemcpy(resident_.data(), pages.data(), pages.size(), hipMemcpyHostToDevice));
}

void KvBlockCache::publish_shared(std::span<const int> owner, std::span<const int> logical) {
    if (!shared()) return;
    if (owner.size_bytes() != shared_owner_.size() || logical.size_bytes() != shared_logical_.size())
        throw std::invalid_argument("one owner per KV page");
    shared_owner_.copy_from_host(owner.data(), shared_owner_.size());
    shared_logical_.copy_from_host(logical.data(), shared_logical_.size());
}

void KvBlockCache::clear(int sequence, hipStream_t stream) {
    if (!blocks_) return;
    if (sequence < 0 || sequence >= sequences_) throw std::invalid_argument("invalid KV sequence");
    const std::size_t blocks = std::size_t(logical_pages_) * kPageBlocks, at = std::size_t(sequence) * blocks_;
    for (auto& a : layers_) {
        CUDA_CHECK(hipMemsetAsync(a.slot_of_block + sequence * blocks, 0xff, blocks * sizeof(int), stream));
        CUDA_CHECK(hipMemsetAsync(a.block_of_slot + at, 0xff, blocks_ * sizeof(int), stream));
        CUDA_CHECK(hipMemsetAsync(a.stamp + at, 0, blocks_ * sizeof(unsigned), stream));
        CUDA_CHECK(hipMemsetAsync(a.referenced + at, 0, blocks_, stream));
    }
}

void KvBlockCache::resize(int blocks, hipStream_t stream, resize::ResizeMark& mark) {
    if (!resizable() || blocks < kPageBlocks || blocks > blocks_ || blocks % kPageBlocks)
        throw std::invalid_argument("invalid KV block cache quota");
    resize::ResizeGuard changing(mark);
    const auto bytes = rank_bytes_ * (blocks / kPageBlocks);
    memory_.ensure(bytes, stream);
    for (int sequence = 0; sequence < sequences_; ++sequence) clear(sequence, stream);
    CUDA_CHECK(hipStreamSynchronize(stream));
    memory_.trim(bytes);
    active_ = blocks;
    resize::point("sized");
    quota_.copy_from_host(&active_, sizeof(active_));
    changing.complete();
}

KvBlockCache::Counters KvBlockCache::counters() const {
    Counters out{};
    if (stats_.size()) stats_.copy_to_host(out.data(), sizeof(out));
    return out;
}

std::vector<unsigned> KvBlockCache::take_page_misses() {
    std::vector<unsigned> out(page_misses_.size() / sizeof(unsigned));
    page_misses_.copy_to_host(out.data(), page_misses_.size());
    page_misses_.fill(0);
    return out;
}

} // namespace shifter_native
