#pragma once
// The memory and the copies of the RAM-limited expert store. Every decision lives in recipes/shared/native/common/expert_tier.h; this header only
// holds the pool in pinned buffers, records copies out of a block or out of the file reader's staging buffer, and binds the pool's chunks for the
// kernels that gather from them.
#include "device.h"
#include "shifter/recipes/shared/native/common/expert_tier.h"
#include "shifter/recipes/shared/native/common/prepared_expert_store.h"
#include "shifter/regions/shared/experts/parallel/prefill_offload.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <future>
#include <memory>
#include <stdexcept>
#include <vector>

namespace expert_prefill = shifter_native::experts::prefill;

namespace shifter_sycl::engine {

class ExpertStoreGlue : public shifter_native::host::ExpertTier {
public:
    std::shared_ptr<shifter_native::host::PreparedExpertView> prepared_view_;
    struct FileCopy { int layer, plane; uint32_t expert; std::byte* destination; uint64_t offset; };
    std::vector<std::shared_ptr<Buffer>> chunks;      // GPU bindings for the mapped RAM blocks
    std::unique_ptr<Buffer> staging;                  // file reads land here before their copy
    std::uint64_t prefetched_bytes = 0;
    std::uint64_t prefill_ram_bytes = 0, prefill_slot_bytes = 0, prefill_copy_regions = 0;

    void bind(Device* device, uint64_t* host_weight_bytes) { device_ = device; host_bytes_ = host_weight_bytes; }

    void preload_all() {
        if (std::uint64_t(blocks()) < keys.size() * std::uint64_t(pool().experts()))
            throw std::invalid_argument("the RAM block store cannot hold every owned expert");
        allocate_pool();
        std::vector<std::vector<int>> kept(keys.size(), std::vector<int>(pool().experts()));
        for (auto& layer : kept)
            for (int expert = 0; expert < pool().experts(); ++expert) layer[expert] = expert;
        file_bytes += pool().repack(kept);
        update_gather_chunks();
    }

    // After the policy's fill: size the pool once, then make the RAM set the plan asks for (reads from the file).
    template<class Residency>
    void fill_store(Residency& residency) {
        if (!limited()) return;
        const auto start = std::chrono::steady_clock::now();
        allocate_pool();
        fill(residency);
        update_gather_chunks();
        fill_ns += seconds_ns(start);
    }

private:
    void allocate_pool() {
        if (chunks.empty()) {
            const auto n = blocks();
            std::vector<std::byte*> bases;
            const auto per_chunk = pool().blocks_per_chunk();
            struct Backing {
                std::shared_ptr<Device> device;
                std::shared_ptr<Buffer> buffer;
            };
            for (unsigned made = 0; made < n; made += per_chunk) {
                const auto count = std::min(per_chunk, n - made);
                auto buffer = std::make_shared<Buffer>(*device_, uint64_t(count) * block_bytes, Place::host);
                if (prepared_view_) {
                    prepared_view_->retain_block(buffer->allocated, std::make_shared<Backing>(Backing{device_owner_, buffer}));
                } else {
                    *host_bytes_ += buffer->allocated;
                }
                bases.push_back(static_cast<std::byte*>(buffer->mapped));
                chunks.push_back(std::move(buffer));
            }
            pool().set_memory(std::move(bases), n);
            ram_bytes = prepared_view_ ? prepared_view_->bytes() : *host_bytes_;
        }
    }

public:
    template<class Cache>
    std::vector<expert_prefill::Place> prefill_places(int layer, const Cache* cache) const {
        std::vector<expert_prefill::Place> places(pool().experts());
        expert_prefill::plan_layer(places, [&](int expert) { return cache ? cache->forward[expert] : -1; },
                                   [&](int expert) { return pool().block(layer, expert); });
        return places;
    }

    // Record the copy of one plane of an expert into `destination`: from its RAM block now, from the file in the batch.
    void copy_plane(int layer, int plane, uint32_t expert, std::byte* destination, uint64_t offset, std::vector<FileCopy>& from_file) {
        const auto at = pool().location(layer, plane, int(expert));
        if (at.chunk == size_t(-1)) { from_file.push_back({layer, plane, expert, destination, offset}); return; }
        const Region copy{at.offset, offset, pool().plane(layer, plane).stride};
        device_->commands->copy(destination, chunks[at.chunk]->handle, &copy, 1);
    }

    // Stream file-only planes through two halves of the granted host staging buffer.
    // The next read can run while earlier copies or compute are in flight on the card.
    void flush_file_copies(std::vector<FileCopy>& pending) {
        if (pending.empty()) return;
        if (!file.is_open()) throw std::runtime_error("expert file reads are disabled after partial placement");
        constexpr uint64_t capacity = staging_bytes / 2;
        if (!staging) {
            staging = std::make_unique<Buffer>(*device_, staging_bytes, Place::host);
            *host_bytes_ += staging->allocated;
        }
        const auto start = std::chrono::steady_clock::now();
        device_->kick();  // Allow previously recorded work to progress while the host reads file planes.
        unsigned half = 0;
        for (size_t first = 0; first < pending.size();) {
            const uint64_t base = half * capacity;
            std::vector<shifter_native::host::FileReader::Request> reads;
            struct Transfer { std::byte* target; Region region; };
            std::vector<Transfer> transfers;
            size_t last = first;
            uint64_t used = 0;
            for (; last < pending.size(); ++last) {
                const auto& item = pending[last];
                const auto stride = pool().plane(item.layer, item.plane).stride;
                if (!append_read(reads, item, base, used)) break;
                const auto source = base + used - aligned_plane(stride);
                if (!transfers.empty() && transfers.back().target == item.destination &&
                    transfers.back().region.from + transfers.back().region.bytes == source &&
                    transfers.back().region.to + transfers.back().region.bytes == item.offset) {
                    transfers.back().region.bytes += stride;
                } else {
                    transfers.push_back({item.destination, {source, item.offset, stride}});
                }
            }
            try {
                const bool prefetched = ahead_.valid() && half == 0 && same_reads(reads);
                if (ahead_.valid()) {
                    const auto bytes = ahead_.get();
                    file_bytes += bytes;
                    if (prefetched) prefetched_bytes += bytes;
                }
                if (!prefetched) file_bytes += pool().file().read_batch(reads);
            } catch (...) {
                device_->submit();  // Drain transfers before unwinding the destination leases.
                throw;
            }
            device_->begin();
            for (const auto& transfer : transfers)
                device_->commands->copy(transfer.target, staging->handle, &transfer.region, 1);
            device_->order();
            device_->kick();
            first = last;
            // Both halves can be read by the device until its submitted copies complete.
            if (half == 1 || first == pending.size()) device_->submit();
            half ^= 1;
        }
        fill_ns += seconds_ns(start);
        pending.clear();
        device_->begin();                 // the caller keeps recording after the synchronous copies
    }

    // Fetch the first file batch for the next layer while the current layer executes.
    // The other half is available to feed copies after the next layer consumes this batch.
    template<class Caches>
    void prefetch_next(size_t current_key, const Caches& caches) {
        if (ahead_.valid()) file_bytes += ahead_.get();
        const int next = layer_of(current_key) + 1;
        if (!staging || size_t(next) >= keys.size()) return;
        ahead_reads_.clear();
        const auto found = caches.find(keys[size_t(next)]);
        const auto places = prefill_places(next, found != caches.end() ? &found->second : nullptr);
        uint64_t used = 0;
        bool full = false;
        for (const auto plane : planes_by_tensor_[size_t(next)]) {
            for (const auto place : places) {
                if (place.source != expert_prefill::Source::file) continue;
                const int expert = place.index;
                if (!append_read(ahead_reads_, {next, plane, uint32_t(expert), {}, 0}, 0, used)) {
                    full = true;
                    break;
                }
            }
            if (full) break;
        }
        if (!ahead_reads_.empty())
            ahead_ = std::async(std::launch::async, [this] { return pool().file().read_batch(ahead_reads_); });
    }

    void remember_plane_order(const std::vector<std::vector<size_t>>& tensors) {
        planes_by_tensor_.resize(tensors.size());
        for (size_t layer = 0; layer < tensors.size(); ++layer) {
            auto ordered = tensors[layer];
            std::sort(ordered.begin(), ordered.end());
            for (const auto id : ordered) planes_by_tensor_[layer].push_back(plane_of(id).plane);
        }
    }

    void place_table(int layer, unsigned* out, int experts) {
        ExpertTier::place_table(layer, out, experts);
        if (chunks.size() <= 2) return;
        for (int key = 0; key < experts; ++key)
            if (out[key] != ~0u) out[key] = gather_block(layer, out[key]);
    }

    bool bank_gather_places(int layer, std::span<const expert_prefill::Place> plan, std::span<uint32_t> places,
                            bool compact) {
        if (chunks.empty() || (chunks.size() > 2 && gather_chunks_[size_t(layer)][0] == no_chunk)) return false;
        unsigned ram_experts = 0;
        size_t destination = 0;
        for (const auto [source, index] : plan) {
            switch (source) {
            case expert_prefill::Source::device:
                if (!compact) places[destination++] = uint32_t(index);
                break;
            case expert_prefill::Source::ram:
                places[destination++] = gather_block(layer, unsigned(index)) | 0x80000000u;
                ++ram_experts;
                break;
            case expert_prefill::Source::file: return false;
            }
        }
        uint64_t expert_bytes = 0;
        for (int plane = 0; plane < pool().planes(layer); ++plane) expert_bytes += pool().plane(layer, plane).stride;
        prefill_ram_bytes += ram_experts * expert_bytes;
        if (!compact) prefill_slot_bytes += (pool().experts() - ram_experts) * expert_bytes;
        return true;
    }

    // A wide step reuses published slots, then uses RAM and the file for the remaining experts.
    template<class Cache>
    void record_bank(size_t tensor, std::byte* target, std::vector<FileCopy>& from_file,
                     std::span<const expert_prefill::Place> plan, const Cache* cache,
                     std::span<const uint32_t> miss_place = {}) {
        const auto [layer, plane] = plane_of(tensor);
        const auto stride = pool().plane(layer, plane).stride;
        std::map<std::byte*, std::vector<Region>> regions;
        const auto add_copy = [&](std::byte* source, uint64_t offset, uint64_t destination) {
            auto& copies = regions[source];
            if (!copies.empty()) {
                auto& last = copies.back();
                if (last.from + last.bytes == offset && last.to + last.bytes == destination) {
                    last.bytes += stride;
                    return;
                }
            }
            copies.push_back({offset, destination, stride});
        };
        for (size_t expert = 0; expert < plan.size(); ++expert) {
            const auto [source, index] = plan[expert];
            if (!miss_place.empty() && source == expert_prefill::Source::device) continue;
            const uint64_t destination = uint64_t(miss_place.empty() ? expert : miss_place[expert]) * stride;
            switch (source) {
            case expert_prefill::Source::device:
                add_copy(cache->planes.at(tensor)->handle, uint64_t(index) * stride, destination);
                prefill_slot_bytes += stride;
                break;
            case expert_prefill::Source::ram: {
                const auto chunk = unsigned(index) / pool().blocks_per_chunk();
                const auto offset = uint64_t(unsigned(index) % pool().blocks_per_chunk()) * pool().block_bytes()
                                  + pool().plane(layer, plane).offset;
                add_copy(chunks[chunk]->handle, offset, destination);
                prefill_ram_bytes += stride;
                break;
            }
            case expert_prefill::Source::file:
                from_file.push_back({layer, plane, uint32_t(expert), target, destination});
                break;
            }
        }
        for (const auto& [source, copies] : regions) {
            device_->commands->copy(target, source, copies.data(), uint32_t(copies.size()));
            prefill_copy_regions += copies.size();
        }
    }

    // Copy the missed experts of a slot cache (`next[e]`: the slot each takes) into its planes; returns the bytes.
    template<class Cache>
    uint64_t copy_misses(Cache& cache, std::span<const bool> misses, std::span<const int> next) {
        std::vector<FileCopy> from_file;
        const int layer = layer_of(cache.key);
        uint64_t bytes = 0;
        for (const auto& [index, bank] : cache.planes) {
            const auto plane = plane_of(index).plane;
            const auto stride = pool().plane(layer, plane).stride;
            for (size_t expert = 0; expert < cache.forward.size(); ++expert)
                if (misses[expert] && next[expert] >= 0) {
                    copy_plane(layer, plane, uint32_t(expert), bank->handle, uint64_t(next[expert]) * stride, from_file);
                    bytes += stride;
                }
        }
        flush_file_copies(from_file);
        return bytes;
    }

    // The gather kernel binds the two chunks used by this layer at the plane offset.
    // Writes views[j] and views[8 + j]; `block_words`/`per_chunk` are the kernel's constants.
    void gather_views(size_t index, View* views, int j) const {
        const auto [layer, plane] = plane_of(index);
        const auto at = pool().plane(layer, plane).offset;
        const auto pair = chunks.size() <= 2 ? std::array<size_t, 2>{0, chunks.size() - 1}
                                             : gather_chunks_.at(size_t(layer));
        const auto& first = *chunks.at(pair[0]);
        const auto& second = *chunks.at(pair[1]);
        views[j] = {first.handle, at, first.allocated - at};
        views[8 + j] = {second.handle, at, second.allocated - at};
    }
    [[nodiscard]] unsigned block_words() const { return limited() ? unsigned(block_bytes / 16) : 0u; }
    [[nodiscard]] unsigned per_chunk() const { return limited() ? pool().blocks_per_chunk() : 0u; }

private:
    static constexpr size_t no_chunk = size_t(-1);
    std::vector<std::array<size_t, 2>> gather_chunks_;

    unsigned gather_block(int layer, unsigned block) const {
        if (chunks.size() <= 2) return block;
        const auto pair = gather_chunks_[size_t(layer)];
        if (pair[0] == no_chunk) return ~0u;
        const auto size = pool().blocks_per_chunk();
        return block % size + (block / size == pair[0] ? 0 : size);
    }

    // Packed blocks are usually adjacent within one layer even when the
    // overall store spans three or more storage-buffer bindings.
    void update_gather_chunks() {
        if (chunks.size() <= 2) return;
        std::vector<std::array<size_t, 2>> chosen(keys.size(), {0, 0});
        for (size_t layer = 0; layer < keys.size(); ++layer) {
            size_t first = no_chunk, second = no_chunk;
            for (int expert = 0; expert < pool().experts(); ++expert) {
                const int block = pool().block(int(layer), expert);
                if (block < 0) continue;
                const size_t chunk = unsigned(block) / pool().blocks_per_chunk();
                if (chunk == first || chunk == second) continue;
                if (first == no_chunk) first = chunk;
                else if (second == no_chunk) second = chunk;
                else {
                    first = no_chunk;
                    second = 0;
                    gather_ok = false;
                    break;
                }
            }
            if (first == no_chunk && second == no_chunk) first = 0;
            chosen[layer] = {first, second == no_chunk ? first : second};
        }
        if (!gather_chunks_.empty() && chosen != gather_chunks_) ++*device_->buffer_epoch;
        gather_chunks_ = std::move(chosen);
    }

    using ReadRequest = shifter_native::host::FileReader::Request;

    static uint64_t aligned_plane(uint64_t bytes) { return (bytes + 15) / 16 * 16; }

    bool append_read(std::vector<ReadRequest>& reads, const FileCopy& item, uint64_t base, uint64_t& used) {
        constexpr uint64_t half_bytes = staging_bytes / 2;
        const auto stride = pool().plane(item.layer, item.plane).stride;
        if (stride > half_bytes) throw std::invalid_argument("an expert plane exceeds the file staging buffer");
        if (used + stride > half_bytes) return false;
        const auto read = pool().file_request(item.layer, item.plane, int(item.expert),
                                            static_cast<std::byte*>(staging->mapped) + base + used);
        if (!reads.empty() && reads.back().offset + reads.back().bytes == read.offset &&
            reads.back().destination + reads.back().bytes == read.destination &&
            reads.back().bytes + read.bytes <= (4ull << 20)) {
            reads.back().bytes += read.bytes;
        } else {
            reads.push_back(read);
        }
        used += aligned_plane(stride);
        return true;
    }

    bool same_reads(const std::vector<ReadRequest>& reads) const {
        return std::equal(reads.begin(), reads.end(), ahead_reads_.begin(), ahead_reads_.end(),
            [](const auto& a, const auto& b) {
                return a.offset == b.offset && a.bytes == b.bytes && a.destination == b.destination;
            });
    }

    std::vector<std::vector<int>> planes_by_tensor_;
    std::vector<ReadRequest> ahead_reads_;
    std::future<std::uint64_t> ahead_;
    Device* device_ = nullptr;
    std::shared_ptr<Device> device_owner_;
    uint64_t* host_bytes_ = nullptr;

    static double seconds_ns(std::chrono::steady_clock::time_point start) {
        return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count();
    }
};

}  // namespace shifter_sycl::engine
