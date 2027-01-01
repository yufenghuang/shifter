#pragma once
// The host tier of the experts: RAM blocks for the experts the plan keeps in RAM, and the model file for the rest
// (docs/2-front-direction/offloading.md A4, decisions D1-D5). Every primary uses this one class, so the file
// reads, the place table and the repack cannot differ between backends.
//
// RAM is one pool of equal blocks, so a layer's share can change from one plan to the next. A block holds one
// expert of any layer: its planes (the packed tensors of gate, up and down and their scales) at fixed offsets.
// The pool's memory is supplied by the primary in chunks (SYCL host allocations, CUDA or HIP pinned memory) so the same
// bytes serve CPU reads and device copies. An expert without a block is read from the model file at
// `file_offset + expert * stride` of its plane. Reads are direct (O_DIRECT, aligned) with a buffered fallback;
// large batches run on a small thread pool because one thread reaches only a quarter of the disk's rate.
#include "shifter/native/host/file.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace shifter_native::host {

// The model file, read through the shared ReadOnlyFile (direct where the file system allows, buffered otherwise).
class FileReader {
public:
    void open(const std::string& path, unsigned threads) {
        file_ = std::make_unique<io::ReadOnlyFile>(path, io::ReadMode::PreferDirect);
        threads_ = std::max(1u, threads);
    }
    void close() { file_.reset(); }
    [[nodiscard]] bool is_open() const { return bool(file_); }
    [[nodiscard]] bool direct() const { return file_ && file_->view().mode == io::ReadMode::PreferDirect; }
    [[nodiscard]] unsigned threads() const { return threads_; }

    struct Request { std::uint64_t offset, bytes; std::byte* destination; };

    // One range; `bounce` is the caller's scratch for the aligned window of a direct read.
    void read(const Request& r, std::vector<std::byte>& bounce) const {
        if (!file_) throw std::runtime_error("expert file reads are disabled after partial placement");
        const auto view = file_->view();
        if (view.mode != io::ReadMode::PreferDirect) {
            file_->read_exact(r.offset, {r.destination, std::size_t(r.bytes)});
            return;
        }
        const auto window = io::read_window_for(view, r.offset, std::size_t(r.bytes));
        bounce.resize(window.bytes + view.memory_alignment);
        auto* base = reinterpret_cast<std::byte*>((reinterpret_cast<std::uintptr_t>(bounce.data()) + view.memory_alignment - 1) &
                                                  ~std::uintptr_t(view.memory_alignment - 1));
        if (file_->read_window(window.offset, {base, window.bytes}) < window.required)
            throw std::runtime_error("short read from the model file");
        std::memcpy(r.destination, base + window.prefix, std::size_t(r.bytes));
    }

    // A batch on up to `threads` threads (one thread reaches a quarter of the disk's rate); returns bytes read.
    std::uint64_t read_batch(const std::vector<Request>& requests) const {
        std::atomic<std::size_t> next{0};
        std::atomic<std::uint64_t> total{0};
        std::atomic<bool> failed{false};
        const unsigned count = unsigned(std::min<std::size_t>(threads_, std::max<std::size_t>(1, requests.size())));
        const auto work = [&] {
            std::vector<std::byte> bounce;
            for (std::size_t i; (i = next.fetch_add(1)) < requests.size() && !failed;) {
                try { read(requests[i], bounce); total += requests[i].bytes; } catch (...) { failed = true; }
            }
        };
        std::vector<std::thread> pool;
        for (unsigned t = 1; t < count; ++t) pool.emplace_back(work);
        work();
        for (auto& t : pool) t.join();
        if (failed) throw std::runtime_error("model file read failed");
        return total;
    }

private:
    std::unique_ptr<io::ReadOnlyFile> file_;
    unsigned threads_ = 1;
};

struct Plane {
    std::uint64_t offset = 0;           // inside a block
    std::uint64_t stride = 0;           // bytes of one expert in this tensor
    std::uint64_t file_offset = 0;      // where expert 0 of this tensor starts in the model file
};

struct Location { std::size_t chunk; std::uint64_t offset; };

// One plane of one expert to read into `destination` (a block or a staging buffer).
struct PlaneRead { int layer, plane, expert; std::byte* destination; };

class ExpertStore {
public:
    // `block_bytes` holds the largest expert; `blocks_per_chunk` blocks form one chunk of memory.
    void configure(FileReader* file, int layers, int experts, std::uint64_t block_bytes, unsigned blocks_per_chunk) {
        file_ = file; experts_ = experts; block_bytes_ = block_bytes; per_chunk_ = std::max(1u, blocks_per_chunk);
        layers_.assign(std::size_t(layers), {});
        place_.assign(std::size_t(layers) * std::size_t(experts), -1);
        owner_.clear(); bases_.clear(); blocks_ = 0;
    }
    void add_layer(int layer, std::vector<Plane> planes) { layers_[std::size_t(layer)].planes = std::move(planes); }
    // A backend whose planes are not one contiguous range in the file (a gate and an up half, or q and r interleaved
    // in one block) supplies the read of one plane of an expert; `repack` and `read_planes` then run it on `threads`.
    using Loader = std::function<void(int layer, int plane, int expert, std::byte* destination)>;
    void set_loader(Loader loader, unsigned threads = 8) { loader_ = std::move(loader); loader_threads_ = std::max(1u, threads); }

    [[nodiscard]] bool configured() const { return file_ != nullptr; }
    [[nodiscard]] std::uint64_t block_bytes() const { return block_bytes_; }
    [[nodiscard]] unsigned blocks_per_chunk() const { return per_chunk_; }
    [[nodiscard]] unsigned blocks() const { return blocks_; }
    [[nodiscard]] int experts() const { return experts_; }
    [[nodiscard]] std::size_t chunks_needed(unsigned blocks) const { return (blocks + per_chunk_ - 1) / per_chunk_; }
    // The pool's memory: `bases[c]` addresses chunk c (chunks_needed(blocks) of them), valid until the next call.
    void set_memory(std::vector<std::byte*> bases, unsigned blocks) {
        bases_ = std::move(bases); blocks_ = blocks;
        owner_.assign(blocks, -1);
        std::fill(place_.begin(), place_.end(), -1);
    }

    [[nodiscard]] int planes(int layer) const { return int(layers_[std::size_t(layer)].planes.size()); }
    [[nodiscard]] const Plane& plane(int layer, int index) const { return layers_[std::size_t(layer)].planes[std::size_t(index)]; }
    [[nodiscard]] int block(int layer, int expert) const { return place_[std::size_t(layer) * experts_ + std::size_t(expert)]; }
    [[nodiscard]] bool in_ram(int layer, int expert) const { return block(layer, expert) >= 0; }
    // Where a plane of an expert lives in RAM (chunk index and byte offset in that chunk); chunk == npos when it is not.
    [[nodiscard]] Location location(int layer, int index, int expert) const {
        const int b = block(layer, expert);
        if (b < 0) return {std::size_t(-1), 0};
        return {std::size_t(b) / per_chunk_, std::uint64_t(b % per_chunk_) * block_bytes_ + plane(layer, index).offset};
    }
    [[nodiscard]] const std::byte* pointer(int layer, int index, int expert) const {
        const auto at = location(layer, index, expert);
        return at.chunk == std::size_t(-1) ? nullptr : bases_[at.chunk] + at.offset;
    }

    // Make the RAM set equal `kept` (per layer, expert ids): experts already placed keep their block; the others take
    // blocks freed by experts that left, and are read from the file. Returns the bytes read.
    std::uint64_t repack(const std::vector<std::vector<int>>& kept) {
        if (kept.size() > layers_.size()) throw std::invalid_argument("more kept layers than the store has");
        for (const auto& layer : kept)
            for (int e : layer) check(e);
        std::vector<char> want(place_.size(), 0);
        std::size_t total = 0;
        for (std::size_t l = 0; l < kept.size(); ++l)
            for (int e : kept[l]) { want[l * experts_ + std::size_t(e)] = 1; ++total; }
        if (total > blocks_) throw std::invalid_argument("more kept experts than RAM blocks");
        std::vector<int> free_blocks;
        for (unsigned b = 0; b < blocks_; ++b) {
            const int owner = owner_[b];
            if (owner < 0 || !want[std::size_t(owner)]) {
                if (owner >= 0) place_[std::size_t(owner)] = -1;
                owner_[b] = -1;
                free_blocks.push_back(int(b));
            }
        }
        std::vector<FileReader::Request> reads;
        std::vector<PlaneRead> loads;
        std::size_t next = 0;
        for (std::size_t l = 0; l < kept.size(); ++l)
            for (int e : kept[l]) {
                const std::size_t id = l * experts_ + std::size_t(e);
                if (place_[id] >= 0) continue;
                const int b = free_blocks.at(next++);
                place_[id] = b;
                owner_[std::size_t(b)] = int(id);
                for (int p = 0; p < planes(int(l)); ++p) {
                    const auto& pl = plane(int(l), p);
                    if (loader_) loads.push_back({int(l), p, e, const_cast<std::byte*>(pointer(int(l), p, e))});
                    else reads.push_back({pl.file_offset + std::uint64_t(e) * pl.stride, pl.stride,
                                          const_cast<std::byte*>(pointer(int(l), p, e))});
                }
            }
        if (loader_) return read_planes(loads);
        return reads.empty() ? 0 : file_->read_batch(reads);
    }

    // Give the RAM block of `from` to `to`, whose bytes the caller then copies into it.
    void transfer_block(int layer, int from, int to) {
        check(from);
        check(to);
        const auto base = std::size_t(layer) * experts_;
        const int b = place_[base + std::size_t(from)];
        if (b < 0 || place_[base + std::size_t(to)] >= 0) throw std::logic_error("invalid expert exchange");
        place_[base + std::size_t(from)] = -1;
        place_[base + std::size_t(to)] = b;
        owner_[std::size_t(b)] = int(base) + to;
    }

    // Read planes of experts (from the loader, else the model file) in parallel; returns the bytes read.
    std::uint64_t read_planes(const std::vector<PlaneRead>& reads) const {
        std::atomic<std::size_t> next{0};
        std::atomic<std::uint64_t> total{0};
        std::atomic<bool> failed{false};
        const auto work = [&] {
            std::vector<std::byte> bounce;
            for (std::size_t i; (i = next.fetch_add(1)) < reads.size() && !failed;) {
                const auto& r = reads[i];
                try {
                    if (loader_) loader_(r.layer, r.plane, r.expert, r.destination);
                    else {
                        const auto q = file_request(r.layer, r.plane, r.expert, r.destination);
                        file_->read(q, bounce);
                    }
                    total += plane(r.layer, r.plane).stride;
                } catch (...) { failed = true; }
            }
        };
        const unsigned count = unsigned(std::min<std::size_t>(loader_ ? loader_threads_ : file_->threads(), std::max<std::size_t>(1, reads.size())));
        std::vector<std::thread> pool;
        for (unsigned t = 1; t < count; ++t) pool.emplace_back(work);
        work();
        for (auto& t : pool) t.join();
        if (failed) throw std::runtime_error("expert read failed");
        return total;
    }

    // Read one plane of an expert into `destination`: from its block, or from the file.
    void read_plane(int layer, int index, int expert, std::byte* destination) const {
        const auto& p = plane(layer, index);
        if (const auto* source = pointer(layer, index, expert)) { std::memcpy(destination, source, p.stride); return; }
        if (loader_) { loader_(layer, index, expert, destination); return; }
        std::vector<std::byte> bounce;
        file_->read({p.file_offset + std::uint64_t(expert) * p.stride, p.stride, destination}, bounce);
    }
    // The file read of one plane, as a request for a batch.
    [[nodiscard]] FileReader::Request file_request(int layer, int index, int expert, std::byte* destination) const {
        const auto& p = plane(layer, index);
        return {p.file_offset + std::uint64_t(expert) * p.stride, p.stride, destination};
    }
    [[nodiscard]] FileReader& file() const { return *file_; }

private:
    void check(int expert) const {
        if (expert < 0 || expert >= experts_) throw std::invalid_argument("invalid expert of the store");
    }
    struct Layer { std::vector<Plane> planes; };
    FileReader* file_ = nullptr;
    int experts_ = 0;
    std::uint64_t block_bytes_ = 0;
    unsigned per_chunk_ = 1, blocks_ = 0;
    std::vector<Layer> layers_;
    std::vector<int> place_, owner_;
    std::vector<std::byte*> bases_;
    Loader loader_;
    unsigned loader_threads_ = 8;
};

}  // namespace shifter_native::host
