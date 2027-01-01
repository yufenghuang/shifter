#pragma once
// The host tier of the experts, every decision that needs no device API: the block layout, the pool size, which
// experts RAM keeps, whether a device shader can gather every device-absent expert from the pool, the place table
// (expert -> block) and the bytes a CPU worker reads. A primary adds only its mechanics (mapping the pool memory,
// copies, bindings). Neutral names: an "item" is one tensor of an expert bank, a "plane" its index in the block.
// No device API or model headers here (tests/test_layering.py enforces it).
#include "shifter/recipes/shared/native/common/host_store.h"

#include <chrono>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <vector>

namespace shifter_native::host {

class ExpertTier {
public:
    static constexpr std::uint64_t staging_bytes = 256ull << 20;   // file staging buffer, out of the RAM grant
    static constexpr std::uint64_t plane_align = 256;              // planes start at multiples of this inside a block
    static constexpr std::uint64_t chunk_reserve = 64ull << 20;    // slack under the device's buffer range limit

    struct Slot { int layer, plane; };
    using ReadScratch = std::map<std::pair<std::size_t, std::uint32_t>, std::vector<std::uint8_t>>;
    struct PlaneInfo { std::uint64_t bytes, file_offset; };        // one item of the whole bank, and where it is in the file

    FileReader file;
    std::shared_ptr<ExpertStore> store = std::make_shared<ExpertStore>();
    [[nodiscard]] ExpertStore& pool() { return *store; }
    [[nodiscard]] const ExpertStore& pool() const { return *store; }
    std::vector<std::size_t> keys;                                 // layer index -> layer key
    std::uint64_t block_bytes = 0, budget = 0;
    std::uint64_t absent = 0;               // experts without a slot on the device
    bool gather_ok = true;                  // a shader can gather every expert the device lacks from the pool
    mutable std::uint64_t ram_bytes = 0, file_bytes = 0, file_experts = 0;
    double fill_ns = 0, place_ns = 0;

    [[nodiscard]] bool limited() const { return budget != 0; }
    [[nodiscard]] bool configured() const { return !keys.empty(); }
    // Blocks the RAM grant holds after the staging buffer.
    [[nodiscard]] unsigned blocks() const { return unsigned((budget - staging_bytes) / block_bytes); }
    [[nodiscard]] Slot plane_of(std::size_t item) const { return items_.at(item); }
    [[nodiscard]] int layer_of(std::size_t key) const { return layers_.at(key); }

    // `planes[i]` are the items of layer i in block order; `info(item)` the bytes and file offset of an item.
    // `max_chunk_bytes`: the largest range one device binding of the pool may span.
    template<class Info>
    void configure(const std::string& path, const std::vector<std::size_t>& layer_keys,
                   const std::vector<std::vector<std::size_t>>& planes, unsigned experts, std::uint64_t ram,
                   unsigned threads, std::uint64_t max_chunk_bytes, Info&& info) {
        if (ram <= staging_bytes) throw std::invalid_argument("the RAM grant of the expert store is too small");
        std::vector<std::vector<Plane>> layout(layer_keys.size());
        std::uint64_t block = 0;
        for (std::size_t layer = 0; layer < layer_keys.size(); ++layer) {
            std::uint64_t offset = 0;
            for (std::size_t i = 0; i < planes[layer].size(); ++i) {
                const PlaneInfo at = info(planes[layer][i]);
                if (at.bytes % experts) throw std::invalid_argument("expert bank does not divide into experts");
                layout[layer].push_back({offset, at.bytes / experts, at.file_offset});
                offset += (at.bytes / experts + plane_align - 1) / plane_align * plane_align;
                items_[planes[layer][i]] = {int(layer), int(i)};
            }
            layers_[layer_keys[layer]] = int(layer);
            block = std::max(block, offset);
        }
        keys = layer_keys;
        budget = ram;
        block_bytes = block;
        file.open(path, threads);
        const std::uint64_t chunk = max_chunk_bytes - chunk_reserve;
        pool().configure(&file, int(layer_keys.size()), int(experts), block, unsigned(std::max<std::uint64_t>(1, chunk / block)));
        for (std::size_t layer = 0; layer < layer_keys.size(); ++layer) pool().add_layer(int(layer), std::move(layout[layer]));
    }

    // Make the RAM set the residency plan asks for (the pool memory exists), and decide whether the device can gather:
    // every expert the device lacks must have a block (the partial regime).
    template<class Residency>
    void fill(Residency& residency) {
        const auto n = blocks();
        const auto kept = residency.plan_ram(std::uint64_t(n) * block_bytes, block_bytes);
        file_bytes += pool().repack(kept);
        absent = 0;
        for (std::size_t layer = 0; layer < keys.size(); ++layer) absent += std::uint64_t(pool().experts()) - std::uint64_t(residency.capacity(keys[layer]));
        gather_ok = absent <= n;
    }

    // Block of each expert of a layer for a gather shader; 0xffffffff when only the file holds it.
    void place_table(int layer, unsigned* out, int experts) {
        const auto start = std::chrono::steady_clock::now();
        for (int e = 0; e < experts; ++e) out[e] = pool().block(layer, e) < 0 ? ~0u : unsigned(pool().block(layer, e));
        place_ns += std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count();
    }

    // Keep file reads only for the lifetime of the worker request that borrows them.
    std::span<const std::uint8_t> host_expert_bytes(std::size_t item, std::uint32_t expert, ReadScratch& scratch) const {
        const auto [layer, plane] = plane_of(item);
        const auto stride = pool().plane(layer, plane).stride;
        if (const auto* at = pool().pointer(layer, plane, int(expert))) return {reinterpret_cast<const std::uint8_t*>(at), std::size_t(stride)};
        auto& copy = scratch[{item, expert}];
        if (copy.empty()) {
            copy.resize(std::size_t(stride));
            pool().read_plane(layer, plane, int(expert), reinterpret_cast<std::byte*>(copy.data()));
            file_bytes += stride;
            ++file_experts;
        }
        return {copy.data(), copy.size()};
    }

private:
    std::map<std::size_t, Slot> items_;
    std::map<std::size_t, int> layers_;
};

}  // namespace shifter_native::host
