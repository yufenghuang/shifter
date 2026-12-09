#pragma once

#include "shifter/recipes/shifter/qwen4_moe/native/diagnostics.h"

#include "shifter/kernels/cuda/linear/pquant/materialize.h"
#include "shifter/native/host/file.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/recipes/types/cuda/native/core/dtype.h"
#include "shifter/recipes/types/cuda/native/core/slot_directory.h"
#include "shifter/recipes/types/cuda/native/core/tiered.h"
#include "shifter/regions/shifter/qwen4_moe/native/rows.h"

#include <array>

#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace shifter_native::models::qwen4_moe {

struct Bank;
struct BankField;

class ExpertResidency {
public:
    ExpertResidency(Device device, int draft_tier, DiagnosticSink diagnostics);
    ~ExpertResidency();
    void register_layer(int layer, Bank& bank, bool file);
    void prepare_file_storage(bool direct);
    [[nodiscard]] std::size_t host_bytes() const { return host_bytes_; }
    void prepare_expert_slots(std::span<const std::array<Bank*, 2>> banks, int experts, bool adaptive);
    [[nodiscard]] bool file_expert_slots() const { return !file_slot_layers_.empty(); }
    std::size_t resize_expert_slots(std::size_t budget);
    struct FileStats {
        std::size_t bytes = 0, read_bytes = 0, gpu_hits = 0, gpu_misses = 0, ram_hits = 0, ram_misses = 0;
        std::size_t prefetched_bytes = 0, prefetched_hits = 0, blocked_ns = 0, pinned_bytes = 0;
    };
    [[nodiscard]] FileStats file_expert_statistics(bool reset);
    void prepare_expert_ram_cache(int budget_mib, bool prefetch);
    void seed_expert_slots(const std::vector<double>& heat, cudaStream_t stream);
    [[nodiscard]] bool direct_expert_slots() const { return expert_slots_.size() != 0; }
    [[nodiscard]] bool adaptive_expert_slots() const { return adaptive_slots_; }
    [[nodiscard]] const ExpertSlotLayer* expert_slots() const {
        return static_cast<const ExpertSlotLayer*>(expert_slots_.data());
    }
    [[nodiscard]] std::array<unsigned long long, 4> expert_slot_statistics(bool reset);
    [[nodiscard]] int expert_slot_quota() const { return expert_slot_quota_; }
    void prepare_cold_cache(std::size_t budget, int experts, bool automatic = false);
    [[nodiscard]] bool cold_cache_enabled() const { return cold_cache_.committed_bytes() != 0; }
    [[nodiscard]] std::size_t cold_cache_bytes() const { return cold_rank_stride_ * cold_quota_; }
    [[nodiscard]] bool cold_cache_auto() const { return cold_control_.size() != 0; }
    [[nodiscard]] int cold_cache_slots() const { return cold_quota_; }
    [[nodiscard]] int cold_cache_limit() const { return cold_slots_; }
    [[nodiscard]] std::size_t cold_cache_rank_bytes() const { return cold_rank_stride_; }
    [[nodiscard]] std::size_t cold_cache_growth(int slots) const { return cold_cache_.growth(cold_rank_stride_ * slots); }
    std::array<unsigned long long, 2> cold_cache_observation();
    void resize_cold_cache(int slots, cudaStream_t stream);
    void lend_cold_cache();
    void restore_cold_cache(cudaStream_t stream);
    // Routed-expert offloading: whether the routed experts are tiered, the bytes they span, and the
    // placement of their chunks. `heat[layer * experts + expert]` ranks the experts (null: layer
    // order); the hottest chunks take up to `budget` bytes of device memory. Returns the bytes placed.
    [[nodiscard]] bool experts_tiered() const { return !tiered_.empty(); }
    [[nodiscard]] bool experts_file_backed() const { return !file_layers_.empty(); }
    [[nodiscard]] bool draft_experts_tiered() const { return draft_tier_ >= 0; }
    void stage_file_layer(int layer, const std::int32_t* routes, int count, int experts, cudaStream_t stream);
    [[nodiscard]] std::size_t tiered_bytes() const;
    [[nodiscard]] std::pair<double, double> marginal_expert_bytes(const std::vector<double>& heat, int experts) const;
    // Device bytes include the staging pools for host chunks (one per layer parity).
    std::size_t place_experts(std::size_t budget, const std::vector<double>* heat, int experts);
    // Device array of per-layer staging tables (indexed by layer), null when no expert is tiered.
    [[nodiscard]] const StageLayer* stage_tables() const {
        return tiered_.empty() ? nullptr : static_cast<const StageLayer*>(stage_tables_.data());
    }
    // Copies every host chunk of a layer into its device view on `stream` (copy engine): one copy
    // from the layer's source window (its host chunks, in staging order) to its parity's pool
    // window. A copy captured in a graph keeps its addresses across re-placements; only its size
    // changes, which `staged_copy_bytes` gives to DecodeGraphExecutable::update_copies.
    void stage_layer(int layer, cudaStream_t stream) const;
    [[nodiscard]] std::size_t staged_weight_bytes() const;
    double measure_staging_bandwidth(cudaStream_t stream) const;
    [[nodiscard]] long long staged_copy_bytes(const void* destination, const void* source) const;
    // Whether the layer has tiered planes. Constant for the program's life, so graphs captured for
    // the layer always hold its staging work; residency flags and copy sizes decide at run time.
    [[nodiscard]] bool layer_staged(int layer) const {
        return layer >= 0 && std::size_t(layer) < source_windows_.size() && source_windows_[layer].slots();
    }
    // The staging pools needed with every expert in RAM: the smallest device footprint of the tier.
    [[nodiscard]] std::size_t staging_floor() const;
    [[nodiscard]] std::size_t staging_bytes() const { return (pools_[0].size() + pools_[1].size() + pools_[2].size()) * TieredBuffer::kChunk; }
    // The share of routed expert bytes read from device memory, for routing counts `counts[layer * experts + e]`.
    [[nodiscard]] double resident_share(const std::vector<double>& counts, int experts) const;
    [[nodiscard]] std::size_t device_bytes() const { return device_bytes_; }

private:
    std::size_t host_bytes_ = 0, device_bytes_ = 0;
    struct TieredPlane { TieredBuffer* buffer; int layer; };
    std::vector<TieredPlane> tiered_;
    struct FilePlane { const io::ReadOnlyFile* file; BankField* field; };
    std::vector<std::vector<FilePlane>> file_layers_;
    DeviceChunks file_chunks_;
    PinnedHostBuffer file_staging_;
    struct FileSlotPlane {
        const io::ReadOnlyFile* file;
        const BankField* field;
        std::size_t storage, cache_offset;
    };
    struct FileSlotLayer : slots::SlotDirectory {
        std::vector<FileSlotPlane> planes;
        std::vector<int> recent;
        std::size_t file_bytes = 0;
    };
    std::vector<FileSlotLayer> file_slot_layers_;
    struct FileRamCache;
    struct FileSlotCache {
        PinnedHostBuffer routes, map;
        std::uint64_t clock = 0;
        FileStats statistics;
        PinnedHostBuffer direct_read_scratch;
        std::unique_ptr<FileRamCache> ram;
    };
    FileSlotCache file_slots_;
    void load_file_expert(int layer, int expert, std::byte* output, PinnedHostBuffer& scratch, FileStats& stats) const;
    void release_file_leases();
    void stage_file_slots(int layer, const std::int32_t* routes, int count, int experts, cudaStream_t stream);
    DemandDeviceBuffer cold_cache_;
    DeviceBuffer cold_keys_;
    struct SlotPlaneStorage { DemandDeviceBuffer data; std::size_t stride; int layer; };
    std::vector<SlotPlaneStorage> expert_slot_planes_;
    std::vector<bool> expert_slot_eligible_;
    DeviceBuffer expert_slots_, expert_slot_banks_, expert_slot_map_, expert_slot_reverse_, expert_slot_stamps_;
    DeviceBuffer expert_slot_clock_, expert_slot_quota_device_, expert_slot_jobs_, expert_slot_stats_;
    DeviceBuffer expert_slot_heat_, expert_slot_heat_epochs_;
    int expert_slot_layers_ = 0, expert_slot_count_ = 0, expert_slot_quota_ = 0;
    bool adaptive_slots_ = false;
    DeviceBuffer cold_control_, cold_seen_, cold_stats_;
    std::vector<std::size_t> cold_layer_stride_;
    std::size_t cold_rank_stride_ = 0;
    int cold_slots_ = 0, cold_quota_ = 0, cold_experts_ = 0;
    void prepare_file_experts();
    int draft_tier_ = -1;
    std::array<DeviceChunks, 3> pools_;
    [[nodiscard]] int stage_pool(int layer) const { return layer == draft_tier_ ? 2 : layer % 2; }
    // Fixed for the program's life (allocated at the first placement): the per-plane residency
    // flags, the stage tables pointing at them, and the copy windows.
    std::vector<DeviceBuffer> residency_;
    DeviceBuffer stage_tables_;
    std::array<ChunkWindow, 3> pool_windows_;
    std::vector<ChunkWindow> source_windows_;
    std::vector<std::size_t> staged_chunks_;
    std::vector<std::vector<int>> slots_;   // per tiered plane and chunk: its staging slot, -1 when resident
    Device device_;
    DiagnosticSink diagnostics_;
    void stage(int experts);
    // A chunk's share of the routing heat: the heat of each expert it holds, weighted by the bytes it holds.
    [[nodiscard]] double chunk_score(std::size_t plane, std::size_t chunk, const std::vector<double>& heat, int experts) const;
};

} // namespace shifter_native::models::qwen4_moe
