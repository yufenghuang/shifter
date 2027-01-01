#pragma once

#include "shifter/regions/shared/experts/placement.h"
#include "shifter/recipes/types/cuda/native/core/diagnostics.h"

#include "shifter/kernels/cuda/linear/pquant/materialize.h"
#include "shifter/native/host/file.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/recipes/types/cuda/native/core/dtype.h"
#include "shifter/recipes/shared/native/common/slot_directory.h"
#include "shifter/recipes/shared/native/common/residency_driver.h"
#include "shifter/recipes/shared/native/common/resize.h"
#include "shifter/recipes/shared/native/common/prepared_expert_store.h"
#include "shifter/recipes/types/cuda/native/core/tiered.h"
#include "shifter/regions/shared/cuda/expert_slots.h"
#include "shifter/regions/shared/experts/parallel/prefill_offload.h"

#include <array>

#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// Where the routed experts of a CUDA program live: device slots, staging, pinned RAM or a bounded pool of it, and the model
// file. A recipe gives the banks of each layer (two operands per expert) and its geometry; the shared policy
// (recipes/shared/native/common/residency_driver.h) decides which experts stay.
namespace shifter_native::cuda_experts {

using cuda_slots::ExpertSlotLayer;
using cuda_slots::ExpertSlotPlane;
using cuda_slots::StageLayer;
using cuda_slots::StagePlane;
using cuda_slots::count_routes;
using cuda_slots::kExpertSlotPlanes;
using cuda_slots::kMaxStagePlanes;
using cuda_slots::seed_slot_layers;
using cuda_slots::stage_experts;

namespace placement = shifter_native::experts::placement;

struct Bank;
struct BankField;

class ExpertResidency {
public:
    static constexpr int kWidthOnePaths = 8;
    ExpertResidency(Device device, int draft_tier, DiagnosticSink diagnostics);
    ~ExpertResidency();
    void register_layer(int layer, Bank& bank, bool file);
    void prepare_file_storage(bool direct);
    // The RAM-limited expert store (recipes/shared/native/common/host_store.h): the routed experts' planes keep no pinned
    // copy; `bytes` of pinned RAM hold a pool of expert blocks and the model file holds the rest.
    void bind_prepared_experts(std::shared_ptr<host::PreparedExpertView> view) {
        prepared_experts_ = std::move(view);
        if (!prepared_experts_->inclusive()) store_ = prepared_experts_->blocks();
    }
    void enable_pool(const std::filesystem::path& model, std::size_t bytes);
    [[nodiscard]] bool pooled() const { return pool_bytes_ != 0; }
    // True when a GPU-side miss can always be copied: not pooled, or every expert is on the device or has a RAM block
    // (after the last fill). Otherwise the CPU worker (or the file) must serve every miss; the kernels copy nothing for
    // an expert without a block, so a GPU-side miss would read stale weights.
    [[nodiscard]] bool gpu_serves_misses() const { return !pooled() || pool_covered_; }
    [[nodiscard]] bool prefill_layer_ram_covered(int layer) const;
    bool stage_predicted_prefill(int layer, const cuda_slots::ExpertSelection&, cudaStream_t) const;
    // The CPU worker's view of a pooled plane: the address of each expert's bytes, null until prepare_cpu_experts
    // has read the expert. `stride` is the bytes of one expert; entries are valid only for pooled planes.
    struct HostTable { const unsigned char* const* entries = nullptr; long long stride = 0; };
    [[nodiscard]] HostTable cpu_table(const BankField& field) const;
    // Make every missed expert of `routes` (mask bit = path) readable by the CPU: its RAM block, else a read of the file.
    void prepare_cpu_experts(const Bank& gate, const Bank& down, const std::int32_t* routes, unsigned mask);
    struct PoolStats { std::uint64_t blocks = 0, file_bytes = 0, file_experts = 0; double fill_ms = 0; };
    [[nodiscard]] PoolStats pool_statistics() const { return pool_stats_; }
    void seal_partial_store();
    [[nodiscard]] bool partial_store_sealed() const { return pooled() && pool_covered_ && !pool_input_; }
    std::array<std::uint64_t, 8> partial_statistics() const;
    [[nodiscard]] std::size_t host_bytes() const { return host_bytes_; }
    // `paths`: the experts one token uses. Compact decode and the report of a single token's routes exist for eight; with
    // another number the first stays off and the second is refused, and the wide path serves every step.
    void prepare_expert_slots(std::span<const std::array<Bank*, 2>> banks, int experts, bool adaptive, int paths = kWidthOnePaths);
    bool set_compact_decode(bool enabled, cudaStream_t stream, bool retain_wide);
    [[nodiscard]] bool compact_decode() const { return compact_experts_.size() != 0; }
    [[nodiscard]] bool file_expert_slots() const { return !file_slot_layers_.empty(); }
    std::size_t resize_expert_slots(std::size_t budget);
    // Slots per layer for the routing `heat` (`[layer * experts + expert]`), in the memory of the uniform layout: the layers
    // whose routes spread over more experts get more. Empty until the misses it would have avoided since the last layout, at
    // the measured speed of the link, have cost as much as the change, at the measured speed of the last one. `tokens`: the
    // decoded tokens since the last call.
    [[nodiscard]] std::vector<int> better_slot_layout(const std::vector<double>& heat, double link_bytes_per_ms, double tokens);
    // The routing behind the first layout, before the slots have memory.
    void set_slot_heat(std::vector<double> heat) { slot_heat_ = std::move(heat); }
    // Applies such a layout; the experts used last keep their slots. Returns the bytes of the tier.
    std::size_t apply_slot_layout(const std::vector<int>& quotas, const std::vector<double>& heat, cudaStream_t stream);
    // The staging area of prompt chunks holds extra slots while no step needs it. Before every step: `routes` is the most
    // expert routes a layer of it has. A step that could miss more experts than a layer has slots stages, and takes it back.
    void share_staging(int routes, cudaStream_t stream);
    // Whether a tier of `budget` bytes would hold another number of slots per layer.
    [[nodiscard]] bool resizes_expert_slots(std::size_t budget) const { return slot_quota_within(budget) != expert_slot_quota_; }
    struct FileStats {
        std::size_t bytes = 0, read_bytes = 0, gpu_hits = 0, gpu_misses = 0, ram_hits = 0, ram_misses = 0;
        std::size_t prefetched_bytes = 0, prefetched_hits = 0, blocked_ns = 0, pinned_bytes = 0;
    };
    [[nodiscard]] FileStats file_expert_statistics(bool reset);
    void prepare_expert_ram_cache(int budget_mib, bool prefetch);
    std::vector<unsigned long long> replay_counters();
    auto prefill_traffic(bool enabled) { return prefill_traffic_.take(enabled); }
    void restore_expert_seed(cudaStream_t stream);
    // The recorded seed fits the slots of now: a resize since then made another layout necessary.
    [[nodiscard]] bool seed_current() const { return !replay_seed_.empty() && replay_quota_ == expert_slot_quota_; }
    // The shared placement policy (recipes/shared/native/common/residency_policy.h) decides the slots on the host:
    // after every step the engine hands over what the step routed; swaps copy from the host copy on a second stream
    // and publish a fixed number of steps later. Capacities per layer come from one ranking over all layers.
    struct HostPolicy {
        int lag = 2, seed_tokens = 512, max_slots = 0;
        unsigned heat_keep = shifter_native::experts::policy::Rule{}.keep;
        std::int64_t hysteresis = 2 * residency::kHeatOne;
        std::uint64_t budget_bytes = 8u << 20;
        bool exchange = true;    // a VRAM-only expert may leave: it trades places with the RAM copy of the incoming one
    };
    void configure_host_policy(const HostPolicy& parameters);
    void begin_host_policy(cudaStream_t stream);                  // forget placement, back to the uniform seed
    [[nodiscard]] bool host_policy_configured() const { return host_policy_configured_; }
    [[nodiscard]] unsigned host_policy_seed_tokens() const { return unsigned(host_parameters_.seed_tokens); }
    void set_residency_log(const char* path) { host_driver_.set_log(path); }
    [[nodiscard]] bool host_policy_filled() const { return host_driver_.filled(); }
    // Which slot holds which expert, as the host may use it to plan a prompt chunk's copies. The host policy keeps it itself.
    // Otherwise the kernels own the map (speculation: every decode step is a verification window), and it is read back
    // for the lifetime of this object, one wide pass: it changes a layer's slots only after that layer's own copies. Not inside a graph capture.
    class SlotDirectory {
    public:
        SlotDirectory(const ExpertResidency& experts, bool wanted, cudaStream_t stream) : experts_(experts) {
            if (wanted) experts_.read_slot_directory(stream);
        }
        ~SlotDirectory() { experts_.slot_directory_.clear(); }
        SlotDirectory(const SlotDirectory&) = delete;
        SlotDirectory& operator=(const SlotDirectory&) = delete;
    private:
        const ExpertResidency& experts_;
    };
    // The experts without a slot, in bytes: what a prompt chunk copies when it stages whole layers. 0 while the directory is unknown.
    [[nodiscard]] std::size_t missing_expert_bytes() const;
    // Times a prompt chunk's kernels without its copies: the layers then read whatever the staging memory holds.
    void suspend_staging(bool value) { staging_suspended_ = value; }
    // Whether a prompt chunk's copies use the copy engines from the first prompt on.
    [[nodiscard]] bool stages_beside_compute() const { return direct_expert_slots() && !pooled() && !experts_file_backed(); }
    [[nodiscard]] bool slot_directory_known() const { return host_driver_.filled() || !slot_directory_.empty(); }
    void fill_host_policy(std::span<const std::int32_t> prompt_counts, int prompt_tokens, cudaStream_t stream);
    void step_host_policy(std::span<const std::int32_t> step_counts, cudaStream_t stream, bool route_ids = false);
    std::array<int, 40> read_width_one_miss_report(int layer) const;
    void read_width_one_routes(std::int32_t* destination, cudaStream_t stream) const;
    [[nodiscard]] unsigned long long host_exchanges() const { return host_exchanges_; }
    [[nodiscard]] std::array<unsigned long long, 3> host_policy_statistics() const {
        return {host_swaps_, host_hits_, host_misses_};
    }
    void seed_expert_slots(const std::vector<double>& heat, cudaStream_t stream);
    [[nodiscard]] bool direct_expert_slots() const { return expert_slots_.size() != 0; }
    [[nodiscard]] const int* expert_slot_map(int layer) const {
        return static_cast<const int*>(expert_slot_map_.data()) + layer * expert_slot_count_;
    }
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
    // The most a budget for `place_experts` can use: it pays for the staging area too, also when every expert is placed.
    [[nodiscard]] std::size_t most_bytes() const { return tiered_bytes() + wide_staging_floor(); }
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
    // What the expert tier cannot go below: the wide staging area, and the slots that the CPU path needs.
    [[nodiscard]] std::size_t staging_floor() const;
    // The memory region of the experts. `placed`: the bytes that the last placement returned (0 before the first). Beside them the region holds
    // tables and caches that no placement changes. `least`: the smallest placement it can run with.
    [[nodiscard]] const MemoryRegion& region() const { return region_; }
    void declare_least(std::size_t placed, std::size_t least) {
        const auto held = region_.held();
        region_.declare(held - std::min(held, placed) + least);
    }
    void on_release(RegionLedger::Release release) { region_.on_release(std::move(release)); }
    // The CPU path will be configured after the load: its spare slot belongs to the smallest placement from the start.
    void expect_host_policy() { host_policy_expected_ = true; }
    [[nodiscard]] bool below_least_slots() const { return expert_slot_quota_ < least_slots(); }
    [[nodiscard]] std::size_t staging_bytes() const { return (pools_[0].size() + pools_[1].size() + pools_[2].size()) * TieredBuffer::kChunk; }
    // The share of routed expert bytes read from device memory, for routing counts `counts[layer * experts + e]`.
    [[nodiscard]] double resident_share(const std::vector<double>& counts, int experts) const;
    [[nodiscard]] std::size_t device_bytes() const { return device_bytes_; }

private:
    MemoryRegion region_ = open_region("experts", true);
    bool host_policy_expected_ = false;
    [[nodiscard]] int least_slots() const;
    [[nodiscard]] std::size_t wide_staging_floor() const;
    void drop_slots_past_quota();
    [[nodiscard]] std::vector<placement::Layer> slot_geometry() const;
    [[nodiscard]] std::vector<int> uniform_quotas(int slots) const;
    [[nodiscard]] std::vector<int> spread_quotas(int slots, const std::vector<double>& heat) const;
    [[nodiscard]] std::size_t layout_bytes(const std::vector<int>& quotas) const;
    std::size_t set_slot_quotas(const std::vector<int>& quotas);   // the device is idle; returns the bytes mapped and unmapped
    void change_slot_layout(const std::vector<int>& quotas);       // the same with the staging area, and times it
    void map_shared_slots();
    void take_back_staging(cudaStream_t stream);
    void unmap_shared_slots();                                    // the device is idle
    std::vector<int> slot_quotas_;                                // per layer, in the slots' own memory
    std::vector<int> shared_quotas_;                              // with the staging area; empty while it is not mapped
    std::vector<double> slot_heat_;                               // behind the layout; empty: uniform
    placement::StagingLoan staging_loan_;
    double layout_ms_per_byte_ = 0, layout_regret_ms_ = 0;
    [[nodiscard]] std::size_t slot_bytes(int quota) const;
    [[nodiscard]] int slot_quota_within(std::size_t budget) const;
    std::size_t compact_wide_staging_ = 0;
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
    DeviceBuffer compact_experts_, compact_expert_map_;
    std::size_t compact_cache_credit_{};
    DeviceBuffer expert_slot_clock_, expert_slot_quota_device_, expert_slot_jobs_, expert_slot_stats_;
    std::vector<int> replay_seed_, replay_quotas_;
    std::vector<ExpertSlotLayer> expert_slot_tables_;
    // ---- the RAM-limited store ----
    // `row_bytes`/`tile_bytes` > 0: the plane is in the tiled layout of prepare_packed_expert_layout, which the loader applies
    // to the file's bytes (`rows` rows per expert).
    struct PoolOperand { int gid, layer, plane; long long stride; std::uint64_t file_offset; int row_bytes, tile_bytes; long long rows; };
    std::filesystem::path pool_file_;
    std::size_t pool_bytes_ = 0;
    shifter_native::host::FileReader pool_reader_;     // unused: the loader reads through Field::read
    std::unique_ptr<io::ReadOnlyFile> pool_input_;
    std::vector<BankField*> pool_fields_;
    std::shared_ptr<host::PreparedExpertView> prepared_experts_;
    std::shared_ptr<host::ExpertStore> store_ = std::make_shared<host::ExpertStore>();
    std::vector<CudaHostRegistration> pool_registrations_;
    std::vector<PinnedHostBuffer> pool_chunks_;
    PinnedHostBuffer pool_ptrs_, pool_stage_;          // device-readable per-expert addresses; file staging
    std::vector<const unsigned char*> cpu_ptrs_;       // the CPU's copy of the addresses (plus file reads)
    std::map<const TieredBuffer*, int> pool_plane_;    // plane -> global plane id
    std::vector<PoolOperand> pool_operands_;           // by global plane id
    std::vector<std::vector<int>> pool_layers_;        // layer -> global plane ids, in store order
    std::vector<std::array<int, 6>> operand_gid_;      // layer -> global plane id of each slot operand (-1: none)
    std::vector<std::pair<int, int>> cpu_overrides_;
    std::map<std::pair<int, int>, std::vector<unsigned char>> cpu_scratch_;
    std::vector<StageLayer> stage_host_;               // host copy of the stage tables (view addresses)
    std::vector<int> pool_slot_scratch_;
    mutable PoolStats pool_stats_;
    bool pool_covered_ = false;                        // set at each fill: no expert is only in the file
    int register_pool_plane(int layer, BankField& field, int experts, long long stride, int operand, int row_bytes, int tile_bytes, long long rows);
    void finish_pool(int layers, int experts);
    void sync_pool_pointers();
    [[nodiscard]] const unsigned char* const* pool_table(int gid) const {
        return reinterpret_cast<const unsigned char* const*>(pool_ptrs_.data()) + std::size_t(gid) * std::size_t(expert_slot_count_);
    }
    struct PoolCopy { int layer, plane, expert; unsigned char* destination; };
    std::size_t pool_flush(std::vector<PoolCopy>& copies, cudaStream_t stream, bool batch_upload = false) const;
    [[nodiscard]] std::vector<PoolCopy> collect_unseeded(const std::vector<int>& keys) const;
    [[nodiscard]] std::vector<PoolCopy> prefill_file_copies(
        int layer, std::span<const experts::prefill::Place> places) const;
    void stage_layer_pooled(int layer, cudaStream_t stream) const;
    // Copies the layer's experts without a device slot (of `predicted`, when given) on the copy engines, so the compute units stay
    // free for the layer that runs meanwhile. False when it cannot: while the host does not know the slots, in a graph capture, or
    // when an expert is only in the file.
    [[nodiscard]] bool stage_layer_dma(int layer, cudaStream_t stream,
                                       const cuda_slots::ExpertSelection* predicted = nullptr) const;
    void read_slot_directory(cudaStream_t stream) const;
    mutable std::vector<int> slot_directory_;
    bool staging_suspended_ = false;
    mutable std::uint64_t dma_stage_bytes_ = 0;
    mutable experts::prefill::TrafficTrace prefill_traffic_;
    shifter_native::residency::Driver host_driver_;
    HostPolicy host_parameters_;
    bool host_policy_configured_ = false;
    std::vector<int> host_layers_;                 // layers that have slot planes, in policy order
    PinnedHostBuffer host_forward_, host_reverse_;
    cudaStream_t copy_stream_ = nullptr;
    cudaEvent_t copy_done_ = nullptr, maps_done_ = nullptr;
    void demote_expert(int layer, int incoming, int victim, int victim_slot);
    void publish_exchange(int layer, int incoming, int victim);
    bool copies_pending_ = false;
    unsigned long long host_swaps_ = 0, host_hits_ = 0, host_misses_ = 0, host_vram_only_hits_ = 0, host_exchanges_ = 0;
    std::size_t layer_physical(int layer, int slots) const;
    int replay_quota_ = 0, paths_ = kWidthOnePaths;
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

} // namespace shifter_native::cuda_experts
