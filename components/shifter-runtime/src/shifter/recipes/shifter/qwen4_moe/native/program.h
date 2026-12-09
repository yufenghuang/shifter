#pragma once

#include "shifter/recipes/shifter/qwen4_moe/native/diagnostics.h"
#include "shifter/native/include/shifter_native/kv_cache_format.h"

#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace shifter_native { struct AllocationBudget; }

namespace shifter_native::models::qwen4_moe {

// Recipe settings beyond the placement arguments. The serving profile sets the ones it
// exposes (speculative.adaptive_depth, speculative.depth_costs_ms, memory.expert_profile,
// dev_overrides.vram_headroom_mib); the others are measurement and development controls with
// automatic defaults. Zero means automatic.
struct Tuning {
    bool adaptive_depth = true;
    std::vector<double> depth_costs_ms;   // draft step, then rounds of width 1-4; empty: measured
    std::string expert_profile;           // versioned checkpoint-specific expert heat
    std::size_t vram_headroom = 0;        // device bytes the expert budget leaves free
    std::size_t kv_reserve = 0;           // load-time KV reserve (2 GiB) and prefill staging bound
    int kv_cache_slots = 0;               // fixed streamed-KV block cache slots
    int kv_resident_tokens = 0;           // narrower recent KV window per sequence
    int expert_adapt_rounds = 512;        // tiered global re-placement interval; 0 disables
    int capability_ceiling = 0;
    int g4_sliced_columns = 32;
    int narrow_moe_columns = 8;
    bool memory_log = false;
    DiagnosticSink diagnostics;
    bool flexible_qsa = false;
    std::string artifact_identity;
    std::optional<std::size_t> replay_expert_budget;
    int workspace_output_rows = 0;
};

// Byte sizes the recipe's resource declaration is built from. Reads the artifact's metadata
// only: no device or pinned allocation.
struct ResourceSizes {
    std::size_t fixed_host = 0;        // embedding and fixed host weights
    std::size_t engram = 0;            // Engram rows
    std::size_t experts = 0;           // routed trunk experts
    std::size_t resident = 0;          // all device weights when experts are resident
    std::size_t workspace = 0;         // forward workspace for the configured chunk
    std::size_t file_staging = 0;      // pinned staging of the file expert path
    std::size_t ingress = 0;           // one row of host-gathered input
    std::size_t staging_chunk = 0;     // one tiered staging chunk
    std::size_t kv_tables = 0;         // paged KV tables
    std::size_t kv_page = 0;           // one KV page
    std::size_t kv_context = 0;        // KV bytes of one full-context sequence
    std::size_t request_reserve = 0;   // device bytes kept free for request-time growth
};
ResourceSizes resource_sizes(const nlohmann::json& artifact, int context, int chunk, int sequences,
                             int mtp_depth, const std::string& proposal_head, std::string_view kv_format,
                             bool elastic_workspace, bool direct_expert_io, int output_rows = 128);

struct ExecutionOptions {
    int context = 0, chunk = 0, sequences = 1, mtp_depth = 0;
    bool graphs = false, a8_prefill = false, a8_decode = false, protected_index = false;
    bool elastic_workspace = false, shared_prefix_cache = false;
    std::string kv_format = "bf16", proposal_head = "auto";
};

struct PlacementOptions {
    std::map<std::string, std::string> selected;
    // Direct native tools use these only when no engine budget is provided.
    std::string direct_experts, direct_kv;
    bool file_engram = false, host_engram_required = false, tier_mtp_experts = false;
    int expert_cache_mib = 0, expert_host_cache_mib = 0;
    bool direct_expert_io = false, expert_prefetch = false, expert_file_graphs = false;
};

class Program {
public:
    Program(const std::filesystem::path& artifact, const nlohmann::json& inventory, int device, const ExecutionOptions& execution,
            const PlacementOptions& placement, const Tuning& tuning,
            std::shared_ptr<AllocationBudget> budget = {});
    ~Program();
    int proposal_rows() const;
    [[nodiscard]] std::string binding_record() const;
    [[nodiscard]] std::vector<std::string> observed_bindings() const;
    Program(const Program&) = delete;
    Program& operator=(const Program&) = delete;

    // Methods below act on the selected sequence slot. Slots hold independent sequences.
    void select(int slot);
    // Device bytes of routed experts cached on the device while they live in RAM or the file.
    [[nodiscard]] std::size_t cache_bytes() const;
    [[nodiscard]] std::size_t cache_target_bytes() const;
    // Return the slot's KV pages to the shared pool; the next reset reinitializes the slot.
    void release(int slot);
    [[nodiscard]] int sequences() const;
    [[nodiscard]] bool supports_batched_mtp() const;
    [[nodiscard]] int frontier_of(int slot) const;
    [[nodiscard]] int kv_pages() const;
    [[nodiscard]] int free_kv_pages() const;
    [[nodiscard]] std::pair<int, int> slot_kv_pages(int slot) const;
    [[nodiscard]] int kv_pages_needed(int tokens) const;
    [[nodiscard]] std::size_t index_bytes_needed(int tokens) const;
    [[nodiscard]] std::size_t index_budget_bytes() const;
    [[nodiscard]] int prefill_chunk_hint() const;
    [[nodiscard]] bool experts_tiered() const;
    [[nodiscard]] bool experts_file_backed() const;
    [[nodiscard]] bool kv_streamed() const;
    [[nodiscard]] bool engram_file_backed() const;
    struct Checkpoint {
        std::shared_ptr<const void> state;
        int position = 0;
        std::size_t size_bytes = 0;
    };
    Checkpoint snapshot(int slot, std::size_t max_bytes);
    void restore(int slot, const Checkpoint& checkpoint);
    void reset();
    std::vector<int> draft(int pending, int count);
    std::vector<float> verify(std::span<const int> ids);
    void verify_device(std::span<const int> ids, void* scores);
    // Draft, then launch verification of the resulting proposal without returning to the caller.
    std::vector<int> draft_verify(int pending, int count, void* scores);
    void enqueue_prefill(std::span<const int> ids, int start);
    void execute_device(std::span<const int> ids, int start, std::span<const int> outputs, void* scores);
    // One decode token for each listed slot in a single forward pass; scores row b for slots[b].
    void execute_decode_batch(std::span<const int> slots, std::span<const int> tokens, void* scores);
    // Batched MTP over distinct slots: proposals for each row, one verifier forward over
    // rows of `width` tokens (scores row-major by row then column), and per-row commits.
    std::vector<std::vector<int>> draft_batch(std::span<const int> slots, std::span<const int> pending, int count);
    void verify_batch(std::span<const int> slots, std::span<const int> ids, int width, void* scores);
    void commit_batch(std::span<const int> slots, std::span<const int> counts);
    // Draft and verify one batched round with device-gathered inputs; returns the drafts.
    std::vector<std::vector<int>> propose_verify_batch(std::span<const int> slots, std::span<const int> pending,
                                                       int count, void* scores);
    std::uintptr_t cuda_stream() const;
    void commit(int count);
    void abort();
    int frontier() const;
    std::vector<float> execute(std::span<const int> tokens, int start, std::span<const int> outputs);
    int execute_argmax(std::span<const int> tokens, int start, int output);
    [[nodiscard]] int vocabulary() const;
    [[nodiscard]] std::size_t host_weight_bytes() const;
    [[nodiscard]] std::size_t managed_host_bytes() const;
    [[nodiscard]] std::shared_ptr<AllocationBudget> allocation_budget() const { return resources_; }
    [[nodiscard]] std::size_t device_weight_bytes() const;
    [[nodiscard]] bool resident_mtp_rows() const;
    // RAM offloading: routing counts per (layer, expert) since the last reset, the share of routed
    // expert bytes they read from VRAM under the current placement, and the routed-expert bytes in VRAM.
    struct ExpertStats { std::vector<double> counts; double resident_share = 1.0; std::size_t device_bytes = 0; };
    ExpertStats expert_stats(bool reset);
    // Weight bytes a forward pass reads, by component, from the loaded banks. Routed experts are
    // given per expert (one entry per trunk layer, and one for the MTP block), so a caller turns
    // routing counts into bytes: a round reads each distinct routed expert once. Row-gathered
    // tables (token embeddings, Engram) are left out: a token reads one row of them.
    struct WeightTraffic {
        std::vector<std::pair<std::string, std::size_t>> components;
        std::vector<std::size_t> expert_bytes;
        std::size_t mtp_expert_bytes = 0;
        int experts = 0, paths = 0;
    };
    [[nodiscard]] WeightTraffic weight_traffic() const;

private:
    // At load under expert offloading: one prefill chunk, two decode rounds and (with several
    // lanes) two batch rounds, so lazy allocations happen; the experts then take the memory left.
    void warm_up();
    struct Impl;
    std::shared_ptr<AllocationBudget> resources_;
    std::unique_ptr<Impl> impl_;
};

} // namespace shifter_native::models::qwen4_moe
