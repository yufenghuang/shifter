#pragma once

#include "shifter/native/host/round_worker.h"
#include "shifter/native/host/screened_head.h"
#include "shifter/recipes/shared/native/common/kernel_runs.h"
#include "shifter/kernels/cuda/block_drafter/block_drafter.h"
#include "shifter/recipes/types/cuda/native/core/diagnostics.h"
#include "shifter/native/include/shifter_native/kv_cache_format.h"
#include "shifter/recipes/shared/native/common/assignment_cost.h"
#include "shifter/regions/shared/experts/parallel/contract.h"
#include "shifter/regions/shared/experts/parallel/host_rows.h"

#include <cstdint>
#include <array>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace shifter_native { struct AllocationBudget; namespace host { class PreparedExpertView; } }

namespace shifter_native::models::qwen4_moe {

using shifter_native::DiagnosticSink;
using shifter_native::LogLevel;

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
    bool cpu_expert_misses = false;
    // Bytes of RAM the routed experts may occupy under the RAM-limited store (0: every expert is pinned in RAM).
    std::size_t expert_ram_bytes = 0;
    std::shared_ptr<host::PreparedExpertView> expert_store;
    // The host's CPU thread team for the CPU expert worker (from the profile): seven CPU IDs or empty.
    std::string expert_team_cores;
    bool expert_team_warm = false;
    int expert_team_active_us = -1;
    bool verify_moe_a16 = true;           // external verification windows keep routed MoE activations in BF16, as a single token does
    bool verify_hc_a16 = true;            // wide external verification windows keep the fused BF16 hyperconnection of a single token
    // Layer-split stage: the layers this GPU executes (empty: all). The other layers' dense weights are not loaded
    // (the recipe's inventory leaves them out) and the forward pass skips them.
    std::vector<int> owned_layers;
    bool partial_expert_store = false;   // sealed before serving: VRAM and RAM together hold every expert
    int multiprocessor_ceiling = 0;      // select kernels as for a card with this many SMs and this much L2
    int l2_ceiling_bytes = 0;
    bool shared_arbitration = false;     // the runtime's arbiter sizes the expert tier and the KV block cache
    // Another program drafts: `mtp_depth` sizes the verifier's windows and nothing of the native draft layer is loaded.
    bool external_drafter = false;
    // Verification takes tokens that no drafter of this program proposed (prompt lookup), up to so many rows with the pending
    // token, with or without a drafter. 0: every window must be the open proposal, and nothing is reserved for others.
    std::vector<int> draft_ids;          // proposal_head "shared": the base vocabulary of the draft head (draft_head.py)
    int supplied_rows = 0;
    // Several sequences: a row's scores depend on its own tokens only, never on how many rows share its pass.
    bool row_exact = false;
    // Greedy verification scores the vocabulary with a 1-bit copy of the output head and the rows near the top with the packed head
    // (screened_head.h), when the copy fits beside everything else on the card. 0: the packed head scores every row. 2: both run and are compared.
    int screened_head = 1;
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
    std::size_t expert_staging = 0;    // device pools that experts in RAM pass through
    std::size_t ingress = 0;           // one row of host-gathered input
    std::size_t staging_chunk = 0;     // one tiered staging chunk
    std::size_t kv_tables = 0;         // paged KV tables
    std::size_t kv_page = 0;           // one KV page
    std::size_t linear_state = 0;      // recurrent state of all sequences
    std::size_t kv_context = 0;        // KV bytes of one full-context sequence
    std::size_t request_reserve = 0;   // device bytes kept free for request-time growth
    // Needed to prepare resident experts, but not part of a plan's own bytes. Lower bounds: a plan they exclude cannot fit.
    std::size_t draft_state = 0;       // prefix states, hidden rows and index rings of the sequences
    std::size_t headroom = 0;          // score buffers and slack beside the KV pool
    std::size_t graph_budget = 0;      // captured graphs, when they are on
};
ResourceSizes resource_sizes(const nlohmann::json& artifact, int context, int chunk, int sequences,
                             int mtp_depth, const std::string& proposal_head, std::string_view kv_format,
                             bool elastic_workspace, bool direct_expert_io, int output_rows = 128, bool external_drafter = false,
                             const std::vector<int>& owned_layers = {}, int supplied_rows = 0);

struct ExecutionOptions {
    int context = 0, chunk = 0, sequences = 1, mtp_depth = 0;
    bool graphs = false, a8_prefill = false, a8_decode = false, protected_index = false;
    bool elastic_workspace = false, shared_prefix_cache = false;
    std::string kv_format = "bf16", proposal_head = "auto";     // auto, optimized: the file's short head; shared: Tuning::draft_ids; full
};
// Whether a draft reads the file's second copy of the frequent output rows.
inline bool loads_short_head(std::string_view proposal_head) { return proposal_head != "full" && proposal_head != "shared"; }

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
    // Free the GPU now, whoever still holds this object. Every later call throws.
    void close();
    int proposal_rows() const;
    // Qualification only (tools/probes/draft_head_probe.py): the shared draft head's token and softmax share for bf16 rows [slots.size()][2048], row i
    // with the context rows of slots[i], whose text becomes histories[i]. An empty text forgets the slot's.
    std::vector<std::pair<int, float>> probe_draft_head(std::span<const std::uint16_t> hidden, std::span<const int> slots,
                                                        const std::vector<std::vector<int>>& histories);
    [[nodiscard]] std::string binding_record() const;
    // JSON {region: {"prefill" / "decode": {kernel path: {weight format: projections}}}}, from the rules the dispatch uses.
    // "general" is the path for any format: correct, and slower than the others.
    [[nodiscard]] int layer_count() const;
    [[nodiscard]] std::string kernel_paths() const;
    // What was launched, and why not the optimized kernel. Both only read the record, during a step too.
    [[nodiscard]] std::vector<KernelRuns::Row> kernel_runs() const;
    [[nodiscard]] std::map<std::string, std::uint64_t> kernel_passes() const;
    [[nodiscard]] std::vector<std::string> observed_bindings() const;
    Program(const Program&) = delete;
    Program& operator=(const Program&) = delete;

    // Methods below act on the selected sequence slot. Slots hold independent sequences.
    void select(int slot);
    // Device bytes of routed experts cached on the device while they live in RAM or the file.
    [[nodiscard]] std::size_t cache_bytes() const;

    // The two regions whose device memory can change hands while the model serves (Tuning::shared_arbitration).
    struct CacheRegion {
        std::size_t current = 0, minimum = 0, wanted = 0;
        double missed = 0, hit = 0;       // link bytes per byte: what the last window would save above, and lose below, current
    };
    struct CacheRegions {
        CacheRegion experts, history;
        std::size_t free = 0, headroom = 0;    // unallocated device bytes, and those the runtime keeps free
    };
    [[nodiscard]] std::size_t history_cache_bytes() const;
    // Close the measurement window. ``tokens`` is the longest sequence to serve now.
    CacheRegions sample_cache_regions(int tokens);
    // After a round that left the expert tier's size alone: move it to the experts that window used.
    void settle_cache_regions(bool after_prompt);
    // Release down to, or grow up to, ``bytes``, after all device work; returns what is held afterwards.
    std::size_t resize_expert_tier(std::size_t bytes);
    std::size_t resize_history_cache(std::size_t bytes);
    [[nodiscard]] std::size_t cache_target_bytes() const;
    // Return the slot's KV pages to the shared pool; the next reset reinitializes the slot.
    void release(int slot);
    // The images of the prompt a slot is about to read: (t, h, w) of every prompt cell, and BF16 rows by first cell. They
    // replace the token embeddings of those cells. Empty positions end them.
    void set_media(int slot, std::vector<int> positions, std::vector<std::pair<int, std::vector<std::uint16_t>>> spans);
    [[nodiscard]] int sequences() const;
    [[nodiscard]] bool supports_batched_mtp() const;
    [[nodiscard]] int frontier_of(int slot) const;
    [[nodiscard]] int kv_pages() const;
    [[nodiscard]] int free_kv_pages() const;
    // Grows when a call gets past its checks. Equal before and after a refused call: that began no work and changed no sequence.
    [[nodiscard]] std::uint64_t work_mark() const noexcept;
    [[nodiscard]] std::pair<int, int> slot_kv_pages(int slot) const;
    [[nodiscard]] int kv_pages_needed(int tokens) const;
    [[nodiscard]] std::size_t index_bytes_needed(int tokens) const;
    [[nodiscard]] std::size_t index_budget_bytes() const;
    // Bytes missing for `lanes` sequences whose index takes up to `demand` bytes each; 0 where they fit.
    [[nodiscard]] std::size_t index_shortfall(std::size_t demand, int lanes) const;
    [[nodiscard]] int prefill_chunk_hint() const;
    [[nodiscard]] bool experts_tiered() const;
    // Sizes the expert cache again from the memory measured free, leaving `bytes` more: for what is made behind the program after its load.
    void make_room(std::size_t bytes);
    // What is missing of the headroom promised to requests, and of `bytes` beside it, once every cache gave what it could.
    [[nodiscard]] bool experts_file_backed() const;
    [[nodiscard]] bool kv_streamed() const;
    [[nodiscard]] bool engram_file_backed() const;
    struct Checkpoint {
        std::shared_ptr<const void> state;
        int position = 0;
        std::size_t size_bytes = 0;
        std::shared_ptr<const std::vector<int>> tokens;                         // the committed text whose state it is
        std::vector<std::pair<std::uintptr_t, std::size_t>> storage;            // (address, bytes) of each piece; checkpoints share full KV pages
    };
    Checkpoint snapshot(int slot, std::size_t max_bytes);
    // The bytes of a checkpoint of the sequence made now, and those among them that no kept checkpoint of it holds.
    [[nodiscard]] std::pair<std::size_t, std::size_t> checkpoint_bytes(int slot);
    void restore(int slot, const Checkpoint& checkpoint);
    void reset();
    std::vector<unsigned long long> replay_counters();
    std::vector<std::array<std::uint64_t, 10>> prefill_traffic(bool enabled);
    // Policy 5 of begin_expert_replay: lag in steps, hysteresis in heat units, bytes per boundary, epoch length,
    // decay shift and the prompt horizon the ranking is seeded from.
    void set_residency_log(const std::string& path);
    // Record every sparse-attention selection of eager execution; an empty path stops.
    void set_selection_log(const std::string& path);
    void configure_expert_residency(int lag, long long hysteresis, unsigned long long budget_bytes, unsigned heat_keep,
                                    int seed_tokens, int max_slots = 0, bool exchange = true);
    std::array<unsigned long long, 3> residency_counters();   // swaps, hits, misses
    // `cost` is the calibrated assignment record (recipes/shared/native/common/assignment_cost.h): it decides, from the
    // number of missed routes of a layer visit, how many the CPU worker takes and how many are staged. A record with
    // cpu_us_per_route == 0 is none: a split then sends the lowest missed ID to the CPU, anything else every miss.
    void begin_expert_replay(bool cpu, bool async, bool retain, int policy, unsigned budget, unsigned window, bool mapped,
                             const shifter_native::assignment::Calibration& cost, bool split,
                             bool notify = false, bool graph = false, bool warp = false);
    // Append the CPU miss timeline to `path` during expert replay; empty stops it.
    void set_miss_timing(const std::string& path);
    // Layer split: later single-token decode steps start at `first_layer` (0 = off) from residual streams
    // set by set_layer_split_input (BF16, streams x width).
    void set_layer_split(int first_layer);
    void set_layer_split_input(const std::uint16_t* residual, std::size_t count);
    void wait_for_layer_stage();
    void set_compact_layer_decode(bool enabled, bool retain_wide = false);
    void prepare_partial_layer();
    std::array<std::uint64_t, 8> partial_layer_statistics();
    // The streamed KV block cache: hits, fills, misses without a free slot (read from RAM in place), resolves. Zero when the KV is resident.
    std::array<unsigned long long, 4> kv_cache_counters();
    // Head shared through host memory. While enabled, a greedy one-token step of a split stage
    // stops at the head input and leaves it in head_input(); project_head scores rows [first, stop) of any head input.
    // With rows [first, stop) the step goes on to score them while the host hands the input on; take_head_best() waits for it.
    void set_head_export(bool enabled, int first = 0, int stop = 0);
    std::pair<float, int> take_head_best();
    std::span<const std::uint16_t> head_input() const;
    std::vector<float> project_head(std::span<const std::uint16_t> input, int first, int stop);
    std::pair<float, int> head_winner(std::span<const std::uint16_t> input, int first, int stop);     // best score, its row
    // Layer stages, prefill: pinned host rows shared with the neighbouring blocks (BF16 residual streams, token-major).
    // execute_staged runs the layers [first, last) of one chunk: a block with first > 0 starts from the rows at
    // `in_offset` bytes, one with last < the layer count leaves its streams at `out_offset`. The ids of a chunk extend
    // the token history the first time the chunk is seen. Returns the scores of `outputs` like execute.
    std::shared_ptr<shifter_native::experts::HostExpertRows> allocate_stage_rows(std::size_t bytes, bool huge_pages = false);
    void prime_prefill_stage(int layer, int start, int tokens);
    void set_stage_prefill_prediction(bool enabled);
    void set_stage_rows(std::shared_ptr<shifter_native::experts::HostExpertRows> rows);
    std::vector<float> execute_staged(std::span<const int> ids, int start, std::span<const int> outputs, int first, int last,
                                      std::ptrdiff_t in_offset, std::ptrdiff_t out_offset);
    std::vector<int> draft(int pending, int count);
    std::vector<float> verify(std::span<const int> ids);
    void verify_device(std::span<const int> ids, void* scores);
    // Draft, then launch verification of the resulting proposal without returning to the caller.
    std::vector<int> draft_verify(int pending, int count, void* scores);
    void enqueue_prefill(std::span<const int> ids, int start);
    void execute_device(std::span<const int> ids, int start, std::span<const int> outputs, void* scores);
    // One decode token for each listed slot in a single forward pass; scores row b for slots[b].
    void execute_decode_batch(std::span<const int> slots, std::span<const int> tokens, void* scores);
    std::vector<int> execute_decode_batch_argmax(std::span<const int> slots, std::span<const int> tokens);
    // Batched MTP over distinct slots: proposals for each row, one verifier forward over
    // rows of `width` tokens (scores row-major by row then column), and per-row commits.
    std::vector<std::vector<int>> draft_batch(std::span<const int> slots, std::span<const int> pending, int count);
    // Windows proposed by another drafter (rows of `width` ids, the pending token first): verify_batch takes them as drafts.
    void adopt_proposals(std::span<const int> slots, std::span<const int> ids, int width);
    // `trees`: each window as a draft tree (native/host/window_tree.h), 0 for a line; empty: all are lines.
    void verify_batch(std::span<const int> slots, std::span<const int> ids, int width, void* scores, std::span<const std::uint32_t> trees = {});
    // Whether windows may be draft trees, and how (Impl::tree_side_depth).
    [[nodiscard]] bool takes_trees();
    [[nodiscard]] const char* tree_refusal();           // why not, or ""
    [[nodiscard]] int tree_side_depth(int start, int columns, int longest);
    // verify_batch for a greedy round: returns the best id of every row. With `drafter` (one sequence, up to eight rows)
    // its next block is queued behind the window on the card; `first` is that block's first position with features.
    // A round whose draft is queued already: waits for the block, takes as many of its tokens as pay for their rows and verifies them
    // with the next block queued behind, before the caller hears of any of it. `row_worth[k]`: tokens that k proposals have to earn;
    // `trust` corrects the drafter's confidences (WindowPolicy.window, whose arithmetic this is). `tail`: the proposal tail
    // of the block queued behind, or null. `block` takes the drafter's result; returns the best token of every row.
    // `leaves`: the window may also hold this many of the drafter's second choices, chosen as WindowPolicy.leaves does. `tree`: the window is the
    // best-first draft tree of at most this many guesses that WindowPolicy.tree chooses (the drafter was made with a table). `drafts` are the
    // guesses of the likeliest path, or the accepted path where that leaves it, and `best` belongs to the pending token and them: a chain, which a
    // commit takes from its front. `first`: the drafter has no context below this position. `rows` counts what was verified, `line` the rows of the likeliest path, `aside` the accepted rows beside it.
    struct DraftedRound { std::vector<std::uint32_t> block; std::vector<int> best, drafts; int rows = 0, line = 0, aside = 0; };
    DraftedRound verify_drafted(int slot, int pending, ops::BlockDrafter& drafter, int sequence, std::span<const double> row_worth,
                                double trust, const std::int32_t* tail, int tree = 0, float temperature = 1, int first = 0);
    // The same as two calls: the round runs on a thread of its own, so that the caller can publish the tokens of the round before
    // meanwhile. Any other call of the program waits for it first. `finish_drafted` returns what verify_drafted would, once.
    void begin_drafted(int slot, int pending, std::shared_ptr<ops::BlockDrafter> drafter, int sequence, std::vector<double> row_worth,
                       double trust, std::vector<std::int32_t> tail, int tree = 0, float temperature = 1, int first = 0);
    DraftedRound finish_drafted();
    void abandon_drafted();         // the round is not wanted; what failed in it is thrown here
    std::vector<int> verify_greedy(std::span<const int> slots, std::span<const int> ids, int width,
                                   ops::BlockDrafter* drafter = nullptr, int first = 0, std::span<const std::uint32_t> trees = {});
    // The same on a stage that ends before the last layer: rows go in and out through the stage rows, at offset 0.
    // Windows of one row are committed with commit(), wider ones with commit_batch().
    void verify_stage_batch(std::span<const int> slots, std::span<const int> ids, int width, int first, int last, std::span<const std::uint32_t> trees = {});
    // One committed token of each sequence through the layers [first, last) of an earlier stage, all rows together. The hidden rows
    // lie in the stage rows in the order of `slots`.
    void execute_stage_batch(std::span<const int> slots, std::span<const int> tokens, int first, int last);
    // `paths`: the rows of each accepted chain, four bits a row, where its window was a draft tree; 0: the first rows.
    void commit_batch(std::span<const int> slots, std::span<const int> counts, std::span<const std::uint32_t> paths = {});
    // Draft and verify one batched round with device-gathered inputs; returns the drafts.
    std::vector<std::vector<int>> propose_verify_batch(std::span<const int> slots, std::span<const int> pending,
                                                       int count, void* scores);
    std::uintptr_t cuda_stream() const;
    // Verify proposals from a separate drafter on a single resident sequence.
    // `consistent`: single-token execution takes the verifier's arithmetic, so a verification row equals a serial step.
    void prepare_external_verifier(int width, bool consistent = false);
    std::vector<int> verify_external(std::span<const int> tokens);
    std::vector<float> score_external(std::span<const int> tokens);
    // Records the block drafter's taps from now on; returns the host address of the ring (see program_impl.h).
    // `on_card`: in device memory, for a drafter on this card that reads the rings in place; else in pinned host memory.
    std::uintptr_t record_features(const std::vector<int>& layers, bool on_card = false);
    // A block drafter on this program's device that reads its output head in place. `recorded`: it also reads the features this
    // program records, one ring per sequence slot; else it allocates rings. The caller closes it before the program.
    [[nodiscard]] bool supports_block_drafter() const;
    std::shared_ptr<ops::BlockDrafter> create_block_drafter(ops::BlockDrafterSetup setup, bool recorded, std::shared_ptr<AllocationBudget> budget = {});
    void commit(int count);
    void abort();
    int frontier() const;
    std::vector<float> execute(std::span<const int> tokens, int start, std::span<const int> outputs);
    int execute_argmax(std::span<const int> tokens, int start, int output);
    [[nodiscard]] int vocabulary() const;
    [[nodiscard]] std::size_t host_weight_bytes() const;
    [[nodiscard]] std::size_t managed_host_bytes() const;
    // Recurrent state of all sequences, then what verification keeps to return to any prefix of a window.
    [[nodiscard]] std::pair<std::size_t, std::size_t> recurrent_state_bytes() const;
    [[nodiscard]] std::shared_ptr<AllocationBudget> allocation_budget() const { return resources_; }
    [[nodiscard]] std::size_t device_weight_bytes() const;
    [[nodiscard]] const ScreenedHeadState& screened_head_state() const;    // whether greedy verification is screened, or what is against it
    std::size_t place_token_inputs();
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
    struct Owned {
        std::unique_ptr<Impl> value;
        std::unique_ptr<host::RoundWorker> rounds;      // of begin_drafted; after `value`, so that it ends first
        Impl& operator*() const {
            if (rounds) rounds->wait();
            if (!value) throw std::logic_error("the CUDA program is closed");
            return *value;
        }
        Impl* operator->() const { return &**this; }
    } impl_;
    DraftedRound drafted_;
    std::exception_ptr drafted_error_;
    bool drafted_open_ = false;
    bool drafted_began_ = false;    // the failed round had passed its checks
    void rethrow_drafted();
};

} // namespace shifter_native::models::qwen4_moe
