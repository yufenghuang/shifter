#pragma once

#include <map>
#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <nlohmann/json.hpp>
#include <span>
#include <sycl/sycl.hpp>
#include <vector>

namespace shifter_native::models::qwen4_moe::sycl_backend {

struct LayerTrace {
    std::span<const std::uint16_t> residual, attention_input, attention_output, mlp_input, mlp_output;
    std::span<const int> expert_ids, selected_tokens;
};

using LayerObserver = std::function<void(int position, int layer, const LayerTrace& trace)>;
using ScoreObserver = std::function<void(std::span<const float> scores)>;

// Eager A16 correctness path for one fresh sequence with BF16 KV and index keys.
// The validated inventory comes from the existing Qwen4 GGUF adapter.
// Returns the last consumed token's vocabulary scores. The optional score
// observer sees scores starting at score_from in sequence order. Callback views are
// valid only for the duration of the callback.
std::vector<float> forward_tokens(sycl::queue& queue, const std::filesystem::path& artifact,
                                  const nlohmann::json& inventory, std::span<const int> token_ids,
                                  const LayerObserver& observe = {}, const ScoreObserver& observe_scores = {},
                                  int score_from = 0, std::size_t resident_weight_budget = 0,
                                  bool a8_projections = false, int prefill_chunk = 64, bool protected_kv = false, bool xmx_router = false, bool gpu_attention_prepare = false, bool fast_router = false, bool matrix_attention = false);

struct ForwardTiming {
    double prefill_seconds = 0;
    double decode_seconds = 0;
    double decode_head_seconds = 0;
    double decode_mix_seconds = 0, decode_attention_seconds = 0, decode_experts_seconds = 0;
    double decode_gdn_seconds = 0, decode_full_attention_seconds = 0;
    double decode_gdn_inputs_seconds = 0, decode_gdn_window_seconds = 0, decode_gdn_output_seconds = 0;
    double decode_gdn_chained_seconds = 0;
    double decode_full_inputs_seconds = 0, decode_full_prepare_seconds = 0, decode_full_attend_seconds = 0, decode_full_output_seconds = 0;
    double decode_routed_seconds = 0, decode_shared_seconds = 0;
    double decode_routed_gate_up_seconds = 0, decode_routed_down_seconds = 0;
    double decode_engram_lookup_seconds = 0, decode_engram_projection_seconds = 0, decode_engram_apply_seconds = 0;
    double decode_engram_host_seconds = 0, decode_engram_materialize_seconds = 0;
    std::size_t decode_engram_cache_hits = 0, decode_engram_cache_misses = 0;
    double decode_router_seconds = 0, decode_expert_gather_seconds = 0;
    double decode_norm_seconds = 0, decode_hc_down_seconds = 0, decode_hc_up_seconds = 0;
    double decode_engram_seconds = 0, decode_inject_seconds = 0;
    double prefill_engram_seconds = 0, prefill_attention_seconds = 0, prefill_experts_seconds = 0;
    double prefill_gdn_seconds = 0, prefill_full_attention_seconds = 0;
    double prefill_gdn_inputs_seconds = 0, prefill_gdn_window_seconds = 0, prefill_gdn_output_seconds = 0;
    double prefill_gdn_chained_seconds = 0;
    double prefill_full_inputs_seconds = 0, prefill_full_prepare_seconds = 0, prefill_full_attend_seconds = 0, prefill_full_output_seconds = 0;
    double prefill_embedding_seconds = 0, prefill_mix_seconds = 0, prefill_head_seconds = 0;
    double prefill_norm_seconds = 0, prefill_hc_down_seconds = 0, prefill_hc_up_seconds = 0;
    double prefill_router_seconds = 0, prefill_routed_seconds = 0, prefill_shared_seconds = 0;
    double prefill_expert_staging_seconds = 0, prefill_expert_project_seconds = 0;
    double prefill_expert_group_seconds = 0, prefill_expert_gather_seconds = 0, prefill_expert_scatter_seconds = 0;
    double prefill_a8_prepare_seconds = 0, prefill_a8_repack_seconds = 0, prefill_a8_xmx_seconds = 0;
    std::size_t resident_bytes_remaining = 0;
    int top_token = -1;
    std::vector<float> final_logits;
};

// D50: weights another owner holds, keyed by checkpoint file offsets. The Intel engine's store implements it in
// the in-process prefill module: dense tensors in imported device slabs, routed experts in imported slot planes or in
// its host RAM blocks.
struct ExternalWeights {
    virtual ~ExternalWeights() = default;
    // Device address of a checkpoint byte range when it is held contiguously in device memory, else null.
    virtual const void* device_range(std::uint64_t file_offset, std::uint64_t bytes) const = 0;
    // Where expert `expert` of the expert part whose expert 0 starts at `part_file_offset` is for this prompt:
    // a device address, a host address, or neither (read it from the file).
    struct Source { std::uint64_t device = 0, host = 0; };
    virtual Source expert_source(int layer, std::uint64_t part_file_offset, int expert) const = 0;
};

// What the caller of a prompt reads besides the logits: the inputs of the token mixers of `layers` (into the ring of the sink "features.ring",
// BF16 [layer][4,096 positions][width], else as planes "<layer>.features"), and the final rows, through the registered reader of that name.
// A speculative method declares them; the prefill does not know what they are for.
struct PromptFeatures {
    std::vector<int> layers;
    std::string reader;
};

// The images of a prompt: (t, h, w) of every prompt cell (a cell past them has its own index on every axis), and BF16 rows that stand in
// place of the token embeddings from cell `first` on. Empty: a text prompt.
struct PromptMedia {
    static constexpr int axes = 3;
    struct Rows { int first = 0, count = 0; std::vector<std::uint16_t> values; };
    std::vector<int> positions;
    std::vector<Rows> rows;
};

// One fresh-sequence prefill over external weights, for a host that keeps the model loaded between prompts.
class InProcessPrefill {
public:
    InProcessPrefill(sycl::queue& queue, const std::filesystem::path& artifact, const nlohmann::json& inventory,
                     std::size_t resident_weight_budget, std::shared_ptr<ExternalWeights> weights);
    ~InProcessPrefill();
    // A plane of exported state, named as the state files: a view into pinned memory that stays valid until the next prefill starts.
    struct Plane { std::string name; const char* data; std::size_t bytes; };
    // One chunk of a prompt through the layers of a stage (set_layers): `first` tokens came before it. The rows in come from the stage before
    // (null: this one starts from the tokens); a last stage gives the scores of the chunk's last position, any other its rows.
    struct Chunk {
        int first = 0;
        const void* rows = nullptr;          // [tokens][streams * width], BF16 or FP32, read before start_chunk returns
        bool rows_bf16 = false;
        bool scores = false;
        int limit = 0;                       // positions the receiving caches hold
    };
    struct Result {
        std::vector<float> logits;                                  // the last position's scores
        std::vector<Plane> planes;                                  // prefill(): everything; finish(): the planes exported after the last layer
        const char* rows = nullptr;                                 // start_chunk: the BF16 rows for the next stage, valid until the next chunk starts
        std::size_t rows_bytes = 0;
        double seconds = 0;
        std::uint64_t miss_bytes = 0, file_bytes = 0, copied_dense_bytes = 0;
        std::vector<std::pair<std::string, double>> stats;     // host-side phase seconds of this prompt
        std::vector<std::array<double, 3>> host_trace;         // layer, kind (0 start, 1 experts in, 2 experts out, 3/4 issue), ms
        std::vector<std::array<double, 4>> repack_trace;       // main queue trace points: layer, kind, start, end (us)
    };
    // The prefill runs on its own thread: layer(l) returns layer l's state when its copies are done (-1: the planes exported after
    // the last layer). The last layer of a window returns only when the thread submits nothing more until the importer asks for the next
    // unit: the importer submits its own work then, and only then. finish() joins the thread.
    // `window` (D74): 0 runs the prompt as one window; otherwise the windows of this many tokens (the last may be shorter) run one after
    // the other and layer(u) takes unit u = window * layers + layer (the state goes to the direct sinks as each window's layer ends).
    // The reader "mtp" fills the draft layer's cache (sinks "mtp.kv" and "mtp.qsa") and returns the last final row as the plane "mtp.tap".
    void start(std::span<const int> token_ids, const PromptFeatures& features, int window = 0);
    // The images of the prompts that start from now on, until the next call.
    void set_media(PromptMedia media);
    // The layers this card runs, [first, stop). Before the first prompt.
    void set_layers(int first, int stop);
    // As start(), for one chunk. `token_ids`: every token up to the end of the chunk (the Engram reads the ones before it). The state stays
    // here for the next chunk, which has to begin where this one ends; a chunk at position 0 starts a new prompt. Every chunk also leaves its
    // whole state in the direct sinks, so the owner may go on by itself after any of them.
    void start_chunk(std::span<const int> token_ids, const Chunk& chunk, const PromptFeatures& features);
    int chunk_end();                         // where the kept state ends (0: none)
    // Goes on behind `position` tokens that the owner's state holds: a sequence that decoded, or came back from a prefix cache. The keys and values stay in
    // the bound caches, and the recurrent states are read from the bound buffers; the rest comes as host planes: "<layer>.keys" (BF16, 128 a block: the
    // finished keys of the attention index) and "ple" (BF16). `position` ends a block of the index.
    void adopt(int position, int limit, const std::map<std::string, std::vector<char>>& planes);
    void drop_state();                       // gives the kept state back
    std::vector<Plane> layer(int layer);
    Result finish();
    Result prefill(std::span<const int> token_ids, const PromptFeatures& features);   // start + finish, planes of the whole prompt
    // Planes named "<layer>.<role>" (roles rec, conv, kv, qsa) are written into this device memory directly (see TokenForward::DirectSink).
    void set_direct_sink(const std::string& key, void* pointer, std::size_t bytes);
    void clear_direct_sinks();
    // Return the device memory kept between prompts (cached scratch, expert banks, dense layouts) to the driver; the next prompt pays for it again.
    void trim();
    void map_tables();          // the lookup tables of the model file, so that a prompt takes no page faults on them
    // The grant for this module's device + shared USM (0: none) and the stream-ordered scratch arena inside it; before the first prompt.
    void set_budget(std::size_t grant_bytes, std::size_t arena_bytes, bool keep = false);
    // D52: run each layer's tokens in slices of this many (0: the whole window).
    void set_slice(int tokens);
    void set_lane_slots(const std::vector<bool>& layers);   // D72 A3: per layer, the store's slots hold the lane layout (read in place)
    void set_lane_store(bool enabled);       // D67: the expert banks are resident in the lane layout (the engine's store converted them in place)
    // What the module holds, from its allocation ledger (blocks the kernel headers allocate themselves are not in it).
    struct MemoryReport {
        struct Site { std::string kind, where; std::size_t bytes = 0, count = 0; };
        std::size_t device = 0, shared = 0, host = 0;                    // live bytes
        std::size_t device_peak = 0, shared_peak = 0, host_peak = 0;     // since the last reset
        std::size_t gpu_peak = 0;                                        // device + shared
        std::size_t in_use_peak = 0;                                     // the same without the idle scratch cache: the working set
        std::size_t cached_device = 0, cached_shared = 0;                // of the live bytes, idle in the scratch caches
        std::size_t arena_capacity = 0, arena_used = 0, arena_peak = 0, arena_served = 0, arena_refused = 0;   // the stream-ordered scratch arena
        std::vector<Site> sites;                                         // largest first
        std::vector<Site> peak_sites;                                    // the blocks in use when the working set peaked (SHIFTER_B70_PEAK_SITES=1)
    };
    MemoryReport memory(bool reset_peaks = false, bool sites = true);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct VerifierParity {
    std::size_t rows = 0, values = 0, mismatches = 0;
    std::size_t state_values = 0, state_mismatches = 0;
    float max_absolute_difference = 0;
};

// Compare the same fixed sequence scored in verifier-sized windows and one
// token at a time, retaining independent fresh recurrent and KV state.
VerifierParity check_verifier_parity(sycl::queue& queue, const std::filesystem::path& artifact,
                                     const nlohmann::json& inventory, std::span<const int> token_ids,
                                     int window, std::size_t resident_weight_budget = 0, bool protected_kv = false);
VerifierParity check_verifier_transaction(sycl::queue& queue, const std::filesystem::path& artifact,
                                          const nlohmann::json& inventory, std::span<const int> token_ids,
                                          int prefix, int window, int keep,
                                          std::size_t resident_weight_budget = 0, bool protected_kv = false);

struct MtpProbe {
    int pending = -1, accepted = 0;
    std::vector<int> proposals;
    VerifierParity verification;
    double draft_seconds = 0, verify_seconds = 0;
};

// Exercise the draft block and compare batched verifier scores with causal replay.
MtpProbe probe_mtp(sycl::queue& queue, const std::filesystem::path& artifact,
                   const nlohmann::json& inventory, std::span<const int> token_ids,
                   int prefix, int depth, std::size_t resident_weight_budget = 0);

struct MtpRounds {
    int initial_pending = -1;
    std::vector<int> accepted_per_round, emitted, draft_widths, draft_attempts;
    std::vector<double> round_seconds, round_draft_seconds;
    std::size_t sequence_mismatches = 0;
    double checkpoint_seconds = 0, draft_seconds = 0, verify_seconds = 0, commit_seconds = 0;
    double verify_forward_seconds = 0, verify_head_seconds = 0;
    ForwardTiming verifier_detail;
    ForwardTiming draft_detail;
    ForwardTiming first_draft_detail;
};

MtpRounds check_mtp_rounds(sycl::queue& queue, const std::filesystem::path& artifact,
                           const nlohmann::json& inventory, std::span<const int> token_ids,
                           int prefix, int depth, int rounds, std::size_t resident_weight_budget = 0,
                           bool adaptive = false, const std::vector<double>& depth_costs_ms = {},
                           bool exercise_sparse_index = false, bool protected_kv = false, bool fast_router = false);

// Times the eager reference on a fixed sequence. Decode consumes the suffix one
// token at a time and reads its logits on each step. Both phases share state.
ForwardTiming time_forward_tokens(sycl::queue& queue, const std::filesystem::path& artifact,
                                  const nlohmann::json& inventory, std::span<const int> token_ids,
                                  int prefill_tokens, int prefill_chunk, bool a8_projections = false,
                                  std::size_t resident_weight_budget = 0, int warmups = 0, bool protected_kv = false, bool xmx_router = false, bool gpu_attention_prepare = false, bool matrix_attention = false);

}  // namespace shifter_native::models::qwen4_moe::sycl_backend
