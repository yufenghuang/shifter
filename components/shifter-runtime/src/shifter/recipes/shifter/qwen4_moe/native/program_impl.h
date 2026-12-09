// Program::Impl: the Qwen4 program's state and member declarations. Private to the recipe;
// each unit under native/ defines the members it owns.
#pragma once

#include "shifter/recipes/shifter/qwen4_moe/native/execution/binding_observations.h"

#include "shifter/recipes/types/cuda/native/core/memory_plan.h"
#include "shifter/recipes/types/cuda/native/core/cpu/task_pool.h"
#include "shifter/recipes/types/cuda/native/core/serving_memory.h"
#include "shifter/kernels/cuda/softmax_attention/dense/causal_cache/int8/launch.h"
#include "shifter/recipes/shifter/qwen4_moe/native/program.h"
#include "shifter/recipes/shifter/qwen4_moe/native/config.h"
#include "shifter/recipes/shifter/qwen4_moe/native/load/weights.h"
#include "shifter/recipes/shared/native/common/context/paged_kv.h"
#include "shifter/recipes/shared/native/common/graph.h"
#include "shifter/recipes/types/cuda/native/core/linear_attention_state.h"
#include "shifter/recipes/types/cuda/native/core/state_image.h"
#include <fstream>
#include <nvtx3/nvToolsExt.h>
#include "shifter/regions/shifter/qwen4_moe/native/pointwise.h"
#include "shifter/regions/shifter/qwen4_moe/native/qsa.h"
#include "shifter/regions/shifter/qwen4_moe/native/projection_policy.h"
#include "shifter/regions/shifter/qwen4_moe/native/rows.h"
#include "shifter/kernels/cuda/linear/pquant/dispatch.h"
#include "shifter/kernels/cuda/linear/pquant/a16_matrix.h"
#include "shifter/kernels/cuda/linear/pquant/packed_moe_decode.h"
#include "shifter/kernels/cuda/linear/pquant/packed_hyperconnection.h"
#include "shifter/regions/shared/cuda/moe/kernels/cuda/groupwise_int/packed_products.h"
#include "shifter/native/include/shifter_native/ops/kv_cache_append.h"
#include "shifter/native/include/shifter_native/ops/argmax.h"
#include "shifter/native/include/shifter_native/ops/causal_conv1d_silu.h"
#include "shifter/native/include/shifter_native/ops/gated_delta_net.h"
#include "shifter/native/include/shifter_native/ops/gdn_control.h"
#include "shifter/regions/shared/cuda/gdn_input/pquant.h"
#include "shifter/regions/shared/cuda/gdn_input/projected_conv.h"
#include "shifter/recipes/types/cuda/native/core/gdn_replay_records.h"
#include "shifter/native/include/shifter_native/ops/gdn_replay.h"
#include "shifter/native/include/shifter_native/ops/moe.h"
#include "shifter/native/include/shifter_native/ops/rmsnorm.h"
#include "shifter/native/include/shifter_native/ops/rope.h"
#include "shifter/native/include/shifter_native/ops/silu_mul.h"
#include "shifter/native/include/shifter_native/ops/softmax_attention.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <limits>
#include <exception>
#include <cublas_v2.h>
#include <numeric>
#include <optional>
#include <tuple>
#include <stdexcept>
#include <string>
#include <thread>
#include <latch>
#include <mutex>
#include <unordered_map>

namespace shifter_native::models::qwen4_moe {
namespace detail {

// Device bytes of each cache save transfers at different rates: an offloaded expert byte is read
// on every use, a streamed KV block beyond the protected recent window only when it misses the
// block cache (about 5% of selections). The values order the caches; the floor is a minimum.
inline constexpr double kExpertCacheValue = 1.0;
inline constexpr double kStreamedKvValue = 0.05;
inline constexpr std::size_t kRecentKvTokens = 1024;
// Device memory a streamed KV window beside resident experts leaves unplanned, for allocations
// made after the warm pass.

class ComponentRange {
public:
    explicit ComponentRange(const char* name) { nvtxRangePushA(name); }
    ~ComponentRange() { nvtxRangePop(); }
    ComponentRange(const ComponentRange&) = delete;
    ComponentRange& operator=(const ComponentRange&) = delete;
};


// What construction placed on the device, stage by stage, for the low-memory report. Every
// figure is the budget's usage for this artifact and these settings.
struct LoadLedger {
    std::size_t limit = 0, available = 0, last = 0;
    bool serving = false;
    std::vector<std::pair<std::string, std::size_t>> stages;
    std::size_t weights = 0, workspace = 0, proposal = 0;
};
inline thread_local LoadLedger load_ledger;

inline void begin_load_ledger(int device, bool serving = false) {
    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaFree(nullptr));
    load_ledger = {};
    load_ledger.serving = serving;
    const auto& budget = active_allocation_budget();
    load_ledger.limit = budget ? budget->device_limit.load() : 0;
    load_ledger.last = device_usage();
    load_ledger.available = device_available();
}

// A shortfall whose size is known: `missing` more bytes would let `stage` fit.
struct LowMemory : std::runtime_error {
    std::size_t missing;
    LowMemory(const std::string& stage, std::size_t bytes) : std::runtime_error(stage), missing(bytes) {}
};

inline std::string mib(std::size_t bytes) { return std::to_string((bytes + (std::size_t(1) << 20) - 1) >> 20) + " MiB"; }

inline std::string low_memory_report(const nlohmann::json& artifact, int context, int chunk, int sequences, int mtp_depth,
                              const std::string& proposal_head, int output_rows, const LowMemory* known, const std::string& cause) {
    const auto& l = load_ledger;
    const std::size_t missing = known ? known->missing : 0;
    std::string r = "Qwen4 does not fit in device memory with these settings: ";
    if (known) r += std::string(known->what()) + " needs " + mib(missing) + " more than is free.";
    else r += "an allocation failed " + (l.stages.empty() ? std::string("while loading the weights")
                                                          : "after the " + l.stages.back().first + " stage") +
              " (" + cause.substr(cause.rfind(": ") == std::string::npos ? 0 : cause.rfind(": ") + 2) + ").";
    r += "\nAvailable to Qwen4 at load: " + mib(l.available);
    if (l.limit) r += " of its device budget of " + mib(l.limit);
    r += ".";
    if (!l.stages.empty()) {
        r += "\nTaken by Qwen4:";
        for (const auto& [stage, bytes] : l.stages) r += " " + stage + " " + mib(bytes) + ";";
        r += " of which weights " + mib(l.weights) + ", workspace " + mib(l.workspace) + ".";
    }
    if (known) r += "\nThese settings need about " + mib(l.available + missing) + " available.";
    r += "\nTo fit, any of:";
    if (l.serving)
        r += "\n  - increase memory.vram_limit_gib or authorize offload with memory.ram_limit_gib or memory.ssd_offload;";
    else
        r += "\n  - expert_placement='slots' keeps the routed experts in pinned RAM;";
    try {
        // Workspace grows with the prefill chunk; find the chunk whose saving covers the shortfall.
        const Geometry geometry(artifact);
        const auto workspace = [&](int c) {
            return workspace_bytes(geometry, context, std::max(c, sequences * (mtp_depth + 1)),
                                   sequences, mtp_depth, output_rows);
        };
        int smaller = chunk / 2;
        while (missing && smaller > 16 && workspace(chunk) - workspace(smaller) < missing) smaller /= 2;
        if (smaller >= 1 && smaller < chunk && workspace(smaller) < workspace(chunk))
            r += "\n  - prefill chunk " + std::to_string(chunk) + " -> " + std::to_string(smaller) + " saves " +
                 mib(workspace(chunk) - workspace(smaller)) + ";";
    } catch (const std::exception&) {}
    for (const auto& [stage, bytes] : l.stages)
        if (stage == "layer state and tables" && sequences > 1) {
            const std::size_t lane = bytes / sequences;
            r += "\n  - fewer lanes: each takes about " + mib(lane) + " of layer state";
            if (missing && lane) {
                const long long keep = sequences - (long long)((missing + lane - 1) / lane);
                if (keep >= 1) r += " (" + std::to_string(keep) + " lanes or fewer cover the shortfall)";
            }
            r += ";";
        }
    if (mtp_depth && proposal_head != "full" && l.proposal)
        r += "\n  - mtp_draft_head=full drops the proposal head (" + mib(l.proposal) + ");";
    r += "\n  - a shorter context (" + std::to_string(context) + " tokens now; KV and index memory scale with it);";
    r += known ? "\n  - or a GPU with at least " + mib(l.available + missing) + " free." : "\n  - or a GPU with more free memory.";
    return r;
}

inline const std::string kText = "model.language_model.";

inline void blas_check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(cublasGetStatusString(status));
}

class Blas {
public:
    // `workspace`: an explicit cuBLAS workspace of this many bytes (0: the library default),
    // for the many secondary streams whose GEMMs are small.
    explicit Blas(cudaStream_t stream, std::size_t workspace = 0) : stream_(stream) {
        blas_check(cublasCreate(&handle_));
        try {
            blas_check(cublasSetStream(handle_, stream));
            if (workspace) {
                int ordinal = 0;
                CUDA_CHECK(cudaGetDevice(&ordinal));
                workspace_ = DeviceBuffer(Device::cuda(ordinal), workspace);
                blas_check(cublasSetWorkspace(handle_, workspace_.data(), workspace));
            }
        } catch (...) {
            cublasDestroy(handle_);
            throw;
        }
    }
    ~Blas() { cublasDestroy(handle_); }
    Blas(const Blas&) = delete;
    Blas& operator=(const Blas&) = delete;
    [[nodiscard]] cudaStream_t stream() const noexcept { return stream_; }

    // Rows [first, first + rows) of each output column; the column stride is the output's (a row slice keeps it).
    void linear(const Tensor& x, const void* weight, int rows, Tensor& output, int first = 0) const {
        const float alpha = 1.0f, beta = 0.0f;
        auto* dest = static_cast<std::uint16_t*>(output.data) + first;
        const int stride = int(output.nb[1] / sizeof(std::uint16_t));
        blas_check(cublasGemmEx(handle_, CUBLAS_OP_T, CUBLAS_OP_N, rows, x.ne[1], x.ne[0],
            &alpha, weight, CUDA_R_16BF, x.ne[0], x.data, CUDA_R_16BF, x.ne[0], &beta,
            dest, CUDA_R_16BF, stride, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Independent one-column GEMVs share the weight matrix and retain the
    // ordinary BF16 router rounding at expert selection boundaries.
    void batched_vectors(const Tensor& x, const void* weight, Tensor& output,
                         int first_row = 0, int row_count = 0) const {
        const int width = x.ne[0], stride = output.ne[0];
        const int rows = row_count ? row_count : stride;
        const auto* w = static_cast<const std::uint16_t*>(weight) + std::size_t(first_row) * width;
        auto* y = static_cast<std::uint16_t*>(output.data) + first_row;
        const float alpha = 1.f, beta = 0.f;
        blas_check(cublasGemmStridedBatchedEx(handle_, CUBLAS_OP_T, CUBLAS_OP_N,
            rows, 1, width, &alpha, w, CUDA_R_16BF, width, 0,
            x.data, CUDA_R_16BF, width, width, &beta, y, CUDA_R_16BF,
            stride, stride, x.ne[1], CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    void scores(const Tensor& q, const Tensor& k, Tensor& scores) const {
        const float alpha = 1.0f, beta = 0.0f;
        blas_check(cublasGemmEx(handle_, CUBLAS_OP_T, CUBLAS_OP_N, k.ne[1], q.ne[1], k.ne[0],
            &alpha, k.data, CUDA_R_16BF, k.ne[0], q.data, CUDA_R_16BF, q.ne[0], &beta,
            scores.data, CUDA_R_32F, scores.ne[0], CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    void integer_scores(const Tensor& q, const Tensor& k, Tensor& dots) const {
        const int alpha = 1, beta = 0;
        blas_check(cublasGemmEx(handle_, CUBLAS_OP_T, CUBLAS_OP_N, k.ne[1], q.ne[1], k.ne[0],
            &alpha, k.data, CUDA_R_8I, k.ne[0], q.data, CUDA_R_8I, q.ne[0], &beta,
            dots.data, CUDA_R_32I, dots.ne[0], CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

private:
    cublasHandle_t handle_{};
    cudaStream_t stream_{};
    DeviceBuffer workspace_;
};

struct PreparedSq8 {
    DeviceBuffer scales, rotation;
    DeviceBuffer codes;   // INT8 rows of packed banks, materialized once for the A8 prefill (else empty)
    Weight view;
};

// A GDN state field of the active slot inside the shared state image.
struct StateRef {
    MemorySpan memory;
    [[nodiscard]] MemorySpan span() const noexcept { return memory; }
    [[nodiscard]] std::size_t size() const noexcept { return memory.bytes; }
    [[nodiscard]] void* data() const noexcept { return memory.data; }
};

struct LayerState {
    DeviceBuffer conv_prefixes, recurrence_prefixes;
    StateRef conv, recurrence;
    int compact = -1;
    DeviceBuffer router, convolution, index_keys;
    DemandDeviceBuffer index_blocks, index_scales;
    int indexed = -1;
    PreparedSq8 shared_gate_up;
    PreparedSq8 gdn_input;
    const Weight* gdn_output = nullptr;
    PreparedSq8 attention_input;
    const Weight* attention_output = nullptr;
    DeviceBuffer gdn_control_weights;
    DeviceBuffer gdn_plain_controls;   // in_proj_a | in_proj_b as BF16 in the unrotated basis (prefill)
    Weight gdn_control_view;
    DeviceBuffer gdn_rotation;   // BF16 input signs when qkv/z project on their own codecs
    Weight gdn_rotation_view;
    PreparedSq8 gdn_unpacked;    // joined qkv|z channel scales, and their INT8 codes under the A8 prefill
};

} // namespace detail

using namespace detail;

// Host-side time between GPU phases of batched MTP, reported when diagnostics are enabled.
struct HostTiming {
    using Clock = std::chrono::steady_clock;
    DiagnosticSink diagnostics;
    bool enabled = false;
    std::map<std::string, std::vector<float>> samples;
    Clock::time_point mark = Clock::now();
    void start() { if (enabled) mark = Clock::now(); }
    const char* phase = "";
    void lap(const char* label) {
        if (!enabled) return;
        const auto now = Clock::now();
        auto& series = samples[std::string(phase) + label];
        if (series.size() < 4096)
            series.push_back(std::chrono::duration<float, std::micro>(now - mark).count());
        mark = now;
    }
    ~HostTiming() {
        for (auto& [label, values] : samples) {
            std::sort(values.begin(), values.end());
            report(diagnostics, LogLevel::Debug, "host timing %-28s median %8.1f us  p90 %8.1f us  x %zu\n", label.c_str(),
                         values[values.size() / 2], values[values.size() * 9 / 10], values.size());
        }
    }
};

struct Program::Impl {
    Tuning tuning;
    HostTiming host_timing;
    bool warned_staging_floor = false;
    DeviceContext context;
    Geometry geometry;
    int context_size, chunk;
    WeightBanks weights;
    DeviceBuffer work_storage;
    DemandDeviceBuffer elastic_work;
    std::size_t work_slice = 0;
    int prefill_hint = 0;
    MemoryArena work;
    Blas blas;
    CudaStream expert_stream{context};
    // An A8 window runs its routed experts and its shared expert side by side on these streams. Both
    // dispatch ahead of the combine stream, where the first half of the routed combine fills the SMs the
    // second half of the down GEMM leaves free; the combine adds the shared expert.
    CudaStream routed_stream{context, StreamPriority::High};
    CudaStream shared_stream{context, StreamPriority::High};
    CudaStream combine_stream{context};

    // Per-row attention chains of a batched step run concurrently on these streams.
    std::vector<std::unique_ptr<CudaStream>> row_streams;
    std::vector<cudaEvent_t> row_events;
    // A batched commit folds GDN records on this stream while the draft cache catches up and the
    // next draft runs: drafting reads neither the records nor the GDN state. Every other entry
    // point settles the fold first.
    CudaStream fold_stream{context};
    // The draft cache catches up on verified windows beside the verifier's final projection.
    CudaStream catch_up_stream{context};
    cudaEvent_t catch_up_ready = nullptr, catch_up_done = nullptr;
    std::size_t arena_high = 0;
    cudaEvent_t fold_ready = nullptr, fold_done = nullptr;
    bool fold_pending = false;
    static constexpr int kFoldRows = 32;
    DeviceBuffer fold_sources_buffer, fold_columns_buffer;
    void settle() {
        if (fold_pending) {
            CUDA_CHECK(cudaStreamWaitEvent(context.stream(), fold_done, 0));
            fold_pending = false;
        }
    }
    CudaExecutionView expert_execution{context.execution_view(expert_stream.stream())};
    CudaExecutionView routed_execution{context.execution_view(routed_stream.stream())};
    CudaExecutionView combine_execution{context.execution_view(combine_stream.stream())};
    Blas auxiliary_blas{expert_stream.stream()};
    // cuBLAS work runs on the stream that issues it: per-row attention chains and the MTP
    // catch-up issue on their own streams, and a handle bound to the main stream would put
    // their GEMMs outside their chain's order. One handle (and workspace) per stream.
    std::map<cudaStream_t, std::unique_ptr<Blas>> stream_blas;
    const Blas& blas_on();
    void prepare_blas(cudaStream_t stream) {
        if (stream != blas.stream() && stream != auxiliary_blas.stream() && !stream_blas[stream])
            stream_blas[stream] = std::make_unique<Blas>(stream, std::size_t(4) << 20);
    }
    CudaCompletionEvent routes_ready{context}, experts_done{context}, up_weights_ready{context};
    CudaCompletionEvent routed_half_ready{context}, routed_half_combined{context}, shared_done{context};
    std::vector<LayerState> layers;
    DeviceBuffer pool, tables, ple_state;
    DeviceBuffer attention_sequence_row;
    std::unique_ptr<models::context::PagedKVCache> kv;
    std::map<const Bank*, DeviceBuffer> converted;
    std::map<const Bank*, PreparedSq8> channel_weights;
    std::vector<const Bank*> shards;
    std::vector<std::int64_t> shard_offsets;
    std::vector<std::int64_t> mult, vocab_offsets, vocab_sizes;
    PinnedHostBuffer embeddings;
    // MTP drafts stage their own token row so verifier rows can fill `embeddings` meanwhile.
    PinnedHostBuffer draft_row;
    // Verifier host rows already gathered during drafting: proposal prefix and history length.
    int pregathered = 0, pregather_width = 0;
    std::size_t pregather_history = 0;
    // Adaptive MTP length: keep a draft position only while it raises expected tokens per
    // millisecond. Draft-head top-1 confidence maps to acceptance through decayed per-bin counts.
    // Stopping depends only on the draft head, so speculative sampling stays exact.
    struct DraftPolicy {
        static constexpr int kBins = 10;
        bool enabled = true;
        double draft_ms = 0.36, round_ms[5] = {0, 4.2, 4.95, 5.55, 6.0};
        double hits[kBins]{}, tries[kBins]{}, mean = 0.5;
        std::vector<int> bins;
        // Costs are measured unless speculative.depth_costs_ms pins them. A draft step costs the time
        // between consecutive readbacks of one round. The rest of a round, from one draft() call
        // to the next minus its steps, is fitted as base + slope * (width - 1) by decayed least
        // squares, held toward the starting table by a small ridge so one width cannot drift it.
        bool measured = true;
        using Clock = std::chrono::steady_clock;
        Clock::time_point round_start{}, readback{};
        int last_steps = 0, last_width = 0;
        double step_weight = 1, step_sum = draft_ms, sums[5]{};  // weight, Σx, Σx², Σr, Σxr
        double prior_base = 0, prior_slope = 0;
        DiagnosticSink diagnostics;
        DraftPolicy() { seed(); }
        // speculative.adaptive_depth and speculative.depth_costs_ms (draft step, then rounds of
        // width 1-4). Pinned costs disable measurement.
        void configure(bool adaptive, const std::vector<double>& costs) {
            enabled = adaptive;
            if (costs.empty()) return;
            if (costs.size() != 5) throw std::invalid_argument("Qwen4 MTP depth costs need five values");
            draft_ms = costs[0];
            for (int w = 1; w <= 4; ++w) round_ms[w] = costs[w];
            measured = false;
            seed();
        }
        void seed() {
            step_weight = 1; step_sum = draft_ms;
            std::fill(std::begin(sums), std::end(sums), 0.0);
            for (int b = 0; b < kBins; ++b) { tries[b] = 4; hits[b] = 4 * (b + 0.5) / kBins; }
            prior_slope = (round_ms[4] - round_ms[1]) / 3; prior_base = round_ms[1];
            for (int w = 1; w <= 4; ++w) add_round(w, round_ms[w]);
        }
        static double ms(Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); }
        void add_round(int width, double rest) {
            constexpr double decay = 0.98;
            const double x = width - 1, values[5] = {1, x, x * x, rest, x * rest};
            for (int k = 0; k < 5; ++k) sums[k] = sums[k] * decay + values[k];
            constexpr double ridge = 0.5;
            const double s0 = sums[0] + ridge, s1 = sums[1] + ridge * 1.5, s2 = sums[2] + ridge * 3.5;
            const double t0 = sums[3] + ridge * (prior_base + 1.5 * prior_slope);
            const double t1 = sums[4] + ridge * (1.5 * prior_base + 3.5 * prior_slope);
            const double slope = std::max(0.0, (s0 * t1 - s1 * t0) / (s0 * s2 - s1 * s1));
            const double base = (t0 - slope * s1) / s0;
            for (int w = 1; w <= 4; ++w) round_ms[w] = base + slope * (w - 1);
        }
        // At each draft() call: the previous round's wall time, if it ran back to back.
        void begin_round() {
            if (!measured) return;
            const auto now = Clock::now();
            if (last_width > 0) {
                const double wall = ms(now - round_start), steps = draft_ms * last_steps;
                if (wall < 2.5 * (steps + round_ms[last_width])) add_round(last_width, wall - steps);
            }
            round_start = now; last_width = 0; last_steps = 0;
        }
        void step_done(int step) {
            if (!measured) return;
            const auto now = Clock::now();
            if (step > 0) {
                const double cost = ms(now - readback);
                if (cost < 3 * draft_ms) {
                    step_weight = step_weight * 0.98 + 1; step_sum = step_sum * 0.98 + cost;
                    draft_ms = step_sum / step_weight;
                }
            }
            readback = now; last_steps = step + 1;
        }
        static int bin(float q) { return std::clamp(int(q * kBins), 0, kBins - 1); }
        double acceptance(int b) const { return hits[b] / tries[b]; }
        void observe(int b, bool hit) {
            constexpr double decay = 0.995;
            tries[b] = tries[b] * decay + 1; hits[b] = hits[b] * decay + hit;
            mean = mean * 0.99 + 0.01 * hit;
        }
    } draft_policy;
    CudaCompletionEvent embedding_uploaded{context};
    bool prefill_queued = false;
    std::vector<int> history;
    struct DecodeReplay {
        GraphSegment prefix_graph, engram_graph, graph;
        Tensor scores;
        bool warmed = false;
    };
    // Graphs capture the active slot's state addresses, so every key includes the slot.
    std::map<std::tuple<int,int,int,bool>,DecodeReplay> decode;
    std::map<int, std::pair<int, DecodeReplay>> prefill_replays;
    struct DraftReplay {
        GraphSegment graph;
        bool warmed = false;
    };
    std::map<std::tuple<int, bool, int>, DraftReplay> draft_graphs;
    std::map<std::tuple<int, int, int>, DraftReplay> commit_graphs;
    std::map<std::vector<std::uintptr_t>, DraftReplay> file_moe_graphs;
    std::size_t file_graph_launches = 0;
    bool file_graphs_enabled = false;

    template <class Operation>
    void file_moe_segment(const std::vector<std::uintptr_t>& key, Operation&& body) {
        if (!file_graphs_enabled) { body(); return; }
        auto& replay = graph_entry(file_moe_graphs, key);
        if (!replay.warmed) {
            body();
            replay.warmed = true;
            return;
        }
        if (!replay.graph.executable.ready()) {
            try {
                prepare_graph(replay.graph, body);
            } catch (const std::exception& error) {
                report(tuning.diagnostics, LogLevel::Warning, "Qwen4 file expert graph unavailable, using eager execution: %s\n", error.what());
                file_graphs_enabled = false;
                file_moe_graphs.clear();
                body();
                return;
            }
        }
        replay.graph.launch(exec());
        ++file_graph_launches;
    }
    // Graph memory is budgeted in bytes. A workload replays the graphs of its current widths and
    // index buckets; graphs of buckets a sequence has grown past are dead. When the graphs taken
    // since the last drop exceed the budget, every graph is dropped and recaptured on demand.
    std::size_t graph_baseline = 0, graph_budget = std::size_t(128) << 20;
    // Expert re-placement changes only device tables, mappings and the sizes of the captured
    // staging copies: a graph is patched before its next launch, never dropped.
    std::uint64_t placement_version = 1;
    void launch_graph(GraphSegment& segment);
    // Captures, instantiates and uploads a graph; when the device has no memory left for it, the
    // expert tier gives some back (release_graph_memory) and the failed step runs once more.
    void prepare_graph(GraphSegment& segment, const std::function<void()>& body) {
        segment.prepare(exec(), body, nullptr, [this] { return release_graph_memory(); });
    }
    bool release_graph_memory();
    void clear_graphs() {
        context.synchronize();
        draft_graphs.clear(); commit_graphs.clear(); batch_graphs.clear(); decode.clear(); prefill_replays.clear(); file_moe_graphs.clear();
        graph_baseline = graph_captured_bytes();
    }
    template <class Map> typename Map::mapped_type& graph_entry(Map& map, const typename Map::key_type& key) {
        if (!map.contains(key) && graph_captured_bytes() - graph_baseline > graph_budget) {
            if (tuning.memory_log)
                report(tuning.diagnostics, LogLevel::Debug, "Qwen4 memory: graphs over their %zu MiB budget (%zu MiB): cleared\n",
                       graph_budget >> 20, (graph_captured_bytes() - graph_baseline) >> 20);
            clear_graphs();
        }
        return map[key];
    }
    CudaStream snapshot_stream{context};
    CudaCompletionEvent prefixes_ready{context}, snapshots_restored{context};
    int index_storage_blocks() const {
        const int blocks = (context_size + geometry.compression - 1) / geometry.compression;
        // cuBLAS INT8 TN GEMM requires a multiple of four output rows.
        return protected_index ? (blocks + 3) / 4 * 4 : blocks;
    }
    int index_block_capacity(int end) const {
        const int blocks=end / geometry.compression;
        return std::min(context_size / geometry.compression,
                        int(std::bit_ceil(static_cast<unsigned>(std::max(1,blocks)))));
    }
    // Index blocks a lane maps once its context reaches `tokens`.
    int index_blocks_for(int tokens) const {
        auto blocks = std::max((tokens + geometry.compression - 1) / geometry.compression, index_block_capacity(tokens));
        if (protected_index) blocks = (blocks + 3) / 4 * 4;
        return std::min(blocks, index_storage_blocks());
    }
    bool graph_enabled;
    bool a8_prefill, a8_decode, protected_kv, protected_index;
    int mtp_depth;
    LayerState draft_layer;
    DeviceBuffer taps, draft_hidden, saved_hidden;
    struct Snapshot {
        StateRef* ref; DeviceBuffer* buffer; DeviceBuffer* prefixes;
        [[nodiscard]] MemorySpan state() const { return ref ? ref->span() : buffer->span(); }
    };
    DeviceBuffer ple_prefixes;
    // Verification writes separate recurrent states for each possible accepted prefix.
    Tensor prefix_slot(DeviceBuffer& buffer, const Tensor& state, int column) {
        auto slot = state;
        slot.data = static_cast<std::byte*>(buffer.span().data) + column * state.bytes();
        return slot;
    }
    std::vector<Snapshot> snapshots;
    std::vector<int> proposal, verified;
    std::vector<std::int32_t> proposal_ids;
    Tensor verifier_embeddings, verifier_positions;
    int verification_start = -1;
    bool drafting = false;
    bool failed = false;
    // Sequence state is zero at reset. Only index positions below index_extent can have been
    // written since, so the next reset clears just that prefix instead of the whole capacity.
    bool state_dirty = true;
    int index_extent = std::numeric_limits<int>::max();

    struct CachedPage;
    // Sequence slots. The Impl members above hold the active slot's state; select() swaps the
    // owning handles with a slot's storage, so single-sequence code paths run unchanged.
    struct SlotState {
        std::vector<DeviceBuffer> keys;
        std::vector<DemandDeviceBuffer> blocks, scales;
        DemandDeviceBuffer draft_blocks, draft_scales;
        DeviceBuffer draft_keys, taps, draft_hidden, saved_hidden, ple_state, ple_prefixes, row;
        std::vector<int> history, proposal, verified, bins;
        std::vector<std::int64_t> pages;
        std::vector<std::shared_ptr<const CachedPage>> page_keys;
        Tensor verifier_embeddings, verifier_positions;
        int verification_start = -1, index_extent = std::numeric_limits<int>::max();
        int pregathered = 0, pregather_width = 0;
        std::size_t pregather_history = 0;
        bool drafting = false, failed = false, state_dirty = true;
    };
    int sequences = 1, active = 0, index_ring = 0;
    // Set while one forward pass serves several sequences: token-parallel work spans every
    // column, and verifier-only single-sequence paths stay disabled.
    bool batch_mode = false;
    struct BatchModeScope {
        Impl* self;
        bool outer;
        explicit BatchModeScope(Impl* impl) : self(impl), outer(impl->batch_mode) { self->batch_mode = true; }
        ~BatchModeScope() { self->batch_mode = outer; }
    };
    std::vector<SlotState> slots;
    std::vector<std::int64_t> pages, free_pages;
    std::vector<unsigned> page_users;
    std::vector<std::shared_ptr<const CachedPage>> page_keys;
    std::unordered_map<const CachedPage*, std::size_t> page_locations;
    PinnedHostBuffer page_staging;
    DeviceBuffer tap_scratch;
    std::size_t page_bytes = 0;
    int logical_pages = 0;

    void exchange(SlotState& slot);

    void select(int slot);

    // GDN conv and recurrence for every slot live in one state image: record s at s*image_bytes.
    StateImageLayout gdn_image;
    std::optional<LinearAttentionStateLayout> gdn_fields;
    DeviceBuffer gdn_arena;
    std::optional<StateImageStorage> gdn_storage;
    std::optional<LinearAttentionStateView> gdn_states;
    std::int64_t gdn_offset(int slot) const { return std::int64_t(slot) * std::int64_t(gdn_image.image_bytes); }
    // GDN state views of every slot in layer order, built on first use.
    std::vector<std::array<StateRef, 2>> gdn_bindings;
    void bind_gdn();

    int frontier_of(int slot) const {
        if (slot < 0 || slot >= sequences) throw std::invalid_argument("invalid Qwen4 sequence slot");
        return int(slot == active ? history.size() : slots[slot].history.size());
    }

    // Index scoring requires contiguous columns, so each lane has a stable virtual index range
    // whose residency follows the KV frontier. A batched score window may size all its rows
    // to the largest row's launch extent.
    template<class Visit>
    void visit_index_planes(int slot, Visit&& visit) {
        const auto both = [&](DemandDeviceBuffer& data, DemandDeviceBuffer& scales) {
            visit(data, std::size_t(geometry.index_dim) * (protected_index ? 1 : 2));
            if (protected_index) visit(scales, 2);
        };
        for (std::size_t i = 0; i < layers.size(); ++i) {
            if (layers[i].indexed < 0) continue;
            auto& other = slots[slot];
            if (slot == active) both(layers[i].index_blocks, layers[i].index_scales);
            else both(other.blocks[i], other.scales[i]);
        }
        if (mtp_depth) {
            auto& other = slots[slot];
            if (slot == active) both(draft_layer.index_blocks, draft_layer.index_scales);
            else both(other.draft_blocks, other.draft_scales);
        }
    }

    void ensure_index(std::span<const int> index_slots, int blocks);
    // Device bytes the active lane's index planes still have to map to reach `tokens`.
    std::size_t index_growth_bytes(int tokens) {
        const auto blocks = std::size_t(index_blocks_for(tokens));
        std::size_t bytes = 0;
        visit_index_planes(active, [&](const DemandDeviceBuffer& plane, std::size_t stride) {
            const auto mapped = plane.mapped_bytes_for(blocks * stride), committed = plane.committed_bytes();
            bytes += mapped > committed ? mapped - committed : 0;
        });
        return bytes;
    }

    // Map logical KV pages [0, end) of the active slot to physical pages from the shared pool.
    void ensure_pages(int end, std::span<const std::shared_ptr<const CachedPage>> shared = {});

    // ---- KV streaming ---------------------------------------------------------------------------
    // The KV pool is one virtual range over every logical page of every sequence, backed by pinned
    // host memory; the most recent pages of each sequence are device-resident within the KV budget
    // and the rest are read in place. Residency follows the sequences' frontiers.
    bool kv_stream = false;
    // A streamed KV beside resident experts: after the warm pass its window grows into the memory
    // that the index of a full context leaves.
    TieredBuffer kv_tier;
    std::size_t kv_device_chunks = 0, kv_elastic_chunks = 0;
    // The index planes were mapped for the whole context at load and stay mapped.
    bool index_premapped = false;
    bool allocate_kv_by_heat = false;
    std::vector<double> kv_chunk_heat;
    std::vector<int> page_owner, page_index, kv_extent;   // per pool page; per slot: pages reached
    MemorySpan kv_span() { return kv_stream ? MemorySpan{kv_tier.data(), kv_tier.size(), context.device()} : pool.span(); }
    // Each sequence's newest tokens a streamed KV keeps on the device: at least kRecentKvTokens, and
    // the dense attention range with a verification window, which a sequence inside it reads in
    // full on every step (the block cache serves only sparse selections).
    std::size_t recent_kv_tokens() const {
        const auto dense = std::size_t(geometry.selection_budget + geometry.compression - 1 + mtp_depth + 1);
        return std::max(kRecentKvTokens, (dense + kPagedKVPageSize - 1) / kPagedKVPageSize * kPagedKVPageSize);
    }

    void track_kv_extent(int slot, int end);

    void rebalance_kv();
    void prime_kv_window();

    // Selected blocks of host pages are cached per sequence and QSA layer in VRAM slots. A resolve between selection and attention keeps used blocks, evicts by CLOCK and
    // points the selection at the slots through an extended page table.
    int kv_slots = 0, kv_stride_ext = 0, kv_layers = 0;
    std::vector<std::int64_t> kv_spans, kv_lows;          // per KV layer: plane span in a page, its offset
    std::vector<unsigned char> kv_resident_host;          // per pool page, as uploaded to kv_resident
    DeviceBuffer kv_prefill_scratch;                      // halves by layer parity, or whole
    PinnedHostBuffer kv_prefill_tables;                   // [layer][logical page]
    std::vector<cudaEvent_t> kv_prefill_uploaded;
    cudaEvent_t kv_prefetch_free[2]{}, kv_prefetch_done[2]{};
    cudaEvent_t kv_appended{}, kv_persisted{};
    bool kv_persist_pending = false;
    std::vector<int> kv_prefetched;                       // per layer: the visible length prefetched for
    // A forward reads the history of the layers below this; it may prefetch theirs.
    int kv_history_layers = std::numeric_limits<int>::max();
    // The end of a forward: its persists land before later work, and a prefetch it left is dropped.
    void finish_kv_staging() {
        join_kv_persist();
        std::fill(kv_prefetched.begin(), kv_prefetched.end(), -1);
        kv_history_layers = std::numeric_limits<int>::max();
    }
    CudaStream kv_copy_stream{context};

    // Prefill reads its history through every query's selection, too scattered to cache: each
    // layer's host-resident pages are copied into a VRAM scratch and the layer's table points
    // there. History from before the chunk is immutable, so the next
    // layer's copy runs on a side stream while this layer computes (double buffered by parity);
    // pages the chunk appends to are copied after the append. The scratch holds two layers'
    // whole histories, bounded by half the reserve; a layer whose host history does not fit in
    // half of it uses all of it, unprefetched. The newest pages are staged first.
    std::size_t prefill_cap() const {
        std::size_t cap = std::size_t(1) << 30;
        if (tuning.kv_reserve) cap = tuning.kv_reserve / 2;
        return cap;
    }
    // Whether the layer's host history fits in half the scratch (then it is double buffered).
    bool prefill_halves(int layer, int visible) const {
        const int last_page = std::min(logical_pages - 1, (visible - 1) / kPagedKVPageSize);
        std::size_t host = 0;
        for (int i = 0; i <= last_page; ++i) host += !kv_resident_host[prefill_pool_page(i)];
        return host * std::size_t(kv_spans[layer]) <= kv_prefill_scratch.size() / 2;
    }
    char* prefill_buffer(int layer, bool halves) {
        return static_cast<char*>(kv_prefill_scratch.data()) + (halves && (layer & 1) ? kv_prefill_scratch.size() / 2 : 0);
    }
    std::vector<int> prefill_host_pages(int layer, int visible, bool halves) const;
    std::size_t prefill_pool_page(int i) const {
        return sequences == 1 ? std::size_t(i) : std::size_t(pages[i] / std::int64_t(page_bytes));
    }
    void copy_prefill_pages(int layer, bool halves, const std::vector<int>& host, std::size_t from, std::size_t to,
                            cudaStream_t stream);
    // Fresh host pages a staged prefill wrote into the scratch, to persist after the append.
    struct PendingPersist { int layer = -1; bool halves = false; std::vector<int> host; std::size_t from = 0; };
    PendingPersist kv_persist;
    // The copy stream persists them while the attention runs. Until join_kv_persist, nothing may
    // write that scratch or read those RAM pages: stage_prefill and the end of the forward join it.
    void persist_prefill() {
        if (kv_persist.layer < 0) return;
        const auto pending = std::exchange(kv_persist, {});
        const cudaStream_t side = kv_copy_stream.stream();
        CUDA_CHECK(cudaEventRecord(kv_appended, context.stream()));
        CUDA_CHECK(cudaStreamWaitEvent(side, kv_appended, 0));
        const std::size_t span = std::size_t(kv_spans[pending.layer]);
        auto* arena = static_cast<char*>(kv_span().data);
        const auto* scratch = prefill_buffer(pending.layer, pending.halves);
        for (std::size_t j = pending.from; j < pending.host.size();) {
            std::size_t run = 1;
            while (j + run < pending.host.size() &&
                   prefill_pool_page(pending.host[j + run]) == prefill_pool_page(pending.host[j]) + run) ++run;
            CUDA_CHECK(cudaMemcpy2DAsync(arena + kv_lows[pending.layer] + prefill_pool_page(pending.host[j]) * page_bytes,
                                         page_bytes, scratch + j * span, span, span, run, cudaMemcpyDefault,
                                         side));
            j += run;
        }
        CUDA_CHECK(cudaEventRecord(kv_persisted, side));
        kv_persist_pending = true;
    }
    void join_kv_persist() {
        if (!kv_persist_pending) return;
        CUDA_CHECK(cudaStreamWaitEvent(context.stream(), kv_persisted, 0));
        kv_persist_pending = false;
    }
    // Copies a layer's history from before the chunk (`first`) into its half of the scratch on the copy
    // stream, once the work the main stream has queued is done with that half.
    void prefetch_prefill(int layer, int visible, int first) {
        if (layer >= kv_history_layers || !prefill_halves(layer, visible)) return;
        const auto host = prefill_host_pages(layer, visible, true);
        const auto until = std::size_t(std::lower_bound(host.begin(), host.end(), first / kPagedKVPageSize) - host.begin());
        if (!until) return;
        const cudaStream_t side = kv_copy_stream.stream();
        CUDA_CHECK(cudaEventRecord(kv_prefetch_free[layer & 1], context.stream()));
        CUDA_CHECK(cudaStreamWaitEvent(side, kv_prefetch_free[layer & 1], 0));
        copy_prefill_pages(layer, true, host, 0, until, side);
        CUDA_CHECK(cudaEventRecord(kv_prefetch_done[layer & 1], side));
        kv_prefetched[layer] = visible;
    }
    // Given `written`, the view also takes the append of tokens from `written` on: their pages are
    // written in the scratch, and persist_prefill copies them to RAM in bulk (writes to pinned RAM in
    // place cross PCIe in pieces of a few bytes). Without `history` the view is for that append only.
    // setup_prefill_staging makes the tables, events and scratch it reads a streamed history through.
    void setup_prefill_staging() {
        if (kv_prefill_tables.size()) return;
        kv_prefill_tables = PinnedHostBuffer(std::size_t(kv_layers) * logical_pages * sizeof(std::int64_t));
        kv_prefill_uploaded.resize(kv_layers);
        for (auto& e : kv_prefill_uploaded) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&kv_appended, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&kv_persisted, cudaEventDisableTiming));
        for (int b = 0; b < 2; ++b) {
            CUDA_CHECK(cudaEventCreateWithFlags(&kv_prefetch_free[b], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&kv_prefetch_done[b], cudaEventDisableTiming));
        }
        kv_prefetched.assign(kv_layers, -1);
        std::size_t need = 0;
        for (int l = 0; l < kv_layers; ++l)
            need = std::max(need, std::min(prefill_cap() / std::size_t(kv_spans[l]), 2 * std::size_t(logical_pages)) * std::size_t(kv_spans[l]));
        kv_prefill_scratch = DeviceBuffer(context.device(), need);
    }
    template <class View>
    View stage_prefill(View cache, int layer, int visible, int first, int written = -1, bool history = true) {
        if (!kv_stream || visible < 1) return cache;
        const cudaStream_t main = context.stream();
        setup_prefill_staging();
        join_kv_persist();
        const bool halves = !history || prefill_halves(layer, visible);
        auto host = prefill_host_pages(layer, visible, halves);
        const int fresh_page = first / kPagedKVPageSize;
        const auto from_page = [&](const std::vector<int>& list, int page) {
            return std::size_t(std::lower_bound(list.begin(), list.end(), page) - list.begin());
        };
        if (!history) host.erase(host.begin(), host.begin() + std::ptrdiff_t(from_page(host, fresh_page)));
        if (host.empty()) return cache;
        // The pages from the one holding `written` are persisted; those it shares with older tokens
        // are copied in first.
        const std::size_t copy_to = written >= 0
            ? from_page(host, (written + kPagedKVPageSize - 1) / kPagedKVPageSize) : host.size();
        const std::size_t persist_from = written >= 0 ? from_page(host, written / kPagedKVPageSize) : host.size();
        // Any copy into this buffer (a prefetch, used or not) lands before this layer reads it.
        CUDA_CHECK(cudaStreamWaitEvent(main, kv_prefetch_done[layer & 1], 0));
        if (!halves) CUDA_CHECK(cudaStreamWaitEvent(main, kv_prefetch_done[(layer + 1) & 1], 0));
        const std::size_t copy_from = history && halves && kv_prefetched[layer] == visible ? from_page(host, fresh_page) : 0;
        copy_prefill_pages(layer, halves, host, std::min(copy_from, copy_to), copy_to, main);
        if (persist_from < host.size()) kv_persist = {layer, halves, host, persist_from};
        kv_prefetched[layer] = -1;
        CUDA_CHECK(cudaEventSynchronize(kv_prefill_uploaded[layer]));
        auto* table = static_cast<std::int64_t*>(kv_prefill_tables.data()) + std::size_t(layer) * logical_pages;
        const int last_page = std::min(logical_pages - 1, (visible - 1) / kPagedKVPageSize);
        const auto* arena = static_cast<const char*>(kv_span().data);
        auto* scratch = prefill_buffer(layer, halves);
        for (int i = 0; i <= last_page; ++i) table[i] = std::int64_t(prefill_pool_page(i) * page_bytes);
        for (std::size_t j = 0; j < host.size(); ++j)
            table[host[j]] = (scratch + j * std::size_t(kv_spans[layer])) - arena - kv_lows[layer];
        auto* ext = static_cast<std::int64_t*>(kv_ext.data()) + (std::size_t(layer) * sequences + active) * kv_stride_ext;
        CUDA_CHECK(cudaMemcpyAsync(ext, table, std::size_t(last_page + 1) * sizeof(std::int64_t), cudaMemcpyHostToDevice, main));
        CUDA_CHECK(cudaEventRecord(kv_prefill_uploaded[layer], main));
        // Prefetch the next layer's history into the other buffer once its last reader (queued
        // on the main stream before this point) is done.
        if (halves) prefetch_prefill(layer + 1, visible, first);
        Tensor staged(ext, context.device(), DType::I64, {kv_stride_ext, 1});
        for (auto* plane : {&cache.k_pages, &cache.v_pages, &cache.k_scale_pages, &cache.v_scale_pages})
            plane->records.page_offsets = staged;
        return cache;
    }
    DeviceBuffer kv_stats, kv_page_misses, kv_resolve_work;
    DeviceBuffer kv_shared_owner, kv_shared_logical;
    DeviceBuffer kv_cache_control;
    bool share_kv_blocks = false;
    DemandDeviceBuffer kv_slot_memory;
    std::size_t kv_cache_rank_bytes = 0;
    int kv_cache_active = 0;
    DeviceBuffer kv_ext, kv_slot_of_block, kv_block_of_slot, kv_stamp, kv_referenced, kv_clock, kv_resident;
    std::vector<KvResolveArgs> kv_resolve;

    void publish_shared_kv_pages();

    void setup_kv_slots();

    void resize_kv_cache(int slots);

    // Forget a sequence's cached blocks (its pages are released or rewritten).
    void clear_kv_slots(int slot);

    // Resolves a layer's compact selection and returns the cache view that reads the slots.
    template <class View>
    View resolve_selection(View cache, int layer, Tensor& selected, const Tensor& positions, const int* row_slots,
                           int rows, int width, int sequence = 0) {
        if (!kv_slots) return cache;
        CUDA_CHECK(resolve_kv_blocks(kv_resolve[layer], static_cast<int*>(selected.data),
                                     static_cast<const int*>(positions.data), row_slots, rows, width, context.stream(), sequence,
                                     selected.ne[0], selected.ne[0] == kCompactDecodeStride ? 4 : 1));
        // A batch view selects rows through table rows; a single-sequence view reads its own row.
        Tensor table = row_slots ? Tensor(kv_resolve[layer].ext, context.device(), DType::I64, {kv_stride_ext, sequences})
                                 : Tensor(kv_resolve[layer].ext + std::size_t(sequence) * kv_stride_ext, context.device(),
                                          DType::I64, {kv_stride_ext, 1});
        for (auto* plane : {&cache.k_pages, &cache.v_pages, &cache.k_scale_pages, &cache.v_scale_pages})
            plane->records.page_offsets = table;
        return cache;
    }

    BindingObservations binding_observations;
    void reserve_workspace(int columns);

    // ---- RAM offloading ------------------------------------------------------------------------
    static bool offload_experts(std::string_view placement) {
        if (placement == "tiered" || placement == "slots" || placement == "fixed-slots") return true;
        if (placement == "device" || placement == "file" || placement == "file-slots") return false;
        if (placement.empty() || placement == "auto") return false;
        throw std::invalid_argument("Qwen4 expert placement requires auto, device, tiered, slots, fixed-slots, file or file-slots");
    }
    // The budget's device usage at each construction stage.
    std::size_t memory_mark_used = 0;
    void memory_mark(const char* stage);
    // What the budget still allows on the device, after the stream's pending work.
    std::size_t budget_free() {
        context.synchronize();
        return device_available();
    }
    std::size_t expert_device_bytes = 0;
    // Routing counts per (layer, expert) of the trunk, kept while the experts are tiered.
    DeviceBuffer route_counts;
    int route_layer(const std::string& base) const;
    // Wide-call staging: layer L's host chunks are copied on stage_stream once layer L-1's MoE has
    // finished with the staging pool of their parity (layers L-2 and L share it).
    CudaStream stage_stream{context};

    std::vector<cudaEvent_t> stage_ready;
    cudaEvent_t pool_free[2]{};
    std::vector<char> stage_issued;
    void stage_wide(int layer);
    // ---- Adaptive expert tier (at placement granularity) ---------------
    // Routing counts seed the heat after a prefill and refresh it every configured interval
    // (default 512 decode calls, 0 disables), halving older heat. When the live routed bytes read
    // from VRAM fall below 97%, experts are re-placed within the same budget; captured graphs are
    // kept (launch_graph patches their staging copies).
    std::size_t expert_budget = 0;
    std::vector<double> live_heat;
    int adapt_rounds = 0;
    bool adapt_seed = false;
    double measured_link_bytes_per_ms = 0, placement_ms = 0;
    std::chrono::steady_clock::time_point adaptation_window;
    std::array<unsigned long long, 5> cache_sample{};
    struct CacheProbe {
        int previous = 0;
        double baseline = 0, repeat_bytes = 0;
    };
    std::optional<CacheProbe> expert_cache_probe;
    double rejected_cache_repeat = 0;
    double cache_move_ms = 0;
    bool initial_expert_cache_trial = false;

    std::size_t expert_probe_reserve() const {
        return initial_expert_cache_trial ? weights.residency().cold_cache_growth(1) : 0;
    }

    bool adapt_caches(const std::vector<double>& counts, int rounds, double window_ms, bool allow_move);

    bool warming = false;
    // Device memory the experts must leave free: the caller's score buffers for a full batch (BF16
    // scores and one FP32 copy), the planned KV window not mapped yet, the graphs the budget still
    // allows, and two chunks of slack.
    // memory.vram_headroom_mib replaces it (for callers that hold more device memory).
    std::size_t headroom() const;
    // The part of the headroom that is not the planned KV window: scores, graphs and staging.
    std::size_t runtime_headroom() const;
    // The expert tier is the elastic consumer: it takes the measured free device memory less the
    // headroom, and gives memory back when something else grew. Below the staging floor the card
    // cannot run with these settings.
    bool rebudget(bool at_load, std::size_t extra_headroom = 0, bool force = false, bool allow_growth = true);

    std::vector<double> window_counts;
    // Routing counts since the last read, also kept for the placement window.
    std::vector<double> drain_counts() {
        auto counts = expert_counts(true);
        if (window_counts.size() != counts.size()) window_counts.assign(counts.size(), 0.0);
        for (std::size_t i = 0; i < counts.size(); ++i) window_counts[i] += counts[i];
        return counts;
    }

    bool adapt_kv_budget(const std::vector<double>& counts, bool allow_move);

    void adapt_experts();

    std::vector<double> expert_counts(bool reset);

    void release_pages();
    bool retain_index_base() const;

    Impl(const std::filesystem::path& artifact, const nlohmann::json& inventory, int device, int capacity, int batch, bool graphs, bool prefill_a8, bool decode_a8, KvCacheStorage kv_storage, bool use_int8_index, int depth, const std::string& proposal_head, int sequence_count,
         const std::string& expert_placement, const std::string& kv_placement, bool file_engram, int expert_cache_mib, bool tier_mtp_experts, bool elastic_workspace, bool shared_prefix_cache,
         int expert_host_cache_mib, bool direct_expert_io, bool expert_prefetch, bool expert_file_graphs,
         const Tuning& settings);
    int kv_page_count = 0;

    // Once a logical page becomes full, keep its host backing current. A later remap or
    // checkpoint can then retain the data without depending on the device allocation.
    void write_committed_pages(int first, int last) {
        if (!kv_stream) return;
        for (int page = first / kPagedKVPageSize; page < last / kPagedKVPageSize; ++page)
            kv_tier.write_back(slot_page_offset(page), page_bytes, context.stream());
    }

    struct CachedPage {
        HostReservation host;
        std::vector<std::byte> bytes;
    };
    struct IndexSnapshot {
        std::vector<std::byte> raw, data, scales;
    };
    struct SavedSequence {
        HostReservation host;
        std::weak_ptr<const int> owner;
        std::vector<int> tokens;
        std::vector<std::shared_ptr<const CachedPage>> kv;
        std::vector<IndexSnapshot> index;
        std::vector<std::byte> recurrent, ple, tap;
    };
    const std::shared_ptr<const int> checkpoint_owner = std::make_shared<const int>(0);
    std::unordered_multimap<std::uint64_t, std::weak_ptr<const CachedPage>> checkpoint_pages;

    std::size_t slot_page_offset(int logical) const {
        return sequences == 1 ? std::size_t(logical) * page_bytes : std::size_t(pages.at(logical));
    }

    int committed_index_blocks() const {
        return int(history.size()) / geometry.compression;
    }

    template<class Visit>
    void visit_active_index(Visit&& visit) {
        for (auto& layer : layers) if (layer.indexed >= 0) visit(layer);
        if (mtp_depth) visit(draft_layer);
    }

    Program::Checkpoint snapshot(std::size_t max_bytes);

    void restore(const Program::Checkpoint& checkpoint);

    // Expert heat for placement: a profile of routing counts, `layers x experts` doubles in a raw
    // file (memory.expert_profile); empty means layer order.
    std::vector<double> expert_heat() const;

    ~Impl();
    CudaExecutionView exec() const { return context.execution_view(); }
    static std::string prefix(std::size_t layer) { return kText + "layers." + std::to_string(layer) + "."; }

    void reset();

    std::vector<std::int64_t> control(const std::string& name, int size);

    Tensor raw(const Bank& bank, std::initializer_list<int> shape) {
        const auto& field = bank.at("weight");
        return Tensor({const_cast<void*>(field.data()), field.bytes(), context.device()}, field.dtype, shape);
    }

    Tensor raw(const std::string& name, std::initializer_list<int> shape) {
        return raw(weights.at(name), shape);
    }

    Tensor bf_weight(const Bank& bank, std::initializer_list<int> shape);

    Tensor bf_weight(const std::string& name, std::initializer_list<int> shape) {
        return bf_weight(weights.at(name), shape);
    }

    DeviceBuffer prepare_router(const std::string& base);
    // The router weight stacks the routed experts and the shared expert gate, padded with zero rows to
    // whole 8-row tiles so a projection of all its rows stores aligned logit columns.
    int router_rows() const { return (geometry.experts + 1 + 7) / 8 * 8; }

    Tensor alloc(int width, int cols) { return work.alloc(DType::BF16, {width, cols}); }

    struct PreparedInput {
        const void* values;
        const float* a16;
        int width;
        bool a8;
    };

    PreparedInput prepare_token(const Tensor& x, const std::int8_t* signs, bool a8,
                                ops::PackedA16Preparation schedule = ops::PackedA16Preparation::Serial);

    void project_token(PreparedInput input, const Bank& bank, Tensor& out, int first, int paths,
                       const int* experts, bool broadcast, bool dependent = false, bool use_slots = false);

    void packed_token_linear(const Tensor& x, const Bank& bank, Tensor& out, int first, int paths,
                             const int* experts = nullptr, bool broadcast = false, bool use_slots = false) {
        auto scope = work.scope();
        const auto input = prepare_token(x, bank.rotation_signs, a8_decode && out.ne[0] * paths >= 2048);
        project_token(input, bank, out, first, paths, experts, broadcast, false, use_slots);
    }

    const Weight& channel_weight(const Bank& bank);

    // Packed G4 banks (SQ4/SQ5/SQ6) with two to eight columns take the sliced MMA kernel on
    // BF16-rounded activations, which reads each row once at tensor-core rate.
    // A zero g4_sliced_columns profile override keeps them on packed GEMV.
    static int g4_bits(ops::PackedRowEncoding e) {
        using E = ops::PackedRowEncoding;
        return e == E::SQ4 ? 4 : e == E::SQ5 ? 5 : e == E::SQ6 ? 6 : 0;
    }
    bool g4_sliced(const Bank& bank, int columns, int first, int rows) const;
    static bool device_sq8(const Bank& bank) {
        return bank.packed && !bank.host_resident && bank.encoding == ops::PackedRowEncoding::SQ8;
    }

    bool use_decode_projections_for_prefill(int columns) const {
        return use_decode_projections_for_prefill(columns, batch_mode);
    }
    bool use_decode_projections_for_prefill(int columns, bool batched) const {
        return columns > 1 && columns <= 4 && !a8_decode && (!mtp_depth || batched) &&
            ops::supports_packed_hc_pipeline(context.capabilities());
    }

    void prepare_joined_sq8(std::span<const std::string> names, PreparedSq8& fused);
    void prepare_materialized_sq8(std::span<const std::string> names, PreparedSq8& fused);
    void join_channel_scales(std::span<const std::string> names, PreparedSq8& fused);

    void prepare_attention_decode(const std::string& base, LayerState& state);

    void prepare_gdn_decode(const std::string& base, LayerState& state);

    static bool unpackable(ops::PackedRowEncoding e) {
        using E = ops::PackedRowEncoding;
        return e == E::SQ4 || e == E::SQ5 || e == E::SQ6 || e == E::SIQ425 || e == E::SIQ300 || e == E::SIQ350;
    }

    // qkv/z on their own codecs: the BF16 input transform (the controls' rotated input) and, for prefill,
    // the M128 channel scales of the joined qkv|z rows. Unpacked, these rows are SQ8 channel rows, so a
    // prefill unpacks both banks into one scratch and takes the joined SQ8 input path.
    void prepare_unpacked_gdn(const Bank& qkv, const Bank& z, LayerState& state);

    LinearRoute select_linear(const Bank& bank, int columns, int rows, int first,
                              bool contiguous, bool batched) const;
    static const char* linear_route_name(LinearRoute route);
    void linear(const Tensor& x, const Bank& bank, Tensor& out, int first = 0);

    HeadRoute select_head(std::string_view role, const Bank&, int columns, bool batched) const;
    static const char* head_route_name(HeadRoute route);
    Tensor project(const Tensor& x, const std::string& name);

    template<std::size_t N>
    void project_siblings(const Tensor& x, const std::array<const Bank*, N>& banks, std::array<Tensor, N>& out,
                          float first_silu_scale = 0.f, const Tensor* rounded_input = nullptr) {
        for (std::size_t i = 0; i < N; ++i)
            if (!out[i].data) out[i] = alloc(banks[i]->rows, x.ne[1]);
        const auto* signs = banks[0]->rotation_signs;
        const bool common = x.ne[1] == 1 && std::all_of(banks.begin(), banks.end(), [&](const Bank* bank) {
            return bank->packed && bank->width == x.ne[0] && bank->rotation_signs == signs;
        });
        if (!common) {
            // Sliced G4 siblings share one rotated, rounded input; the rest project one by one.
            std::array<bool, N> sliced{};
            const std::int8_t* sliced_signs = nullptr;
            int sharing = 0;
            for (std::size_t i = 0; i < N; ++i) {
                const auto& bank = *banks[i];
                if (!x.is_contiguous() || !out[i].is_contiguous() || bank.width != x.ne[0] ||
                    !g4_sliced(bank, x.ne[1], 0, out[i].ne[0])) continue;
                if (sharing && bank.rotation_signs != sliced_signs) continue;
                sliced_signs = bank.rotation_signs;
                sliced[i] = true;
                ++sharing;
            }
            if (sharing > 1) {
                auto scope = work.scope();
                Tensor rounded;
                if (rounded_input) {
                    rounded = *rounded_input;
                } else {
                    const auto prepared = prepare_token(x, sliced_signs, false);
                    rounded = work.alloc(DType::BF16, {x.ne[0], x.ne[1]});
                    CUDA_CHECK(ops::round_columns_bf16(prepared.a16, rounded.data, x.ne[0], x.ne[1], context.stream()));
                }
                for (int bits : {4, 5, 6}) {
                    ops::PackedProjectionSet set{};
                    for (std::size_t i = 0; i < N; ++i) {
                        if (!sliced[i] || g4_bits(banks[i]->encoding) != bits) continue;
                        const int index = set.count++;
                        set.bank[index] = banks[i]->packed_rows();
                        set.rows[index] = banks[i]->rows;
                        set.outputs[index] = out[i].data;
                    }
                    if (set.count > 1) {
                        CUDA_CHECK(ops::project_g4_rounded_set(set, bits, rounded.data, x.ne[0],
                                                               x.ne[1], context.stream()));
                    } else if (set.count == 1) {
                        CUDA_CHECK(ops::project_g4_rounded(set.bank[0], bits, rounded.data, x.ne[0],
                            set.rows[0], x.ne[1], set.outputs[0], context.stream()));
                    }
                }
            }
            for (std::size_t i = 0; i < N; ++i)
                if (sharing < 2 || !sliced[i]) linear(x, *banks[i], out[i]);
            if (first_silu_scale != 0.f) scale_silu(out[0], first_silu_scale, exec());
            return;
        }
        auto scope = work.scope();
        const auto encoding = banks[0]->encoding;
        const bool quantized = a8_decode && std::any_of(banks.begin(), banks.end(), [](const Bank* bank) {
            return bank->rows >= 2048;
        });
        const auto input = prepare_token(x, signs, quantized);
        if (std::all_of(banks.begin(), banks.end(), [&](const Bank* bank) { return bank->encoding == encoding; })) {
            ops::PackedProjectionSet set{};
            set.count = N;
            for (std::size_t i = 0; i < N; ++i) {
                set.bank[i] = banks[i]->packed_rows();
                set.outputs[i] = out[i].data;
                set.rows[i] = out[i].ne[0];
            }
            if (quantized)
                CUDA_CHECK(ops::project_packed_a8_set(set, encoding, input.values, input.a16, input.width, context.stream()));
            else {
                CUDA_CHECK(ops::project_packed_a16_set(set, encoding, input.a16, input.width,
                                                       context.stream(), first_silu_scale));
                return;
            }
        } else {
            const PreparedInput plain{input.a16, input.a16, input.width, false};
            for (std::size_t i = 0; i < N; ++i)
                project_token(banks[i]->rows >= 2048 ? input : plain, *banks[i], out[i], 0, 1, nullptr, false);
        }
        if (first_silu_scale != 0.f) scale_silu(out[0], first_silu_scale, exec());
    }

    Tensor normalize_streams(const Tensor& x, const std::string& weights_name);

    struct StreamUpdate {
        Tensor value;
        Tensor gates;
        bool pending = false;
    };

    Tensor mix(Tensor& residual, const std::string& base, Tensor* injection = nullptr,
               StreamUpdate* previous = nullptr, Tensor out = {}, ops::ProjectionReadAhead read_ahead = {});

    // Several sequences in one GDN call: column b*T+t belongs to row b. Rows address their slot's
    // state record by byte offset. Decode updates state in place; verification records the
    // window for a later fold of each accepted prefix.
    struct GdnBatch {
        Tensor offsets;       // device I64 [B]
        Tensor valid;         // device I32 [B], or empty when every column is valid
        int rows = 0, width = 0;
        const GdnReplayRecords* records = nullptr;
    };

    Tensor gdn(const Tensor& x, const std::string& base, LayerState& state, Tensor out = {}, int prefix = 0,
               const GdnBatch* batch = nullptr);

    Tensor attention(const Tensor& x, const std::string& base, LayerState& layer,
                     const Tensor& positions, int frontier, bool stationary_shape, Tensor out = {}, bool state_only = false, Tensor prepared_qkv = {}, Tensor projection_input = {}, Tensor prepared_index = {});

    void routed_experts_bf16(const Tensor& input, const Bank& gate, const Bank& down,
                             const Tensor& ids, const Tensor& coeff, Tensor& output, bool use_slots);

    // Windows for the tensor-core router projection (cuBLAS is faster outside this range).

    Tensor moe(const Tensor& input, const std::string& base, const LayerState& layer, Tensor output = {});

    void upload(const Tensor& dest, const void* source) {
        CUDA_CHECK(cudaMemcpyAsync(dest.data, source, dest.bytes(), cudaMemcpyHostToDevice, context.stream()));
    }

    struct EngramWindow { Tensor key, value; };

    EngramWindow project_engram_window(const Tensor& ngrams, CudaExecutionView execution);

    void ple(Tensor& residual, const Tensor& ngrams, const std::string& base,
             const EngramWindow& window, int column = 0);

    // Stage only selected rows. The vocabulary and Engram tables stay in host memory.
    struct GatheredRows {
        int count, width, code_bytes, group_bytes;
        ops::PackedRowEncoding encoding;
        unsigned char* data;

        GatheredRows(const Bank& bank, int count, void* data)
            : count(count), width(bank.width), code_bytes(int(ops::code_bytes(bank.encoding, bank.width))),
              group_bytes(bank.encoding == ops::PackedRowEncoding::SQ8 ? 0 : bank.width / 16),
              encoding(bank.encoding), data(static_cast<unsigned char*>(data)) {}

        void copy(ops::PackedRows source, int row, int dest) const {
            const auto codes = size_t(count) * code_bytes;
            std::memcpy(data + size_t(dest) * code_bytes, source.codes + size_t(row) * code_bytes, code_bytes);
            if (group_bytes)
                std::memcpy(data + codes + size_t(dest) * group_bytes,
                            source.groups + size_t(row) * group_bytes, group_bytes);
            std::memcpy(data + codes + size_t(count)*group_bytes + dest*2,
                        static_cast<const std::uint16_t*>(source.scales)+row, 2);
        }
        // Start the cache misses of one row; copy() then finds its lines on the way.
        void prefetch(const ops::PackedRows& source, int row) const {
            const auto* codes = source.codes + size_t(row) * code_bytes;
            for (int offset = 0; offset < code_bytes; offset += 64) __builtin_prefetch(codes + offset);
            __builtin_prefetch(codes + code_bytes - 1);
            if (group_bytes) {
                const auto* groups = source.groups + size_t(row) * group_bytes;
                for (int offset = 0; offset < group_bytes; offset += 64) __builtin_prefetch(groups + offset);
                __builtin_prefetch(groups + group_bytes - 1);
            }
            __builtin_prefetch(static_cast<const std::uint16_t*>(source.scales) + row);
        }
        std::size_t bytes() const { return size_t(count) * (code_bytes + group_bytes + 2); }
        void unpack(MemoryArena& work, Tensor& out, cudaStream_t stream) const {
            auto scope = work.scope();
            unpack(work.alloc_bytes(bytes()).data, out, stream);
        }
        // `staging`: device memory of bytes() for the packed rows.
        void unpack(void* staging, Tensor& out, cudaStream_t stream) const {
            const auto codes = size_t(count)*code_bytes, groups = size_t(count)*group_bytes;
            const auto bytes = this->bytes();
            auto* device = static_cast<unsigned char*>(staging);
            CUDA_CHECK(cudaMemcpyAsync(device,data,bytes,cudaMemcpyHostToDevice,stream));
            const ops::PackedRows rows{device,groups ? device+codes : nullptr,device+codes+groups,
                                       nullptr,nullptr,nullptr};
            CUDA_CHECK(ops::materialize_packed_rows(rows,encoding,width,0,count,out.data,stream));
        }
    };

    // Gather row i of `ids` (token embedding and engram rows) into the host staging layout.
    void gather_host_rows(std::span<const int> ids, std::size_t i, std::uint16_t* packed, std::uint16_t* lex);

    // While draft step `known` runs, stage verifier rows for proposal tokens the host already has.
    void pregather_verifier(int verify_count);

    // `defer_engram`: a wide chunk may upload its Engram rows when finish_engram is called, at PLE of
    // an eager forward or between the segments of a replay. `engram_staging`: device memory for
    // their packed rows (engram_staging_bytes), needed when nothing else may be allocated meanwhile.
    void prepare_embeddings(std::span<const int> ids, Tensor& input, Tensor& ngrams,
                            const Tensor* decode_inputs = nullptr, std::int32_t position = 0,
                            GraphSegment* prefix_graph = nullptr, bool defer_engram = false,
                            void* engram_staging = nullptr);
    // Host threads that gather the input rows of `columns` tokens.
    static std::size_t gather_workers(std::size_t columns) {
        return std::min({std::size_t(8), std::max<std::size_t>(1, columns / 128),
                         std::max<std::size_t>(1, std::thread::hardware_concurrency())});
    }
    std::size_t engram_staging_bytes(int columns) const {
        return GatheredRows(*shards.front(), columns * int(vocab_offsets.size()), nullptr).bytes();
    }

    // One gather of a wide chunk's input rows on the gather pool: each task gathers its token rows,
    // counts down `tokens`, then its deferred Engram rows, and counts down `done`.
    struct GatherJob {
        explicit GatherJob(std::ptrdiff_t tasks) : tokens(tasks), done(tasks) {}
        std::latch tokens, done;
        const std::function<void(std::size_t, std::size_t)>* token_rows = nullptr;   // until `tokens`
        std::function<void(std::size_t, std::size_t)> engram_rows;
        std::mutex failure_mutex;
        std::exception_ptr token_failure, engram_failure;
        void fail(std::exception_ptr& slot) {
            std::lock_guard lock(failure_mutex);
            if (!slot) slot = std::current_exception();
        }
    };
    // The Engram rows of a wide chunk are gathered while the device runs the layers before PLE, which
    // uploads them (finish_engram).
    std::shared_ptr<GatherJob> engram_job;
    std::function<void()> engram_upload;
    void finish_engram();
    void abandon_engram() noexcept {
        if (engram_job) engram_job->done.wait();
        engram_job = nullptr;
        engram_upload = nullptr;
    }
    // Its threads outlive a chunk: starting them cost half a millisecond before each wide chunk.
    std::unique_ptr<TaskPool> gather_pool;
    TaskPool& gather_threads() {
        if (!gather_pool)
            gather_pool = std::make_unique<TaskPool>(TaskPoolOptions{std::uint32_t(gather_workers(~std::size_t(0))), 16});
        return *gather_pool;
    }

    void copy_device(void* to, const void* from, std::size_t bytes) {
        CUDA_CHECK(cudaMemcpyAsync(to,from,bytes,cudaMemcpyDeviceToDevice,context.stream()));
    }

    Tensor tap_rows(int first, int count) {
        const int rows = int(taps.size() / (std::size_t(geometry.full_width()) * 2));
        return Tensor(taps.span(),DType::BF16,{geometry.full_width(),rows}).slice(1,first,count);
    }

    // The draft aligns token t+1 with the target's pre-collapse stream at t.
    // In prefill/commit only the draft attention cache has persistent effects.
    Tensor mtp_block(const Tensor& embedding, const Tensor& prior, const Tensor& pos,
                     int start, bool kv_only, bool stationary_shape = false);

    void extend_mtp_cache(const Tensor& embedding,int start, bool first_cached = false, Tensor pos = {});

    std::vector<int> draft(int pending,int count);

    std::vector<float> verify(std::span<const int> ids, void* device_scores = nullptr);

    void commit(int count);

    Tensor forward(const Tensor& embedding, const Tensor& ngrams, const Tensor& pos, int start,
                   std::span<const int> outputs, bool graph_shape,
                   const std::function<void(int)>& segment_boundary = {});

    // ---- Several sequences in one forward pass ------------------------------------------
    struct BatchRow {
        int slot = 0, start = 0, valid = 0;   // valid: this row's columns
        int first = 0;                        // the row's first column in the batch
        std::vector<int> ids;
    };

    std::vector<int>& history_of(int slot) { return slot == active ? history : slots[slot].history; }
    DeviceBuffer& taps_of(int slot) { return slot == active ? taps : slots[slot].taps; }
    DeviceBuffer& ple_state_of(int slot) { return slot == active ? ple_state : slots[slot].ple_state; }
    DeviceBuffer& ple_prefixes_of(int slot) { return slot == active ? ple_prefixes : slots[slot].ple_prefixes; }
    PinnedHostBuffer batch_staging;

    // Host rows travel as packed codes and are decoded on the device when every table allows it.
    bool raw_rows = false;
    const Bank* token_bank = nullptr;
    ops::PackedRows token_planes{};
    std::vector<ops::PackedRows> shard_planes;

    static std::size_t raw_bytes(const GatheredRows& rows) {
        return std::size_t(rows.count) * (rows.code_bytes + rows.group_bytes + 2);
    }
    // Packed staging of whole columns: token rows, then Engram rows on a 256-byte boundary.
    struct RawLayout {
        GatheredRows tokens, lex;
        std::size_t lex_offset, bytes;
    };
    RawLayout raw_layout(std::size_t columns, void* host) const;
    void materialize_rows(const GatheredRows& rows, const unsigned char* device, void* output, cudaStream_t stream) {
        const auto codes = std::size_t(rows.count) * rows.code_bytes, groups = std::size_t(rows.count) * rows.group_bytes;
        const ops::PackedRows planes{device, groups ? device + codes : nullptr, device + codes + groups,
                                     nullptr, nullptr, nullptr};
        CUDA_CHECK(ops::materialize_packed_rows(planes, rows.encoding, rows.width, 0, rows.count, output, stream));
    }
    // Decodes columns staged by prepare_batch_embeddings; part of the step that consumes them.
    void materialize_staged(const unsigned char* device, std::size_t columns, const Tensor& input, const Tensor& ngrams) {
        if (!device) return;
        const auto layout = raw_layout(columns, nullptr);
        materialize_rows(layout.tokens, device, input.data, context.stream());
        materialize_rows(layout.lex, device + layout.lex_offset, ngrams.data, context.stream());
    }

    // ---- Device-resident inputs ---------------------------------------------------------------
    // The token embedding is copied to device memory and the Engram shards are pinned and mapped, so
    // a batched round gathers every input on the device: draft steps and the verifier queue without
    // host round trips.
    bool resident_rows = false;
    CudaCompletionEvent engram_inputs{context}, engram_rows_ready{context};
    DeviceBuffer token_device, row_arrays;
    std::vector<CudaHostRegistration> engram_pins;
    RowTables row_tables{};

    void setup_resident_rows();

    void map_resident_rows();

    // Control of a resident round: host-written arrays first, then the drafts the device writes.
    struct ResidentLayout { std::size_t pending, history, sizes, draft_pos, verify_pos, catch_up, offsets, drafts, bytes; };
    ResidentLayout resident_layout() const;
    DeviceBuffer resident_device, resident_staging;
    PinnedHostBuffer resident_host;
    std::size_t resident_verify_staging = 0;
    CudaCompletionEvent drafts_ready{context};

    // Index arrays of a batched step are staged in pinned memory, one slot per array: an upload
    // from pageable memory waits for the stream.
    static constexpr std::size_t kControlBytes = 4096;
    enum ControlSlot { kDraftPositions, kVerifyPositions, kVerifyOffsets, kCatchUpPositions, kFoldSources, kFoldColumns, kControlSlots };
    PinnedHostBuffer batch_control;
    template <class T>
    void upload_control(void* device, const std::vector<T>& values, ControlSlot slot, cudaStream_t stream) {
        const auto bytes = values.size() * sizeof(T);
        if (bytes > kControlBytes) throw std::invalid_argument("Qwen4 batched step is too wide");
        if (!batch_control.size()) batch_control = PinnedHostBuffer(kControlSlots * kControlBytes);
        auto* host = static_cast<std::byte*>(batch_control.data()) + slot * kControlBytes;
        std::memcpy(host, values.data(), bytes);
        CUDA_CHECK(cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice, stream));
    }

    // Verifier rows gathered while draft steps ran: valid for these slots, histories and id prefixes.
    struct BatchStaged {
        std::vector<int> slots, histories;
        std::vector<std::vector<int>> ids;
        int width = 0;
        bool raw = false;
    } batch_staged;

    // Host token and Engram rows of column t of batch row b; ids holds the row's window up to t.
    // With prefetch set it only touches the rows it would copy, so the misses of a whole step overlap.
    void gather_batch_column(int slot, std::span<const int> ids, std::size_t b, int t, int width, std::size_t columns,
                             bool raw, bool prefetch = false);

    void reserve_batch_staging(std::size_t columns) {
        const std::size_t bytes = columns * (geometry.width + geometry.engram_dim) * sizeof(std::uint16_t);
        if (batch_staging.size() < bytes) batch_staging = PinnedHostBuffer(bytes);
    }

    // Host token and Engram rows for every column. Decoded rows take one upload each; packed rows
    // take one upload and return their device address for materialize_staged.
    unsigned char* prepare_batch_embeddings(std::span<const BatchRow> rows, int width, Tensor& input, Tensor& ngrams,
                                            bool raw = false);

    void ple_batch(Tensor& residual, const Tensor& ngrams, const std::string& base,
                   std::span<const BatchRow> rows, int width, bool record);

    // Index buffers of `slot` for `state` (a target layer or the draft layer), wherever they live now.
    std::array<void*, 3> index_buffers(int slot, LayerState& state);

    // Sparse attention for every row of a batched step with one launch per stage. Rows share the
    // launch shape (equal widths, contiguous columns, one sparse block capacity); each row reads its
    // own slot's index state and KV pages. Returns false when the step does not fit.

    void attention_batch(const Tensor& x, const std::string& base, LayerState& state, const Tensor& pos,
                         std::span<const BatchRow> rows, Tensor& out, bool state_only = false,
                         bool stationary = false);

    // One forward pass over rows.size() sequences of `width` columns each. Returns target scores
    // for every column. Verification records GDN windows in `records` and PLE prefixes per slot.
    Tensor forward_batch(const Tensor& embedding, const Tensor& ngrams, const Tensor& pos,
                         std::span<const BatchRow> rows, int width, const GdnReplayRecords* records,
                         const Tensor& offsets, const Tensor& valid, bool stationary = false,
                         const Tensor* catch_up_positions = nullptr,
                         const CudaCompletionEvent* engram_ready = nullptr);

    // Draft cache entries of the verified drafts: column t+1's embedding with column t's final
    // streams. Every window catches up its full width: entries past the accepted prefix lie
    // beyond the frontier and are rewritten before any draft reads them. Runs on its own stream
    // beside the verifier's final projection.
    void catch_up_batch(const Tensor& embedding, const Tensor& residual, const Tensor& pos,
                        std::span<const BatchRow> rows, int width, bool stationary);

    DeviceBuffer batch_offsets;
    Tensor upload_offsets(std::span<const BatchRow> rows, Tensor& valid, bool ragged);

    // ---- Batched graphs -----------------------------------------------------------------
    // A batched step captures each row's slot addresses and attention launch extent. Inputs
    // are uploaded to the same arena addresses before every replay.
    struct BatchReplay {
        GraphSegment graph;
        Tensor output;
        bool warmed = false;
    };
    std::map<std::vector<int>, BatchReplay> batch_graphs;

    // Attention launch shape of a batched step: 0 while every window is dense, otherwise the
    // largest sparse block capacity among the rows. Sharing it keeps one graph per capacity
    // instead of one per combination of row shapes.
    int shared_blocks = 0;
    struct SharedShape {
        Impl* self;
        SharedShape(Impl* impl, std::span<const BatchRow> rows, int width) : self(impl) {
            const int dense_end = impl->geometry.selection_budget + impl->geometry.compression - 1;
            int blocks = 0;
            for (const auto& row : rows)
                if (row.start + width > dense_end)
                    blocks = std::max(blocks, impl->index_block_capacity(row.start + width));
            if (blocks) {
                std::array<int, 32> index_slots{};
                for (std::size_t i = 0; i < rows.size(); ++i) index_slots[i] = rows[i].slot;
                impl->ensure_index(std::span<const int>(index_slots).first(rows.size()), blocks);
            }
            impl->shared_blocks = blocks;
        }
        ~SharedShape() { self->shared_blocks = 0; }
    };

    BatchReplay* batch_replay(bool enabled, const std::vector<int>& key) {
        if (!enabled) return nullptr;
        return &graph_entry(batch_graphs, key);
    }

    // Eager the first time (lazy allocations happen there), captured the second, replayed after.
    Tensor replay_or_run(BatchReplay* replay, const std::function<Tensor()>& body);

    // ---- Batched MTP ------------------------------------------------------------------
    // Draft: the MTP block runs one column per sequence for each proposal step. Verify: one
    // target forward over every window records GDN transitions instead of state snapshots.
    // Commit: each row folds its accepted prefix into its slot's state record.
    std::vector<int>& proposal_of(int slot) { return slot == active ? proposal : slots[slot].proposal; }

    Tensor mtp_block_batch(const Tensor& embedding, const Tensor& prior, const Tensor& pos,
                           std::span<const BatchRow> rows, bool kv_only, Tensor next_prior = {},
                           bool stationary = false);

    DeviceBuffer draft_prior;       // [full_width, sequences]: draft streams of the last batched step
    PinnedHostBuffer draft_tokens;  // host embedding rows of one batched step

    std::vector<std::vector<int>> draft_batch(std::span<const int> slot_ids, std::span<const int> pendings, int count);

    struct RecordSet {
        DeviceBuffer storage;
        GdnReplayRecords records;
        std::unique_ptr<ops::GdnReplayFoldPlan> fold;
    };
    std::map<int, RecordSet> record_sets;   // by verifier width
    DeviceBuffer fold_offsets;              // unused metadata for the fold plan's state view
    std::vector<int> record_row;            // per slot: physical record row of its open window, or -1
    int record_width = 0, record_rows = 0;

    RecordSet& records_for(int width);

    void verify_batch(std::span<const int> slot_ids, std::span<const int> ids, int width, void* device_scores);

    // One batched MTP round with every input gathered on the device. Draft steps and the verifier
    // queue back to back; the host waits only for the drafts it returns, while the verifier runs.
    std::vector<std::vector<int>> propose_verify_batch(std::span<const int> slot_ids, std::span<const int> pendings,
                                                       int count, void* device_scores);

    void commit_batch(std::span<const int> slot_ids, std::span<const int> counts);

    // Ordinary decode for several sequences: one token each, scores for every row.
    void execute_decode_batch(std::span<const int> slot_ids, std::span<const int> tokens, void* device_scores);

    std::vector<float> execute(std::span<const int> ids, int start, std::span<const int> outputs,
                               int* argmax = nullptr, void* device_scores = nullptr, bool queue_prefix = false);
};

} // namespace shifter_native::models::qwen4_moe
