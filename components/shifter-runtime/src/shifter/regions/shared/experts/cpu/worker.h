#pragma once
// The CPU expert worker: computes the routes a primary assigns to the CPU from RAM-resident packed experts and
// returns the unweighted result of every route. One worker serves every primary (NVIDIA, AMD and Intel). It owns the route jobs,
// their scratch, the CPU lanes and the two partitioned phases (gate/up, then down). A codec owns what differs
// between weight layouts: decoding, rotation, the activation and the rounding, so every primary keeps the
// arithmetic of its own GPU kernels. The primary keeps routing, command recording, fences and the join.
#include "shifter/recipes/shared/native/common/cpu_decode.h"
#include "shifter/recipes/shared/native/common/expert_team.h"
#include "shifter/recipes/shared/native/common/expert_worker.h"
#include "shifter/regions/shared/experts/parallel/contract.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace shifter_native::experts {

// Codec for the canonical packed rows read through cpu_decode (the Intel primary).
template <class Matrices>
struct PackedCodec {
    using Expert = cpu_decode::RoutedExpert;
    static constexpr bool kBankRotation = false;   // rotation signs may differ per expert
    unsigned experts, input_columns, hidden_rows;
    bool shared_rotation, scalar_wave32;
    std::span<const float> silu;
    const Matrices& matrices;

    unsigned expert_count() const { return experts; }
    unsigned columns() const { return input_columns; }
    unsigned hidden() const { return hidden_rows; }
    Expert expert(unsigned id) const { return matrices(id); }
    std::span<const float> rotate_gate(const Expert& e, std::span<const float> x, std::span<float> scratch) const {
        return cpu_decode::detail::rotate(e.gate, x, scratch);
    }
    std::span<const float> rotate_up(const Expert& e, std::span<const float> x, std::span<const float> gate_input,
                                     std::span<float> scratch) const {
        return shared_rotation ? gate_input : cpu_decode::detail::rotate(e.up, x, scratch);
    }
    void gate_up(const Expert& e, std::span<const float> gate_input, std::span<const float> up_input,
                 std::span<float> gate, std::span<float> up, unsigned first) const {
        namespace cpu = cpu_decode;
        cpu::detail::project_rows(e.gate, gate_input, gate, first, scalar_wave32);
        cpu::detail::project_rows(e.up, up_input, up, first, scalar_wave32);
        for (std::size_t row = 0; row < gate.size(); ++row) {
            const auto g = cpu::round_bf16(gate[row]);
            const auto activated = silu.empty() ? cpu::round_bf16(g / (1.f + std::exp(-g)))
                                                : silu[std::bit_cast<std::uint32_t>(g) >> 16];
            gate[row] = cpu::round_bf16(activated * cpu::round_bf16(up[row]));
        }
    }
    std::span<const float> rotate_down(const Expert& e, std::span<const float> hidden, std::span<float> scratch) const {
        return cpu_decode::detail::rotate(e.down, hidden, scratch);
    }
    void down(const Expert& e, std::span<const float> input, std::span<float> output, unsigned first) const {
        cpu_decode::detail::project_rows(e.down, input, output, first, scalar_wave32);
        for (auto& value : output) value = cpu_decode::round_bf16(value);
    }
};

class CpuExpertWorker {
public:
    enum class Stage { gate, rotate, down };

    // A codec provides: Expert expert(id), expert_count(), columns(), hidden(), rotate_gate, rotate_up, gate_up
    // (activated hidden rows into `gate`), rotate_down and down (finished output rows), and kBankRotation (the
    // input rotation is one per bank, so routes of one token share it). `lanes` CPU lanes split every expert's
    // rows; `pool`, when given, replaces the worker's own pool. `stage(Stage)` marks progress for miss timing.
    // Out of line: inlined into a primary's small route wrapper, the B70 mailbox path ran ~10x slower a route
    // (16 GiB replay, 44-63 ms against 9-17 ms for 10 routes), with identical arithmetic.
    template <class Codec, class StageMark>
    [[gnu::noinline]] void run(const ExpertRequest& request, const Codec& codec, unsigned lanes,
                               const StageMark& stage, TaskPool* pool = nullptr) {
        const auto count = static_cast<unsigned>(request.assigned.size());
        if (count > 64) throw std::invalid_argument("too many CPU expert routes");
        if (!count) return;
        const unsigned columns = codec.columns(), hidden = codec.hidden();
        const auto scratch_size = 2 * std::size_t(columns) + 3 * std::size_t(hidden);
        scratch_.resize(scratch_size * count);
        if (!team_ && !team_cores_.empty())
            team_ = std::make_unique<ExpertTeam>(team_cores_.c_str(), team_warm_, team_active_us_);
        const bool use_team = team_ && lanes == 8;
        if (!use_team && !pool && !pool_) pool_ = std::make_unique<TaskPool>(TaskPoolOptions{7, 16});
        struct Job {
            typename Codec::Expert matrices;
            std::span<const float> gate_input, up_input, down_input;
            std::span<float> gate, up, rotation, output;
        };
        std::array<Job, 64> jobs;
        unsigned rotated_token = ~0u;
        std::span<const float> rotated_gate, rotated_up;
        for (unsigned i = 0; i < count; ++i) {
            const auto route = request.assigned[i];
            const auto expert = request.experts[route];
            if (expert >= codec.expert_count()) throw std::runtime_error("the router returned an invalid expert");
            auto& job = jobs[i];
            job.matrices = codec.expert(expert);
            auto scratch = std::span(scratch_).subspan(i * scratch_size, scratch_size);
            const auto token = route / request.paths;
            if (Codec::kBankRotation && token == rotated_token) {
                job.gate_input = rotated_gate;
                job.up_input = rotated_up;
            } else {
                const std::span<const float> x{request.activations + std::size_t(token) * columns, columns};
                job.gate_input = codec.rotate_gate(job.matrices, x, scratch.first(columns));
                job.up_input = codec.rotate_up(job.matrices, x, job.gate_input, scratch.subspan(columns, columns));
                rotated_token = token;
                rotated_gate = job.gate_input;
                rotated_up = job.up_input;
            }
            job.gate = scratch.subspan(2 * columns, hidden);
            job.up = scratch.subspan(2 * columns + hidden, hidden);
            job.rotation = scratch.last(hidden);
            job.output = {request.results + std::size_t(route) * request.width, request.width};
        }
        stage(Stage::gate);
        ExpertWorker worker(use_team ? team_.get() : nullptr, pool ? pool : pool_.get(), count, lanes);
        worker.project(hidden, [&](unsigned i, unsigned first, unsigned end) {
            auto& job = jobs[i];
            codec.gate_up(job.matrices, job.gate_input, job.up_input, job.gate.subspan(first, end - first),
                          job.up.subspan(first, end - first), first);
        });
        stage(Stage::rotate);
        for (unsigned i = 0; i < count; ++i)
            jobs[i].down_input = codec.rotate_down(jobs[i].matrices, jobs[i].gate, jobs[i].rotation);
        stage(Stage::down);
        worker.project(request.width, [&](unsigned i, unsigned first, unsigned end) {
            auto& job = jobs[i];
            codec.down(job.matrices, job.down_input, job.output.subspan(first, end - first), first);
        });
    }

    // The packed-row form of the AMD and Intel primaries: `matrices(expert)` gives the expert's packed gate, up
    // and down rows; `shared_rotation`: gate and up share their input rotation; `silu` is an optional
    // bf16-indexed activation table (empty: computed).
    template <class Matrices, class StageMark>
    void run(const ExpertRequest& request, unsigned expert_count, unsigned columns, unsigned hidden,
             bool shared_rotation, bool scalar_wave32, unsigned lanes, std::span<const float> silu,
             const Matrices& matrices, const StageMark& stage) {
        const PackedCodec<Matrices> codec{expert_count, columns, hidden, shared_rotation, scalar_wave32, silu, matrices};
        run(request, codec, lanes, stage);
    }

    // The host's thread team for eight-lane jobs, from the profile: seven pinned CPU IDs ("" for none), whether to
    // keep the vector units warm, and the active window in microseconds (negative: default). Before the first run.
    // The team is built on first use, by the thread that serves the routes: its threads inherit that thread's
    // scheduling attributes (built on the loading thread, the B70 mailbox routes ran ~10x slower).
    void configure_team(const std::string& cores, bool warm, int active_us) {
        team_.reset();
        team_cores_ = cores;
        team_warm_ = warm;
        team_active_us_ = active_us;
    }

private:
    std::vector<float> scratch_;
    std::unique_ptr<TaskPool> pool_;
    std::unique_ptr<ExpertTeam> team_;
    std::string team_cores_;
    bool team_warm_ = false;
    int team_active_us_ = -1;
};

}  // namespace shifter_native::experts
