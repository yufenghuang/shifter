#include "shifter/kernels/cuda/linear/pquant/products/products.h"
#include "shifter/kernels/cuda/linear/pquant/packed_tiling.h"
#include "shifter/regions/shared/cuda/moe/kernels/cuda/groupwise_int/launch.h"
#include "shifter/kernels/cuda/linear/pquant/balanced_three.h"
// SPDX-License-Identifier: Apache-2.0
#include "shifter/recipes/shifter/qwen3_5/cuda.h"
#include "shifter/native/include/shifter_native/ops/activation_policy.h"
#include "shifter/native/include/shifter_native/ops/projection_phase.h"
#include "shifter/native/include/shifter_native/ops/sequence.h"
#include "shifter/native/include/shifter_native/ops/indexing.h"
#include "shifter/recipes/shifter/qwen3_5/native/execution/linear.h"
#include "shifter/recipes/shifter/qwen3_5/native/execution/mtp.h"
#include "shifter/recipes/shifter/qwen3_5/native/execution/profile.h"
#include "shifter/recipes/shifter/qwen3_5/native/execution/text.h"
#include "shifter/recipes/shifter/qwen3_5/native/load.h"
#include "shifter/recipes/shifter/qwen3_5/native/program/planning/startup.h"
#include "shifter/recipes/shifter/qwen3_5/native/program/resources.h"
#include "shifter/recipes/types/cuda/device_compatibility.h"
#include "shifter/recipes/types/cuda/native/core/decode_graph.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/startup.h"
#include "shifter/weights/native/reader.h"
#include "shifter/weights/native/sq_repack.h"
#include "shifter/recipes/types/cuda/native/runtime/engine/startup_memory.h"
namespace shifter_native::ops::detail {
void set_pquant_int8_outlier_protection(bool);
DeviceBuffer shi4_three_prepare(const Weight &, cudaStream_t);
} // namespace shifter_native::ops::detail
#include "shifter/kernels/cuda/linear/library/region.h"
#include "shifter/kernels/cuda/linear/pquant/blas.h"
#include "shifter/kernels/cuda/linear/pquant/a4.h"
#include "shifter/kernels/cuda/linear/pquant/dispatch.h"
#include "shifter/kernels/cuda/linear/pquant/verifier_schedule.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <vector>
namespace shifter::recipes::qwen35 {
using namespace shifter_native;
namespace {
constexpr auto moe_experts_pin = "moe_experts";
constexpr auto moe_per_token = "shifter/kernels/cuda/moe-expert-per-token-v1";
constexpr auto gdn_replay_role = "gdn_replay";
constexpr auto gdn_fused_replay = "shifter/kernels/cuda/gdn-fused-replay-v1";
using namespace ops::detail;
using KernelBindings = std::map<std::string, std::string>;

std::string_view binding_request(const KernelBindings& bindings, const char* role) {
    const auto it = bindings.find(role);
    return it == bindings.end() ? std::string_view{} : std::string_view(it->second);
}

bool valid_projection_components(std::map<std::string, std::string> selected) {
    using namespace ops::detail;
    const auto packed_request = binding_request(selected, packed_tiling_role);
    const bool tiled_requested = packed_request == packed_tiling_binding;
    if (const auto pin = selected.find(packed_tiling_role); pin != selected.end()) {
        if (pin->second != packed_tiling_binding && pin->second != packed_row_binding) return false;
        selected.erase(pin);
    }

    if (const auto sq = selected.find(sq_verifier_role); sq != selected.end()) {
        if (sq->second != sq_register_schedule && sq->second != sq_wide_tiled_schedule)
            return false;
        if (sq->second == sq_wide_tiled_schedule && !tiled_requested)
            return false;
        selected.erase(sq);
    }
    for (const auto& [role, implementation] : {
             std::pair{moe_verifier_gate_role, moe_sparse_gate_schedule},
             std::pair{qkv_verifier_role, qkv_joint_schedule},
             std::pair{gdn_replay_role, gdn_fused_replay},
             std::pair{gdn_record_role, gdn_record_shared_qk},
             std::pair{signed_product_verifier_role, signed_product_register_schedule},
             std::pair{vocabulary_projection_role, vocabulary_transposed_blas}}) {
        const auto pin = selected.find(role);
        if (pin == selected.end()) continue;
        if (pin->second != implementation) return false;
        selected.erase(pin);
    }
    if (const auto pin = selected.find(moe_experts_pin); pin != selected.end()) {
        if (pin->second != moe_per_token) return false;
        selected.erase(pin);
    }
    if (const auto pin = selected.find(signed_product_role); pin != selected.end()) {
        if (pin->second != signed_product_general && pin->second != signed_product_rtx4090 &&
            pin->second != signed_product_e0m3) return false;
        selected.erase(pin);
    }
    for (auto role : {shi4_gate_pin, shi4_down_pin}) {
        auto pin = selected.find(role);
        if (pin == selected.end()) continue;
        if (pin->second != shi4_general && pin->second != shi4_three_stage_wide &&
            !rtx5090_shi4_binding(pin->second)) return false;
        selected.erase(pin);
    }
    return selected == projection_components();
}


}

namespace q = shifter_native::models::qwen3_5;
struct EventPair {
    cudaEvent_t start = nullptr, end = nullptr;
    EventPair() {
        CUDA_CHECK(cudaEventCreate(&start));
        try {
            CUDA_CHECK(cudaEventCreate(&end));
        } catch (...) {
            cudaEventDestroy(start);
            throw;
        }
    }
    ~EventPair() {
        if (end)
            cudaEventDestroy(end);
        if (start)
            cudaEventDestroy(start);
    }
};
namespace {
std::shared_ptr<const q::execution::ModelProfile>
slice_profile(const q::execution::ModelProfile& full, std::uint32_t begin, std::uint32_t end) {
    auto out   = std::make_shared<q::execution::ModelProfile>(full);
    auto& text = out->config.text;
    text.layer_types.assign(full.config.text.layer_types.begin() + begin,
                            full.config.text.layer_types.begin() + end);
    text.compact_layer_indices.clear();
    text.full_attention_layers   = 0;
    text.linear_attention_layers = 0;
    for (const auto kind : text.layer_types)
        text.compact_layer_indices.push_back(kind == q::MixerKind::FullAttention
                                                 ? text.full_attention_layers++
                                                 : text.linear_attention_layers++);
    text.num_hidden_layers = end - begin;
    out->text.layers.assign(full.text.layers.begin() + begin, full.text.layers.begin() + end);
    return out;
}
} // namespace

struct PreparedRecipe::Impl {
    DeviceContext device;
    ops::detail::PquantBlasContext blas;
    std::optional<DeviceContext> tail_device;
    DeviceContext* tail_ctx = nullptr;
    void* tail_staging      = nullptr;
    void* tail_head_staging = nullptr;
    size_t tail_head_staging_bytes = 0;
    bool tail_tables = false;
    std::optional<ops::detail::PquantBlasContext> tail_blas;
    std::uint32_t tail_first_layer = 0;
    q::execution::RegionBindings regions, static_a4_verifier_regions;
    int verifier_a4_min_columns = 0;
    bool signed_product_a4_prefill = false;
    std::size_t shi4_verifier_a4_gate_up = 0, shi4_verifier_a4_down = 0;
    std::map<std::string, std::string> selected_regions, selected_kernels;
    EventPair target_events, draft_events, commit_events, transfer_events;
    bool pending_commit_timing = false;
    std::unique_ptr<PinnedHostBuffer> commit_ingress;
    void collect_commit_timing() {
        if (!pending_commit_timing) return;
        CUDA_CHECK(cudaEventSynchronize(commit_events.end));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, commit_events.start, commit_events.end));
        commit_seconds += ms * .001;
        pending_commit_timing = false;
    }
    bool pending_target_timing = false;
    void collect_target_timing() {
        if (pending_target_timing) {
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, target_events.start, target_events.end));
            target_seconds += ms * .001;
            pending_target_timing = false;
        }
    }
    std::shared_ptr<const q::ModelDefinition> definition;
    std::unique_ptr<q::ModelShard> model;
    std::shared_ptr<const q::execution::ModelProfile> profile;
    std::unique_ptr<q::execution::Parameters> parameters;
    std::unique_ptr<ops::library::Owner> library_plans;
    std::unique_ptr<q::detail::SequencePlanImpl> plan;
    std::unique_ptr<q::Resources> resources;
    std::unique_ptr<q::Resources> tail_resources;
    DeviceBuffer logits_buffer, selected_buffer;
    DeviceBuffer previous_replay_storage;
    std::optional<GdnReplayRecords> previous_replay;
    bool replay_commit_pending = false;
    std::size_t fused_replay_rounds = 0;
    std::unique_ptr<PinnedHostBuffer> verification_ingress;
    std::vector<DeviceBuffer> shi_three_buffers;
    std::vector<SignedProductSlice> signed_product_slices;
    std::size_t prepared_product_slices = 0;
    std::size_t tuned_shi4_gate_up = 0, tuned_shi4_down = 0;
    std::size_t tiled_shi4_gate_up = 0, tiled_shi4_down = 0, tiled_append_shift_weights = 0;
    std::size_t shi4_3p_projections[2] = {};
    std::size_t shi4_3p_three_stage_wide[2] = {};
    bool packed_tiling_budget_limited = false;
    bool packed_tiling_automatic = false;
    std::vector<int> frontiers;
    std::vector<bool> leased;
    int context, chunk, slots, max_outputs, vocab, public_tokens, hidden;
    size_t image_bytes, page_bytes, slot_kv_bytes, kv_offset;
    size_t tail_image_bytes = 0, tail_page_bytes = 0, tail_slot_kv_bytes = 0, tail_kv_offset = 0;
    std::unique_ptr<q::detail::SequencePlanImpl> tail_plan;
    std::uint32_t tail_attention_offset = 0, tail_gdn_offset = 0;
    bool closed = false, quarantined = false;
    bool sealed = false;
    double target_seconds = 0, draft_seconds = 0, commit_seconds = 0;
    int depth;
    bool optimized_proposal;
    enum class Transaction { Idle, Drafted, Verified };
    Transaction transaction = Transaction::Idle;
    int transaction_slot = -1, verification_width = 0, verification_valid = 0;
    bool verifying = false;
    bool graphs;
    bool protect;
    const bool protect_int8_query;
    std::map<std::tuple<int, int, int, bool>, DecodeGraphExecutable> decode_graphs;
    std::map<int, DecodeGraphExecutable> draft_graphs;
    std::map<std::tuple<int, int, int, int>, DecodeGraphExecutable> commit_graphs;
    std::map<std::tuple<int, int, int, bool, bool>, DecodeGraphExecutable> batch_graphs;
    std::map<std::tuple<int, int, bool>, DecodeGraphExecutable> batch_draft_graphs;
    std::vector<int> transaction_slots;
    std::vector<bool> transaction_pending;
    int verification_batch = 1;
    std::map<std::tuple<int, bool, bool>, DecodeGraphExecutable> batch_commit_graphs;
    std::size_t graph_oom_fallbacks = 0, tiled_expert_weights = 0, tiled_dense_weights = 0;
    std::size_t available_preparation_bytes = 0;
    std::size_t packed_balanced_scratch = 0;
    std::size_t head_activation_bindings = 0, a4_outlier_bindings = 0, a4_affine_bindings = 0;
    size_t align(size_t n) { return (n + 255) & ~size_t(255); }
    void require() {
        if (closed)
            throw std::runtime_error("batch program is closed");
        if (quarantined)
            throw std::runtime_error("batch program is quarantined");
        device.bind_to_current_thread();
        ops::detail::set_pquant_int8_outlier_protection(protect);
    }
    template<class Key, class Operation>
    void run_graph(std::map<Key, DecodeGraphExecutable> &cache, const Key &key,
                   const Operation &operation) {
        if (!graphs) {
            operation();
            return;
        }
        auto graph = cache.find(key);
        if (graph == cache.end()) {
            DecodeGraphDefinition definition;
            definition.capture(device.stream(), operation);
            DecodeGraphExecutable executable;
            if (!executable.try_instantiate(definition)) {
                // Capture has enqueued no model work. Remember the failed shape
                // and execute it once on the same stream.
                ++graph_oom_fallbacks;
            }
            graph = cache.emplace(key, std::move(executable)).first;
        }
        if (graph->second.ready()) graph->second.launch(device.stream());
        else operation();
    }
    Tensor packed(const Tensor &t, std::initializer_list<int> shape) {
        return Tensor({t.data, t.bytes(), t.device}, t.dtype, shape);
    }
    void mirror_ingress(const q::FrameInputView& pinned, int count, int batch,
                        const q::FrameIngress* ingress) {
        if (!tail_resources) return;
        CudaDeviceScope scope(tail_ctx->device());
        auto& f    = tail_resources->frame;
        auto input = f.input_view(count, batch);
        for (auto tensors : {std::pair{input.ids, pinned.ids},
                             std::pair{input.cache_positions, pinned.cache_positions},
                             std::pair{input.rope_positions, pinned.rope_positions}})
            CUDA_CHECK(cudaMemcpyAsync(tensors.first.data, tensors.second.data,
                                       tensors.first.bytes(), cudaMemcpyHostToDevice,
                                       tail_ctx->stream()));
        *f.host_ingress = *ingress;
        for (auto* field : {&f.host_ingress->state_source_offsets,
                            &f.host_ingress->state_destination_offsets})
            for (auto& value : *field)
                value = value / int64_t(image_bytes) * int64_t(tail_image_bytes);
        CUDA_CHECK(cudaMemcpyAsync(f.ingress.data, f.host_ingress, sizeof(q::FrameIngress),
                                   cudaMemcpyHostToDevice, tail_ctx->stream()));
        CUDA_CHECK(cudaStreamSynchronize(tail_ctx->stream()));
    }
    q::execution::MtpExecutionView mtp_view() {
        return {*parameters,
                resources->work,
                device.execution_view(),
                resources->decoder.mtp_cache()->batch_layer_view(0),
                optimized_proposal ? ProposalHead::Optimized : ProposalHead::Full,
                &regions};
    }
    void history(int count, int slot, int skip, int row = 0, int batch = 1) {
        const int width = count - skip;
        if (!width)
            return;
        auto &r = *resources;
        auto &f = r.frame;
        auto &m = *f.mtp;
        auto whole = f.input_view(count, batch);
        auto input = q::FrameInputView{
            whole.ids.slice(1, row, 1).view({count, 1}),
            whole.cache_positions.slice(1, row, 1).view({count, 1}),
            whole.rope_positions, whole.hidden.slice(2, row, 1)};
        auto input_rope = whole.rope_positions.view({count, batch, 3}).slice(1, row, 1).permute({0, 2, 1, 3});
        auto h = packed(m.history_conditioning, {hidden, width, 1});
        auto ids = packed(m.history_ids, {width, 1});
        auto positions = packed(m.history_positions, {width, 1});
        auto rope = packed(m.history_rope_positions, {width, 3});
        auto lengths = m.history_columns.slice(0, 0, 1);
        auto previous = r.state_images.continuation_hidden(int64_t(slot * image_bytes));
        ops::prepare_causal_pairs(
            {input.hidden.view({hidden, count, 1}),
             previous.view({hidden, 1}),
             input.ids,
             input.cache_positions,
             input_rope,
             f.previous_rope.view({slots, 3}).slice(0, 0, 1).permute({1, 0, 2, 3}),
             f.valid_columns.slice(0, row, 1),
             f.history_skip.slice(0, row, 1),
             {}},
            {h, ids, positions, lengths, rope.view({width, 1, 3}).permute({0, 2, 1, 3})},
            device.execution_view());
        r.work.reset();
        q::execution::mtp_history(
            mtp_view(),
            {ids, h, positions, rope, lengths, f.backend_table_rows.slice(0, row, 1), nullptr},
            {0, uint32_t(width)});
    }
    void publish_hidden(int count, int slot) {
        const auto from = resources->frame.input_view(count, 1).hidden.slice(1, count - 1, 1);
        const auto to = resources->state_images.continuation_hidden(int64_t(slot * image_bytes));
        CUDA_CHECK(cudaMemcpyAsync(to.data, from.data, to.bytes(), cudaMemcpyDeviceToDevice,
                                   device.stream()));
    }
    // Deferred rounds cover every slot. The separate commit buffer keeps the
    // previous row offsets and prefix counts intact across draft and verify ingress.
    void flush_deferred_replay() {
        if (!replay_commit_pending) return;
        auto& r = *resources;
        const auto offsets = r.frame.commit_destination_offsets.slice(0, 0, slots);
        r.replay_fold->execute(offsets, offsets, r.frame.accepted_columns.slice(0, 0, slots),
                               device.execution_view());
        replay_commit_pending = false;
    }

    void prepare_deferred_verification() {
        auto& r = *resources;
        const auto offsets = r.frame.commit_destination_offsets.slice(0, 0, slots);
        r.replay_fold->execute_convolution(offsets, r.frame.accepted_columns.slice(0, 0, slots),
                                           device.execution_view());
        // Preserve the old recurrence operands before this round writes its replay records.
        for (auto pair : {std::pair{previous_replay->key, r.replay_records->key},
                          std::pair{previous_replay->value, r.replay_records->value},
                          std::pair{previous_replay->gate, r.replay_records->gate}})
            CUDA_CHECK(cudaMemcpyAsync(pair.first.data, pair.second.data, pair.first.bytes(),
                                       cudaMemcpyDeviceToDevice, device.stream()));
    }

    ops::CausalAttentionExecutionEnvelope attention_envelope() const {
        return {1, static_cast<std::uint32_t>(context), protect_int8_query};
    }

    // Main forward: embedding -> repeated attention/GDN + dense/MoE blocks ->
    // final normalization -> selected LM-head rows. TextRun implements the block
    // traversal; these calls add only the request-independent batch/state envelope.
    void body(int count, int slot, const std::vector<int> &outputs, int batch = 1,
              bool fold_previous = false) {
        const int columns = count * batch;
        const bool verify_a4 = verifying && verifier_a4_min_columns > 0 &&
                               columns >= verifier_a4_min_columns;
        const auto phase = verifying
            ? (verify_a4 ? ops::ProjectionPhase::VerifyA4 : ops::ProjectionPhase::Verify)
            : count <= 1 ? ops::ProjectionPhase::Decode
            : signed_product_a4_prefill ? ops::ProjectionPhase::PrefillA4 : ops::ProjectionPhase::Prefill;
        const ops::ProjectionPhaseScope projection_phase(phase);
        const ops::detail::VerifierScheduleScope schedule({
            verifying && selected_kernels.contains(sq_verifier_role),
            verifying && selected_kernels.contains(moe_verifier_gate_role),
            verifying && binding_request(selected_kernels, sq_verifier_role) == sq_wide_tiled_schedule,
            verifying && selected_kernels.contains(signed_product_verifier_role),
            verifying && device.compute_capability() >= 80 &&
                selected_kernels.contains(qkv_verifier_role),
            verifying && selected_kernels.contains(gdn_record_role),
        });
        auto &r = *resources;
        auto &f = r.frame;
        r.work.reset();
        auto input = f.input_view(count, batch);
        q::execution::TextInputs inputs{input.ids,
                                        input.cache_positions,
                                        input.rope_positions,
                                        f.valid_columns.slice(0, 0, batch),
                                        f.main_table_rows.slice(0, 0, batch),
                                        f.state_source_offsets.slice(0, 0, batch),
                                        f.state_destination_offsets.slice(0, 0, batch),
                                        {}};
        q::execution::TextStateUpdate update =
            verifying
                ? q::execution::TextStateUpdate{q::execution::ReplayRecords{
                      *r.replay_records, fold_previous ? &*previous_replay : nullptr,
                      fold_previous ? f.commit_destination_offsets.slice(0, 0, batch) : Tensor{},
                      fold_previous ? f.accepted_columns.slice(0, 0, batch) : Tensor{}}}
            : (count == 1 || batch > 1) ? q::execution::TextStateUpdate{q::execution::StepUpdate{}}
                         : q::execution::TextStateUpdate{q::execution::SequenceUpdate{
                               int64_t(slot * image_bytes), int64_t(slot * image_bytes)}};
        {
            const auto& bindings = verify_a4 && (shi4_verifier_a4_gate_up || shi4_verifier_a4_down)
                ? static_a4_verifier_regions : regions;
            std::optional<q::execution::TextTail> tail;
            if (tail_resources) {
                auto& tr = *tail_resources;
                auto& tf = tr.frame;
                tr.work.reset();
                auto tail_input = tf.input_view(count, batch);
                tail.emplace(q::execution::TextTail{
                    tail_first_layer,
                    {*parameters, tr.work, tail_ctx->execution_view(), tr.decoder.text_kv,
                     tr.state_images.linear(), &bindings},
                    {tail_input.ids, tail_input.cache_positions, tail_input.rope_positions,
                     tf.valid_columns.slice(0, 0, batch), tf.main_table_rows.slice(0, 0, batch),
                     tf.state_source_offsets.slice(0, 0, batch),
                     tf.state_destination_offsets.slice(0, 0, batch), {}},
                    &*tail_blas, tail_staging,
                    (count == 1 || batch > 1)
                        ? q::execution::TextStateUpdate{q::execution::StepUpdate{}}
                        : q::execution::TextStateUpdate{q::execution::SequenceUpdate{
                              int64_t(slot * tail_image_bytes), int64_t(slot * tail_image_bytes)}},
                    tail_attention_offset, tail_gdn_offset, tail_tables});
            }
            q::execution::TextRun run({*parameters, r.work, device.execution_view(),
                                       r.decoder.text_kv, r.state_images.linear(), &bindings},
                                      inputs, update, attention_envelope(), input.hidden, nullptr,
                                      tail ? &*tail : nullptr);
            run.execute();
        }
        if (depth && !verifying) {
            if (batch != 1) throw std::logic_error("MTP history batching is not prepared");
            history(count, slot, frontiers[slot] == 0 ? 1 : 0);
            publish_hidden(count, slot);
        }
        if (outputs.empty())
            return;
        Tensor selected;
        bool all_columns = outputs.size() == size_t(count * batch);
        for (size_t row = 0; all_columns && row < outputs.size(); ++row)
            all_columns = outputs[row] == int(row);
        if (all_columns)
            selected = input.hidden.view({hidden, count * batch});
        else if (outputs.size() == 1)
            selected = input.hidden.view({hidden, count * batch}).slice(1, outputs[0], 1);
        else {
            selected = Tensor(selected_buffer.span(), DType::BF16, {hidden, int(outputs.size())});
            for (size_t j = 0; j < outputs.size(); ++j)
                CUDA_CHECK(cudaMemcpyAsync(
                    static_cast<char *>(selected.data) + j * hidden * 2,
                    static_cast<char *>(input.hidden.data) + size_t(outputs[j]) * hidden * 2,
                    size_t(hidden) * 2, cudaMemcpyDeviceToDevice, device.stream()));
        }
        Tensor logits(logits_buffer.span(), DType::BF16, {vocab, int(outputs.size())});
        r.work.reset();
        if (tail_resources && tail_tables) {
            const size_t rows      = outputs.size();
            const size_t in_bytes  = rows * size_t(hidden) * 2;
            const size_t out_bytes = rows * size_t(vocab) * 2;
            if (tail_head_staging_bytes < out_bytes) {
                if (tail_head_staging) CUDA_CHECK(cudaFreeHost(tail_head_staging));
                tail_head_staging = nullptr;
                CUDA_CHECK(cudaHostAlloc(&tail_head_staging, out_bytes, cudaHostAllocPortable));
                tail_head_staging_bytes = out_bytes;
            }
            CUDA_CHECK(cudaMemcpy2DAsync(tail_head_staging, size_t(hidden) * 2, selected.data,
                                         size_t(selected.nb[1]), size_t(hidden) * 2, rows,
                                         cudaMemcpyDeviceToHost, device.stream()));
            device.synchronize();
            {
                CudaDeviceScope scope(tail_ctx->device());
                ops::detail::PquantBlasScope numerical(*tail_blas);
                auto& tw = tail_resources->work;
                tw.reset();
                Tensor tail_in  = tw.alloc(DType::BF16, {hidden, int(rows)});
                Tensor tail_out = tw.alloc(DType::BF16, {vocab, int(rows)});
                CUDA_CHECK(cudaMemcpyAsync(tail_in.data, tail_head_staging, in_bytes,
                                           cudaMemcpyHostToDevice, tail_ctx->stream()));
                q::execution::project(tail_in, parameters->text.output_head, tail_out, tw,
                                      tail_ctx->execution_view());
                CUDA_CHECK(cudaMemcpyAsync(tail_head_staging, tail_out.data, out_bytes,
                                           cudaMemcpyDeviceToHost, tail_ctx->stream()));
                CUDA_CHECK(cudaStreamSynchronize(tail_ctx->stream()));
            }
            CUDA_CHECK(cudaMemcpyAsync(logits.data, tail_head_staging, out_bytes,
                                       cudaMemcpyHostToDevice, device.stream()));
        } else {
            q::execution::project(selected, parameters->text.output_head, logits, r.work,
                                  device.execution_view());
        }
    }

  public:
    void bind_regions(const std::map<std::string, std::string> &selected) {
        require();
        if (sealed)
            throw std::logic_error("prepared recipe component bindings are immutable");
        if (std::any_of(leased.begin(), leased.end(), [](bool v) { return v; }) ||
            !decode_graphs.empty() || !draft_graphs.empty())
            throw std::logic_error(
                "region composition is immutable after admission or graph capture");
        const auto &available = region_components();
        if (selected != available)
            throw std::invalid_argument("unsupported or incomplete native region composition");
        regions = q::execution::RegionBindings{};
        if (selected_kernels.contains(moe_experts_pin))
            regions.routed = &models::moe::execute_per_token;
        selected_regions = selected;
    }
    void bind_kernels(const std::map<std::string, std::string> &selected) {
        require();
        if (sealed)
            throw std::logic_error("prepared recipe component bindings are immutable");
        if (std::any_of(leased.begin(), leased.end(), [](bool v) { return v; }) ||
            !decode_graphs.empty() || !draft_graphs.empty())
            throw std::logic_error(
                "kernel composition is immutable after admission or graph capture");
        if (!valid_projection_components(selected))
            throw std::invalid_argument("unsupported or incomplete native kernel composition");
        regions.projections = ops::ProjectionKernels{};
        regions.routed = selected.contains(moe_experts_pin)
            ? &models::moe::execute_per_token : &models::moe::execute;
        selected_kernels = selected;
    }
    std::map<std::string, std::string> kernel_bindings() const { return selected_kernels; }
    std::map<std::string, std::string> component_bindings() const { return selected_regions; }
    Impl(const artifact::Reader &reader, int ordinal, int max_context, int max_chunk, int capacity,
         int output_capacity, bool cuda_graphs, bool protected_a8, int mtp_depth,
         bool optimized_head, bool int8_hadamard_kv, bool protect_query,
         const std::map<std::string, std::string>& activation_limits = {},
         std::string_view packed_binding = {},
         const decltype(RecipeOptions::signed_product_operands)& product_operands = {},
         std::string_view signed_product_binding = {},
         std::string_view vocabulary_binding = {},
         bool wide_tiled_verifier = false, bool deferred_replay = false,
         const artifact::DirectSqInputs* direct_sq = nullptr,
         const StartupObserver* startup_observer = nullptr)
        : device(shifter_binding::checked_device(ordinal)), blas(ordinal), context(max_context), chunk(max_chunk),
          slots(capacity), max_outputs(output_capacity), depth(mtp_depth),
          optimized_proposal(optimized_head), graphs(cuda_graphs), protect(protected_a8),
          protect_int8_query(protect_query) {
        if (context < 1 || chunk < 1 || slots < 1 || slots > 8 || max_outputs < 1)
            throw std::invalid_argument("invalid batch capacities");
        if (depth < 0 || depth > 5 ||
            (depth && (chunk < depth + 1 || max_outputs < (depth + 1) * slots)))
            throw std::invalid_argument(
                "MTP requires depth 1..5 and adequate batch/output capacities");
        ops::detail::set_pquant_int8_outlier_protection(protect);
        if (const char* value = std::getenv("SHIFTER_TAIL_DEVICE")) {
            const int tail_ordinal = std::atoi(value);
            const char* first      = std::getenv("SHIFTER_TAIL_FIRST_LAYER");
            if (!first || depth)
                throw std::invalid_argument(
                    "a second device requires SHIFTER_TAIL_FIRST_LAYER and no MTP");
            tail_first_layer = static_cast<std::uint32_t>(std::atoi(first));
            if (tail_ordinal == ordinal) {
                tail_ctx = &device;
            } else {
                tail_device.emplace(tail_ordinal);
                tail_ctx = &*tail_device;
            }
            tail_blas.emplace(tail_ordinal);
            device.bind_to_current_thread();
            graphs = false;
            tail_tables = std::getenv("SHIFTER_TAIL_TABLES") != nullptr;
        }
        // 1. Describe topology and numerical profiles before allocating weights.
        models::LoadOptions features;
        if (depth) {
            features.speculative = SpeculativeBackend::Mtp;
            features.proposal_head =
                optimized_proposal ? ProposalHead::Optimized : ProposalHead::Full;
        }
        for (const auto& [role, _] : product_operands) {
            const auto binding = reader.directory().bindings.find(role);
            if (binding == reader.directory().bindings.end() || binding->second.parts.size() != 1 ||
                !packed_product_layout(reader.geometry(binding->second.parts.front().object).layout))
                throw std::invalid_argument("signed products require a compact native cache for " + role +
                                            "; rebuild it from the original GGUF");
        }
        definition = q::read_definition(reader, features, activation_limits);
        profile = q::execution::describe_model(*definition);
        if (context > int(profile->config.text.max_position_embeddings))
            throw std::invalid_argument("context exceeds model position domain");
        // Describe request state and scratch before selecting device weight placement.
        EngineOptions planning;
        planning.max_context = context;
        planning.prefill_chunk = chunk;
        planning.max_concurrency = slots;
        planning.use_cuda_graph = false;
        planning.context_cache.enabled = false;
        planning.kv_cache =
            int8_hadamard_kv ? KvCacheStorage::Int8HadamardVector : KvCacheStorage::BFloat16;
        if (depth) {
            planning.speculative.backend = SpeculativeBackend::Mtp;
            planning.speculative.draft_tokens = depth;
            planning.speculative.proposal_head = features.proposal_head;
        }
        const int output_rows = std::min(max_outputs,
            std::max(std::min(chunk, context), slots * (depth + 1)));
        // 2. Bind weights to prepared projection/region operands.
        auto weights = q::resolve_load(
            reader, definition, device.device(), {},
            tail_device ? std::optional<Device>(tail_device->device()) : std::nullopt,
            tail_first_layer);
        const auto initial_memory = device_memory_snapshot(device.device());
        const auto limit = runtime::device_budget(initial_memory.available_bytes());
        runtime::StartupMemoryBudget budget(initial_memory, limit,
                                            0, weights.materialization().host_capacity_bytes);
        const auto check_budget = [&](std::size_t bytes, const char* feature) {
            const auto available = budget.allocation_available(device_memory_snapshot(device.device()));
            if (bytes > available)
                throw std::runtime_error(std::string("CUDA memory budget for ") + feature +
                    ": " + std::to_string(bytes) + " bytes required, " +
                    std::to_string(available) + " bytes available");
        };
        check_budget(weights.materialization().device_capacity_bytes,
                     optimized_proposal ? "model weights and indexed MTP head" : "model weights");
        model = q::materialize_model(std::move(weights), device, startup_observer, direct_sq,
                                     tail_device ? &*tail_device : nullptr);
        const StartupObserver no_observer;
        StartupPhaseScope initialization(startup_observer ? *startup_observer : no_observer,
                                         StartupPhase::ProgramInitialize);
        library_plans =
            std::make_unique<ops::library::Owner>(device.device(), std::max(chunk, max_outputs));
        {
            ops::library::Preparation preparation(*library_plans);
            parameters = std::make_unique<q::execution::Parameters>(*model, profile, slots);
        }
        library_plans->finalize();
        const auto &head = parameters->text.output_head;
        const auto output_workspace = ops::linear_workspace_capacity_bytes(
            head.weight, head.policy, 1, output_rows);
        std::shared_ptr<const q::execution::ModelProfile> head_profile = profile;
        if (tail_ctx) {
            const auto total = static_cast<std::uint32_t>(profile->config.text.layer_types.size());
            if (tail_first_layer == 0 || tail_first_layer >= total)
                throw std::invalid_argument("SHIFTER_TAIL_FIRST_LAYER must split the layers");
            head_profile           = slice_profile(*profile, 0, tail_first_layer);
            const auto tail_profile = slice_profile(*profile, tail_first_layer, total);
            tail_attention_offset  = head_profile->config.text.full_attention_layers;
            tail_gdn_offset        = head_profile->config.text.linear_attention_layers;
            CudaDeviceScope scope(tail_ctx->device());
            auto tail_planner = q::detail::make_sequence_planner_impl(tail_profile, *tail_ctx,
                                                                      planning, output_workspace);
            tail_plan          = std::move(tail_planner->minimum);
            tail_image_bytes   = tail_plan->persistent.state_images.images.image_bytes;
            tail_page_bytes    = tail_plan->persistent.decoder.text_kv.pages.page_bytes;
            tail_slot_kv_bytes = ((context + 63) / 64) * tail_page_bytes;
            tail_kv_offset     = align(slots * tail_image_bytes);
            tail_plan->persistent.context_bytes = tail_kv_offset + slots * tail_slot_kv_bytes;
        }
        auto planner = q::detail::make_sequence_planner_impl(head_profile, device, planning, output_workspace);
        plan = std::move(planner->minimum);
        image_bytes = plan->persistent.state_images.images.image_bytes;
        page_bytes = plan->persistent.decoder.text_kv.pages.page_bytes;
        slot_kv_bytes = ((context + 63) / 64) * page_bytes;
        kv_offset = align(slots * image_bytes);
        const size_t mtp_start = kv_offset + slots * slot_kv_bytes;
        const size_t mtp_slot_bytes =
            depth ? ((context + 63) / 64) * plan->persistent.decoder.mtp_kv->pages.page_bytes : 0;
        plan->persistent.context_bytes = mtp_start + slots * mtp_slot_bytes;
        const size_t output_bytes = size_t(max_outputs) *
            (size_t(profile->config.text.vocab_size) + profile->config.text.hidden_size) * 2;
        const auto base_bytes = plan->persistent.bytes + plan->persistent.context_bytes +
                                plan->workspace.capacity + output_bytes;
        check_budget(base_bytes, depth ? "request state, workspace and MTP" : "request state and workspace");
        const auto available = budget.allocation_available(device_memory_snapshot(device.device()));
        available_preparation_bytes = available > base_bytes ? available - base_bytes : 0;
        if (chunk >= kPackedBalancedDenseMinTokens) {
            // One reused projection buffer. Device-resident model weights stay packed.
            const auto& directory = reader.directory();
            std::vector<bool> excluded(directory.objects.size());
            const auto exclude_binding = [&](std::string_view role) {
                const auto binding = directory.bindings.find(role);
                if (binding != directory.bindings.end())
                    for (const auto& part : binding->second.parts) excluded[part.object.index] = true;
            };
            exclude_binding("text/token_embedding");
            if (output_rows < kPackedBalancedDenseMinTokens) exclude_binding("text/output_head");
            for (std::size_t i = 0; i < directory.objects.size(); ++i) {
                if (excluded[i] || !std::holds_alternative<artifact::TensorObject>(directory.objects[i]))
                    continue;
                const auto geometry = reader.geometry({i});
                if (packed_balanced_layout(geometry.layout))
                    packed_balanced_scratch = std::max(packed_balanced_scratch, align(geometry.elements));
            }
            if (packed_balanced_scratch <= available_preparation_bytes) {
                plan->workspace.capacity += packed_balanced_scratch;
                plan->workspace.general_capacity += packed_balanced_scratch;
                available_preparation_bytes -= packed_balanced_scratch;
            } else {
                packed_balanced_scratch = 0;
            }
        }
        packed_tiling_automatic = packed_binding.empty() && product_operands.empty() &&
            std::holds_alternative<q::DenseConfig>(profile->config.text.ffn) &&
            prefer_append_shift_tiles(slots, depth);
        if (product_operands.empty() &&
            (packed_binding == packed_tiling_binding || packed_tiling_automatic)) {
            if (const auto* moe = std::get_if<q::MoeConfig>(&profile->config.text.ffn);
                moe && device.compute_capability() >= 80) {
                const int hidden_rows = profile->config.text.hidden_size;
                const int expert_rows = moe->moe_intermediate_size;
                using ops::detail::moe_cuda::groupwise_int::prepare_expert_tiles;
                for (auto& layer : parameters->text.layers) {
                    auto& bank = std::get<models::moe::Parameters>(layer.ffn).resident;
                    tiled_expert_weights += prepare_expert_tiles(bank.gate_up, bank.count,
                        2 * expert_rows, hidden_rows, device.stream());
                    tiled_expert_weights += prepare_expert_tiles(bank.down, bank.count,
                        hidden_rows, expert_rows, device.stream());
                }
                if (tiled_expert_weights) device.synchronize();
            } else {
                prepare_tiled_dense_weights(false, wide_tiled_verifier);
            }
        }
        if (!product_operands.empty())
            prepare_signed_product_weights(reader, product_operands, signed_product_binding);
        if (vocabulary_binding == vocabulary_transposed_blas && protect &&
            depth > 0 && slots * (depth + 1) == 32 && output_rows >= 32 &&
            ops::allows_a8(head.policy) && head.weight.qtype == QType::PQ_INT8_CHANNEL_BF16 &&
            head.weight.n % 128 == 0 && head.weight.k >= 5120 && head.weight.k % 128 == 0) {
            const auto transpose_bytes = std::size_t(head.weight.n) * head.weight.k;
            const auto required = pquant_vocabulary_workspace_bytes(head.weight.n, head.weight.k);
            const auto extra = required > output_workspace ? align(required - output_workspace) : 0;
            if (transpose_bytes <= available_preparation_bytes &&
                extra <= available_preparation_bytes - transpose_bytes &&
                blas.prepare_vocabulary_transpose(static_cast<const unsigned char*>(head.weight.qdata),
                                                  head.weight.n, head.weight.k, device.stream())) {
                plan->workspace.capacity += extra;
                plan->workspace.general_capacity += extra;
                available_preparation_bytes -= transpose_bytes + extra;
            }
        }
        resources = std::make_unique<q::Resources>(device, plan->persistent, plan->workspace);
        if (tail_ctx) {
            CudaDeviceScope scope(tail_ctx->device());
            tail_resources =
                std::make_unique<q::Resources>(*tail_ctx, tail_plan->persistent, tail_plan->workspace);
            tail_ctx->synchronize();
        }
        if (deferred_replay && device.compute_capability() >= 80 && depth == 3 && slots == 8 &&
            resources->replay_records) {
            const auto& spec = resources->replay_records->spec;
            if (spec.layers == 48 && spec.qk_heads == 16 && spec.value_heads == 48) {
                LayoutBuilder builder;
                const auto layout = plan_gdn_replay_records(builder, spec);
                const auto bytes = builder.finish();
                if (bytes <= available_preparation_bytes) {
                    previous_replay_storage = DeviceBuffer(device.device(), bytes);
                    previous_replay.emplace(previous_replay_storage.span(), layout);
                    available_preparation_bytes -= bytes;
                }
            }
        }
        hidden = int(profile->config.text.hidden_size);
        if (tail_ctx)
            CUDA_CHECK(cudaHostAlloc(&tail_staging, size_t(chunk) * hidden * 2,
                                     cudaHostAllocPortable));
        vocab = int(profile->config.text.vocab_size);
        public_tokens = int(profile->public_tokens);
        logits_buffer = DeviceBuffer(device.device(), size_t(max_outputs) * vocab * 2);
        selected_buffer = DeviceBuffer(device.device(), size_t(max_outputs) * hidden * 2);
        frontiers.assign(slots, 0);
        leased.assign(slots, false);
        std::vector<int64_t> offsets((context + 63) / 64);
        for (int s = 0; s < slots; ++s) {
            for (size_t page = 0; page < offsets.size(); ++page)
                offsets[page] = int64_t(kv_offset + s * slot_kv_bytes + page * page_bytes);
            resources->decoder.text_kv.tables().publish(
                s, 0, offsets, resources->frame.host_storage.span().subspan(0, offsets.size() * 8),
                device.execution_view());
            device.synchronize();
            if (tail_resources) {
                CudaDeviceScope scope(tail_ctx->device());
                std::vector<int64_t> tail_offsets(offsets.size());
                for (size_t page = 0; page < tail_offsets.size(); ++page)
                    tail_offsets[page] = int64_t(tail_kv_offset + s * tail_slot_kv_bytes +
                                                 page * tail_page_bytes);
                tail_resources->decoder.text_kv.tables().publish(
                    s, 0, tail_offsets,
                    tail_resources->frame.host_storage.span().subspan(0, tail_offsets.size() * 8),
                    tail_ctx->execution_view());
                tail_ctx->synchronize();
            }
            if (depth) {
                for (size_t page = 0; page < offsets.size(); ++page)
                    offsets[page] =
                        int64_t(mtp_start + s * mtp_slot_bytes +
                                page * plan->persistent.decoder.mtp_kv->pages.page_bytes);
                resources->decoder.mtp_cache()->tables().publish(
                    s, 0, offsets,
                    resources->frame.host_storage.span().subspan(0, offsets.size() * 8),
                    device.execution_view());
                device.synchronize();
            }
        }
        initialization.complete();
    }
    ~Impl() { close(); }
    int reserve() {
        require();
        for (int s = 0; s < slots; ++s)
            if (!leased[s]) {
                leased[s] = true;
                frontiers[s] = 0;
                resources->state_images.storage().clear(int64_t(s * image_bytes),
                                                        device.execution_view());
                device.synchronize();
                if (tail_resources) {
                    CudaDeviceScope scope(tail_ctx->device());
                    tail_resources->state_images.storage().clear(int64_t(s * tail_image_bytes),
                                                                 tail_ctx->execution_view());
                    tail_ctx->synchronize();
                }
                return s;
            }
        return -1;
    }
    void release(int slot) {
        if (closed)
            throw std::runtime_error("batch program is closed");
        device.bind_to_current_thread();
        if (slot < 0 || slot >= slots || !leased[slot])
            throw std::invalid_argument("invalid state lease");
        if (!quarantined) flush_deferred_replay();
        device.synchronize();
        collect_commit_timing();
        if (transaction != Transaction::Idle) abort(slot);
        leased[slot] = false;
        frontiers[slot] = 0;
    }
    Scores execute(const std::vector<int> &ids, const std::vector<int> &positions, int slot,
                   const std::vector<int> &outputs, bool padded_scores = false,
                   std::uintptr_t device_output = 0) {
        require();
        int count = int(ids.size());
        if (transaction != Transaction::Idle && !verifying)
            throw std::logic_error("a speculative transaction is pending");
        if (slot < 0 || slot >= slots || !leased[slot] || !count || count > chunk ||
            positions.size() != ids.size() || outputs.size() > size_t(max_outputs))
            throw std::invalid_argument("batch outside prepared capacity");
        for (int j = 0; j < count; ++j)
            if (ids[j] < 0 || ids[j] >= public_tokens ||
                positions[j] !=
                    frontiers[slot] + (verifying ? std::min(j, verification_valid - 1) : j) ||
                positions[j] >= context)
                throw std::invalid_argument("invalid token/position/frontier");
        for (int j : outputs)
            if (j < 0 || j >= count)
                throw std::invalid_argument("invalid output row");
        const int score_columns = padded_scores ? vocab : public_tokens;
        Scores result;
        result.rows = device_output ? 0 : outputs.size();
        result.columns = device_output ? 0 : score_columns;
        result.values.resize(result.rows * result.columns);
        std::vector<uint16_t> host(device_output ? 0 : outputs.size() * size_t(vocab));
        if (device_output) {
            cudaPointerAttributes attr{};
            CUDA_CHECK(cudaPointerGetAttributes(&attr, reinterpret_cast<void *>(device_output)));
            if (attr.type != cudaMemoryTypeDevice || attr.device != device.device().index())
                throw std::invalid_argument(
                    "score output must be device storage on the program device");
        }
        double seconds = 0;
        try {
            flush_deferred_replay();
            auto &f = resources->frame;
            auto input = f.input_view(count, 1);
            auto pinned = f.host_input_view(count, 1);
            std::copy(ids.begin(), ids.end(), static_cast<int *>(pinned.ids.data));
            std::copy(positions.begin(), positions.end(),
                      static_cast<int *>(pinned.cache_positions.data));
            auto *rope = static_cast<int *>(pinned.rope_positions.data);
            for (int axis = 0; axis < pinned.rope_positions.ne[1]; ++axis)
                std::copy(positions.begin(), positions.end(), rope + axis * count);
            *f.host_ingress = {};
            f.host_ingress->valid_columns[0] = verifying ? verification_valid : count;
            f.host_ingress->main_table_rows[0] = slot;
            f.host_ingress->backend_table_rows[0] = slot;
            f.host_ingress->history_skip[0] = frontiers[slot] == 0 ? 1 : 0;
            for (int axis = 0; axis < 3; ++axis)
                f.host_ingress->previous_rope[axis * slots] = std::max(0, frontiers[slot] - 1);
            f.host_ingress->state_source_offsets[0] = int64_t(slot * image_bytes);
            f.host_ingress->state_destination_offsets[0] = int64_t(slot * image_bytes);
            for (auto tensors : {std::pair{input.ids, pinned.ids},
                                 std::pair{input.cache_positions, pinned.cache_positions},
                                 std::pair{input.rope_positions, pinned.rope_positions}})
                CUDA_CHECK(cudaMemcpyAsync(tensors.first.data, tensors.second.data,
                                           tensors.first.bytes(), cudaMemcpyHostToDevice,
                                           device.stream()));
            CUDA_CHECK(cudaMemcpyAsync(f.ingress.data, f.host_ingress, sizeof(q::FrameIngress),
                                       cudaMemcpyHostToDevice, device.stream()));
            mirror_ingress(pinned, count, 1, f.host_ingress);
            auto &events = target_events;
            auto start = events.start;
            auto end = events.end;
            CUDA_CHECK(cudaEventRecord(start, device.stream()));
            if (verifying || (count == 1 && outputs == std::vector<int>{0} &&
                              (!depth || frontiers[slot] > 0))) {
                const auto key = std::tuple{slot, count, int(outputs.size()), verifying};
                run_graph(decode_graphs, key, [&] { body(count, slot, outputs); });
            } else
                body(count, slot, outputs);
            CUDA_CHECK(cudaEventRecord(end, device.stream()));
            if (device_output && !outputs.empty())
                CUDA_CHECK(cudaMemcpy2DAsync(
                    reinterpret_cast<void *>(device_output), size_t(score_columns) * 2,
                    logits_buffer.data(), size_t(vocab) * 2, size_t(score_columns) * 2,
                    outputs.size(), cudaMemcpyDeviceToDevice, device.stream()));
            if (!host.empty())
                CUDA_CHECK(cudaMemcpyAsync(host.data(), logits_buffer.data(), host.size() * 2,
                                           cudaMemcpyDeviceToHost, device.stream()));
            device.synchronize();
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, end));
            seconds = ms * .001;
            target_seconds += seconds;
            if (!verifying)
                frontiers[slot] += count;
        } catch (...) {
            quarantined = true;
            throw;
        }
        auto *out = result.values.data();
        if (!device_output)
            for (size_t row = 0; row < outputs.size(); ++row)
                for (int col = 0; col < score_columns; ++col) {
                    uint32_t bits = uint32_t(host[row * vocab + col]) << 16;
                    std::memcpy(out + row * score_columns + col, &bits, 4);
                }
        result.seconds = seconds;
        return result;
    }
    Scores execute_decode_batch(const std::vector<int> &ids, const std::vector<int> &positions,
                                const std::vector<int> &row_slots, std::uintptr_t device_output) {
        return execute_rectangular(ids, positions, row_slots, 1, 1, false, device_output);
    }
    Scores execute_rectangular(const std::vector<int> &ids, const std::vector<int> &positions,
                               const std::vector<int> &row_slots, int width, int valid,
                               bool record, std::uintptr_t device_output, bool resident_proposals = false,
                               std::optional<std::uintptr_t> consumer = std::nullopt) {
        require();
        const int batch = int(row_slots.size());
        if ((!record && (depth || transaction != Transaction::Idle)) || batch < 1 || batch > slots ||
            width < 1 || valid < 1 || valid > width || batch * width > chunk ||
            batch * valid > max_outputs || ids.size() != size_t(batch * width) ||
            positions.size() != ids.size())
            throw std::invalid_argument("decode batch outside prepared capacity");
        std::vector<bool> seen(slots, false);
        for (int row = 0; row < batch; ++row) {
            const int slot = row_slots[row];
            if (slot < 0 || slot >= slots || !leased[slot] || seen[slot])
                throw std::invalid_argument("invalid decode batch slot");
            for (int j = 0; j < width; ++j) {
                const int at = row * width + j;
                if (ids[at] < 0 || ids[at] >= public_tokens || positions[at] >= context ||
                    positions[at] != frontiers[slot] + std::min(j, valid - 1))
                    throw std::invalid_argument("invalid decode batch token/frontier");
            }
            seen[slot] = true;
        }
        if (device_output) {
            cudaPointerAttributes attr{};
            CUDA_CHECK(cudaPointerGetAttributes(&attr, reinterpret_cast<void *>(device_output)));
            if (attr.type != cudaMemoryTypeDevice || attr.device != device.device().index())
                throw std::invalid_argument("score output must belong to the program device");
        }
        Scores result;
        result.rows = device_output ? 0 : batch * valid;
        result.columns = device_output ? 0 : public_tokens;
        result.values.resize(result.rows * result.columns);
        std::vector<uint16_t> host(device_output ? 0 : size_t(batch * valid) * vocab);
        try {
            const bool fold_previous = replay_commit_pending && record && batch == slots &&
                width == 4 && valid == 4;
            if (!fold_previous) flush_deferred_replay();
            auto &f = resources->frame;
            auto input = f.input_view(width, batch);
            auto pinned = f.host_input_view(width, batch);
            std::copy(ids.begin(), ids.end(), static_cast<int *>(pinned.ids.data));
            std::copy(positions.begin(), positions.end(), static_cast<int *>(pinned.cache_positions.data));
            auto *rope = static_cast<int *>(pinned.rope_positions.data);
            // Proposal uploads may still read the original pinned ingress.
            // Target metadata has independent staging, so both uploads can be
            // queued in stream order without a host wait or a write/read race.
            if (resident_proposals && !verification_ingress)
                verification_ingress = std::make_unique<PinnedHostBuffer>(sizeof(q::FrameIngress));
            auto* staged_ingress = resident_proposals
                ? static_cast<q::FrameIngress*>(verification_ingress->data()) : f.host_ingress;
            *staged_ingress = {};
            for (int row = 0; row < batch; ++row) {
                const int slot = row_slots[row];
                for (int axis = 0; axis < 3; ++axis) {
                    for (int j = 0; j < width; ++j)
                        rope[axis * batch * width + row * width + j] = positions[row * width + j];
                    staged_ingress->previous_rope[axis * slots + row] = std::max(0, frontiers[slot] - 1);
                }
                staged_ingress->valid_columns[row] = valid;
                staged_ingress->anchors[row] = ids[row * width];
                staged_ingress->proposal_valid_columns[row] = valid - 1;
                staged_ingress->main_table_rows[row] = slot;
                staged_ingress->backend_table_rows[row] = slot;
                staged_ingress->state_source_offsets[row] = int64_t(slot * image_bytes);
                staged_ingress->state_destination_offsets[row] = int64_t(slot * image_bytes);
            }
            for (auto tensors : {std::pair{input.ids, pinned.ids},
                                 std::pair{input.cache_positions, pinned.cache_positions},
                                 std::pair{input.rope_positions, pinned.rope_positions}})
                if (!resident_proposals || tensors.first.data != input.ids.data)
                    CUDA_CHECK(cudaMemcpyAsync(tensors.first.data, tensors.second.data, tensors.first.bytes(),
                                               cudaMemcpyHostToDevice, device.stream()));
            CUDA_CHECK(cudaMemcpyAsync(f.ingress.data, staged_ingress, sizeof(q::FrameIngress),
                                       cudaMemcpyHostToDevice, device.stream()));
            mirror_ingress(pinned, width, batch, staged_ingress);
            if (resident_proposals) {
                auto drafts = f.mtp->proposals(batch);
                ops::prepare_verify_ids(f.anchors.slice(0, 0, batch), drafts,
                    f.proposal_valid_columns.slice(0, 0, batch), input.ids, device.execution_view());
            }
            std::vector<int> outputs;
            for (int row = 0; row < batch; ++row)
                for (int j = 0; j < valid; ++j) outputs.push_back(row * width + j);
            const auto key = std::tuple{batch, width, valid, record, fold_previous};
            CUDA_CHECK(cudaEventRecord(target_events.start, device.stream()));
            run_graph(batch_graphs, key, [&] {
                if (fold_previous) prepare_deferred_verification();
                body(width, -1, outputs, batch, fold_previous);
            });
            if (fold_previous) {
                replay_commit_pending = false;
                ++fused_replay_rounds;
            }
            CUDA_CHECK(cudaEventRecord(target_events.end, device.stream()));
            if (device_output)
                CUDA_CHECK(cudaMemcpy2DAsync(reinterpret_cast<void *>(device_output), size_t(public_tokens) * 2,
                    logits_buffer.data(), size_t(vocab) * 2, size_t(public_tokens) * 2,
                    batch * valid, cudaMemcpyDeviceToDevice, device.stream()));
            else
                CUDA_CHECK(cudaMemcpyAsync(host.data(), logits_buffer.data(), host.size() * 2,
                                           cudaMemcpyDeviceToHost, device.stream()));
            if (resident_proposals && consumer && device_output) {
                CUDA_CHECK(cudaEventRecord(transfer_events.end, device.stream()));
                CUDA_CHECK(cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(*consumer), transfer_events.end, 0));
                // CPU proposals and draft ingress become reusable before the target finishes.
                CUDA_CHECK(cudaEventSynchronize(transfer_events.start));
                pending_target_timing = true;
            } else {
                device.synchronize();
                float ms = 0;
                CUDA_CHECK(cudaEventElapsedTime(&ms, target_events.start, target_events.end));
                result.seconds = ms * .001;
                target_seconds += result.seconds;
            }
            if (resident_proposals) *f.host_ingress = *staged_ingress;
            if (!record) for (int slot : row_slots) frontiers[slot] += width;
        } catch (...) {
            quarantined = true;
            throw;
        }
        for (size_t row = 0; row < result.rows; ++row)
            for (int col = 0; col < public_tokens; ++col) {
                const uint32_t bits = uint32_t(host[row * vocab + col]) << 16;
                std::memcpy(&result.values[row * public_tokens + col], &bits, sizeof(float));
            }
        return result;
    }
    void configure_activation_controls(const RecipeOptions& options) {
        const auto head = [&](q::execution::LinearParameters& projection) {
            auto& w = projection.weight;
            if (!ops::allows_a8(projection.policy) || w.qtype != QType::PQ_INT8_CHANNEL_BF16 ||
                w.pre_rotation_scales || w.rotation_signs || w.n != 248320 || w.k != 5120)
                return;
            w.head_int8_activations = options.head_int8_activations;
            ++head_activation_bindings;
        };
        head(parameters->text.output_head);
        if (parameters->mtp) head(parameters->mtp->output_head);
        if (parameters->proposal) head(parameters->proposal->head);
        if (parameters->draft) head(parameters->draft->output_head);
        const auto a4 = [&](q::execution::LinearParameters& projection) {
            auto& w = projection.weight;
            if (!ops::allows_a4(projection.policy) || w.pre_rotation_scales || w.k != 5120 ||
                (w.qtype != QType::PQ_INT4_G8_INT2_BF16 && w.qtype != QType::PQ_INT4_G8_INT4_BF16))
                return;
            w.a4_affine = options.a4_affine;
            ++a4_affine_bindings;
            if (!w.a4_offsets) {
                w.a4_outlier_count = options.a4_outlier_count;
                ++a4_outlier_bindings;
            }
        };
        const auto ffn = [&](auto& block) {
            if (auto* dense = std::get_if<q::execution::DenseParameters>(&block)) {
                a4(dense->gate_up);
                a4(dense->down);
            }
        };
        for (auto& layer : parameters->text.layers) {
            std::visit([&](auto& mixer) { a4(mixer.output); }, layer.mixer);
            ffn(layer.ffn);
        }
        if (parameters->mtp) ffn(parameters->mtp->ffn);
    }

    void prepare_signed_product_weights(
            const artifact::Reader& reader,
            const decltype(RecipeOptions::signed_product_operands)& operands,
            std::string_view requested) {
        using namespace ops::detail;
        struct Entry {
            SignedProductSlice slice;
            artifact::ObjectHandle object;
            const void* scales;
            int columns;
            std::size_t logical_bytes;
        };
        std::vector<Entry> entries;
        std::size_t maximum_upload = 0;
        const auto gpu = shifter_binding::device_properties(device.device().index());
        const auto schedule = select_signed_product_schedule(device.compute_capability(), gpu.name, requested);
        if (requested == signed_product_e0m3 && schedule != SignedProductSchedule::E0M3) {
            // An explicit symmetric operand range must not fall through to signed INT4.
            std::clog << "Warning: E0M3 signed products are unavailable on this CUDA build/device; using packed A8\n";
            return;
        }
        const auto has_signed_product_backing = [](const Weight& weight) {
            return packed_product_layout(weight.layout);
        };
        for (const auto& weight : model->weight_data()) {
            auto it = operands.find(weight.name);
            if (it == operands.end()) continue;
            const auto& [object, count, radix, clip] = it->second;
            const auto bound = ops::prepare_linear_weight(
                model->input(models::WeightId{std::size_t(&weight - model->weight_data().data())})).weight;
            if (!supports_signed_products(bound.k) || !has_signed_product_backing(bound))
                continue;
            const auto bytes = std::size_t(bound.n) * bound.k * 9 / 16;
            const bool canonical_g4 = count == 1 && radix == 1;
            if (!(canonical_g4 || (count == 2 && radix == 8) || (count == 3 && (radix == 8 || radix == 16))) ||
                (!canonical_g4 &&
                 signed_product_prepared_panel_bytes(bound.k, count) >= std::size_t(128) * bound.k) ||
                !(clip > 0 && clip <= 1))
                throw std::invalid_argument("invalid signed product preparation for " + weight.name);
            std::vector<std::uint32_t> table(bound.n / 128);
            CUDA_CHECK(cudaMemcpy(table.data(), bound.qhigh, table.size() * 4,
                                  cudaMemcpyDeviceToHost));
            const auto first = table.front() >> 2;
            const bool compact = count == 2 && bound.layout == QuantLayout::PquantChannelM128CompactProductsH512 &&
                                 (table.front() & 3) == 2;
            if (compact && device.compute_capability() / 10 != 8)
                continue;
            if (canonical_g4 && device.compute_capability() < 80)
                throw std::invalid_argument("signed INT4 1P requires SM80 or newer for " + weight.name);
            const bool canonical = canonical_g4 || compact;
            const std::uint32_t tag = canonical_g4 ? 1 : (compact ? 2 : 3);
            const bool from_core = !canonical && object.empty();
            const auto handle = canonical || from_core ? artifact::ObjectHandle{} : reader.find(object);
            if (!canonical && !from_core) maximum_upload = std::max(maximum_upload, bytes);
            auto* base = static_cast<unsigned char*>(const_cast<void*>(bound.qdata));
            const auto& parent = weight.view.parts.front().parent->geometry;
            if (from_core) {
                // These descriptors refer to canonical GGUF panels, so keep
                // the decode view and derive the A4 operands in workspace.
                const unsigned expected = radix == 8 ? 3 : 5;
                for (const auto descriptor : table) {
                    const auto offset = descriptor >> 2;
                    if ((descriptor & 3) != tag || offset + sizeof(std::uint32_t) > parent.code_bytes)
                        throw std::invalid_argument("invalid canonical signed product panel");
                    std::uint32_t mode;
                    CUDA_CHECK(cudaMemcpy(&mode, base + offset, sizeof(mode), cudaMemcpyDeviceToHost));
                    const bool coalesced = radix == 16 && mode == (8u << 16);
                    const auto panel_bytes = coalesced
                        ? align(16 + std::size_t(128) * bound.k * 9 / 16)
                        : extended_channel_panel_bytes(bound.k, expected);
                    if ((!coalesced && mode != (expected << 16)) ||
                        offset + panel_bytes > parent.code_bytes)
                        throw std::invalid_argument("canonical signed product panel differs from its descriptor");
                }
            } else {
                const auto stride = canonical ? std::size_t(128) * bound.k * 10 / 32
                                              : signed_product_panel_bytes(bound.k, count);
                if (first + table.size() * stride > parent.code_bytes)
                    throw std::invalid_argument("signed product span exceeds packed code storage");
                for (std::size_t i = 0; i < table.size(); ++i)
                    if ((table[i] & 3) != tag || (table[i] >> 2) != first + i * stride)
                        throw std::invalid_argument("signed product span is not stored contiguously");
                if (!canonical) {
                    std::uint32_t mode;
                    CUDA_CHECK(cudaMemcpy(&mode, base + first, sizeof(mode), cudaMemcpyDeviceToHost));
                    if (mode != (std::uint32_t(count) << 8 | std::uint32_t(radix)))
                        throw std::invalid_argument("signed product span mode differs from the artifact");
                }
            }
            const SignedProductSlice slice{from_core ? base : base + first, bound.n, count, radix,
                                           clip, bound.qhigh, compact, schedule, from_core};
            entries.push_back({slice, handle, bound.scales, bound.k,
                               signed_product_logical_bytes(bound.n)});
        }
        if (entries.empty()) return;
        std::sort(entries.begin(), entries.end(), [&](const Entry& a, const Entry& b) {
            return signed_product_anchor(a.slice) < signed_product_anchor(b.slice);
        });
        for (std::size_t i = 1; i < entries.size(); ++i) {
            const auto& previous = entries[i - 1];
            if (signed_product_anchor(previous.slice) + previous.logical_bytes
                > signed_product_anchor(entries[i].slice))
                throw std::invalid_argument("overlapping signed product weight ranges");
        }
        // The embedding never consumes product operands, including when it shares
        // storage with the output head.
        const auto& embedding = parameters->text.token_embedding;
        if (has_signed_product_backing(embedding)) {
            const auto begin = signed_product_anchor(embedding);
            const auto end = begin + signed_product_logical_bytes(embedding.n);
            std::erase_if(entries, [&](const Entry& entry) {
                const auto start = signed_product_anchor(entry.slice);
                return start < end && start + entry.logical_bytes > begin;
            });
        }
        // In-place preparation can replace a fused operand only as a complete set.
        // An explicit A8 limit on either half leaves that fused binding in A8.
        const auto preserve_fused_a8 = [&](const Weight& w, int branch_rows) {
            if (!has_signed_product_backing(w)) return;
            const auto begin = signed_product_anchor(w), end = begin + signed_product_logical_bytes(w.n);
            const auto first = std::lower_bound(entries.begin(), entries.end(), begin,
                [&](const Entry& entry, auto point) { return signed_product_anchor(entry.slice) < point; });
            const auto last = std::lower_bound(first, entries.end(), end,
                [&](const Entry& entry, auto point) { return signed_product_anchor(entry.slice) < point; });
            if (first == last) return;
            auto covered = begin;
            bool crosses_branch = false;
            for (auto it = first; it != last; ++it) {
                if (signed_product_anchor(it->slice) != covered) break;
                covered += it->logical_bytes;
                if (branch_rows && covered > begin + signed_product_logical_bytes(branch_rows) &&
                    signed_product_anchor(it->slice) < begin + signed_product_logical_bytes(branch_rows)) {
                    crosses_branch = true;
                    break;
                }
            }
            if (crosses_branch || covered != end) {
                entries.erase(first, last);
                std::clog << "Warning: partial signed operands for a fused projection; using A8\n";
            }
        };
        for (const auto& layer : parameters->text.layers) {
            std::visit([&](const auto& mixer) { preserve_fused_a8(mixer.output.weight, 0); }, layer.mixer);
            if (const auto* dense = std::get_if<q::execution::DenseParameters>(&layer.ffn)) {
                preserve_fused_a8(dense->gate_up.weight, dense->gate_up.weight.n / 2);
                preserve_fused_a8(dense->down.weight, 0);
            }
        }
        if (entries.empty()) return;
        // Account for fused gate/up intermediates and one activation panel before packing.
        const auto max_rows = std::max_element(entries.begin(), entries.end(),
            [](const Entry& a, const Entry& b) { return a.slice.rows < b.slice.rows; })->slice.rows;
        const auto max_columns = std::max_element(entries.begin(), entries.end(),
            [](const Entry& a, const Entry& b) { return a.columns < b.columns; })->columns;
        std::size_t a4_staging = 0, a8_staging = 0;
        for (const auto& entry : entries) {
            a4_staging = std::max(a4_staging, signed_product_stage_bytes(entry.slice, entry.columns));
            if (!signed_product_preserves_base(entry.slice))
                a8_staging = std::max(a8_staging, std::size_t(entry.slice.rows) * entry.columns + 256);
        }
        // The E0M3 pair can stage two derived operands at once. The SM8x
        // paired kernel already reads one compact operand directly.
        if (schedule == SignedProductSchedule::E0M3) a4_staging *= 2;
        const auto a4_extra = std::size_t(chunk) * (8 * max_rows + max_columns + 64) + 1024 + a4_staging;
        const auto a8_extra = 2 * a8_staging;
        const std::size_t extra = align(std::max(a4_extra, a8_extra));
        if (extra + maximum_upload > available_preparation_bytes) {
            std::clog << "Warning: signed product layout exceeds preparation budget; using A8\n";
            return;
        }

        // Attach the immutable routing spans before modifying any packed backing.
        signed_product_slices.reserve(entries.size());
        for (const auto& entry : entries) signed_product_slices.push_back(entry.slice);
        std::vector<bool> bound_slices(entries.size(), false);
        const auto attach = [&](Weight& w) {
            if (!has_signed_product_backing(w)) return;
            const auto first = std::lower_bound(signed_product_slices.begin(), signed_product_slices.end(),
                signed_product_anchor(w), [&](const SignedProductSlice& slice, std::uintptr_t point) {
                    return signed_product_anchor(slice) < point;
                });
            const auto last = std::lower_bound(first, signed_product_slices.end(),
                signed_product_anchor(w) + signed_product_logical_bytes(w.n),
                [&](const SignedProductSlice& slice, std::uintptr_t point) {
                    return signed_product_anchor(slice) < point;
                });
            if (first == last) return;
            for (auto it = first; it != last; ++it)
                if (signed_product_anchor(*it) + signed_product_logical_bytes(it->rows) >
                    signed_product_anchor(w) + signed_product_logical_bytes(w.n))
                    throw std::invalid_argument("signed product operand crosses the bound projection");
            w.signed_products = &*first;
            w.signed_product_count = last - first;
            for (auto it = first; it != last; ++it)
                bound_slices[it - signed_product_slices.begin()] = true;
        };
        for (auto& layer : parameters->text.layers) {
            std::visit([&](auto& mixer) {
                attach(mixer.output.weight);
                if (auto* single = std::get_if<q::execution::LinearParameters>(&mixer.projection))
                    attach(single->weight);
                else {
                    auto& pair = std::get<ops::PairedProjectionWeights>(mixer.projection);
                    attach(pair.first);
                    attach(pair.second);
                }
            }, layer.mixer);
            if (auto* dense = std::get_if<q::execution::DenseParameters>(&layer.ffn)) {
                attach(dense->gate_up.weight);
                attach(dense->down.weight);
            }
        }
        attach(parameters->text.output_head.weight);
        if (std::none_of(bound_slices.begin(), bound_slices.end(), [](bool bound) { return bound; }))
            return;
        DeviceBuffer upload(device.device(), maximum_upload);
        for (std::size_t i = 0; i < entries.size(); ++i) {
            if (!bound_slices[i]) continue;
            const auto& entry = entries[i];
            const auto& slice = entry.slice;
            if (signed_product_preserves_base(slice)) {
                ++prepared_product_slices;
                continue;
            }
            const auto raw = reader.read_object(entry.object);
            if (raw.size() != std::size_t(slice.rows) * entry.columns * 9 / 16)
                throw std::invalid_argument("signed product payload extent differs from its projection");
            CUDA_CHECK(cudaMemcpyAsync(upload.data(), raw.data(), raw.size(),
                                       cudaMemcpyHostToDevice, device.stream()));
            // The adapter already validated exact reconstruction from the source operands.
            pack_signed_products(upload.data(), slice.codes, entry.scales,
                                 slice.rows, entry.columns, slice.products, slice.radix, device.stream());
            device.synchronize();
            ++prepared_product_slices;
        }
        plan->workspace.capacity += extra;
        plan->workspace.general_capacity += extra;
        available_preparation_bytes -= extra;
        std::clog << "Resolved signed product layout for " << prepared_product_slices << " projections\n";
    }

    bool tile_balanced(const Weight& weight, const char* role) const {
        return weight.shi_three_stage_wide ||
            prefer_balanced_tiles(device.compute_capability(), weight.shi_three_rtx5090,
                                  slots, depth, binding_request(selected_kernels, role));
    }

    void prepare_tiled_dense_weights(bool balanced = false, bool wide_verifier = false) {
        std::map<const WeightParent*, std::vector<models::WeightId>> borrowers;
        const auto weights = model->weight_data();
        for (std::size_t i=0; i<weights.size(); ++i)
            for (const auto& part : weights[i].view.parts)
                borrowers[part.parent].push_back({i});
        for (const auto& bank : model->expert_banks()) {
            borrowers[bank.gate_up.parent].push_back({});
            borrowers[bank.down.parent].push_back({});
        }

        std::vector<Weight*> selected;
        std::size_t scratch_bytes=0;
        std::size_t selected_gate_up = 0, selected_down = 0;
        const auto direct_verifier = [&](const Weight& weight) {
            if (!packed_tiling_automatic) return true;
            if (!ops::detail::supports_tiled_projection_output(weight)) return false;
            for (int width = depth + 1; width <= slots * (depth + 1); ++width)
                if (!ops::detail::supports_direct_packed_a1s1_projection(weight, width)) return false;
            return true;
        };
        const auto add = [&](Weight& w, std::initializer_list<models::WeightId> users) {
            using ops::detail::PackedTiling, ops::detail::supports_packed_tiling;
            if (!supports_packed_tiling(w, balanced ? PackedTiling::Balanced : PackedTiling::AppendShift))
                return;
            if (wide_verifier && !balanced &&
                w.qtype != QType::PQ_INT4_G8_A1S1_BF16 &&
                w.qtype != QType::PQ_INT5_G8_A1S1_BF16) return;
            const auto& view=weights[users.begin()->index].view;
            if (view.parts.size()!=1) return;
            const auto* parent=view.parts.front().parent;
            if (!parent || parent->device != device.device() || w.qdata != parent->data ||
                std::uint64_t(w.n)*w.k != parent->geometry.elements) return;
            const auto& actual=borrowers.at(parent);
            if (actual.size()!=users.size() || !std::is_permutation(actual.begin(),actual.end(),
                                                                  users.begin(),users.end())) return;
            if (std::any_of(users.begin(),users.end(),[&](auto id){return weights[id.index].uses.size()!=1;}))
                return;
            if (parent->geometry.code_bytes != parent->geometry.high_offset) return;
            scratch_bytes=std::max(scratch_bytes,std::size_t(parent->geometry.code_bytes +
                                                             parent->geometry.high_bytes));
            selected.push_back(&w);
        };

        const auto& layers=definition->weights().text.layers;
        for (std::size_t i=0; i<layers.size(); ++i) {
            // Mixer outputs can use the same packed layout as dense FFN outputs.
            if (!balanced) std::visit([&](const auto& binding) {
                using Binding = std::decay_t<decltype(binding)>;
                using Prepared = std::conditional_t<std::is_same_v<Binding, q::AttentionWeights>,
                    q::execution::AttentionParameters, q::execution::GdnParameters>;
                auto& mixer = std::get<Prepared>(parameters->text.layers[i].mixer);
                if (auto* pair = std::get_if<ops::PairedProjectionWeights>(&mixer.projection);
                    pair && ops::detail::supports_paired_tiled_verification(
                        pair->first, pair->second, device.compute_capability(), depth + 1)) {
                    add(pair->first, {binding.query, binding.key});
                    if constexpr (std::is_same_v<Binding, q::AttentionWeights>)
                        add(pair->second, {binding.gate, binding.value});
                    else
                        add(pair->second, {binding.value, binding.z});
                }
                auto& output = mixer.output.weight;
                if (ops::detail::supports_tiled_projection_output(output) && direct_verifier(output))
                    add(output, {binding.output});
            }, layers[i].mixer);
            const auto* definition=std::get_if<q::DenseWeights>(&layers[i].ffn);
            auto* prepared=std::get_if<q::execution::DenseParameters>(&parameters->text.layers[i].ffn);
            if (!definition || !prepared) continue;
            auto before = selected.size();
            if (balanced ? tile_balanced(prepared->gate_up.weight, shi4_gate_pin) :
                           direct_verifier(prepared->gate_up.weight))
                add(prepared->gate_up.weight,{definition->gate,definition->up});
            selected_gate_up += selected.size() - before;
            before = selected.size();
            if (balanced ? tile_balanced(prepared->down.weight, shi4_down_pin) :
                           direct_verifier(prepared->down.weight))
                add(prepared->down.weight,{definition->down});
            selected_down += selected.size() - before;
        }
        if (selected.empty()) return;
        // A fallback can restore the two packed operands of a fused pair simultaneously.
        const auto fallback = balanced ? std::size_t{0} : 2 * (scratch_bytes + 256);
        if (scratch_bytes + fallback > available_preparation_bytes) {
            packed_tiling_budget_limited = true;
            return;
        }
        device.bind_to_current_thread();
        DeviceBuffer scratch;
        try {
            scratch = DeviceBuffer(device.device(), scratch_bytes);
        } catch (const DeviceAllocationError&) {
            packed_tiling_budget_limited = true;
            return;
        }
        for (auto* w : selected) {
            if (balanced)
                ops::detail::prepare_balanced_tiled_weight(*w,scratch.data(),scratch.size(),device.stream());
            else
                ops::detail::prepare_a1s1_tiled_weight(*w,scratch.data(),scratch.size(),device.stream());
        }
        device.synchronize();
        tiled_dense_weights += selected.size();
        if (balanced) {
            tiled_shi4_gate_up = selected_gate_up;
            tiled_shi4_down = selected_down;
        } else {
            tiled_append_shift_weights = selected.size();
        }
        if (fallback) {
            plan->workspace.capacity += fallback;
            plan->workspace.general_capacity += fallback;
            available_preparation_bytes -= fallback;
        }
    }
    void configure_shi4(const std::vector<std::vector<float>> &clips, bool three_product = false,
                        const std::vector<std::vector<float>> &three_clips = {}) {
        require();
        if (sealed)
            throw std::logic_error("prepared recipe numerical policy is immutable");
        if (((!clips.empty() || !three_product) && clips.size() != parameters->text.layers.size()) ||
            (!three_clips.empty() && three_clips.size() != parameters->text.layers.size()) ||
            std::any_of(leased.begin(), leased.end(), [](bool x) { return x; }) ||
            !decode_graphs.empty())
            throw std::invalid_argument("SHI4 policy must match every layer before execution");
        for (size_t i = 0; i < clips.size(); ++i) {
            if (clips[i].size() != 3)
                throw std::invalid_argument("SHI4 requires gate/up/down clipping factors");
            const auto *p =
                std::get_if<q::execution::DenseParameters>(&parameters->text.layers[i].ffn);
            if (!p)
                throw std::invalid_argument("SHI4 policy requires dense MLP parameters");
            for (float value : clips[i])
                if (!std::isfinite(value) || value < 0 || value > 1)
                    throw std::invalid_argument("invalid clipping factor");
            if (p->gate_up.weight.qtype == QType::PQ_INT4_G8_INT4_BF16 &&
                std::any_of(clips[i].begin(), clips[i].end(), [](float x) { return x <= 0; }))
                throw std::invalid_argument("missing SHI4 clipping factor");
        }
        if (three_product && clips.empty()) {
            for (const auto &layer : parameters->text.layers) {
                const auto *p = std::get_if<q::execution::DenseParameters>(&layer.ffn);
                if (!p) throw std::invalid_argument("SHI4 policy requires dense MLP parameters");
                for (const auto *w : {&p->gate_up.weight, &p->down.weight})
                    if (w->qtype == QType::PQ_INT4_G8_INT4_BF16 && !w->pre_rotation_scales)
                        throw std::invalid_argument("legacy SHI4 requires clipping companions");
            }
        }
        for (size_t i = 0; i < three_clips.size(); ++i) {
            const auto& factors = three_clips[i];
            const auto& p = std::get<q::execution::DenseParameters>(parameters->text.layers[i].ffn);
            const bool balanced = p.gate_up.weight.pre_rotation_scales && p.down.weight.pre_rotation_scales &&
                p.gate_up.weight.qtype == QType::PQ_INT4_G8_INT4_BF16 &&
                p.down.weight.qtype == QType::PQ_INT4_G8_INT4_BF16;
            if (balanced != !factors.empty() || (!factors.empty() && factors.size() != 6))
                throw std::invalid_argument("static 3P policy must cover every balanced gate/up/down");
            for (const float factor : factors)
                if (!std::isfinite(factor) || factor <= 0 || factor > 1)
                    throw std::invalid_argument("invalid static 3P clipping factor");
        }
        if (!shi_three_buffers.empty())
            throw std::invalid_argument("SHI policy already prepared");
        std::vector<DeviceBuffer> derived;
        std::vector<Weight *> weights;
        if (three_product) {
            device.bind_to_current_thread();
            const auto gpu = shifter_binding::device_properties(device.device().index());
            for (std::size_t i = 0; i < parameters->text.layers.size(); ++i) {
                auto& p = std::get<q::execution::DenseParameters>(parameters->text.layers[i].ffn);
                const auto prepare_projection = [&](q::execution::LinearParameters& projection,
                                                    const char* role, int operation,
                                                    std::size_t& tuned_count) {
                    auto& w = projection.weight;
                    if (w.qtype != QType::PQ_INT4_G8_INT4_BF16) return;
                    const auto requested = binding_request(selected_kernels, role);
                    const bool static_clipping = !three_clips.empty() && !three_clips[i].empty();
                    select_shi4_three_product_layout(w, operation, std::min(chunk, context),
                                                     static_clipping, ops::allows_a4(projection.policy),
                                                     requested, gpu);
                    ++shi4_3p_projections[operation - 1];
                    if (w.pre_rotation_scales && !w.shi_three_rtx5090)
                        derived.push_back(ops::detail::balanced_three_prepare(w, device.stream()));
                    else
                        derived.push_back(ops::detail::shi4_three_prepare(w, device.stream()));
                    tuned_count += w.shi_three_rtx5090;
                    weights.push_back(&w);
                };
                prepare_projection(p.gate_up, shi4_gate_pin, 2, tuned_shi4_gate_up);
                prepare_projection(p.down, shi4_down_pin, 1, tuned_shi4_down);
            }
        }
        for (size_t i = 0; i < clips.size(); ++i) {
            auto &p = std::get<q::execution::DenseParameters>(parameters->text.layers[i].ffn);
            p.gate_up.weight.shi_clipping[0] = clips[i][0];
            p.gate_up.weight.shi_clipping[1] = clips[i][1];
            p.down.weight.shi_clipping[0] = clips[i][2];
        }
        for (size_t i = 0; i < three_clips.size(); ++i) {
            const auto& factors = three_clips[i];
            if (factors.empty()) continue;
            auto& p = std::get<q::execution::DenseParameters>(parameters->text.layers[i].ffn);
            for (int d = 0; d < 2; ++d) {
                p.gate_up.weight.shi_three_base_clip[d] = factors[2*d];
                p.gate_up.weight.shi_three_sum_clip[d] = factors[2*d+1];
            }
            p.down.weight.shi_three_base_clip[0] = factors[4];
            p.down.weight.shi_three_sum_clip[0] = factors[5];
        }
        shi_three_buffers = std::move(derived);
        for (size_t i = 0; i < weights.size(); ++i)
            weights[i]->shi_three_aux = shi_three_buffers[i].data();
        if (std::any_of(weights.begin(), weights.end(), [&](const Weight* w) {
                return tile_balanced(*w, shi4_gate_pin) || tile_balanced(*w, shi4_down_pin);
            })) {
            // The optional packing buffer shares the remaining startup budget
            // with the required 3P operands allocated above.
            for (const auto& aux : shi_three_buffers)
                available_preparation_bytes -= std::min(available_preparation_bytes, aux.size());
            prepare_tiled_dense_weights(true);
        }
        for (auto* weight : weights) {
            if (!weight->shi_three_stage_wide) continue;
            weight->shi_three_stage_wide = weight->layout == kBalancedTiledLayout;
            if (weight->shi_three_stage_wide)
                ++shi4_3p_three_stage_wide[weight->k == 5120 ? 1 : 0];
        }
    }
    std::vector<int> draft(int slot, int pending, int count) {
        require();
        if (!depth || slot < 0 || slot >= slots || !leased[slot] || transaction == Transaction::Verified ||
            (transaction == Transaction::Drafted && std::find(transaction_slots.begin(), transaction_slots.end(), slot) != transaction_slots.end()) ||
            frontiers[slot] < 1 || pending < 0 || pending >= public_tokens || count < 0 ||
            count > depth || frontiers[slot] + count >= context)
            throw std::invalid_argument("invalid MTP proposal transaction");
        std::vector<int> result(count);
        try {
            auto &r = *resources;
            auto &f = r.frame;
            auto &m = *f.mtp;
            *f.host_ingress = {};
            f.host_ingress->anchors[0] = pending;
            f.host_ingress->backend_table_rows[0] = slot;
            // Every proposal position is known before dispatch. Stage the complete
            // ingress once so graph replay requires no per-step metadata copies.
            for (int step = 0; step < std::max(count, 1); ++step) {
                *static_cast<int *>(f.host_step_positions.slice(1, step, 1).data) = frontiers[slot] - 1 + step;
                *static_cast<int *>(f.host_step_valid_columns.slice(1, step, 1).data) = 1;
                std::fill_n(static_cast<int *>(f.host_step_rope_positions.slice(1, step, 1).data),
                            3, frontiers[slot] - 1 + step);
            }
            CUDA_CHECK(cudaMemcpyAsync(f.ingress.data, f.host_ingress, sizeof(q::FrameIngress),
                                       cudaMemcpyHostToDevice, device.stream()));
            auto &timing = draft_events;
            CUDA_CHECK(cudaEventRecord(timing.start, device.stream()));
            for (int step = 0; step < std::max(count, 1); ++step) {
                auto input = m.step_view(step, 1);
                auto ids = step == 0 ? f.anchors.slice(0, 0, 1) : m.step_view(step - 1, 1).ids;
                auto previous =
                    step == 0 ? r.state_images.continuation_hidden(int64_t(slot * image_bytes))
                              : packed(step % 2 ? m.ar_hidden : m.next_hidden, {hidden, 1});
                auto next = packed(step % 2 ? m.next_hidden : m.ar_hidden, {hidden, 1, 1});
                auto operation = [&] {
                    r.work.reset();
                    q::execution::mtp_forward(mtp_view(),
                                              {ids.view({1, 1}), previous.view({hidden, 1, 1}),
                                               input.positions.view({1, 1}), input.rope_positions,
                                               input.valid_columns,
                                               f.backend_table_rows.slice(0, 0, 1), nullptr},
                                              attention_envelope(), next);
                    if (count) {
                        auto proposal_logits = m.proposal_logits.slice(1, 0, 1);
                        q::execution::mtp_propose(mtp_view(), next.view({hidden, 1}), proposal_logits, input.ids);
                    }
                };
                const int key = 16 * slot + 2 * step + int(count > 0);
                run_graph(draft_graphs, key, operation);
            }
            CUDA_CHECK(cudaEventRecord(timing.end, device.stream()));
            std::vector<int> gathered(size_t(slots) * count);
            if (count)
                CUDA_CHECK(cudaMemcpyAsync(gathered.data(), m.drafts.data, gathered.size() * sizeof(int),
                                           cudaMemcpyDeviceToHost, device.stream()));
            device.synchronize();
            for (int step = 0; step < count; ++step) result[step] = gathered[step * slots];
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, timing.start, timing.end));
            draft_seconds += ms * .001;
            if (transaction == Transaction::Idle) {
                transaction_slots.clear();
                transaction_pending.clear();
            }
            transaction_slots.push_back(slot);
            transaction_pending.push_back(true);
            transaction = Transaction::Drafted;
            transaction_slot = transaction_slots.size() == 1 ? slot : -1;
        } catch (...) {
            quarantined = true;
            throw;
        }
        return result;
    }
    std::vector<std::vector<int>> draft_batch(const std::vector<int> &row_slots,
                                              const std::vector<int> &pending, int count, bool resident = false,
                        std::optional<std::uintptr_t> consumer = std::nullopt) {
        require();
        const int batch = int(row_slots.size());
        if (!depth || transaction != Transaction::Idle || batch < 1 || batch > slots ||
            pending.size() != row_slots.size() || count < 0 || count > depth)
            throw std::invalid_argument("invalid MTP batch proposal");
        std::vector<bool> seen(slots, false);
        for (int row = 0; row < batch; ++row) {
            const int slot = row_slots[row];
            if (slot < 0 || slot >= slots || !leased[slot] || seen[slot] ||
                frontiers[slot] < 1 || frontiers[slot] + count >= context ||
                pending[row] < 0 || pending[row] >= public_tokens)
                throw std::invalid_argument("invalid MTP batch slot/token/frontier");
            seen[slot] = true;
        }
        std::vector<std::vector<int>> result(batch, std::vector<int>(count));
        try {
            auto &r = *resources;
            auto &f = r.frame;
            auto &m = *f.mtp;
            *f.host_ingress = {};
            auto base = packed(m.base_conditioning, {hidden, 1, batch});
            for (int row = 0; row < batch; ++row) {
                f.host_ingress->anchors[row] = pending[row];
                f.host_ingress->backend_table_rows[row] = row_slots[row];
                auto from = r.state_images.continuation_hidden(int64_t(row_slots[row] * image_bytes));
                auto to = base.slice(2, row, 1);
                CUDA_CHECK(cudaMemcpyAsync(to.data, from.data, from.bytes(), cudaMemcpyDeviceToDevice, device.stream()));
            }
            for (int step = 0; step < std::max(count, 1); ++step) {
                auto position = f.host_step_positions.slice(1, step, 1);
                auto rope = f.host_step_rope_positions.slice(1, step, 1);
                auto valid = f.host_step_valid_columns.slice(1, step, 1);
                for (int row = 0; row < batch; ++row) {
                    const int at = frontiers[row_slots[row]] - 1 + step;
                    static_cast<int *>(position.data)[row] = at;
                    static_cast<int *>(valid.data)[row] = 1;
                    for (int axis = 0; axis < 3; ++axis) static_cast<int *>(rope.data)[axis * batch + row] = at;
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(f.ingress.data, f.host_ingress, sizeof(q::FrameIngress),
                                       cudaMemcpyHostToDevice, device.stream()));
            CUDA_CHECK(cudaEventRecord(draft_events.start, device.stream()));
            for (int step = 0; step < std::max(count, 1); ++step) {
                auto input = m.step_view(step, batch);
                auto ids = step == 0 ? f.anchors.slice(0, 0, batch) : m.step_view(step - 1, batch).ids;
                auto previous = step == 0 ? base : packed(step % 2 ? m.ar_hidden : m.next_hidden, {hidden, 1, batch});
                auto next = packed(step % 2 ? m.next_hidden : m.ar_hidden, {hidden, 1, batch});
                auto operation = [&] {
                    r.work.reset();
                    q::execution::mtp_forward(mtp_view(),
                        {ids.view({1, batch}), previous, input.positions.view({1, batch}),
                         input.rope_positions, input.valid_columns, f.backend_table_rows.slice(0, 0, batch), nullptr},
                        attention_envelope(), next);
                    if (count) {
                        auto proposal_logits = m.proposal_logits.slice(1, 0, batch);
                        q::execution::mtp_propose(mtp_view(), next.view({hidden, batch}), proposal_logits, input.ids);
                    }
                };
                const auto key = std::tuple{batch, step, count > 0};
                run_graph(batch_draft_graphs, key, operation);
            }
            CUDA_CHECK(cudaEventRecord(draft_events.end, device.stream()));
            if (resident) {
                CUDA_CHECK(cudaMemcpyAsync(f.host_drafts.data, m.drafts.data, size_t(slots) * count * sizeof(int),
                                           cudaMemcpyDeviceToHost, device.stream()));
                CUDA_CHECK(cudaEventRecord(transfer_events.start, device.stream()));
                transaction = Transaction::Drafted;
                transaction_slot = batch == 1 ? row_slots[0] : -1;
                transaction_slots = row_slots;
                transaction_pending.assign(batch, true);
                return result;
            }
            std::vector<int> gathered(size_t(slots) * count);
            if (count)
                CUDA_CHECK(cudaMemcpyAsync(gathered.data(), m.drafts.data, gathered.size() * sizeof(int),
                                           cudaMemcpyDeviceToHost, device.stream()));
            device.synchronize();
            for (int row = 0; row < batch; ++row)
                for (int step = 0; step < count; ++step) result[row][step] = gathered[step * slots + row];
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, draft_events.start, draft_events.end));
            draft_seconds += ms * .001;
            transaction = Transaction::Drafted;
            transaction_slot = batch == 1 ? row_slots[0] : -1;
            transaction_slots = row_slots;
            transaction_pending.assign(batch, true);
        } catch (...) { quarantined = true; throw; }
        return result;
    }
    std::pair<std::vector<std::vector<int>>, Scores> propose_verify_batch(
            const std::vector<int> &row_slots, const std::vector<int> &pending,
            int count, std::uintptr_t device_output, std::optional<std::uintptr_t> consumer) {
        // Tail windows retain the established padding policy and primitive path.
        // Full windows keep drafts resident through target execution.
        require();
        if (device_output) {
            cudaPointerAttributes attr{};
            CUDA_CHECK(cudaPointerGetAttributes(&attr, reinterpret_cast<void*>(device_output)));
            if (attr.type != cudaMemoryTypeDevice || attr.device != device.device().index())
                throw std::invalid_argument("score output must belong to the program device");
        }
        const bool resident = count == depth;
        auto proposals = draft_batch(row_slots, pending, count, resident);
        std::vector<std::vector<int>> ids(row_slots.size());
        for (size_t row = 0; row < row_slots.size(); ++row) {
            ids[row].assign(count + 1, pending[row]);
            if (!resident) std::copy(proposals[row].begin(), proposals[row].end(), ids[row].begin() + 1);
        }
        auto scores = verify_batch(row_slots, ids, device_output, resident, consumer);
        if (resident) {
            const auto* gathered = static_cast<const int*>(resources->frame.host_drafts.data);
            for (size_t row = 0; row < row_slots.size(); ++row)
                for (int step = 0; step < count; ++step) proposals[row][step] = gathered[step * slots + row];
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, draft_events.start, draft_events.end));
            draft_seconds += ms * .001;
        }
        return {std::move(proposals), std::move(scores)};
    }
    Scores verify_batch(const std::vector<int> &row_slots,
                        const std::vector<std::vector<int>> &ids, std::uintptr_t device_output, bool resident = false,
                        std::optional<std::uintptr_t> consumer = std::nullopt) {
        require();
        const int batch = int(row_slots.size());
        const int valid = ids.empty() ? 0 : int(ids[0].size());
        if (transaction != Transaction::Drafted || row_slots != transaction_slots ||
            batch < 1 || ids.size() != row_slots.size() || valid < 1 || valid > depth + 1 ||
            std::any_of(transaction_pending.begin(), transaction_pending.end(), [](bool v) { return !v; }))
            throw std::invalid_argument("invalid MTP batch verification");
        std::vector<int> tokens, positions;
        for (int row = 0; row < batch; ++row) {
            if (ids[row].size() != size_t(valid)) throw std::invalid_argument("MTP batch windows differ");
            for (int j = 0; j < depth + 1; ++j) {
                tokens.push_back(ids[row][std::min(j, valid - 1)]);
                positions.push_back(frontiers[row_slots[row]] + std::min(j, valid - 1));
            }
        }
        verification_valid = valid;
        verification_width = depth + 1;
        verification_batch = batch;
        verifying = true;
        try {
            auto result = execute_rectangular(tokens, positions, row_slots, verification_width,
                                               valid, true, device_output, resident, consumer);
            verifying = false;
            transaction = Transaction::Verified;
            return result;
        } catch (...) { verifying = false; throw; }
    }
    Scores verify(int slot, const std::vector<int> &ids, std::uintptr_t device_output = 0) {
        require();
        if (transaction != Transaction::Drafted || transaction_slots.size() != 1 ||
            slot != transaction_slot || ids.empty() ||
            ids.size() > size_t(depth + 1))
            throw std::invalid_argument("invalid MTP verification transaction");
        verification_valid = int(ids.size());
        verification_width = depth + 1;
        verification_batch = 1;
        std::vector<int> padded = ids;
        padded.resize(verification_width, ids.back());
        std::vector<int> positions(verification_width), outputs(ids.size());
        for (int i = 0; i < verification_width; ++i)
            positions[i] = frontiers[slot] + std::min(i, verification_valid - 1);
        for (size_t i = 0; i < ids.size(); ++i)
            outputs[i] = int(i);
        verifying = true;
        try {
            auto result = execute(padded, positions, slot, outputs, false, device_output);
            verifying = false;
            transaction = Transaction::Verified;
            return result;
        } catch (...) {
            verifying = false;
            throw;
        }
    }
    bool begin_commit() {
        // A prior asynchronous commit owns its pinned metadata until this event.
        collect_commit_timing();
        if (!pending_target_timing) return false;
        CUDA_CHECK(cudaEventSynchronize(target_events.end));
        collect_target_timing();
        if (!commit_ingress)
            commit_ingress = std::make_unique<PinnedHostBuffer>(sizeof(q::FrameIngress));
        return true;
    }

    void upload_commit_ingress(q::FrameIngress* ingress, void* destination, bool overlap) {
        const void* source = ingress;
        if (overlap) {
            // The scheduler can start preparing the next draft as soon as commit returns.
            std::memcpy(commit_ingress->data(), ingress, sizeof(*ingress));
            source = commit_ingress->data();
        }
        CUDA_CHECK(cudaMemcpyAsync(destination, source, sizeof(*ingress),
                                   cudaMemcpyHostToDevice, device.stream()));
    }

    void commit(int slot, int count) {
        require();
        const auto selected = std::find(transaction_slots.begin(), transaction_slots.end(), slot);
        const int row = int(selected - transaction_slots.begin());
        if (transaction != Transaction::Verified || selected == transaction_slots.end() ||
            !transaction_pending[row] || count < 0 || count > verification_valid)
            throw std::invalid_argument("invalid MTP commit prefix");
        try {
            const bool overlap = begin_commit();
            auto &timing = commit_events;
            CUDA_CHECK(cudaEventRecord(timing.start, device.stream()));
            if (count) {
                auto &r = *resources;
                auto &f = r.frame;
                f.host_ingress->valid_columns[row] = count;
                f.host_ingress->history_skip[row] = 1;
                upload_commit_ingress(f.host_ingress, f.ingress.data, overlap);
                auto operation = [&] {
                    std::vector<ops::GdnReplayFoldRow> rows(verification_batch, {0, 0, 0});
                    rows[row] = {int64_t(slot * image_bytes), int64_t(slot * image_bytes), count};
                    r.replay_fold->execute(rows, device.execution_view());
                    if (count > 1) history(verification_width, slot, 1, row, verification_batch);
                    const auto from = f.input_view(verification_width, verification_batch).hidden
                        .slice(2, row, 1).slice(1, count - 1, 1);
                    const auto to = r.state_images.continuation_hidden(int64_t(slot * image_bytes));
                    CUDA_CHECK(cudaMemcpyAsync(to.data, from.data, to.bytes(),
                                               cudaMemcpyDeviceToDevice, device.stream()));
                };
                const auto key = std::tuple{slot, row, verification_batch, count};
                run_graph(commit_graphs, key, operation);
                frontiers[slot] += count;
            }
            CUDA_CHECK(cudaEventRecord(timing.end, device.stream()));
            pending_commit_timing = true;
            if (!overlap) collect_commit_timing();
            transaction_pending[row] = false;
            if (std::none_of(transaction_pending.begin(), transaction_pending.end(), [](bool v) { return v; })) {
                transaction = Transaction::Idle;
                transaction_slot = -1;
                verification_width = 0;
            }
        } catch (...) {
            quarantined = true;
            throw;
        }
    }
    void commit_batch(const std::vector<int> &row_slots, const std::vector<int> &counts) {
        require();
        const int batch = int(row_slots.size());
        if (transaction != Transaction::Verified || row_slots != transaction_slots ||
            counts.size() != row_slots.size() || batch != verification_batch)
            throw std::invalid_argument("invalid MTP batch commit");
        bool repair = false;
        for (int row = 0; row < batch; ++row) {
            if (counts[row] < 0 || counts[row] > verification_valid ||
                (!transaction_pending[row] && counts[row]))
                throw std::invalid_argument("invalid MTP batch prefix");
            repair |= counts[row] > 1;
        }
        try {
            const bool overlap = begin_commit();
            auto &r = *resources;
            auto &f = r.frame;
            auto &m = *f.mtp;
            *f.host_commit = {};
            const bool defer_replay = previous_replay && batch == slots &&
                verification_width == 4 && verification_valid == 4;
            for (int row = 0; row < batch; ++row) {
                f.host_commit->state_destination_offsets[row] = int64_t(row_slots[row] * image_bytes);
                f.host_commit->accepted_columns[row] = counts[row];
                f.host_commit->last_columns[row] = counts[row] - 1;
                f.host_ingress->history_skip[row] = 1;
            }
            CUDA_CHECK(cudaMemcpyAsync(f.commit.data, f.host_commit, sizeof(q::FrameCommit),
                                       cudaMemcpyHostToDevice, device.stream()));
            upload_commit_ingress(f.host_ingress, f.ingress.data, overlap);
            auto operation = [&] {
                const auto cuda = device.execution_view();
                if (!defer_replay)
                    r.replay_fold->execute(f.state_source_offsets.slice(0, 0, batch),
                        f.commit_destination_offsets.slice(0, 0, batch), f.accepted_columns.slice(0, 0, batch), cuda);
                auto main = f.input_view(verification_width, batch);
                if (repair) {
                    auto base = packed(m.base_conditioning, {hidden, batch});
                    const std::array fields{ops::StateGather{
                        r.state_images.continuation_hidden(f.state_source_offsets.slice(0, 0, batch)),
                        f.accepted_columns.slice(0, 0, batch), base}};
                    ops::gather_state_fields(fields, cuda);
                    auto conditioning = packed(m.history_conditioning, {hidden, depth, batch});
                    auto ids = packed(m.history_ids, {depth, batch});
                    auto positions = packed(m.history_positions, {depth, batch});
                    auto rope = packed(m.history_rope_positions, {depth * batch, 3});
                    auto valid = m.history_columns.slice(0, 0, batch);
                    ops::prepare_causal_pairs(
                        {main.hidden, base, main.ids, main.cache_positions,
                         main.rope_positions.view({verification_width, batch, 3}).permute({0, 2, 1, 3}),
                         f.previous_rope.slice(0, 0, batch).permute({1, 0, 2, 3}),
                         f.accepted_columns.slice(0, 0, batch), f.history_skip.slice(0, 0, batch), {}},
                        {conditioning, ids, positions, valid,
                         rope.view({depth, batch, 3}).permute({0, 2, 1, 3})}, cuda);
                    r.work.reset();
                    q::execution::mtp_history(mtp_view(),
                        {ids, conditioning, positions, rope, valid, f.backend_table_rows.slice(0, 0, batch), nullptr},
                        {0, uint32_t(depth)});
                }
                ops::scatter_batch_columns(main.hidden, f.last_columns.slice(0, 0, batch),
                    r.state_images.continuation_hidden(f.commit_destination_offsets.slice(0, 0, batch)), cuda);
            };
            CUDA_CHECK(cudaEventRecord(commit_events.start, device.stream()));
            const auto key = std::tuple{batch, repair, defer_replay};
            run_graph(batch_commit_graphs, key, operation);
            replay_commit_pending = defer_replay;
            CUDA_CHECK(cudaEventRecord(commit_events.end, device.stream()));
            pending_commit_timing = true;
            if (!overlap) collect_commit_timing();
            for (int row = 0; row < batch; ++row) frontiers[row_slots[row]] += counts[row];
            std::fill(transaction_pending.begin(), transaction_pending.end(), false);
            transaction = Transaction::Idle;
            transaction_slot = -1;
            verification_width = 0;
        } catch (...) { quarantined = true; throw; }
    }
    void abort(int slot) {
        if (closed) return;
        device.bind_to_current_thread();
        if (slot < 0 || slot >= slots) throw std::invalid_argument("invalid transaction slot");
        auto found = std::find(transaction_slots.begin(), transaction_slots.end(), slot);
        if (transaction == Transaction::Idle || found == transaction_slots.end()) return;
        device.synchronize();
        collect_target_timing();
        transaction_pending[found - transaction_slots.begin()] = false;
        if (std::none_of(transaction_pending.begin(), transaction_pending.end(), [](bool v) { return v; })) {
            transaction = Transaction::Idle;
            transaction_slot = -1;
            verification_width = 0;
        }
    }
    std::vector<int> positions() const { return frontiers; }
    std::uintptr_t cuda_stream() const { return reinterpret_cast<std::uintptr_t>(device.stream()); }
    int public_vocabulary() const { return public_tokens; }
    std::map<std::string, double> timings() {
        collect_commit_timing();
        std::map<std::string, double> d;
        d["target_seconds"] = target_seconds;
        d["draft_seconds"] = draft_seconds;
        d["commit_seconds"] = commit_seconds;
        return d;
    }
    std::map<std::string, std::size_t> memory() const {
        std::map<std::string, std::size_t> d;
        d["resident_weights_bytes"] = model ? model->storage_stats().device_capacity_bytes : 0;
        d["mapped_proposal_head"] = 0;
        d["registered_host_weight_bytes"] = model ? model->storage_stats().registered_host_bytes : 0;
        d["state_bytes"] = resources ? resources->context.size() : 0;
        d["workspace_bytes"] = resources ? resources->workspace_storage.size() : 0;
        d["packed_balanced_scratch_bytes"] = packed_balanced_scratch;
        d["gdn_fused_replay_storage_bytes"] = previous_replay_storage.size();
        d["gdn_fused_replay_rounds"] = fused_replay_rounds;
        d["persistent_bytes"] = resources
            ? resources->persistent.size() + previous_replay_storage.size() : 0;
        d["output_bytes"] = logits_buffer.size() + selected_buffer.size();
        d["graph_oom_fallbacks"] = graph_oom_fallbacks;
        d["device_compute_capability"] = device.compute_capability();
        d["tiled_dense_weights"] = tiled_dense_weights;
        d["tiled_expert_weights"] = tiled_expert_weights;
        d["tiled_append_shift_weights"] = tiled_append_shift_weights;
        std::set<const WeightParent*> interleaved;
        if (model) {
            for (const auto& weight : model->weight_data())
                for (const auto& part : weight.view.parts)
                    if (part.parent && part.parent->geometry.layout ==
                            QuantLayout::PquantChannelM128CompactProductsH512)
                        interleaved.insert(part.parent);
        }
        d["interleaved_packed_weights"] = interleaved.size();
        d["packed_tiling_budget_limited"] = packed_tiling_budget_limited;
        d["packed_tiling_automatic"] = packed_tiling_automatic;
        d["shi4_3p_gate_up"] = shi4_3p_projections[1];
        d["shi4_3p_down"] = shi4_3p_projections[0];
        d["shi4_3p_three_stage_wide_gate_up"] = shi4_3p_three_stage_wide[1];
        d["shi4_3p_three_stage_wide_down"] = shi4_3p_three_stage_wide[0];
        d["shi4_tiled_gate_up"] = tiled_shi4_gate_up;
        d["shi4_tiled_down"] = tiled_shi4_down;
        d["signed_product_slices"] = prepared_product_slices;
        d["shared_packed_product_slices"] = std::count_if(signed_product_slices.begin(), signed_product_slices.end(),
            [](const SignedProductSlice& slice) { return slice.from_packed_core; });
        d["canonical_g4_product_slices"] = std::count_if(signed_product_slices.begin(), signed_product_slices.end(),
            [](const auto& slice) { return slice.products == 1; });
        d["compact_sq2_product_slices"] = std::count_if(signed_product_slices.begin(), signed_product_slices.end(),
            [](const auto& slice) { return slice.compact_sq2; });
        d["sm8x_cutlass_product_slices"] = std::count_if(signed_product_slices.begin(), signed_product_slices.end(),
            [](const auto& slice) { return slice.schedule == SignedProductSchedule::CutlassSm8x; });
        d["rtx4090_product_slices"] = std::count_if(signed_product_slices.begin(), signed_product_slices.end(),
            [](const auto& slice) { return slice.schedule == SignedProductSchedule::Rtx4090; });
        d["e0m3_one_product_slices"] = std::count_if(signed_product_slices.begin(), signed_product_slices.end(),
            [](const auto& slice) { return slice.products == 1 && slice.schedule == SignedProductSchedule::E0M3; });
        d["head_int8_activations_bindings"] = head_activation_bindings;
        d["a4_outlier_count_bindings"] = a4_outlier_bindings;
        d["a4_affine_bindings"] = a4_affine_bindings;
        size_t derived = 0;
        for (const auto &b : shi_three_buffers)
            derived += b.size();
        d["vocabulary_transpose_bytes"] = blas.vocabulary_transpose_bytes();
        d["derived_projection_bytes"] = derived + blas.vocabulary_transpose_bytes();
        d["shi4_3p_rtx5090_gate_up"] = tuned_shi4_gate_up;
        d["shi4_3p_rtx5090_down"] = tuned_shi4_down;
        d["verifier_a4_min_columns"] = verifier_a4_min_columns;
        d["shi4_verifier_a4_gate_up"] = shi4_verifier_a4_gate_up;
        d["shi4_verifier_a4_down"] = shi4_verifier_a4_down;
        d["library_weights_bytes"] = library_plans ? library_plans->resident_bytes() : 0;
        d["library_workspace_bytes"] = library_plans ? library_plans->workspace_bytes() : 0;
        return d;
    }
    void close() noexcept {
        if (closed)
            return;
        closed = true;
        device.bind_to_current_thread_noexcept();
        cudaStreamSynchronize(device.stream());
        decode_graphs.clear();
        batch_graphs.clear();
        batch_draft_graphs.clear();
        batch_commit_graphs.clear();
        draft_graphs.clear();
        commit_graphs.clear();
        previous_replay.reset();
        previous_replay_storage = DeviceBuffer();
        if (tail_resources) {
            cudaSetDevice(tail_ctx->device().index());
            cudaStreamSynchronize(tail_ctx->stream());
            tail_resources.reset();
            if (tail_staging) cudaFreeHost(tail_staging);
            if (tail_head_staging) cudaFreeHost(tail_head_staging);
            tail_head_staging = nullptr;
            tail_staging = nullptr;
            device.bind_to_current_thread_noexcept();
        }
        resources.reset();
        verification_ingress.reset();
        shi_three_buffers.clear();
        blas.clear_vocabulary_transpose();
        parameters.reset();
        library_plans.reset();
        model.reset();
        logits_buffer = DeviceBuffer();
        selected_buffer = DeviceBuffer();
        profile.reset();
        definition.reset();
    }
};

void validate_recipe_options(const RecipeOptions &options) {
    if (options.protect_int8_query && !options.int8_hadamard_kv)
        throw std::invalid_argument("query protection requires rotated INT8 KV");
    if (options.a4_outlier_count != 0 && options.a4_outlier_count != 8 &&
        options.a4_outlier_count != 16 && options.a4_outlier_count != 32)
        throw std::invalid_argument("A4 outlier count must be 0, 8, 16 or 32");

    if (options.architecture != "qwen3_5" && options.architecture != "qwen3_5_moe")
        throw std::invalid_argument("unsupported Qwen recipe architecture");
    if (options.device < 0 || options.context < 1 || options.chunk < 1 || options.chunk % 128 ||
        options.capacity < 1 || options.capacity > 8 || options.output_capacity < 1)
        throw std::invalid_argument("invalid native recipe capacities");
    if (options.mtp_depth < 0 || options.mtp_depth > 5 ||
        (options.mtp_depth && (options.chunk < options.mtp_depth + 1 ||
                               options.output_capacity < (options.mtp_depth + 1) * options.capacity)))
        throw std::invalid_argument("invalid MTP recipe capacities");
    if (options.shi_execution != "artifact" && options.shi_execution != "three-product-dynamic")
        throw std::invalid_argument("unknown SHI execution profile");
    if ((options.shi_execution == "three-product-dynamic" || !options.three_product_clipping.empty()) &&
        options.architecture != "qwen3_5")
        throw std::invalid_argument(
            "three-product SHI requires dense architecture");
    if (options.verifier_a4_min_columns < 0 ||
        (options.verifier_a4_min_columns > 0 &&
         (!options.mtp_depth || options.verifier_a4_min_columns >
                                    options.capacity * (options.mtp_depth + 1))))
        throw std::invalid_argument("target verification width outside prepared workload");
    const auto &regions = region_components();
    if (options.regions != regions || !valid_projection_components(options.kernels))
        throw std::invalid_argument("unsupported or incomplete recipe component composition");
    for (const auto &layer : options.clipping) {
        if (layer.size() != 3)
            throw std::invalid_argument("SHI clipping requires gate/up/down factors");
        for (float factor : layer)
            if (!std::isfinite(factor) || factor < 0 || factor > 1)
                throw std::invalid_argument("invalid SHI clipping factor");
    }
}

PreparedRecipe::PreparedRecipe(const std::string &path, const RecipeOptions &options,
                               const std::string &proposal_path,
                               const artifact::DirectSqInputs* direct_sq,
                               const StartupObserver* startup_observer) {
    validate_recipe_options(options);
    // Metadata inspection precedes model-sized allocation and validates the
    // selected architecture against the prepared artifact, not its filename.
    artifact::Reader reader(path, proposal_path);
    auto arch = models::resolve_architecture(reader.directory());
    if (arch != (options.architecture == "qwen3_5_moe" ? models::Architecture::Qwen3_5Moe
                                                       : models::Architecture::Qwen3_5))
        throw std::invalid_argument("recipe architecture differs from artifact");
    impl_ = std::make_unique<Impl>(reader, options.device, options.context, options.chunk,
                                   options.capacity, options.output_capacity, options.graphs,
                                   options.protected_a8, options.mtp_depth,
                                   options.optimized_proposal, options.int8_hadamard_kv, options.protect_int8_query,
                                   options.projection_activation_limits,
                                   binding_request(options.kernels, packed_tiling_role),
                                   options.signed_product_operands,
                                   binding_request(options.kernels, signed_product_role),
                                   binding_request(options.kernels, vocabulary_projection_role),
                                   binding_request(options.kernels, sq_verifier_role) == sq_wide_tiled_schedule,
                                   binding_request(options.kernels, gdn_replay_role) == gdn_fused_replay,
                                   direct_sq, startup_observer);
    impl_->bind_regions(options.regions);
    impl_->bind_kernels(options.kernels);
    const bool three = options.shi_execution == "three-product-dynamic" || !options.three_product_clipping.empty();
    if (!options.clipping.empty() || three)
        impl_->configure_shi4(options.clipping, three, options.three_product_clipping);
    impl_->signed_product_a4_prefill = options.signed_product_a4_prefill;
    if (options.verifier_a4_min_columns && !options.three_product_clipping.empty()) {
        for (const auto& layer : impl_->parameters->text.layers) {
            const auto& dense = std::get<q::execution::DenseParameters>(layer.ffn);
            impl_->shi4_verifier_a4_gate_up +=
                ops::supports_static_three_product(dense.gate_up.weight, dense.gate_up.policy, 2);
            impl_->shi4_verifier_a4_down +=
                ops::supports_static_three_product(dense.down.weight, dense.down.policy, 1);
        }
        if (impl_->shi4_verifier_a4_gate_up || impl_->shi4_verifier_a4_down) {
            impl_->static_a4_verifier_regions = impl_->regions;
            impl_->static_a4_verifier_regions.projections = ops::static_shi4_a4_projection_kernels();

        }
    }
    if (impl_->prepared_product_slices || impl_->shi4_verifier_a4_gate_up || impl_->shi4_verifier_a4_down)
        impl_->verifier_a4_min_columns = options.verifier_a4_min_columns;
    impl_->configure_activation_controls(options);
    impl_->sealed = true;
}
PreparedRecipe::PreparedRecipe(const std::string &path, int device, int context, int chunk,
                               int capacity, int outputs, bool graphs, bool protect, int depth,
                               bool optimized)
    : impl_(std::make_unique<Impl>(artifact::Reader(path), device, context, chunk, capacity, outputs, graphs, protect,
                                   depth, optimized, false, false)) {}
PreparedRecipe::~PreparedRecipe() = default;
int PreparedRecipe::reserve() { return impl_->reserve(); }
void PreparedRecipe::release(int slot) { impl_->release(slot); }
Scores PreparedRecipe::execute(const std::vector<int> &ids, const std::vector<int> &pos, int slot,
                               const std::vector<int> &outputs, bool padded,
                               std::uintptr_t device_output) {
    ops::detail::PquantBlasScope numerical(impl_->blas);
    return impl_->execute(ids, pos, slot, outputs, padded, device_output);
}
Scores PreparedRecipe::execute_decode_batch(const std::vector<int> &ids, const std::vector<int> &positions,
                                            const std::vector<int> &slots, std::uintptr_t output) {
    ops::detail::PquantBlasScope numerical(impl_->blas);
    return impl_->execute_decode_batch(ids, positions, slots, output);
}
std::vector<int> PreparedRecipe::draft(int slot, int pending, int count) {
    ops::detail::PquantBlasScope numerical(impl_->blas);
    return impl_->draft(slot, pending, count);
}
std::vector<std::vector<int>> PreparedRecipe::draft_batch(const std::vector<int> &slots,
                                                         const std::vector<int> &pending, int count) {
    ops::detail::PquantBlasScope numerical(impl_->blas);
    return impl_->draft_batch(slots, pending, count);
}
std::pair<std::vector<std::vector<int>>, Scores> PreparedRecipe::propose_verify_batch(
        const std::vector<int> &slots, const std::vector<int> &pending,
        int count, std::uintptr_t output, std::optional<std::uintptr_t> consumer) {
    ops::detail::PquantBlasScope scope(impl_->blas);
    return impl_->propose_verify_batch(slots, pending, count, output, consumer);
}
Scores PreparedRecipe::verify_batch(const std::vector<int> &slots,
                                    const std::vector<std::vector<int>> &ids, std::uintptr_t output) {
    ops::detail::PquantBlasScope numerical(impl_->blas);
    return impl_->verify_batch(slots, ids, output);
}
Scores PreparedRecipe::verify(int slot, const std::vector<int> &ids, std::uintptr_t output) {
    ops::detail::PquantBlasScope numerical(impl_->blas);
    return impl_->verify(slot, ids, output);
}
void PreparedRecipe::commit(int slot, int count) {
    ops::detail::PquantBlasScope numerical(impl_->blas);
    impl_->commit(slot, count);
}
void PreparedRecipe::commit_batch(const std::vector<int> &slots, const std::vector<int> &counts) {
    ops::detail::PquantBlasScope numerical(impl_->blas);
    impl_->commit_batch(slots, counts);
}
void PreparedRecipe::abort(int slot) { impl_->abort(slot); }
void PreparedRecipe::close() noexcept { impl_->close(); }

std::vector<int> PreparedRecipe::positions() const { return impl_->positions(); }
int PreparedRecipe::public_vocabulary() const { return impl_->public_vocabulary(); }
std::uintptr_t PreparedRecipe::cuda_stream() const { return impl_->cuda_stream(); }
std::map<std::string, double> PreparedRecipe::timings() const { return impl_->timings(); }
std::map<std::string, std::size_t> PreparedRecipe::memory() const { return impl_->memory(); }
std::map<std::string, std::string> PreparedRecipe::component_bindings() const {
    return impl_->component_bindings();
}
std::map<std::string, std::string> PreparedRecipe::kernel_bindings() const {
    return impl_->kernel_bindings();
}
void PreparedRecipe::bind_regions(const std::map<std::string, std::string> &value) {
    impl_->bind_regions(value);
}
void PreparedRecipe::bind_kernels(const std::map<std::string, std::string> &value) {
    impl_->bind_kernels(value);
}
void PreparedRecipe::configure_shi4(const std::vector<std::vector<float>> &clips, bool three) {
    impl_->configure_shi4(clips, three);
}
std::vector<std::string> PreparedRecipe::execution_stages() const {
    return {"token_embedding",
            "decoder_blocks: rmsnorm -> attention_or_gdn -> residual -> rmsnorm -> "
            "dense_or_routed_mlp -> residual",
            "final_rmsnorm", "selected_lm_head_rows"};
}
} // namespace shifter::recipes::qwen35
