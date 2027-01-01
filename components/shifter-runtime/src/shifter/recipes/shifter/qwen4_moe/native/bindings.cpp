// SPDX-License-Identifier: Apache-2.0
// What Python sees of the Qwen4 program (CUDA). The common bindings of the backend are in recipes/types/cuda/bindings/cuda.cpp.
#include "shifter/recipes/shared/native/common/region_bindings.h"
#include "shifter/recipes/shared/native/common/resize_bindings.h"
#include "shifter/regions/shifter/qwen4_moe/native/qsa.h"
#include "shifter/weights/native/sq_repack.h"
#include "shifter/recipes/shifter/qwen4_moe/native/program.h"
#include "shifter/recipes/types/cuda/native/core/allocation_budget.h"
#include "shifter/recipes/types/cuda/native/core/serving_memory.h"
#include "shifter/recipes/types/cuda/native/core/memory_plan.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/native/include/shifter_native/types.h"
#include "shifter/recipes/types/cuda/device_compatibility.h"
#include "shifter/recipes/types/cuda/native/core/quant_library.h"
#include "shifter/kernels/cuda/block_drafter/block_drafter.h"
#include "shifter/kernels/cuda/block_drafter/draft_head.h"
#include "shifter/native/host/host_budget_binding.h"
#include "shifter/native/host/prepared_expert_store_binding.h"
#include "shifter/native/host/expert_worker_binding.h"

#include <cstring>
#include <atomic>
#include <chrono>
#include <optional>
#include <stdexcept>
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;

static py::tuple drafted_tuple(shifter_native::models::qwen4_moe::Program::DraftedRound round) {
    py::array_t<std::uint32_t> block({py::ssize_t(1), py::ssize_t(round.block.size())});
    std::copy(round.block.begin(), round.block.end(), block.mutable_data());
    return py::make_tuple(std::move(block), std::move(round.best), std::move(round.drafts), round.rows, round.line, round.aside);
}

void register_qwen4(py::module_ &m) {
    using shifter_native::models::qwen4_moe::DiagnosticSink;
    using shifter_native::models::qwen4_moe::LogLevel;
    py::enum_<LogLevel>(m, "Qwen4LogLevel", py::module_local())
        .value("DEBUG", LogLevel::Debug)
        .value("INFO", LogLevel::Info)
        .value("WARNING", LogLevel::Warning);
    using Qwen4Program = shifter_native::models::qwen4_moe::Program;
    m.def("qwen4_attention_policy", [](const std::string& kv, const std::string& index,
                                        int dim, int heads, int kv_heads, int index_heads, int index_dim) {
        using namespace shifter_native;
        using namespace shifter_native::models::qwen4_moe;
        const auto storage = resolve_qsa_storage(kv, dim, heads, kv_heads);
        const bool protected_index = resolve_protected_qsa_index(index, index_heads, index_dim);
        return py::make_tuple(storage == KvCacheStorage::Int8HadamardVector ? "int8-protected" : "bf16",
                              protected_index ? "int8-protected" : "bf16");
    });
    // Sizes for the Qwen4 recipe's resource declaration; metadata only, no allocation.
    const auto qwen4_inventory = [](const std::string& artifact, const std::vector<int>& owned_layers) {
        const auto module = py::module_::import("shifter.weights.adapters.ggml_qwen4");
        return nlohmann::json::parse(module.attr("native_inventory")(artifact, owned_layers).cast<std::string>());
    };
    m.def("qwen4_resource_sizes", [qwen4_inventory](const std::string& artifact, int context, int chunk, int sequences, int mtp_depth,
                                     const std::string& proposal_head, const std::string& kv_format, bool elastic_workspace,
                                     bool direct_expert_io, int output_rows, const std::vector<int>& owned_layers,
                                     bool external_drafter, int supplied_rows) {
        const auto s = shifter_native::models::qwen4_moe::resource_sizes(qwen4_inventory(artifact, owned_layers), context, chunk, sequences, mtp_depth,
            proposal_head, kv_format, elastic_workspace, direct_expert_io, output_rows, external_drafter, owned_layers, supplied_rows);
        py::dict d;
        d["fixed_host"] = s.fixed_host; d["engram"] = s.engram; d["experts"] = s.experts; d["resident"] = s.resident;
        d["workspace"] = s.workspace; d["file_staging"] = s.file_staging; d["expert_staging"] = s.expert_staging; d["ingress"] = s.ingress;
        d["staging_chunk"] = s.staging_chunk; d["kv_tables"] = s.kv_tables; d["kv_page"] = s.kv_page;
        d["kv_context"] = s.kv_context; d["request_reserve"] = s.request_reserve;
        d["linear_state"] = s.linear_state; d["draft_state"] = s.draft_state;
        d["headroom"] = s.headroom; d["graph_budget"] = s.graph_budget;
        return d;
    }, py::arg("artifact"), py::arg("context"), py::arg("chunk"), py::arg("sequences"), py::arg("mtp_depth"),
       py::arg("proposal_head"), py::arg("kv_format"), py::arg("elastic_workspace"), py::arg("direct_expert_io"), py::arg("output_rows") = 128,
       py::arg("owned_layers") = std::vector<int>{}, py::arg("external_drafter") = false, py::arg("supplied_rows") = 0);
    m.def("qwen4_draft_head_bytes", &shifter_native::ops::DraftHead::required_bytes, py::arg("rows"), py::arg("sequences"));
    py::class_<Qwen4Program::Checkpoint>(m, "Qwen4Checkpoint", py::module_local())
        .def_readonly("position", &Qwen4Program::Checkpoint::position)
        .def_readonly("size_bytes", &Qwen4Program::Checkpoint::size_bytes)
        .def("storage", [](const Qwen4Program::Checkpoint& checkpoint) { return checkpoint.storage; })
        .def("follows", [](const Qwen4Program::Checkpoint& checkpoint, const std::vector<int>& tokens) {
            return checkpoint.tokens && *checkpoint.tokens == tokens;
        });
    using shifter_native::models::qwen4_moe::ExecutionOptions;
    using shifter_native::models::qwen4_moe::PlacementOptions;
    using shifter_native::models::qwen4_moe::Tuning;
    py::class_<ExecutionOptions>(m, "Qwen4ExecutionOptions", py::module_local())
        .def(py::init<>())
        .def_readwrite("context", &ExecutionOptions::context)
        .def_readwrite("chunk", &ExecutionOptions::chunk)
        .def_readwrite("sequences", &ExecutionOptions::sequences)
        .def_readwrite("mtp_depth", &ExecutionOptions::mtp_depth)
        .def_readwrite("graphs", &ExecutionOptions::graphs)
        .def_readwrite("a8_prefill", &ExecutionOptions::a8_prefill)
        .def_readwrite("a8_decode", &ExecutionOptions::a8_decode)
        .def_readwrite("protected_index", &ExecutionOptions::protected_index)
        .def_readwrite("elastic_workspace", &ExecutionOptions::elastic_workspace)
        .def_readwrite("shared_prefix_cache", &ExecutionOptions::shared_prefix_cache)
        .def_readwrite("kv_format", &ExecutionOptions::kv_format)
        .def_readwrite("proposal_head", &ExecutionOptions::proposal_head);
    py::class_<PlacementOptions>(m, "Qwen4PlacementOptions", py::module_local())
        .def(py::init<>())
        .def_readwrite("selected", &PlacementOptions::selected)
        .def_readwrite("direct_experts", &PlacementOptions::direct_experts)
        .def_readwrite("direct_kv", &PlacementOptions::direct_kv)
        .def_readwrite("file_engram", &PlacementOptions::file_engram)
        .def_readwrite("host_engram_required", &PlacementOptions::host_engram_required)
        .def_readwrite("tier_mtp_experts", &PlacementOptions::tier_mtp_experts)
        .def_readwrite("expert_cache_mib", &PlacementOptions::expert_cache_mib)
        .def_readwrite("expert_host_cache_mib", &PlacementOptions::expert_host_cache_mib)
        .def_readwrite("direct_expert_io", &PlacementOptions::direct_expert_io)
        .def_readwrite("expert_prefetch", &PlacementOptions::expert_prefetch)
        .def_readwrite("expert_file_graphs", &PlacementOptions::expert_file_graphs);
    py::class_<Tuning>(m, "Qwen4Tuning", py::module_local())
        .def(py::init<>())
        .def_readwrite("adaptive_depth", &Tuning::adaptive_depth)
        .def_readwrite("depth_costs_ms", &Tuning::depth_costs_ms)
        .def_readwrite("expert_profile", &Tuning::expert_profile)
        .def_readwrite("vram_headroom", &Tuning::vram_headroom)
        .def_readwrite("kv_resident_tokens", &Tuning::kv_resident_tokens)
        .def_readwrite("kv_cache_slots", &Tuning::kv_cache_slots)
        .def_readwrite("capability_ceiling", &Tuning::capability_ceiling)
        .def_readwrite("g4_sliced_columns", &Tuning::g4_sliced_columns)
        .def_readwrite("narrow_moe_columns", &Tuning::narrow_moe_columns)
        .def_readwrite("expert_adapt_rounds", &Tuning::expert_adapt_rounds)
        .def_readwrite("shared_arbitration", &Tuning::shared_arbitration)
        .def_readwrite("external_drafter", &Tuning::external_drafter)
        .def_readwrite("supplied_rows", &Tuning::supplied_rows)
        .def_readwrite("draft_ids", &Tuning::draft_ids)
        .def_readwrite("row_exact", &Tuning::row_exact)
        .def_readwrite("screened_head", &Tuning::screened_head)
        .def_readwrite("multiprocessor_ceiling", &Tuning::multiprocessor_ceiling)
        .def_readwrite("l2_ceiling_bytes", &Tuning::l2_ceiling_bytes)
        .def_readwrite("memory_log", &Tuning::memory_log)
        .def_readwrite("cpu_expert_misses", &Tuning::cpu_expert_misses)
        .def_readwrite("expert_ram_bytes", &Tuning::expert_ram_bytes)
        .def_readwrite("expert_store", &Tuning::expert_store)
        .def_readwrite("expert_team_cores", &Tuning::expert_team_cores)
        .def_readwrite("expert_team_warm", &Tuning::expert_team_warm)
        .def_readwrite("expert_team_active_us", &Tuning::expert_team_active_us)
        .def_readwrite("diagnostics", &Tuning::diagnostics)
        .def_readwrite("flexible_qsa", &Tuning::flexible_qsa)
        .def_readwrite("artifact_identity", &Tuning::artifact_identity)
        .def_readwrite("replay_expert_budget", &Tuning::replay_expert_budget)
        .def_readwrite("workspace_output_rows", &Tuning::workspace_output_rows)
        .def_readwrite("verify_moe_a16", &Tuning::verify_moe_a16)
        .def_readwrite("verify_hc_a16", &Tuning::verify_hc_a16)
        .def_readwrite("partial_expert_store", &Tuning::partial_expert_store)
        .def_readwrite("owned_layers", &Tuning::owned_layers);

    const auto check_capability_ceiling = [](int ceiling) {
        if (ceiling && (SHIFTER_NATIVE_HAS_TMA || SHIFTER_NATIVE_HAS_E0M3 ||
                        SHIFTER_NATIVE_HAS_PROGRAMMATIC_DEPENDENT_LAUNCH))
            throw std::invalid_argument("capability ceiling requires a portable CUDA build");
    };
    py::class_<Qwen4Program, std::shared_ptr<Qwen4Program>>(m, "Qwen4Program", py::module_local())
        .def(py::init([check_capability_ceiling,qwen4_inventory](const std::string& artifact, int device,
                    const ExecutionOptions& execution, const PlacementOptions& placement, const Tuning& tuning,
                    std::shared_ptr<shifter_native::AllocationBudget> budget) {
            check_capability_ceiling(tuning.capability_ceiling);
            const auto inventory = qwen4_inventory(artifact, tuning.owned_layers);
            py::gil_scoped_release release;
            return std::make_shared<Qwen4Program>(artifact, inventory, device, execution, placement, tuning, std::move(budget));
        }), py::arg("artifact"), py::arg("device"), py::arg("execution"), py::arg("placement"),
             py::arg("tuning"), py::arg("budget"))
        .def(py::init([check_capability_ceiling,qwen4_inventory](const std::string& artifact, int device, int context, int chunk, bool graphs, bool prefill_a8, bool decode_a8, bool protected_kv, std::optional<bool> protected_index, int mtp_depth, const std::string& proposal_head, int sequences, const std::string& expert_placement, const std::string& kv_placement, bool file_engram, int expert_cache_mib, bool tier_mtp_experts, bool elastic_workspace, bool shared_prefix_cache,
                         int expert_host_cache_mib, bool direct_expert_io, bool expert_prefetch, bool expert_file_graphs,
                         const std::map<std::string, std::string>& placements, bool host_engram_required,
                         bool adaptive_depth, std::vector<double> depth_costs_ms, const std::string& expert_profile, std::size_t vram_headroom,
                         std::size_t kv_reserve, int kv_cache_slots, int kv_resident_tokens, int expert_adapt_rounds,
                         std::shared_ptr<shifter_native::AllocationBudget> budget,
                         int capability_ceiling, int g4_sliced_columns, int narrow_moe_columns, bool memory_log, DiagnosticSink diagnostics, const std::string& kv_format, bool flexible_qsa, const std::string& artifact_identity) {
            shifter_native::models::qwen4_moe::Tuning tuning{adaptive_depth, std::move(depth_costs_ms), expert_profile, vram_headroom,
                kv_reserve, kv_cache_slots, kv_resident_tokens, expert_adapt_rounds,
                capability_ceiling, g4_sliced_columns, narrow_moe_columns, memory_log, std::move(diagnostics), flexible_qsa, artifact_identity, std::nullopt};
            check_capability_ceiling(capability_ceiling);
            const std::string storage = kv_format.empty() ? (protected_kv ? "int8-protected" : "bf16") : kv_format;
            const auto native_storage = shifter_native::kv_cache_storage_from_option(
                storage == "int8-protected" ? "int8-hadamard" : storage);
            const ExecutionOptions execution{context, chunk, sequences, mtp_depth, graphs, prefill_a8, decode_a8,
                protected_index.value_or(native_storage == shifter_native::KvCacheStorage::Int8HadamardVector),
                elastic_workspace, shared_prefix_cache, storage, proposal_head};
            const PlacementOptions placement{placements, expert_placement, kv_placement, file_engram,
                host_engram_required, tier_mtp_experts, expert_cache_mib, expert_host_cache_mib,
                direct_expert_io, expert_prefetch, expert_file_graphs};
            const auto inventory = qwen4_inventory(artifact, tuning.owned_layers);
            py::gil_scoped_release release;
            return std::make_shared<Qwen4Program>(artifact, inventory, device, execution, placement, tuning, std::move(budget));
        }), py::arg("artifact"), py::arg("device"), py::arg("context"), py::arg("chunk"), py::arg("graphs") = false,
             py::arg("prefill_a8") = false, py::arg("decode_a8") = false, py::arg("protected_kv") = false, py::arg("protected_index") = py::none(), py::arg("mtp_depth") = 0, py::arg("proposal_head") = "auto",
             py::arg("sequences") = 1, py::arg("expert_placement") = "", py::arg("kv_placement") = "", py::arg("file_engram") = false, py::arg("expert_cache_mib") = 0, py::arg("tier_mtp_experts") = false, py::arg("elastic_workspace") = false, py::arg("shared_prefix_cache") = false,
             py::arg("expert_host_cache_mib") = 0, py::arg("direct_expert_io") = false,
             py::arg("expert_prefetch") = false, py::arg("expert_file_graphs") = false,
             py::arg("placements") = std::map<std::string, std::string>{}, py::arg("host_engram_required") = false,
             py::arg("adaptive_depth") = true, py::arg("depth_costs_ms") = std::vector<double>{}, py::arg("expert_profile") = "",
             py::arg("vram_headroom") = 0, py::arg("kv_reserve") = 0, py::arg("kv_cache_slots") = 0, py::arg("kv_resident_tokens") = 0,
             py::arg("expert_adapt_rounds") = 512,
             py::arg("budget") = std::shared_ptr<shifter_native::AllocationBudget>{},
             py::arg("capability_ceiling") = 0, py::arg("g4_sliced_columns") = 32,
             py::arg("narrow_moe_columns") = 8, py::arg("memory_log") = false,
             py::arg("diagnostics") = DiagnosticSink{}, py::arg("kv_format") = "", py::arg("flexible_qsa") = false,
             py::arg("artifact_identity") = "")
        .def("close", &Qwen4Program::close, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("sequences", &Qwen4Program::sequences)
        .def("work_mark", &Qwen4Program::work_mark)
        .def_property_readonly("supports_batched_mtp", &Qwen4Program::supports_batched_mtp)
        .def_property_readonly("kv_pages", &Qwen4Program::kv_pages)
        .def_property_readonly("free_kv_pages", &Qwen4Program::free_kv_pages)
        .def("slot_kv_pages", &Qwen4Program::slot_kv_pages)
        .def_property_readonly("experts_tiered", &Qwen4Program::experts_tiered)
        .def("make_room", &Qwen4Program::make_room, py::arg("bytes"), py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("experts_file_backed", &Qwen4Program::experts_file_backed)
        .def_property_readonly("kv_streamed", &Qwen4Program::kv_streamed)
        .def_property_readonly("engram_file_backed", &Qwen4Program::engram_file_backed)
        .def("kv_pages_needed", &Qwen4Program::kv_pages_needed)
        .def("index_bytes_needed", &Qwen4Program::index_bytes_needed)
        .def_property_readonly("index_budget_bytes", &Qwen4Program::index_budget_bytes)
        .def("index_shortfall", &Qwen4Program::index_shortfall)
        .def_property_readonly("prefill_chunk_hint", &Qwen4Program::prefill_chunk_hint)
        .def("checkpoint_bytes", &Qwen4Program::checkpoint_bytes)
        .def("snapshot", &Qwen4Program::snapshot, py::call_guard<py::gil_scoped_release>())
        .def("restore", &Qwen4Program::restore, py::call_guard<py::gil_scoped_release>())
        .def("frontier_of", &Qwen4Program::frontier_of)
        .def("release", &Qwen4Program::release, py::call_guard<py::gil_scoped_release>())
        .def("set_media", [](Qwen4Program& program, int slot, const py::array_t<std::int32_t, py::array::c_style>& positions,
                             const std::vector<std::pair<int, py::array_t<std::uint16_t, py::array::c_style>>>& spans) {
            std::vector<std::pair<int, std::vector<std::uint16_t>>> rows;
            for (const auto& [start, values] : spans) rows.emplace_back(start, std::vector(values.data(), values.data() + values.size()));
            program.set_media(slot, std::vector<int>(positions.data(), positions.data() + positions.size()), std::move(rows));
        }, py::arg("slot"), py::arg("positions").noconvert(), py::arg("spans"))
        .def_property_readonly("proposal_rows", &Qwen4Program::proposal_rows)
        .def("_probe_draft_head", [](Qwen4Program& program, py::array_t<std::uint16_t, py::array::c_style | py::array::forcecast> hidden, const std::vector<int>& slots,
                                     const std::vector<std::vector<int>>& histories) {
            return program.probe_draft_head({hidden.data(), std::size_t(hidden.size())}, slots, histories);
        })
        .def("binding_record", &Qwen4Program::binding_record, py::call_guard<py::gil_scoped_release>())
        .def("kernel_paths", &Qwen4Program::kernel_paths)
        .def_property_readonly("layer_count", &Qwen4Program::layer_count)
        .def("kernel_runs", &Qwen4Program::kernel_runs)
        .def("kernel_passes", &Qwen4Program::kernel_passes)
        .def("observed_bindings", &Qwen4Program::observed_bindings)
        .def("_place_token_inputs", &Qwen4Program::place_token_inputs, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("resident_mtp_rows", &Qwen4Program::resident_mtp_rows)
        .def("weight_traffic", [](const Qwen4Program& program) {
            const auto traffic = program.weight_traffic();
            py::dict components;
            for (const auto& [name, bytes] : traffic.components) components[py::str(name)] = bytes;
            return py::make_tuple(components, traffic.expert_bytes, traffic.mtp_expert_bytes, traffic.experts, traffic.paths);
        })
        .def("expert_stats", [](Qwen4Program& program, bool reset) {
            auto stats = program.expert_stats(reset);
            return py::make_tuple(std::move(stats.counts), stats.resident_share, stats.device_bytes);
        }, py::arg("reset") = false)
        .def("draft", [](Qwen4Program& program,int slot,int pending,int count) {
            program.select(slot);
            return program.draft(pending,count);
        }, py::call_guard<py::gil_scoped_release>())
        .def("verify", [](Qwen4Program& program,int slot,const std::vector<int>& ids) {
            std::vector<float> scores;
            { py::gil_scoped_release release; program.select(slot); scores=program.verify(ids); }
            py::array_t<float> result({py::ssize_t(ids.size()),py::ssize_t(program.vocabulary())});
            std::memcpy(result.mutable_data(),scores.data(),scores.size()*sizeof(float));
            return py::make_tuple(std::move(result),0);
        })
        .def_property_readonly("cuda_stream", &Qwen4Program::cuda_stream)
        .def("verify", [](Qwen4Program& program, int slot, const std::vector<int>& ids, std::uintptr_t scores) {
            program.select(slot);
            program.verify_device(ids, reinterpret_cast<void*>(scores));
        }, py::call_guard<py::gil_scoped_release>())
        .def("draft_verify", [](Qwen4Program& program, int slot, int pending, int count, std::uintptr_t scores) {
            program.select(slot);
            return program.draft_verify(pending, count, reinterpret_cast<void*>(scores));
        }, py::call_guard<py::gil_scoped_release>())
        .def("enqueue_prefill", [](Qwen4Program& program, const std::vector<int>& ids, int start, int slot) {
            py::gil_scoped_release release;
            program.select(slot);
            program.enqueue_prefill(ids, start);
        }, py::arg("ids"), py::arg("start"), py::arg("slot") = 0)
        .def("execute_device", [](Qwen4Program& program, const std::vector<int>& ids, int start,
                                  const std::vector<int>& outputs, std::uintptr_t scores, int slot) {
            program.select(slot);
            program.execute_device(ids,start,outputs,reinterpret_cast<void*>(scores));
        }, py::arg("ids"), py::arg("start"), py::arg("outputs"), py::arg("scores"), py::arg("slot") = 0,
           py::call_guard<py::gil_scoped_release>())
        .def("draft_batch", [](Qwen4Program& program, const std::vector<int>& slots,
                               const std::vector<int>& pending, int count) {
            return program.draft_batch(slots, pending, count);
        }, py::call_guard<py::gil_scoped_release>())
        .def("adopt_proposals", [](Qwen4Program& program, const std::vector<int>& slots,
                                   const std::vector<int>& ids, int width) {
            program.adopt_proposals(slots, ids, width);
        }, py::call_guard<py::gil_scoped_release>())
        .def("verify_batch", [](Qwen4Program& program, const std::vector<int>& slots,
                                const std::vector<std::vector<int>>& ids, std::uintptr_t scores, const std::vector<std::uint32_t>& trees) {
            if (ids.empty()) throw std::invalid_argument("empty Qwen4 verification batch");
            const auto width = ids.front().size();
            std::vector<int> flat;
            for (const auto& row : ids) {
                if (row.size() != width) throw std::invalid_argument("Qwen4 verification windows differ");
                flat.insert(flat.end(), row.begin(), row.end());
            }
            program.verify_batch(slots, flat, int(width), reinterpret_cast<void*>(scores), trees);
        }, py::arg("slots"), py::arg("ids"), py::arg("scores"), py::arg("trees") = std::vector<std::uint32_t>{}, py::call_guard<py::gil_scoped_release>())
        // The best id of every row of `ids` (flat, `width` a slot). With `drafter` its next block is queued behind the
        // window; `next_rows` (the window after this one) is of no use to this program.
        .def("verify_greedy", [](Qwen4Program& program, const std::vector<int>& slots, const std::vector<int>& ids, int width,
                                 shifter_native::ops::BlockDrafter* drafter, int first, int, const std::vector<std::uint32_t>& trees) {
            return program.verify_greedy(slots, ids, width, drafter, first, trees);
        }, py::arg("slots"), py::arg("ids"), py::arg("width"), py::arg("drafter") = nullptr, py::arg("first") = 0,
           py::arg("next_rows") = 0, py::arg("trees") = std::vector<std::uint32_t>{}, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("takes_trees", &Qwen4Program::takes_trees)
        .def("tree_refusal", &Qwen4Program::tree_refusal)
        .def("tree_side_depth", &Qwen4Program::tree_side_depth, py::arg("start"), py::arg("rows"), py::arg("longest"))
        // (the drafter's block as `take` gives it, the best ids, the drafts they belong to, the rows verified, those of the likeliest path, the accepted rows beside it): Program::verify_drafted.
        .def("verify_drafted", [](Qwen4Program& program, int slot, int pending, shifter_native::ops::BlockDrafter& drafter, int sequence,
                                  const std::vector<double>& row_worth, double trust, const std::optional<py::array>& tail, int tree, float temperature, int first) {
            using shifter_native::ops::BlockDrafter;
            if (tail && tail->nbytes() != BlockDrafter::kTail * 4) throw std::invalid_argument("invalid proposal tail");
            const auto* rows = tail ? static_cast<const std::int32_t*>(tail->data()) : nullptr;
            Qwen4Program::DraftedRound round;
            {
                py::gil_scoped_release release;
                round = program.verify_drafted(slot, pending, drafter, sequence, row_worth, trust, rows, tree, temperature, first);
            }
            return drafted_tuple(std::move(round));
        }, py::arg("slot"), py::arg("pending"), py::arg("drafter"), py::arg("sequence"), py::arg("row_worth"), py::arg("trust"),
           py::arg("tail") = py::none(), py::arg("tree") = 0, py::arg("temperature") = 1, py::arg("first") = 0)
        .def("begin_drafted", [](Qwen4Program& program, int slot, int pending, std::shared_ptr<shifter_native::ops::BlockDrafter> drafter, int sequence,
                                 std::vector<double> row_worth, double trust, const std::optional<py::array>& tail, int tree, float temperature, int first) {
            std::vector<std::int32_t> rows;
            if (tail) {
                if (tail->nbytes() != shifter_native::ops::BlockDrafter::kTail * 4) throw std::invalid_argument("invalid proposal tail");
                const auto* data = static_cast<const std::int32_t*>(tail->data());
                rows.assign(data, data + shifter_native::ops::BlockDrafter::kTail);
            }
            py::gil_scoped_release release;
            program.begin_drafted(slot, pending, std::move(drafter), sequence, std::move(row_worth), trust, std::move(rows), tree, temperature, first);
        }, py::arg("slot"), py::arg("pending"), py::arg("drafter"), py::arg("sequence"), py::arg("row_worth"), py::arg("trust"),
           py::arg("tail") = py::none(), py::arg("tree") = 0, py::arg("temperature") = 1, py::arg("first") = 0)
        .def("abandon_drafted", &Qwen4Program::abandon_drafted, py::call_guard<py::gil_scoped_release>())
        .def("finish_drafted", [](Qwen4Program& program) {
            Qwen4Program::DraftedRound round;
            {
                py::gil_scoped_release release;
                round = program.finish_drafted();
            }
            return drafted_tuple(std::move(round));
        })
        .def("verify_stage_batch", [](Qwen4Program& program, const std::vector<int>& slots, const std::vector<int>& ids,
                                      int width, int first, int last, const std::vector<std::uint32_t>& trees) {
            program.verify_stage_batch(slots, ids, width, first, last, trees);
        }, py::arg("slots"), py::arg("ids"), py::arg("width"), py::arg("first"), py::arg("last"), py::arg("trees") = std::vector<std::uint32_t>{},
           py::call_guard<py::gil_scoped_release>())
        .def("execute_stage_batch", [](Qwen4Program& program, const std::vector<int>& slots, const std::vector<int>& tokens,
                                       int first, int last) {
            program.execute_stage_batch(slots, tokens, first, last);
        }, py::arg("slots"), py::arg("tokens"), py::arg("first"), py::arg("last"), py::call_guard<py::gil_scoped_release>())
        .def("commit_batch", [](Qwen4Program& program, const std::vector<int>& slots, const std::vector<int>& counts,
                                const std::vector<std::optional<std::vector<int>>>& paths) {
            std::vector<std::uint32_t> words;           // paths: the rows that stay, from row 0 on, or None
            for (std::size_t b = 0; b < paths.size(); ++b) {
                words.push_back(0);
                if (!paths[b]) continue;
                if (paths[b]->size() > shifter::window_tree::kRows || b >= counts.size() || int(paths[b]->size()) != counts[b])
                    throw std::invalid_argument("a commit path has one row a token");
                for (std::size_t d = 0; d < paths[b]->size(); ++d) words[b] |= std::uint32_t((*paths[b])[d] & 15) << (4 * d);
            }
            program.commit_batch(slots, counts, words);
        }, py::arg("slots"), py::arg("counts"), py::arg("paths") = std::vector<std::optional<std::vector<int>>>{}, py::call_guard<py::gil_scoped_release>())
        .def("propose_verify_batch", [](Qwen4Program& program, const std::vector<int>& slots,
                                        const std::vector<int>& pending, int count, std::uintptr_t scores,
                                        std::optional<std::uintptr_t> consumer) {
            // Scores are produced on the program stream, which is also the score pool's consumer stream.
            if (consumer && *consumer != program.cuda_stream())
                throw std::invalid_argument("Qwen4 scores are consumed on the program stream");
            std::vector<std::vector<int>> drafts;
            {
                py::gil_scoped_release release;
                drafts = program.propose_verify_batch(slots, pending, count, reinterpret_cast<void*>(scores));
            }
            return py::make_tuple(std::move(drafts), py::none());
        }, py::arg("slots"), py::arg("pending"), py::arg("count"), py::arg("device_output") = 0,
           py::arg("consumer_stream") = std::nullopt)
        .def("execute_decode_batch", [](Qwen4Program& program, const std::vector<int>& slots,
                                        const std::vector<int>& tokens, std::uintptr_t scores) {
            program.execute_decode_batch(slots, tokens, reinterpret_cast<void*>(scores));
        }, py::arg("slots"), py::arg("tokens"), py::arg("scores"), py::call_guard<py::gil_scoped_release>())
        .def("execute_decode_batch_argmax", [](Qwen4Program& program, const std::vector<int>& slots,
                                               const std::vector<int>& tokens) {
            return program.execute_decode_batch_argmax(slots, tokens);
        }, py::arg("slots"), py::arg("tokens"), py::call_guard<py::gil_scoped_release>())
        .def("prepare_external_verifier", &Qwen4Program::prepare_external_verifier, py::arg("width"),
             py::arg("consistent") = false, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("supports_block_drafter", &Qwen4Program::supports_block_drafter)
        // Its block drafter masks the block as the checkpoint was trained, unless dev_overrides.dflash2_causal says otherwise.
        .def_property_readonly("drafter_causal_default", [](const Qwen4Program&) { return true; })
        .def("create_block_drafter", [](Qwen4Program& program, const py::array_t<std::uint8_t, py::array::c_style>& weights,
                                        const std::map<std::string, std::int64_t>& at, const std::vector<std::int32_t>& ids, bool recorded,
                                        std::shared_ptr<shifter_native::AllocationBudget> budget) {
            using namespace shifter_native::ops;
            const auto matrix = [&](const std::string& name) {
                const auto part = [&](const char* suffix) { const auto found = at.find(name + suffix); return found == at.end() ? -1 : found->second; };
                return DraftMatrix{at.at(name), part("_scale"), part("_states"), part("_signs")};
            };
            BlockDrafterSetup setup{};
            setup.weights = {reinterpret_cast<const std::byte*>(weights.data()), std::size_t(weights.size())};
            setup.ids = ids;
            setup.fc = matrix("fc"); setup.context_kv = matrix("context_kv"); setup.gate = matrix("gate");
            setup.hidden_norm = at.at("hidden_norm"); setup.final_norm = at.at("final_norm"); setup.mask_row = at.at("mask_row");
            setup.predecessor = at.at("predecessor"); setup.successor = at.at("successor");
            if (const auto found = at.find("option.causal"); found != at.end()) setup.causal = found->second != 0;
            if (const auto found = at.find("option.table"); found != at.end()) setup.table = found->second != 0;
            for (int i = 0; i < 5; ++i) {
                const auto layer = std::to_string(i) + ".";
                const auto get = [&](const char* name) { return at.at(layer + name); };
                setup.layers[i] = {get("input_norm"), get("post_norm"), get("q_norm"), get("k_norm"), get("attention_base"), get("mlp_base"),
                                   matrix(layer + "attention_dyn"), matrix(layer + "mlp_dyn"), matrix(layer + "qkv"), matrix(layer + "out"),
                                   matrix(layer + "gate_up"), matrix(layer + "down")};
            }
            py::gil_scoped_release release;
            try {
                return program.create_block_drafter(setup, recorded, std::move(budget));
            } catch (const shifter_native::DeviceAllocationError& error) {
                throw shifter_native::runtime::CapacityError(error.what(), error.requested_bytes());     // the recipe tries its next placement
            }
        }, py::arg("weights"), py::arg("offsets"), py::arg("ids"), py::arg("recorded"), py::arg("budget") = nullptr, py::keep_alive<0, 1>())
        .def("record_features", &Qwen4Program::record_features, py::arg("layers"), py::arg("on_card") = false, py::call_guard<py::gil_scoped_release>())
        .def("verify_external", [](Qwen4Program& program, const std::vector<int>& tokens) {
            return program.verify_external(tokens);
        }, py::arg("tokens"), py::call_guard<py::gil_scoped_release>())
        .def("score_external", [](Qwen4Program& program, const std::vector<int>& ids) {
            std::vector<float> scores;
            {
                py::gil_scoped_release release;
                scores = program.score_external(ids);
            }
            py::array_t<float> result({py::ssize_t(ids.size()), py::ssize_t(program.vocabulary())});
            std::memcpy(result.mutable_data(), scores.data(), scores.size() * sizeof(float));
            return result;
        }, py::arg("tokens"))
        .def("commit", [](Qwen4Program& program,int slot,int count) {
            program.select(slot);
            program.commit(count);
        },py::call_guard<py::gil_scoped_release>())
        .def("abort", [](Qwen4Program& program,int slot) {
            program.select(slot);
            program.abort();
        },py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("frontier",&Qwen4Program::frontier)
        .def("_expert_replay_counters", &Qwen4Program::replay_counters)
        .def("_prefill_traffic", &Qwen4Program::prefill_traffic)
        .def("_configure_expert_residency", &Qwen4Program::configure_expert_residency, py::arg("lag"), py::arg("hysteresis"),
             py::arg("budget_bytes"), py::arg("heat_keep"), py::arg("seed_tokens"), py::arg("max_slots") = 0,
             py::arg("exchange") = true)
        .def("_set_residency_log", &Qwen4Program::set_residency_log, py::arg("path"))
        .def("_set_selection_log", &Qwen4Program::set_selection_log, py::arg("path"))
        .def("_residency_counters", &Qwen4Program::residency_counters)
        .def("_allocate_stage_rows", [](Qwen4Program& program, std::size_t bytes, bool huge_pages) {
            return shifter_native::experts::export_host_expert_rows(program.allocate_stage_rows(bytes, huge_pages));
        }, py::arg("bytes"), py::arg("huge_pages") = false)
        .def("_stage_row_view", [](Qwen4Program&, py::object capsule) {
            auto rows = shifter_native::experts::bind_host_expert_rows(capsule);
            if (!rows || rows->bytes % 2) throw std::invalid_argument("invalid pinned BF16 rows");
            return py::array_t<std::uint16_t>(static_cast<py::ssize_t>(rows->bytes / 2),
                                              static_cast<std::uint16_t*>(rows->data), capsule);
        })
        .def("_prime_prefill_stage", &Qwen4Program::prime_prefill_stage, py::call_guard<py::gil_scoped_release>())
        .def("_set_stage_prefill_prediction", &Qwen4Program::set_stage_prefill_prediction)
        .def("_set_stage_rows", [](Qwen4Program& program, py::object rows) {
            program.set_stage_rows(rows.is_none() ? nullptr : shifter_native::experts::bind_host_expert_rows(rows));
        }, py::arg("rows"))
        .def("execute_staged", [](Qwen4Program& program, const std::vector<int>& ids, int start,
                                  const std::vector<int>& outputs, int first, int last, std::ptrdiff_t in_offset,
                                  std::ptrdiff_t out_offset, int slot) {
            std::vector<float> scores;
            {
                py::gil_scoped_release release;
                program.select(slot);
                scores = program.execute_staged(ids, start, outputs, first, last, in_offset, out_offset);
            }
            const auto rows = py::ssize_t(outputs.size()), columns = py::ssize_t(program.vocabulary());
            if (scores.empty()) return py::array_t<float>({rows, columns});
            if (scores.size() != size_t(rows)*size_t(columns)) throw std::runtime_error("invalid logit count");
            auto storage = std::make_unique<std::vector<float>>(std::move(scores));
            auto* data = storage->data();
            py::capsule owner(storage.get(), [](void* ptr) { delete static_cast<std::vector<float>*>(ptr); });
            storage.release();
            return py::array_t<float>({rows, columns}, {py::ssize_t(sizeof(float))*columns, py::ssize_t(sizeof(float))}, data, owner);
        }, py::arg("ids"), py::arg("start"), py::arg("outputs"), py::arg("first"), py::arg("last"), py::arg("in_offset"),
           py::arg("out_offset"), py::arg("slot") = 0)
        .def("_set_layer_split", &Qwen4Program::set_layer_split)
        .def("_wait_for_layer_stage", &Qwen4Program::wait_for_layer_stage, py::call_guard<py::gil_scoped_release>())
        .def("_prepare_partial_layer", &Qwen4Program::prepare_partial_layer, py::call_guard<py::gil_scoped_release>())
        .def("_kv_cache_counters", &Qwen4Program::kv_cache_counters, py::call_guard<py::gil_scoped_release>())
        .def("_partial_layer_statistics", &Qwen4Program::partial_layer_statistics, py::call_guard<py::gil_scoped_release>())
        .def("_set_compact_layer_decode", &Qwen4Program::set_compact_layer_decode,
             py::arg("enabled"), py::arg("retain_wide") = false)
        .def("_set_head_export", &Qwen4Program::set_head_export, py::arg("enabled"), py::arg("first") = 0, py::arg("stop") = 0)
        .def("_take_head_best", &Qwen4Program::take_head_best, py::call_guard<py::gil_scoped_release>())
        .def("_head_input", [](const Qwen4Program& program) {
            const auto row = program.head_input();
            return py::array_t<std::uint16_t>(py::ssize_t(row.size()), row.data());
        })
        .def("_head_winner", [](Qwen4Program& program, py::array_t<std::uint16_t, py::array::c_style> input, int first, int stop) {
            const std::span<const std::uint16_t> row(input.data(), std::size_t(input.size()));
            py::gil_scoped_release release;
            return program.head_winner(row, first, stop);
        }, py::arg("input"), py::arg("first"), py::arg("stop"))
        .def("_project_head", [](Qwen4Program& program, py::array_t<std::uint16_t, py::array::c_style> input, int first, int stop) {
            std::vector<float> scores;
            {
                const std::span<const std::uint16_t> row(input.data(), std::size_t(input.size()));
                py::gil_scoped_release release;
                scores = program.project_head(row, first, stop);
            }
            return py::array_t<float>(py::ssize_t(scores.size()), scores.data());
        }, py::arg("input"), py::arg("first"), py::arg("stop"))
        .def("_set_layer_split_input", [](Qwen4Program& program, py::array_t<std::uint16_t, py::array::c_style> residual) {
            program.set_layer_split_input(residual.data(), std::size_t(residual.size()));
        })
        .def("_begin_expert_replay", [](Qwen4Program& program, bool cpu, bool async_mode, bool retain, int policy, unsigned budget,
                unsigned window, bool mapped, long long cpu_us_per_route, long long stage_us_per_expert, long long cpu_lanes,
                long long overlap_us, bool split, bool notify, bool graph, bool warp) {
            // The calibrated assignment record (recipes/types/host/calibration.py); all zero means none.
            shifter_native::assignment::Calibration cost;
            cost.cpu_us_per_route = cpu_us_per_route;
            cost.stage_us_per_expert = stage_us_per_expert;
            cost.cpu_lanes = cpu_lanes;
            cost.overlap_us = overlap_us;
            program.begin_expert_replay(cpu, async_mode, retain, policy, budget, window, mapped, cost, split, notify, graph, warp);
        }, py::arg("cpu"), py::arg("async_mode") = false, py::arg("retain") = true,
            py::arg("policy") = 0, py::arg("budget") = 4194304, py::arg("window") = 16, py::arg("mapped") = false,
            py::arg("cpu_us_per_route") = 0, py::arg("stage_us_per_expert") = 0, py::arg("cpu_lanes") = 1, py::arg("overlap_us") = 0,
            py::arg("split") = false, py::arg("notify") = false, py::arg("graph") = false, py::arg("warp") = false,
            py::call_guard<py::gil_scoped_release>())
        .def("_set_miss_timing", &Qwen4Program::set_miss_timing, py::arg("path"))
        .def("reset", [](Qwen4Program& program, int slot) {
            program.select(slot);
            program.reset();
        }, py::arg("slot") = 0, py::call_guard<py::gil_scoped_release>())
        .def("execute_argmax", [](Qwen4Program& program, const std::vector<int>& ids, int start, int output, int slot) {
            program.select(slot);
            return program.execute_argmax(ids, start, output);
        }, py::arg("ids"), py::arg("start"), py::arg("output"), py::arg("slot") = 0,
           py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("vocabulary", &Qwen4Program::vocabulary)
        .def_property_readonly("host_weight_bytes", &Qwen4Program::host_weight_bytes)
        .def_property_readonly("_allocation_budget", &Qwen4Program::allocation_budget)
        .def_property_readonly("cache_target_bytes", &Qwen4Program::cache_target_bytes)
        .def_property_readonly("cache_bytes", &Qwen4Program::cache_bytes)
        .def_property_readonly("history_cache_bytes", &Qwen4Program::history_cache_bytes)
        .def("sample_cache_regions", [](Qwen4Program& program, int tokens) {
            Qwen4Program::CacheRegions sample;
            { py::gil_scoped_release release; sample = program.sample_cache_regions(tokens); }
            const auto region = [](const Qwen4Program::CacheRegion& r) {
                py::dict d;
                d["current"] = r.current; d["minimum"] = r.minimum; d["wanted"] = r.wanted;
                d["missed"] = r.missed; d["hit"] = r.hit;
                return d;
            };
            py::dict d;
            d["experts"] = region(sample.experts); d["history"] = region(sample.history);
            d["free"] = sample.free; d["headroom"] = sample.headroom;
            return d;
        }, py::arg("tokens"))
        .def("settle_cache_regions", &Qwen4Program::settle_cache_regions, py::arg("after_prompt"), py::call_guard<py::gil_scoped_release>())
        .def("resize_expert_tier", &Qwen4Program::resize_expert_tier, py::arg("bytes"), py::call_guard<py::gil_scoped_release>())
        .def("resize_history_cache", &Qwen4Program::resize_history_cache, py::arg("bytes"), py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("managed_host_bytes", &Qwen4Program::managed_host_bytes)
        .def_property_readonly("recurrent_state_bytes", &Qwen4Program::recurrent_state_bytes)
        .def_property_readonly("device_weight_bytes", &Qwen4Program::device_weight_bytes)
        .def_property_readonly("screened_head_state", [](const Qwen4Program& p) {
            const auto& s = p.screened_head_state();
            py::dict d;
            d["setting"] = s.setting;
            d["bits"] = s.bits;
            d["verifies"] = s.verifies;
            d["whole"] = s.whole;
            d["on_card"] = s.on_card;
            d["experts_on_card"] = s.experts_on_card;
            d["kernel"] = s.kernel;
            d["needed"] = s.needed;
            d["room"] = s.room;
            d["bytes"] = s.bytes;
            return d;
        })
        .def("execute", [](Qwen4Program& program, const std::vector<int>& ids, int start,
                           const std::vector<int>& outputs, int slot) {
            std::vector<float> scores;
            {
                py::gil_scoped_release release;
                program.select(slot);
                scores = program.execute(ids, start, outputs);
            }
            const auto rows = py::ssize_t(outputs.size()), columns = py::ssize_t(program.vocabulary());
            if (scores.empty()) return py::array_t<float>({rows, columns});
            if (scores.size() != size_t(rows)*size_t(columns)) throw std::runtime_error("invalid logit count");
            auto storage = std::make_unique<std::vector<float>>(std::move(scores));
            auto* data = storage->data();
            py::capsule owner(storage.get(), [](void* ptr) { delete static_cast<std::vector<float>*>(ptr); });
            storage.release();
            return py::array_t<float>({rows, columns}, {py::ssize_t(sizeof(float))*columns, py::ssize_t(sizeof(float))}, data, owner);
        }, py::arg("ids"), py::arg("start"), py::arg("outputs"), py::arg("slot") = 0);
}
