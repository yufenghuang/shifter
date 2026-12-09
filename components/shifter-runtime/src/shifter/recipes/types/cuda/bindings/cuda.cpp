#include "shifter/regions/shifter/qwen4_moe/native/qsa.h"
// SPDX-License-Identifier: Apache-2.0
// Thin Python integration for the independently compiled native recipe.
#include "shifter/recipes/shifter/qwen3_5/cuda.h"
#include "shifter/weights/native/sq_repack.h"
#include "shifter/recipes/shifter/qwen4_moe/native/program.h"
#include "shifter/recipes/types/cuda/native/core/allocation_budget.h"
#include "shifter/recipes/types/cuda/native/core/serving_memory.h"
#include "shifter/recipes/types/cuda/native/core/memory_plan.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/native/include/shifter_native/types.h"
#include "shifter/recipes/types/cuda/device_compatibility.h"
#include "shifter/recipes/types/cuda/native/core/quant_library.h"
#include <cstring>
#include <optional>
#include <stdexcept>
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
using shifter::recipes::qwen35::PreparedRecipe;
using shifter::recipes::qwen35::RecipeOptions;
using shifter::recipes::qwen35::Scores;

static py::tuple python_scores(Scores result) {
    py::array_t<float> values({py::ssize_t(result.rows), py::ssize_t(result.columns)});
    if (!result.values.empty())
        std::memcpy(values.mutable_data(), result.values.data(),
                    result.values.size() * sizeof(float));
    return py::make_tuple(std::move(values), result.seconds);
}
void register_sampling(py::module_ &);
PYBIND11_MODULE(_cuda, m) {
    m.def(
        "device_capabilities",
        [](int ordinal) {
            auto p = shifter_binding::device_properties(ordinal);
            py::dict d;
            d["device"] = ordinal;
            d["name"] = p.name;
            d["architecture"] = "sm_" + std::to_string(p.major) + std::to_string(p.minor);
            d["compiled_architecture"] = SHIFTER_NATIVE_COMPILED_ARCHITECTURE;
            d["compatible"] = shifter_binding::compatible(p);
            d["portable_dispatch"] = !(SHIFTER_NATIVE_HAS_TMA || SHIFTER_NATIVE_HAS_E0M3 ||
                                        SHIFTER_NATIVE_HAS_PROGRAMMATIC_DEPENDENT_LAUNCH);
            return d;
        },
        py::arg("device") = 0);
    m.def("initialize_quant_library", &shifter_native::quant_library::initialize);
    // The engine enters serving mode before preparing recipes; development switches are then ignored.
    // Engine-owned memory budgets: one host ledger per process, one budget per served profile.
    py::class_<shifter_native::SharedHostBudget, std::shared_ptr<shifter_native::SharedHostBudget>>(m, "HostLedger")
        .def(py::init(&shifter_native::runtime::make_host_ledger), py::arg("limit"))
        .def_property_readonly("limit", [](const shifter_native::SharedHostBudget& b) { return b.limit; })
        .def_property_readonly("used", [](const shifter_native::SharedHostBudget& b) { return b.used.load(); });
    py::class_<shifter_native::SharedDeviceBudget, std::shared_ptr<shifter_native::SharedDeviceBudget>>(m, "DeviceLedger")
        .def(py::init(&shifter_native::runtime::make_device_ledger), py::arg("device"), py::arg("ceiling"))
        .def_property_readonly("device", [](const shifter_native::SharedDeviceBudget& b) { return b.device; })
        .def_property_readonly("ceiling", [](const shifter_native::SharedDeviceBudget& b) { return b.ceiling; });
    using Budget = shifter_native::AllocationBudget;
    py::class_<Budget, std::shared_ptr<Budget>>(m, "MemoryBudget")
        .def(py::init(&shifter_native::runtime::make_budget), py::arg("device_limit"), py::arg("host_limit"),
             py::arg("host_offload"), py::arg("file_offload"), py::arg("device_ledger"), py::arg("host_ledger"))
        // The engine lowers a limit only to at least the instance's usage (release before grant).
        .def_property("device_limit", [](const Budget& b) { return b.device_limit.load(); },
                      [](Budget& b, std::size_t bytes) { b.device_limit = bytes; b.device_target = bytes; })
        .def_property_readonly("device_target", [](const Budget& b) { return b.device_target.load(); })
        .def_property_readonly("host_limit", [](const Budget& b) { return b.host_limit.load(); })
        .def_property_readonly("host_target", [](const Budget& b) { return b.host_target.load(); })
        .def_readonly("host_offload", &Budget::host_offload)
        .def_readonly("file_offload", &Budget::file_offload)
        .def_property_readonly("device_used", [](const Budget& b) { return b.device_used.load(); })
        .def_property_readonly("host_used", [](const Budget& b) { return b.host_used.load(); })
        .def_property_readonly("overhead", [](const Budget& b) { return b.overhead.load(); })
        .def("usage", [](const Budget& b) {
            py::dict d;
            d["device"] = b.device_used.load(); d["host"] = b.host_used.load(); d["overhead"] = b.overhead.load();
            return d;
        })
        .def("device_available", [](const std::shared_ptr<Budget>& b) {
            shifter_native::CudaDeviceScope scope(shifter_native::Device::cuda(b->shared_device ? b->shared_device->device : 0));
            shifter_native::AllocationBudgetScope allocation(b);
            return shifter_native::device_available();
        })
        .def("host_available", [](const std::shared_ptr<Budget>& b) {
            shifter_native::AllocationBudgetScope allocation(b);
            return shifter_native::host_available();
        })
        .def("begin_preparation", [](Budget& b) { shifter_native::begin_preparation(b); })
        .def("end_preparation", [](Budget& b) { shifter_native::end_preparation(b); });
    m.def("device_memory", [](int device) {
        const auto s = shifter_native::device_memory_snapshot(shifter_native::Device::cuda(device));
        py::dict d;
        d["free"] = s.cuda_free_bytes; d["total"] = s.total_bytes;
        d["system_available"] = s.system_available_bytes; d["system_total"] = s.system_total_bytes;
        d["shared_physical_memory"] = s.shared_physical_memory;
        return d;
    }, py::arg("device"));
    using shifter_native::models::qwen4_moe::DiagnosticSink;
    using shifter_native::models::qwen4_moe::LogLevel;
    py::enum_<LogLevel>(m, "Qwen4LogLevel")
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
    const auto qwen4_inventory = [](const std::string& artifact) {
        const auto module = py::module_::import("shifter.weights.adapters.ggml_qwen4");
        return nlohmann::json::parse(module.attr("native_inventory")(artifact).cast<std::string>());
    };
    m.def("qwen4_resource_sizes", [qwen4_inventory](const std::string& artifact, int context, int chunk, int sequences, int mtp_depth,
                                     const std::string& proposal_head, const std::string& kv_format, bool elastic_workspace,
                                     bool direct_expert_io, int output_rows) {
        const auto s = shifter_native::models::qwen4_moe::resource_sizes(qwen4_inventory(artifact), context, chunk, sequences, mtp_depth,
            proposal_head, kv_format, elastic_workspace, direct_expert_io, output_rows);
        py::dict d;
        d["fixed_host"] = s.fixed_host; d["engram"] = s.engram; d["experts"] = s.experts; d["resident"] = s.resident;
        d["workspace"] = s.workspace; d["file_staging"] = s.file_staging; d["ingress"] = s.ingress;
        d["staging_chunk"] = s.staging_chunk; d["kv_tables"] = s.kv_tables; d["kv_page"] = s.kv_page;
        d["kv_context"] = s.kv_context; d["request_reserve"] = s.request_reserve;
        return d;
    }, py::arg("artifact"), py::arg("context"), py::arg("chunk"), py::arg("sequences"), py::arg("mtp_depth"),
       py::arg("proposal_head"), py::arg("kv_format"), py::arg("elastic_workspace"), py::arg("direct_expert_io"), py::arg("output_rows") = 128);
    py::class_<Qwen4Program::Checkpoint>(m, "Qwen4Checkpoint")
        .def_readonly("position", &Qwen4Program::Checkpoint::position)
        .def_readonly("size_bytes", &Qwen4Program::Checkpoint::size_bytes);
    using shifter_native::models::qwen4_moe::ExecutionOptions;
    using shifter_native::models::qwen4_moe::PlacementOptions;
    using shifter_native::models::qwen4_moe::Tuning;
    py::class_<ExecutionOptions>(m, "Qwen4ExecutionOptions")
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
    py::class_<PlacementOptions>(m, "Qwen4PlacementOptions")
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
    py::class_<Tuning>(m, "Qwen4Tuning")
        .def(py::init<>())
        .def_readwrite("adaptive_depth", &Tuning::adaptive_depth)
        .def_readwrite("depth_costs_ms", &Tuning::depth_costs_ms)
        .def_readwrite("expert_profile", &Tuning::expert_profile)
        .def_readwrite("vram_headroom", &Tuning::vram_headroom)
        .def_readwrite("capability_ceiling", &Tuning::capability_ceiling)
        .def_readwrite("g4_sliced_columns", &Tuning::g4_sliced_columns)
        .def_readwrite("narrow_moe_columns", &Tuning::narrow_moe_columns)
        .def_readwrite("expert_adapt_rounds", &Tuning::expert_adapt_rounds)
        .def_readwrite("memory_log", &Tuning::memory_log)
        .def_readwrite("diagnostics", &Tuning::diagnostics)
        .def_readwrite("flexible_qsa", &Tuning::flexible_qsa)
        .def_readwrite("artifact_identity", &Tuning::artifact_identity)
        .def_readwrite("replay_expert_budget", &Tuning::replay_expert_budget)
        .def_readwrite("workspace_output_rows", &Tuning::workspace_output_rows);

    const auto check_capability_ceiling = [](int ceiling) {
        if (ceiling && (SHIFTER_NATIVE_HAS_TMA || SHIFTER_NATIVE_HAS_E0M3 ||
                        SHIFTER_NATIVE_HAS_PROGRAMMATIC_DEPENDENT_LAUNCH))
            throw std::invalid_argument("capability ceiling requires a portable CUDA build");
    };
    py::class_<Qwen4Program>(m, "Qwen4Program")
        .def(py::init([check_capability_ceiling,qwen4_inventory](const std::string& artifact, int device,
                    const ExecutionOptions& execution, const PlacementOptions& placement, const Tuning& tuning,
                    std::shared_ptr<shifter_native::AllocationBudget> budget) {
            check_capability_ceiling(tuning.capability_ceiling);
            const auto inventory = qwen4_inventory(artifact);
            py::gil_scoped_release release;
            return std::make_unique<Qwen4Program>(artifact, inventory, device, execution, placement, tuning, std::move(budget));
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
            const auto inventory = qwen4_inventory(artifact);
            py::gil_scoped_release release;
            return std::make_unique<Qwen4Program>(artifact, inventory, device, execution, placement, tuning, std::move(budget));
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
        .def_property_readonly("sequences", &Qwen4Program::sequences)
        .def_property_readonly("supports_batched_mtp", &Qwen4Program::supports_batched_mtp)
        .def_property_readonly("kv_pages", &Qwen4Program::kv_pages)
        .def_property_readonly("free_kv_pages", &Qwen4Program::free_kv_pages)
        .def("slot_kv_pages", &Qwen4Program::slot_kv_pages)
        .def_property_readonly("experts_tiered", &Qwen4Program::experts_tiered)
        .def_property_readonly("experts_file_backed", &Qwen4Program::experts_file_backed)
        .def_property_readonly("kv_streamed", &Qwen4Program::kv_streamed)
        .def_property_readonly("engram_file_backed", &Qwen4Program::engram_file_backed)
        .def("kv_pages_needed", &Qwen4Program::kv_pages_needed)
        .def("index_bytes_needed", &Qwen4Program::index_bytes_needed)
        .def_property_readonly("index_budget_bytes", &Qwen4Program::index_budget_bytes)
        .def_property_readonly("prefill_chunk_hint", &Qwen4Program::prefill_chunk_hint)
        .def("snapshot", &Qwen4Program::snapshot, py::call_guard<py::gil_scoped_release>())
        .def("restore", &Qwen4Program::restore, py::call_guard<py::gil_scoped_release>())
        .def("frontier_of", &Qwen4Program::frontier_of)
        .def("release", &Qwen4Program::release, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("proposal_rows", &Qwen4Program::proposal_rows)
        .def("binding_record", &Qwen4Program::binding_record, py::call_guard<py::gil_scoped_release>())
        .def("observed_bindings", &Qwen4Program::observed_bindings)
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
        .def("verify_batch", [](Qwen4Program& program, const std::vector<int>& slots,
                                const std::vector<std::vector<int>>& ids, std::uintptr_t scores) {
            if (ids.empty()) throw std::invalid_argument("empty Qwen4 verification batch");
            const auto width = ids.front().size();
            std::vector<int> flat;
            for (const auto& row : ids) {
                if (row.size() != width) throw std::invalid_argument("Qwen4 verification windows differ");
                flat.insert(flat.end(), row.begin(), row.end());
            }
            program.verify_batch(slots, flat, int(width), reinterpret_cast<void*>(scores));
        }, py::call_guard<py::gil_scoped_release>())
        .def("commit_batch", [](Qwen4Program& program, const std::vector<int>& slots, const std::vector<int>& counts) {
            program.commit_batch(slots, counts);
        }, py::call_guard<py::gil_scoped_release>())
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
        .def("commit", [](Qwen4Program& program,int slot,int count) {
            program.select(slot);
            program.commit(count);
        },py::call_guard<py::gil_scoped_release>())
        .def("abort", [](Qwen4Program& program,int slot) {
            program.select(slot);
            program.abort();
        },py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("frontier",&Qwen4Program::frontier)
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
        .def_property_readonly("managed_host_bytes", &Qwen4Program::managed_host_bytes)
        .def_property_readonly("device_weight_bytes", &Qwen4Program::device_weight_bytes)
        .def("execute", [](Qwen4Program& program, const std::vector<int>& ids, int start,
                           const std::vector<int>& outputs, int slot) {
            std::vector<float> scores;
            {
                py::gil_scoped_release release;
                program.select(slot);
                scores = program.execute(ids, start, outputs);
            }
            py::array_t<float> result({py::ssize_t(outputs.size()), py::ssize_t(program.vocabulary())});
            if (!scores.empty())
                std::memcpy(result.mutable_data(), scores.data(), scores.size() * sizeof(float));
            return result;
        }, py::arg("ids"), py::arg("start"), py::arg("outputs"), py::arg("slot") = 0);
    register_sampling(m);
    py::class_<RecipeOptions>(m, "RecipeOptions")
        .def(py::init<>())
        .def_readwrite("device", &RecipeOptions::device)
        .def_readwrite("context", &RecipeOptions::context)
        .def_readwrite("chunk", &RecipeOptions::chunk)
        .def_readwrite("capacity", &RecipeOptions::capacity)
        .def_readwrite("output_capacity", &RecipeOptions::output_capacity)
        .def_readwrite("mtp_depth", &RecipeOptions::mtp_depth)
        .def_readwrite("verifier_a4_min_columns", &RecipeOptions::verifier_a4_min_columns)
        .def_readwrite("signed_product_a4_prefill", &RecipeOptions::signed_product_a4_prefill)
        .def_readwrite("signed_product_operands", &RecipeOptions::signed_product_operands)
        .def_readwrite("head_int8_activations", &RecipeOptions::head_int8_activations)
        .def_readwrite("a4_affine", &RecipeOptions::a4_affine)
        .def_readwrite("a4_outlier_count", &RecipeOptions::a4_outlier_count)
        .def_readwrite("graphs", &RecipeOptions::graphs)
        .def_readwrite("protected_a8", &RecipeOptions::protected_a8)
        .def_readwrite("optimized_proposal", &RecipeOptions::optimized_proposal)
        .def_readwrite("int8_hadamard_kv", &RecipeOptions::int8_hadamard_kv)
        .def_readwrite("protect_int8_query", &RecipeOptions::protect_int8_query)
        .def_readwrite("architecture", &RecipeOptions::architecture)
        .def_readwrite("serving_resources", &RecipeOptions::serving_resources)
        .def_readwrite("placements", &RecipeOptions::placements)
        .def_readwrite("budget", &RecipeOptions::budget)
        .def_readwrite("expert_placement", &RecipeOptions::expert_placement)
        .def_readwrite("shi_execution", &RecipeOptions::shi_execution)
        .def_readwrite("regions", &RecipeOptions::regions)
        .def_readwrite("kernels", &RecipeOptions::kernels)
        .def_readwrite("clipping", &RecipeOptions::clipping)
        .def_readwrite("three_product_clipping", &RecipeOptions::three_product_clipping)
        .def_readwrite("projection_activation_limits", &RecipeOptions::projection_activation_limits);
    using shifter_native::artifact::DirectSqInputs;
    py::register_exception<shifter_native::artifact::DirectSqUnavailable>(m, "DirectSqUnavailable");
    // Preparation refused the engine's plan; the engine tries its next candidate.
    py::register_exception<shifter_native::runtime::CapacityError>(m, "CapacityError", PyExc_RuntimeError);
    m.def("prepare_recipe", [](const std::string &path, const RecipeOptions &options,
                               const std::string &proposal_path, const std::string& source,
                               const decltype(DirectSqInputs::objects)& objects,
                               const py::object& write_sq, const py::object& progress) {
        DirectSqInputs direct{source, objects, {}};
        if (!write_sq.is_none()) {
            direct.write_canonical = [&](const std::string& id, std::size_t offset,
                                         std::span<const std::byte> bytes) {
                py::gil_scoped_acquire acquire;
                write_sq(id, offset, py::memoryview::from_memory(bytes.data(), bytes.size()));
            };
        }
        shifter_native::StartupObserver observer;
        if (!progress.is_none()) {
            observer.callback = [&](const shifter_native::StartupEvent& event) {
                using shifter_native::StartupPhase;
                using shifter_native::StartupStatus;
                if (event.phase == StartupPhase::WeightsMaterialize) {
                    py::gil_scoped_acquire acquire;
                    progress(event.current, event.total);
                } else if (event.phase == StartupPhase::ProgramInitialize &&
                           event.status == StartupStatus::Begin) {
                    py::gil_scoped_acquire acquire;
                    progress(0, 0);
                }
            };
        }
        py::gil_scoped_release release;
        return std::make_unique<PreparedRecipe>(path, options, proposal_path,
                                                objects.empty() ? nullptr : &direct,
                                                observer.callback ? &observer : nullptr);
    }, py::arg("path"), py::arg("options"), py::arg("proposal_path") = "",
       py::arg("source_gguf") = "", py::arg("direct_sq") = decltype(DirectSqInputs::objects){},
       py::arg("write_sq") = py::none(), py::arg("progress") = py::none());
    py::class_<PreparedRecipe>(m, "BatchProgram")
        .def(py::init([](const std::string &path, int device, int context, int chunk, int capacity,
                         int outputs, bool graphs, bool protect, int depth, bool optimized) {
                 py::gil_scoped_release release;
                 return std::make_unique<PreparedRecipe>(path, device, context, chunk, capacity,
                                                         outputs, graphs, protect, depth, optimized);
             }),
             py::arg("path"), py::arg("device") = 0, py::arg("context") = 8192,
             py::arg("chunk") = 4096, py::arg("capacity") = 1, py::arg("output_capacity") = 256,
             py::arg("graphs") = true, py::arg("protected_a8") = true, py::arg("mtp_depth") = 0,
             py::arg("optimized_proposal") = false)
        .def_property_readonly("_allocation_budget", &PreparedRecipe::allocation_budget)
        .def_property_readonly("public_vocabulary", &PreparedRecipe::public_vocabulary)
        .def_property_readonly("cuda_stream", &PreparedRecipe::cuda_stream)
        .def(
            "execute",
            [](PreparedRecipe &p, const std::vector<int> &ids, const std::vector<int> &positions,
               int slot, const std::vector<int> &outputs, bool padded, std::uintptr_t target) {
                Scores result;
                {
                    py::gil_scoped_release release;
                    result = p.execute(ids, positions, slot, outputs, padded, target);
                }
                return python_scores(std::move(result));
            },
            py::arg("ids"), py::arg("positions"), py::arg("slot"), py::arg("outputs"),
            py::arg("padded_scores") = false, py::arg("device_output") = 0)
        .def("execute_decode_batch", [](PreparedRecipe &p, const std::vector<int> &ids,
                const std::vector<int> &positions, const std::vector<int> &slots, std::uintptr_t output) {
            Scores result;
            { py::gil_scoped_release release; result = p.execute_decode_batch(ids, positions, slots, output); }
            return python_scores(std::move(result));
        }, py::arg("ids"), py::arg("positions"), py::arg("slots"), py::arg("device_output") = 0)
        .def(
            "verify",
            [](PreparedRecipe &p, int slot, const std::vector<int> &ids, std::uintptr_t target) {
                Scores result;
                {
                    py::gil_scoped_release release;
                    result = p.verify(slot, ids, target);
                }
                return python_scores(std::move(result));
            },
            py::arg("slot"), py::arg("ids"), py::arg("device_output") = 0)
        .def("draft_batch", &PreparedRecipe::draft_batch, py::call_guard<py::gil_scoped_release>())
        .def("propose_verify_batch", [](PreparedRecipe &p, const std::vector<int> &slots,
                const std::vector<int> &pending, int count, std::uintptr_t output, std::optional<std::uintptr_t> consumer) {
            std::pair<std::vector<std::vector<int>>, Scores> result;
            { py::gil_scoped_release release; result = p.propose_verify_batch(slots, pending, count, output, consumer); }
            return py::make_tuple(std::move(result.first), python_scores(std::move(result.second)));
        }, py::arg("slots"), py::arg("pending"), py::arg("count"), py::arg("device_output") = 0, py::arg("consumer_stream") = std::nullopt)
        .def("verify_batch", [](PreparedRecipe &p, const std::vector<int> &slots,
                const std::vector<std::vector<int>> &ids, std::uintptr_t output) {
            Scores result;
            { py::gil_scoped_release release; result = p.verify_batch(slots, ids, output); }
            return python_scores(std::move(result));
        }, py::arg("slots"), py::arg("ids"), py::arg("device_output") = 0)
        .def("bind_regions", &PreparedRecipe::bind_regions,
             py::call_guard<py::gil_scoped_release>())
        .def("component_bindings", &PreparedRecipe::component_bindings,
             py::call_guard<py::gil_scoped_release>())
        .def("bind_kernels", &PreparedRecipe::bind_kernels,
             py::call_guard<py::gil_scoped_release>())
        .def("kernel_bindings", &PreparedRecipe::kernel_bindings,
             py::call_guard<py::gil_scoped_release>())
        .def("reserve", &PreparedRecipe::reserve, py::call_guard<py::gil_scoped_release>())
        .def("release", &PreparedRecipe::release, py::call_guard<py::gil_scoped_release>())
        .def("frontiers", &PreparedRecipe::positions, py::call_guard<py::gil_scoped_release>())
        .def("draft", &PreparedRecipe::draft, py::call_guard<py::gil_scoped_release>())
        .def("commit", &PreparedRecipe::commit, py::call_guard<py::gil_scoped_release>())
        .def("commit_batch", &PreparedRecipe::commit_batch, py::call_guard<py::gil_scoped_release>())
        .def("abort", &PreparedRecipe::abort, py::call_guard<py::gil_scoped_release>())
        .def("timings", &PreparedRecipe::timings, py::call_guard<py::gil_scoped_release>())
        .def("memory", &PreparedRecipe::memory, py::call_guard<py::gil_scoped_release>())
        .def("execution_stages", &PreparedRecipe::execution_stages,
             py::call_guard<py::gil_scoped_release>())
        .def("close", &PreparedRecipe::close, py::call_guard<py::gil_scoped_release>())
        .def("configure_shi4", &PreparedRecipe::configure_shi4, py::arg("clips"),
             py::arg("three_product") = false, py::call_guard<py::gil_scoped_release>());
}
