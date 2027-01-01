#include "shifter/recipes/shared/native/common/region_bindings.h"
#include "shifter/recipes/shared/native/common/resize_bindings.h"
// SPDX-License-Identifier: Apache-2.0
// Thin Python integration for the independently compiled native recipe.
#include "shifter/recipes/shifter/qwen3_5/cuda.h"
#include "shifter/weights/native/sq_repack.h"
#include "shifter/recipes/types/cuda/native/core/allocation_budget.h"
#include "shifter/recipes/types/cuda/native/core/serving_memory.h"
#include "shifter/recipes/types/cuda/native/core/memory_plan.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/native/include/shifter_native/types.h"
#include "shifter/recipes/types/cuda/device_compatibility.h"
#include "shifter/recipes/types/cuda/native/core/quant_library.h"
#include "shifter/kernels/cuda/block_drafter/block_drafter.h"
#include "shifter/kernels/cuda/block_drafter/draft_head.h"
#include <cstring>
#include <atomic>
#include <chrono>
#include <optional>
#include <stdexcept>
#include "shifter/native/host/host_budget_binding.h"
#include "shifter/native/host/prepared_expert_store_binding.h"
#include "shifter/native/host/expert_worker_binding.h"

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
void register_qwen4(py::module_ &);         // each model binds its own program, beside its recipe
void register_vision(py::module_ &);
/// The arguments of `BlockDrafter.cycle` and `.launch` as drafts; they borrow the arrays' memory.
static std::vector<shifter_native::ops::BlockDrafter::Draft> block_drafts(
        const std::vector<std::array<int, 4>>& drafts, const std::vector<py::array>& rows,
        const std::vector<std::optional<py::array>>& tails) {
    using shifter_native::ops::BlockDrafter;
    std::vector<BlockDrafter::Draft> cycles;
    if (rows.size() != drafts.size() || tails.size() != drafts.size()) throw std::invalid_argument("uneven block drafts");
    for (std::size_t i = 0; i < drafts.size(); ++i) {
        if (rows[i].nbytes() != BlockDrafter::kPackedRow || (tails[i] && tails[i]->nbytes() != BlockDrafter::kTail * 4))
            throw std::invalid_argument("invalid embedding row or proposal tail");
        const auto& [sequence, hist, first, anchor] = drafts[i];
        cycles.push_back({sequence, hist, first, anchor, rows[i].data(),
                          tails[i] ? static_cast<const std::int32_t*>(tails[i]->data()) : nullptr});
    }
    return cycles;
}

PYBIND11_MODULE(_cuda, m) {
    shifter_native::resize::bind(m);
    register_vision(m);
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
    shifter_native::bind_host_budget(m);
    // Residual rows between the exchange formats of two stages: FP32 to BF16 (nearest, ties to even) and back.
    m.def("rows_to_bf16", [](py::array_t<float, py::array::c_style> rows, py::array_t<std::uint16_t, py::array::c_style> out) {
        const auto count = rows.size();
        if (out.size() < count) throw std::invalid_argument("the BF16 rows do not fit");
        const auto* source = reinterpret_cast<const std::uint32_t*>(rows.data());
        auto* target = out.mutable_data();
        py::gil_scoped_release release;
        for (py::ssize_t i = 0; i < count; ++i)
            target[i] = std::uint16_t((source[i] + 0x7fffu + ((source[i] >> 16) & 1u)) >> 16);
    }, py::arg("rows").noconvert(), py::arg("out").noconvert());
    m.def("rows_to_fp32", [](py::array_t<std::uint16_t, py::array::c_style> rows, py::array_t<float, py::array::c_style> out) {
        const auto count = rows.size();
        if (out.size() < count) throw std::invalid_argument("the FP32 rows do not fit");
        const auto* source = rows.data();
        auto* target = reinterpret_cast<std::uint32_t*>(out.mutable_data());
        py::gil_scoped_release release;
        for (py::ssize_t i = 0; i < count; ++i) target[i] = std::uint32_t(source[i]) << 16;
    }, py::arg("rows").noconvert(), py::arg("out").noconvert());
    shifter_native::bind_prepared_expert_store(m);
    py::class_<shifter_native::SharedDeviceBudget, std::shared_ptr<shifter_native::SharedDeviceBudget>>(m, "DeviceLedger", py::module_local())
        .def(py::init(&shifter_native::runtime::make_device_ledger), py::arg("device"), py::arg("ceiling"))
        .def_property_readonly("device", [](const shifter_native::SharedDeviceBudget& b) { return b.device; })
        .def_property_readonly("ceiling", [](const shifter_native::SharedDeviceBudget& b) { return b.ceiling.load(); })
        .def_readwrite("shared_account", &shifter_native::SharedDeviceBudget::shared_account);
    py::class_<shifter_native::ExternalDeviceMemory>(m, "ExternalDeviceMemory", py::module_local())
        .def(py::init<int, std::size_t>(), py::arg("device"), py::arg("bytes"));
    using Budget = shifter_native::AllocationBudget;
    py::class_<Budget, std::shared_ptr<Budget>> budget(m, "MemoryBudget", py::module_local());
    shifter_native::bind_regions<Budget>(m, budget);
    budget
        .def("region_shortfall", [](const std::shared_ptr<Budget>& b) {
            shifter_native::CudaDeviceScope scope(shifter_native::Device::cuda(b->shared_device ? b->shared_device->device : 0));
            shifter_native::AllocationBudgetScope allocation(b);
            return std::pair(shifter_native::region_shortfall(), shifter_native::region_promises());
        })
        .def(py::init(&shifter_native::runtime::make_budget), py::arg("device_limit"), py::arg("host_limit"),
             py::arg("host_offload"), py::arg("file_offload"), py::arg("device_ledger"), py::arg("host_ledger"))
        // The engine lowers a limit only to at least the instance's usage (release before grant).
        .def_property("device_limit", [](const Budget& b) { return b.device_limit.load(); },
                      [](Budget& b, std::size_t bytes) { b.device_limit = bytes; b.device_target = bytes; })
        .def("extend", &Budget::extend, py::arg("bytes"))
        .def("reserve", &Budget::reserve, py::arg("bytes"))
        .def_property_readonly("borrowed", [](const Budget& b) { return b.borrowed.load(); })
        .def_property_readonly("device_target", [](const Budget& b) { return b.device_target.load(); })
        .def_property_readonly("host_limit", [](const Budget& b) { return b.host_limit.load(); })
        .def_property_readonly("host_target", [](const Budget& b) { return b.host_target.load(); })
        .def_readonly("host_offload", &Budget::host_offload)
        .def_readonly("file_offload", &Budget::file_offload)
        .def_property_readonly("device_used", [](const Budget& b) { return b.device_used.load(); })
        .def_property_readonly("device_peak", [](const Budget& b) { return b.device_peak.load(); })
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
    register_qwen4(m);
    using shifter_native::ops::BlockDrafter;
    py::class_<BlockDrafter, std::shared_ptr<BlockDrafter>>(m, "BlockDrafter", py::module_local())
        .def("catch_up", [](BlockDrafter& d, int sequence, const std::vector<int>& hist, int first) { d.catch_up(sequence, hist, first); },
             py::arg("sequence"), py::arg("hist"), py::arg("first"), py::call_guard<py::gil_scoped_release>())
        .def("cycle", [](BlockDrafter& d, const std::vector<std::array<int, 4>>& drafts, const std::vector<py::array>& rows,
                         const std::vector<std::optional<py::array>>& tails) {
            // drafts: (sequence, hist, first, anchor); returns uint32 [drafts][24]
            const auto cycles = block_drafts(drafts, rows, tails);
            py::array_t<std::uint32_t> results({py::ssize_t(drafts.size()), py::ssize_t(BlockDrafter::kResult)});
            auto* out = results.mutable_data();
            {
                py::gil_scoped_release release;
                d.cycle(cycles, out);
            }
            return results;
        }, py::arg("drafts"), py::arg("rows"), py::arg("tails"))
        .def("launch", [](BlockDrafter& d, const std::vector<std::array<int, 4>>& drafts, const std::vector<py::array>& rows,
                          const std::vector<std::optional<py::array>>& tails) {
            const auto cycles = block_drafts(drafts, rows, tails);
            py::gil_scoped_release release;
            d.launch(cycles);
        }, py::arg("drafts"), py::arg("rows"), py::arg("tails"))
        .def("take", [](BlockDrafter& d, int sequence) {
            py::array_t<std::uint32_t> result({py::ssize_t(1), py::ssize_t(BlockDrafter::kResult)});
            auto* out = result.mutable_data();
            {
                py::gil_scoped_release release;
                d.take(sequence, out);
            }
            return result;
        }, py::arg("sequence"))
        .def("grown", [](const BlockDrafter& d, int sequence, float temperature) {
            const auto tree = d.grown(sequence, temperature);
            static_assert(sizeof(tree) == 24 * 4);
            py::array_t<std::uint32_t> words(py::ssize_t(24));
            std::memcpy(words.mutable_data(), &tree, sizeof(tree));
            return words;
        }, py::arg("sequence"), py::arg("temperature"))
        .def_property_readonly("follows", &BlockDrafter::follows)
        .def("set_tail", [](BlockDrafter& d, int sequence, const py::array& tail) {
            if (tail.nbytes() != BlockDrafter::kTail * 4) throw std::invalid_argument("invalid proposal tail");
            const auto* rows = static_cast<const std::int32_t*>(tail.data());
            py::gil_scoped_release release;
            d.set_tail(sequence, rows);
        }, py::arg("sequence"), py::arg("tail"))
        .def("own_features", [](const BlockDrafter& d, int sequence) { return reinterpret_cast<std::uintptr_t>(d.own_features(sequence)); })
        .def_property_readonly("device_bytes", &BlockDrafter::device_bytes);
    register_sampling(m);
    py::class_<RecipeOptions>(m, "RecipeOptions", py::module_local())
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
    py::class_<PreparedRecipe>(m, "BatchProgram", py::module_local())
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
