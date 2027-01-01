#include "shifter/recipes/shared/hip/common/region_bindings.h"
#include "shifter/recipes/shared/hip/common/resize_bindings.h"
// SPDX-License-Identifier: Apache-2.0
// Thin Python integration for the independently compiled native recipe.
#include "shifter/weights/hip/sq_repack.h"
#include "shifter/recipes/types/hip/native/core/allocation_budget.h"
#include "shifter/recipes/types/hip/native/core/serving_memory.h"
#include "shifter/recipes/types/hip/native/core/memory_plan.h"
#include "shifter/recipes/types/hip/native/aql/aql.h"
#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/native/include/shifter_native/types.h"
#include "shifter/recipes/types/hip/device_compatibility.h"
#include "shifter/recipes/types/hip/native/core/quant_library.h"
#include "shifter/kernels/hip/block_drafter/block_drafter.h"
#include "shifter/kernels/hip/block_drafter/draft_head.h"
#include "shifter/kernels/hip/idle/clock_keeper.h"
#include <cstring>
#include <atomic>
#include <chrono>
#include <optional>
#include <stdexcept>
#include "shifter/native/host/host_budget_binding.h"
#include "shifter/native/host/prepared_expert_store_binding.h"
#include "shifter/native/host/expert_worker_binding.h"
#include "shifter/native/host/window_tree.h"

#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
void register_sampling(py::module_ &);
void register_qwen4(py::module_ &);         // each model binds its own program, beside its recipe
void register_vision(py::module_&);

PYBIND11_MODULE(_hip, m) {
    register_vision(m);
    shifter_native::resize::bind(m);
    m.def("select_submission", &shifter_native::aql::select, py::arg("queues"),
          "Chooses direct AQL queues or HIP for the whole process, before its first stream; returns the path in use, 'aql' or 'hip'.");
    m.def(
        "device_capabilities",
        [](int ordinal) {
            auto p = shifter_binding::device_properties(ordinal);
            py::dict d;
            d["device"] = ordinal;
            d["name"] = p.name;
            d["architecture"] = std::string(p.gcnArchName).substr(0, std::string(p.gcnArchName).find(':'));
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
        .def_property_readonly("loading_peak", [](const Budget& b) { return b.loading_peak.load(); })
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
        const auto h = shifter_native::device_holdings(shifter_native::Device::cuda(device));
        py::dict d;
        d["free"] = h.free; d["total"] = s.total_bytes;
        d["held"] = h.held; d["uncharged"] = h.uncharged;
        d["system_available"] = s.system_available_bytes; d["system_total"] = s.system_total_bytes;
        d["shared_physical_memory"] = s.shared_physical_memory;
        return d;
    }, py::arg("device"));
    using shifter_native::ops::idle::ClockKeeper;
    py::class_<ClockKeeper>(m, "ClockKeeper", py::module_local(), "Keeps this card's clocks up while it waits for other cards")
        .def(py::init<int>(), py::arg("device"))
        .def("work", &ClockKeeper::work)
        .def("wait", &ClockKeeper::wait);
    register_qwen4(m);
    using shifter_native::ops::BlockDrafter;
    py::class_<BlockDrafter, std::shared_ptr<BlockDrafter>>(m, "BlockDrafter", py::module_local())
        .def("catch_up", [](BlockDrafter& d, int sequence, const std::vector<int>& hist, int first) { d.catch_up(sequence, hist, first); },
             py::arg("sequence"), py::arg("hist"), py::arg("first"), py::call_guard<py::gil_scoped_release>())
        .def("cycle", [](BlockDrafter& d, const std::vector<std::array<int, 4>>& drafts, const std::vector<py::array>& rows,
                         const std::vector<std::optional<py::array>>& tails) {
            // drafts: (sequence, hist, first, anchor); returns uint32 [drafts][24]
            std::vector<BlockDrafter::Draft> cycles;
            if (rows.size() != drafts.size() || tails.size() != drafts.size()) throw std::invalid_argument("uneven block drafts");
            for (std::size_t i = 0; i < drafts.size(); ++i) {
                if (rows[i].nbytes() != BlockDrafter::kPackedRow || (tails[i] && tails[i]->nbytes() != BlockDrafter::kTail * 4))
                    throw std::invalid_argument("invalid embedding row or proposal tail");
                const auto& [sequence, hist, first, anchor] = drafts[i];
                cycles.push_back({sequence, hist, first, anchor, rows[i].data(),
                                  tails[i] ? static_cast<const std::int32_t*>(tails[i]->data()) : nullptr});
            }
            py::array_t<std::uint32_t> results({py::ssize_t(drafts.size()), py::ssize_t(BlockDrafter::kResult)});
            auto* out = results.mutable_data();
            {
                py::gil_scoped_release release;
                d.cycle(cycles, out);
            }
            return results;
        }, py::arg("drafts"), py::arg("rows"), py::arg("tails"))
        .def_property_readonly("follows", &BlockDrafter::follows)
        .def("set_tail", [](BlockDrafter& d, int sequence, const py::array& tail) {
            if (tail.nbytes() != BlockDrafter::kTail * 4) throw std::invalid_argument("invalid proposal tail");
            const auto* rows = static_cast<const std::int32_t*>(tail.data());
            py::gil_scoped_release release;
            d.set_tail(sequence, rows);
        }, py::arg("sequence"), py::arg("tail"))
        .def("grown", [](const BlockDrafter& d, int sequence, float temperature) { return py::array_t<std::uint32_t>(24, d.grown(sequence, temperature)); },
             py::arg("sequence"), py::arg("temperature"))
        .def("set_cut", [](BlockDrafter& d, int sequence, const std::vector<float>& worth, float trust) { d.set_cut(sequence, worth, trust); },
             py::arg("sequence"), py::arg("worth"), py::arg("trust"))
        .def("set_tree", [](BlockDrafter& d, int sequence, int most, float temperature, const std::vector<float>& worth) {
                 d.set_tree(sequence, most, temperature, worth); },
             py::arg("sequence"), py::arg("most"), py::arg("temperature") = 1.0f, py::arg("worth") = std::vector<float>{})
        .def("take", [](BlockDrafter& d, int sequence) {
            py::array_t<std::uint32_t> result({py::ssize_t(BlockDrafter::kResult)});
            auto* out = result.mutable_data();
            {
                py::gil_scoped_release release;
                d.take(sequence, out);
            }
            return result;
        }, py::arg("sequence"))
        .def("own_features", [](const BlockDrafter& d, int sequence) { return reinterpret_cast<std::uintptr_t>(d.own_features(sequence)); })
        .def_property_readonly("device_bytes", &BlockDrafter::device_bytes);
    register_sampling(m);
    // Preparation refused the engine's plan; the engine tries its next candidate.
    py::register_local_exception<shifter_native::runtime::CapacityError>(m, "CapacityError", PyExc_RuntimeError);
}
