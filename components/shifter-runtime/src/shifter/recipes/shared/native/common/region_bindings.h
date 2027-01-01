// The memory regions of one program for Python, the same on every backend (region_ledger.h).
#pragma once

#include "shifter/recipes/shared/native/common/region_ledger.h"

#include <memory>
#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace shifter_native {

inline pybind11::dict region_rows(const RegionLedger& ledger, RegionLedger::Owner owner) {
    pybind11::dict out;
    for (const auto& row : ledger.rows()) {
        if (row.owner != owner) continue;
        pybind11::dict d;
        d["elastic"] = row.elastic; d["minimum"] = row.minimum; d["peak"] = row.peak; d["held"] = row.held; d["most"] = row.most;
        d["owed"] = row.owed(); d["reclaimable"] = row.reclaimable(); d["undeclared"] = row.undeclared();
        out[pybind11::str(row.name)] = d;
    }
    return out;
}

// `with budget.within("drafter"):` what this thread allocates inside belongs to that region.
struct PythonRegionScope {
    RegionLedger::Id id;
    std::vector<std::unique_ptr<RegionScope>> entered;
};

// Regions that a recipe's Python code declares for memory it allocates beside a program. They belong to the budget and end with it, or
// when its next preparation begins. `Budget` has `regions` and `owner()`.
template <class Budget, class Class>
void bind_regions(pybind11::module_& module, Class& budget) {
    namespace py = pybind11;
    py::class_<PythonRegionScope, std::shared_ptr<PythonRegionScope>>(module, "MemoryRegionScope", py::module_local())
        .def("__enter__", [](std::shared_ptr<PythonRegionScope> s) { s->entered.push_back(std::make_unique<RegionScope>(s->id)); return s; })
        .def("__exit__", [](PythonRegionScope& s, py::args) { s.entered.pop_back(); });
    budget
        .def("declare_region", [](Budget& b, const std::string& name, std::size_t minimum, std::size_t peak, bool elastic, int order,
                                  std::optional<std::function<void(std::size_t)>> release) {
            auto id = b.regions->find(b.owner(), name);
            if (!id) id = b.regions->open(b.owner(), name, elastic, order);
            b.regions->declare(id, minimum, peak);
            if (release) b.regions->on_release(id, [call = std::move(*release)](std::size_t bytes) { const py::gil_scoped_acquire gil; call(bytes); });
        }, py::arg("name"), py::arg("minimum") = 0, py::arg("peak") = 0, py::kw_only(), py::arg("elastic") = false, py::arg("order") = 0,
           py::arg("release") = py::none(),
           "Opens or changes a region: what it must hold, the most it must hold, and for an elastic one how it gives memory back.")
        .def("settle_region", [](Budget& b, const std::string& name) {
            const auto id = b.regions->find(b.owner(), name);
            if (!id) throw std::invalid_argument("no memory region " + name);
            const auto held = b.regions->row(id).held;
            b.regions->declare(id, held, held);
        }, py::arg("name"), "Everything the region needs is allocated: it needs no more than it holds.")
        .def("within", [](Budget& b, const std::string& name) {
            return std::make_shared<PythonRegionScope>(PythonRegionScope{b.regions->find(b.owner(), name), {}});
        }, py::arg("name"))
        .def("reconcile", [](const Budget& b) {
            const auto counted = [&]() -> std::size_t { if constexpr (requires { b.counted_bytes(); }) return b.counted_bytes(); else return b.device_used.load(); }();
            const auto held = b.regions->held_by(b.owner());
            pybind11::dict out;
            out["counted"] = counted; out["in_regions"] = held; out["unassigned"] = std::int64_t(counted) - std::int64_t(held);
            out["unbalanced"] = b.regions->unbalanced();
            return out;
        }, "The bytes that the allocators count beside those of the regions. `unassigned` was allocated in no region; negative or `unbalanced`: an error.")
        .def_property_readonly("regions", [](const Budget& b) { return region_rows(*b.regions, b.owner()); });
}

} // namespace shifter_native
