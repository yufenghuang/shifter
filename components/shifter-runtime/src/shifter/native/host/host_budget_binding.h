#pragma once

#include "shifter/recipes/shared/native/common/byte_budget.h"

#include <memory>
#include <new>
#include <pybind11/pybind11.h>

namespace shifter_native {

// Host bytes held by a Python object, returned by free() or with the object.
struct HostCharge {
    std::shared_ptr<SharedHostBudget> budget;
    std::size_t bytes;
    HostCharge(std::shared_ptr<SharedHostBudget> account, std::size_t size) : budget(std::move(account)), bytes(size) {
        if (!budget->try_charge(bytes)) throw HostGrantError(*budget, bytes, false);
    }
    HostCharge(const HostCharge&) = delete;
    ~HostCharge() { free(); }
    void free() {
        if (budget) budget->release(bytes);
        budget.reset();
    }
};

inline void bind_host_budget(pybind11::module_& module) {
    namespace py = pybind11;
    // The backends may be imported in any order. Register one type
    // so the same shared_ptr can be passed through both extension modules.
    if (auto* registered = py::detail::get_type_info(typeid(SharedHostBudget))) {
        module.attr("HostLedger") = py::reinterpret_borrow<py::object>(
            reinterpret_cast<PyObject*>(registered->type));
        return;
    }
    py::class_<HostCharge, std::shared_ptr<HostCharge>>(module, "HostCharge").def("free", &HostCharge::free);
    py::class_<SharedHostBudget, std::shared_ptr<SharedHostBudget>>(module, "HostLedger")
        .def(py::init([](std::size_t limit) { return std::make_shared<SharedHostBudget>(limit); }), py::arg("limit"))
        .def("subgrant", [](const std::shared_ptr<SharedHostBudget>& budget, std::size_t limit) {
            auto subgrant = std::make_shared<SharedHostBudget>(limit);
            subgrant->parent = budget;
            return subgrant;
        }, py::arg("limit"))
        .def("allocate", [](const std::shared_ptr<SharedHostBudget>& budget, std::size_t bytes) {
            return std::make_shared<HostCharge>(budget, bytes);
        }, py::arg("bytes"))
        .def_property_readonly("limit", [](const SharedHostBudget& budget) { return budget.limit.load(); })
        .def_property_readonly("used", [](const SharedHostBudget& budget) { return budget.used.load(); });
}

} // namespace shifter_native
