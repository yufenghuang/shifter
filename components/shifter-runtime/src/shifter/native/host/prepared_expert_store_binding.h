#pragma once

#include "shifter/recipes/shared/native/common/prepared_expert_store.h"

#include <pybind11/pybind11.h>

namespace shifter_native {

inline void bind_prepared_expert_store(pybind11::module_& module) {
    namespace py = pybind11;
    using host::PreparedExpertStore;
    using host::PreparedExpertView;
    if (auto* registered = py::detail::get_type_info(typeid(PreparedExpertView))) {
        module.attr("PreparedExpertView") = py::reinterpret_borrow<py::object>(
            reinterpret_cast<PyObject*>(registered->type));
        module.attr("PreparedExpertStore") = py::reinterpret_borrow<py::object>(
            reinterpret_cast<PyObject*>(py::detail::get_type_info(typeid(PreparedExpertStore))->type));
        return;
    }
    py::class_<PreparedExpertView, std::shared_ptr<PreparedExpertView>>(module, "PreparedExpertView")
        .def("clear", &PreparedExpertView::clear);
    py::class_<PreparedExpertStore, std::shared_ptr<PreparedExpertStore>>(module, "PreparedExpertStore")
        .def(py::init<std::shared_ptr<SharedHostBudget>>())
        .def("add_view", &PreparedExpertStore::add_view)
        .def("layer_range_bytes", &PreparedExpertStore::layer_range_bytes)
        .def_property_readonly("bytes", &PreparedExpertStore::bytes)
        .def_property_readonly("host_bytes", &PreparedExpertStore::host_bytes)
        .def_property_readonly("host_limit", &PreparedExpertStore::host_limit);
}

} // namespace shifter_native
