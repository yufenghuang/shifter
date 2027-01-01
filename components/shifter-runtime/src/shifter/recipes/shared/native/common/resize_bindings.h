// The Python side of resize.h, for every backend module.
#pragma once

#include "shifter/recipes/shared/native/common/resize.h"

#include <pybind11/pybind11.h>

#include <utility>

namespace shifter_native::resize {

// A refusal arrives in Python as the one class the shared arbiter knows, whichever backend module raised it.
inline void bind(pybind11::module_& module) {
    namespace py = pybind11;
    py::register_local_exception_translator([](std::exception_ptr raised) {
        try {
            if (raised) std::rethrow_exception(raised);
        } catch (const ResizeRefused& error) {
            py::set_error(py::module_::import("shifter.runtime.regions").attr("ResizeRefused"), error.what());
        }
    });
    module.def("_fail_next_resize", [](std::string name) { planned_failure() = std::move(name); }, py::arg("point"));
}

} // namespace shifter_native::resize
