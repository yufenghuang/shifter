#include "shifter/recipes/types/cuda/native/core/allocation_budget.h"
#include "shifter/regions/shared/cuda/vision/encoder.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <set>
#include <stdexcept>
#include <string>

namespace py = pybind11;

void register_vision(py::module_& m) {
    using shifter_native::vision::Arithmetic;
    using shifter_native::vision::Encoder;
    using shifter_native::vision::EncoderShape;
    using Bytes = py::array_t<std::uint8_t, py::array::c_style>;
    py::class_<EncoderShape>(m, "VisionShape", py::module_local())
        .def(py::init([](int layers, int width, int heads, int hidden, int patch, int merge, int table, int output,
                         std::set<std::string> exact, bool int8_scores, float eps, float theta) {
            return EncoderShape{layers, width, heads, hidden, patch, merge, table, output, std::move(exact), int8_scores, eps, theta};
        }), py::kw_only(), py::arg("layers"), py::arg("width"), py::arg("heads"), py::arg("hidden"), py::arg("patch"),
            py::arg("merge"), py::arg("table"), py::arg("output"), py::arg("exact"), py::arg("int8_scores"), py::arg("eps"), py::arg("theta"));
    const auto arithmetic = [](const std::string& name) {
        if (name == "bf16") return Arithmetic::Float;
        if (name == "int8") return Arithmetic::Int8;
        if (name == "packed") return Arithmetic::Packed;
        if (name == "int8-blas") return Arithmetic::Int8Blas;
        throw std::invalid_argument("vision arithmetic is bf16, int8, packed or int8-blas");
    };
    py::class_<Encoder>(m, "VisionEncoder", py::module_local())
        .def(py::init([arithmetic](const EncoderShape& shape, const std::string& precision, int device, int patches,
                                   std::shared_ptr<shifter_native::AllocationBudget> budget) {
            return std::make_unique<Encoder>(shape, arithmetic(precision), device, patches, std::move(budget));
        }), py::arg("shape"), py::arg("arithmetic"),
             py::arg("device"), py::arg("patches"), py::arg("budget") = py::none(),
             py::call_guard<py::gil_scoped_release>())
        .def_static("weight_bytes", [arithmetic](const EncoderShape& shape, const std::string& precision) {
            return Encoder::weight_bytes(shape, arithmetic(precision));
        })
        .def_static("scratch_bytes", [arithmetic](const EncoderShape& shape, const std::string& precision, int patches) {
            return Encoder::scratch_bytes(shape, arithmetic(precision), patches);
        })
        .def("load", [](Encoder& e, const std::string& name, const py::buffer& data) {
            const auto view = data.request();
            py::gil_scoped_release release;
            e.load(name, view.ptr, std::size_t(view.size * view.itemsize));
        })
        .def("finish_loading", &Encoder::finish_loading, py::call_guard<py::gil_scoped_release>())
        .def("encode", [](Encoder& e, const Bytes& pixels, int rows, int columns,
                          py::array_t<std::uint16_t, py::array::c_style>& out, int row_bytes, int width) {
            if (rows < 1 || columns < 1 || pixels.size() != py::ssize_t(rows) * columns * row_bytes
                || out.size() != py::ssize_t(rows) * columns / 4 * width)
                throw std::invalid_argument("the image or its row buffer has the wrong size");
            const auto* source = pixels.data();
            auto* target = out.mutable_data();
            py::gil_scoped_release release;
            e.encode(source, rows, columns, target);
        }, py::arg("pixels").noconvert(), py::arg("rows"), py::arg("columns"), py::arg("out").noconvert(), py::arg("row_bytes"),
           py::arg("width"))
        .def("tap", [](Encoder& e, int layer, const py::object& out) {
            e.tap(layer, out.is_none() ? nullptr : py::cast<py::array_t<float, py::array::c_style>>(out).mutable_data());
        })
        .def("profile", &Encoder::profile)
        .def_property_readonly("costs", &Encoder::costs)
        .def_property_readonly("device_seconds", &Encoder::device_seconds)
        .def_property_readonly("patches", &Encoder::patches)
        .def_property_readonly("bytes", &Encoder::bytes);
}
