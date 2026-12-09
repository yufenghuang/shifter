// SPDX-License-Identifier: Apache-2.0
// Test-only entries for native CUDA projection contractions.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include "shifter/recipes/types/cuda/native/core/platform.h"
#include "shifter/kernels/cuda/linear/pquant/a16_matrix.h"
#include "shifter/kernels/cuda/linear/pquant/dispatch.h"
#include "shifter/native/include/shifter_native/ops/activation_policy.h"
#include "shifter/native/include/shifter_native/ops/linear_h512.h"
#include "shifter/native/include/shifter_native/ops/weight_input.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include <vector>
#include <stdexcept>
namespace py = pybind11;
using namespace shifter_native;

static_assert(ops::select_projection_activation(ops::LinearPolicy::A16Only, 128, 2, 64) ==
              ops::ProjectionActivation::BF16);
static_assert(ops::select_projection_activation(ops::LinearPolicy::AllowA4, 1, 2, 64) ==
              ops::ProjectionActivation::BF16);
static_assert(ops::select_projection_activation(ops::LinearPolicy::AllowA4, 32, 2, 64) ==
              ops::ProjectionActivation::A8);
static_assert(ops::select_projection_activation(ops::LinearPolicy::AllowA4, 64, 2, 64) ==
              ops::ProjectionActivation::A4);
py::array_t<std::uint16_t> project(
    py::array_t<std::int8_t,py::array::c_style> codes,
    py::array_t<std::uint16_t,py::array::c_style> input, int rows,int columns,int tokens,bool scaled,bool split) {
    if(rows<128||rows%128||columns<512||columns%512||tokens<1||
       codes.size()!=std::int64_t(rows)*columns||input.size()!=std::int64_t(tokens)*columns)
        throw std::invalid_argument("invalid projection probe geometry");
    DeviceContext d(0);
    std::vector<std::uint16_t> channels(std::size_t(rows/128)*(128+columns),0x3f80);
    const auto domains=ops::detail::pquant_domains(rows);
    if(scaled)for(int row=0;row<rows;row+=128){
        const int domain=domains.index(row);
        const std::uint16_t bits=std::uint16_t(0x3f00+domain*0x80);
        std::fill_n(channels.data()+std::size_t(row/128)*(128+columns)+128,columns,bits);
    }
    DeviceBuffer q(d.device(),codes.size()),x(d.device(),input.size()*2),scales(d.device(),channels.size()*2);
    DeviceBuffer y(d.device(),std::size_t(rows)*tokens*2);
    DeviceBuffer scratch(d.device(),ops::detail::pquant_a16_matrix_bytes(rows,columns,tokens)+1024);
    q.copy_from_host(codes.data(),codes.size());x.copy_from_host(input.data(),input.size()*2);
    scales.copy_from_host(channels.data(),channels.size()*2);
    Weight w{};w.device=d.device();w.qtype=QType::PQ_INT8_CHANNEL_BF16;
    w.layout=QuantLayout::PquantChannelM128;w.n=rows;w.k=columns;w.ndim=2;
    w.shape[0]=w.padded_shape[0]=rows;w.shape[1]=w.padded_shape[1]=columns;
    w.qdata=q.data();w.scales=scales.data();w.scale_dtype=DType::BF16;
    w.scale_nb[0]=2;w.scale_nb[1]=2LL*(128+columns);
    Tensor source(x.data(),d.device(),DType::BF16,{columns,tokens});
    Tensor output(y.data(),d.device(),DType::BF16,{rows,tokens});
    MemoryArena arena(scratch.span());
    py::array_t<std::uint16_t> result({tokens,rows});
    if(split){
        std::vector<DeviceBuffer> buffers;std::vector<Tensor> outputs;
        for(int i=0;i<domains.count;++i){
            const int width=(i+1<domains.count?domains.begin[i+1]:rows)-domains.begin[i];
            buffers.emplace_back(d.device(),std::size_t(width)*tokens*2);
            outputs.emplace_back(buffers.back().data(),d.device(),DType::BF16,std::initializer_list<int>{width,tokens});
        }
        ops::detail::pquant_a16_split(source,w,outputs,arena,d.stream());d.synchronize();
        for(int i=0;i<domains.count;++i){
            const int width=outputs[i].ne[0];std::vector<std::uint16_t> values(std::size_t(width)*tokens);
            buffers[i].copy_to_host(values.data(),values.size()*2);
            for(int token=0;token<tokens;++token)std::copy_n(values.data()+std::size_t(token)*width,width,
                result.mutable_data()+std::size_t(token)*rows+domains.begin[i]);
        }
    }else{
        ops::detail::pquant_a16_matrix(source,w,output,arena,d.stream(),0);d.synchronize();
        y.copy_to_host(result.mutable_data(),result.size()*2);
    }
    return result;
}
py::tuple project_input_scale_domains(
    py::array_t<std::int8_t, py::array::c_style> codes,
    py::array_t<std::uint16_t, py::array::c_style> input, bool equal_domains, bool gdn_a16) {
    const int rows = codes.shape(0), columns = codes.shape(1), tokens = input.shape(0);
    const auto domains = ops::detail::pquant_domains(rows);
    if (domains.count < 2 || input.shape(1) != columns || (gdn_a16 && domains.count != 2))
        throw std::invalid_argument("the scale-domain probe needs a multi-domain matrix");
    const auto format = QType::PQ_INT8_CHANNEL_BF16;
    const auto layout = QuantLayout::PquantChannelM128;
    const std::array<std::uint64_t, 2> shape{std::uint64_t(rows), std::uint64_t(columns)};
    const auto geometry = weight_geometry(format, layout, shape);
    DeviceContext device(0);
    DeviceBuffer bank(device.device(), geometry.bytes);
    bank.copy_from_host(codes.data(), codes.size());
    std::vector<std::uint16_t> scales(std::size_t(rows / 128) * (128 + columns), 0x3f80);
    if (!equal_domains) {
        const auto panel = std::size_t(domains.begin[1] / 128) * (128 + columns);
        scales[panel + 128] = 0x3f00;  // One differing CI word must preserve both domains.
    }
    bank.copy_from_host(scales.data(), scales.size() * sizeof(std::uint16_t), geometry.scale_offset);
    WeightParent parent{geometry, device.device(), static_cast<const std::byte*>(bank.data())};
    WeightView view{{shape[0], shape[1]}, {{&parent, 0, shape[0] * shape[1]}}};
    const auto policy = ops::LinearPolicy::AllowA8;
    const auto baseline = native_weight(view);
    const auto prepared = ops::prepare_linear_weight({view, policy}).weight;
    DeviceBuffer x(device.device(), input.size() * sizeof(std::uint16_t));
    DeviceBuffer y(device.device(), std::size_t(rows) * tokens * sizeof(std::uint16_t));
    x.copy_from_host(input.data(), input.size() * sizeof(std::uint16_t));
    const auto bytes = gdn_a16
        ? std::size_t(domains.count) * columns * tokens * sizeof(std::uint16_t)
        : ops::linear_workspace_capacity_bytes(format, rows, columns, policy, tokens, tokens);
    DeviceBuffer scratch(device.device(), bytes);
    Tensor source(x.span(), DType::BF16, {columns, tokens});
    Tensor destination(y.span(), DType::BF16, {rows, tokens});
    MemoryArena arena(scratch.span());
    const auto run = [&](const Weight& weight) {
        if (gdn_a16) {
            const int first = domains.begin[1];
            const auto first_bytes = std::size_t(first) * tokens * sizeof(std::uint16_t);
            Tensor qkv(y.span().subspan(0, first_bytes), DType::BF16, {first, tokens});
            Tensor z(y.span().subspan(first_bytes, y.size() - first_bytes),
                     DType::BF16, {rows - first, tokens});
            ops::detail::pquant_a16_gdn(source, weight, qkv, z, scratch.data(), device.stream());
        } else {
            ops::linear(source, weight, destination, policy, arena, device.execution_view());
        }
        device.synchronize();
        py::array_t<std::uint16_t> result({tokens, rows});
        y.copy_to_host(result.mutable_data(), result.size() * sizeof(std::uint16_t));
        return result;
    };
    return py::make_tuple(prepared.shared_pquant_input_scales, run(baseline), run(prepared));
}

py::array_t<std::uint16_t> packed_a8_residual(
        py::array_t<std::uint8_t, py::array::c_style> codes,
        py::array_t<std::uint16_t, py::array::c_style> input,
        py::array_t<std::uint16_t, py::array::c_style> residual,
        py::array_t<std::uint16_t, py::array::c_style> output_scales, bool interleaved, bool allow_a8) {
    constexpr int panel_rows = 128;
    const int tokens = input.shape(0), columns = input.shape(1), rows = output_scales.size();
    const int panel_bytes = panel_rows * columns * 10 / 32;
    if (rows <= 0 || rows % panel_rows || columns <= 0 || columns % 512 ||
        residual.shape(0) != tokens || residual.shape(1) != rows ||
        codes.size() != std::int64_t(rows) * columns * 10 / 32)
        throw std::invalid_argument("invalid packed A8 residual probe operands");
    std::vector<std::uint32_t> tags(rows / panel_rows);
    std::vector<std::uint16_t> scales(std::size_t(tags.size()) * (panel_rows + columns), 0x3f80);
    for (std::size_t panel = 0; panel < tags.size(); ++panel) {
        tags[panel] = (panel * panel_bytes << 2) | 1u;
        std::copy_n(output_scales.data() + panel * panel_rows, panel_rows,
                    scales.data() + panel * (panel_rows + columns));
    }
    DeviceContext device(0);
    const auto d = device.device();
    DeviceBuffer weights(d, codes.size()), descriptors(d, tags.size() * 4);
    DeviceBuffer channels(d, scales.size() * 2), unity(d, columns * 2);
    DeviceBuffer x(d, input.size() * 2), y(d, residual.size() * 2);
    weights.copy_from_host(codes.data(), codes.size());
    descriptors.copy_from_host(tags.data(), tags.size() * 4);
    channels.copy_from_host(scales.data(), scales.size() * 2);
    unity.copy_from_host(scales.data() + panel_rows, columns * 2);
    x.copy_from_host(input.data(), input.size() * 2);
    y.copy_from_host(residual.data(), residual.size() * 2);

    Weight w{};
    w.device = d;
    w.qtype = QType::PQ_INT8_CHANNEL_BF16;
    w.layout = interleaved ? QuantLayout::PquantChannelM128CompactProductsH512
                           : QuantLayout::PquantChannelM128PackedBalancedH512;
    w.ndim = 2;
    w.n = w.shape[0] = w.padded_shape[0] = rows;
    w.k = w.shape[1] = w.padded_shape[1] = columns;
    w.qdata = weights.data();
    w.qhigh = descriptors.data();
    w.scales = channels.data();
    w.scale_dtype = DType::BF16;
    w.scale_nb[0] = 2;
    w.scale_nb[1] = 2 * (panel_rows + columns);
    w.pre_rotation_scales = w.rotation_signs = unity.data();

    // Leave room for the four per-group peak values used by the short cooperative kernel.
    const std::size_t peak_scratch = std::size_t(tokens) * (columns / 512) * 4 * sizeof(float) + 256;
    const auto activation_bytes = allow_a8
        ? ops::detail::pquant_a8_bytes(rows, columns, tokens, false) + peak_scratch
        : std::size_t(tokens) * columns * sizeof(std::uint16_t) + 256;
    DeviceBuffer scratch(d, activation_bytes);
    MemoryArena arena(scratch.span());
    Tensor source(x.span(), DType::BF16, {columns, tokens});
    Tensor destination(y.span(), DType::BF16, {rows, tokens});
    ops::detail::pquant_add(source, w, destination, arena, device.stream(), allow_a8, false);
    device.synchronize();

    py::array_t<std::uint16_t> result({tokens, rows});
    y.copy_to_host(result.mutable_data(), result.size() * 2);
    return result;
}

py::tuple padded_h512_projection(
    py::array_t<std::int8_t, py::array::c_style> codes,
    py::array_t<std::uint16_t, py::array::c_style> input, bool allow_a8) {
    const int rows = codes.shape(0), columns = codes.shape(1);
    const int tokens = input.shape(0), logical = input.shape(1);
    DeviceContext device(0);
    const auto policy = allow_a8 ? ops::LinearPolicy::AllowA8 : ops::LinearPolicy::A16Only;
    std::vector<std::uint16_t> channels(std::size_t(rows / 128) * (128 + columns), 0x3f80);
    std::vector<std::uint16_t> signs(columns, 0x3f80);
    std::vector<std::uint16_t> padded(std::size_t(columns) * tokens);
    for (int i = 0; i < tokens; ++i)
        std::copy_n(input.data() + i * logical, logical, padded.data() + i * columns);
    DeviceBuffer q(device.device(), codes.size()), x(device.device(), input.size() * 2);
    DeviceBuffer full(device.device(), padded.size() * 2), y(device.device(), std::size_t(rows) * tokens * 2);
    DeviceBuffer scales(device.device(), channels.size() * 2), rotation(device.device(), signs.size() * 2);
    q.copy_from_host(codes.data(), codes.size());
    x.copy_from_host(input.data(), input.size() * 2);
    full.copy_from_host(padded.data(), padded.size() * 2);
    scales.copy_from_host(channels.data(), channels.size() * 2);
    rotation.copy_from_host(signs.data(), signs.size() * 2);
    Weight w{.device=device.device(), .payload=q.data(), .payload_bytes=std::size_t(codes.size()),
        .qtype=QType::PQ_INT8_CHANNEL_BF16, .shape={rows,columns,1,1}, .padded_shape={rows,columns,1,1},
        .ndim=2, .qdata=q.data(), .scales=scales.data(), .rotation_signs=rotation.data(),
        .n=rows, .k=columns, .layout=QuantLayout::PquantChannelM128, .scale_dtype=DType::BF16,
        .scale_ne={128+columns,rows/128,1,1}, .scale_nb={2,2LL*(128+columns),0,0},
        .shared_pquant_input_scales=true};
    const auto capacity = ops::linear_workspace_capacity_bytes(w, policy, tokens, tokens);
    DeviceBuffer scratch(device.device(), capacity + padded.size() * 2 + 256);
    MemoryArena arena(scratch.span());
    const Tensor source(x.span(), DType::BF16, {logical, tokens});
    const Tensor reference(full.span(), DType::BF16, {columns, tokens});
    Tensor output(y.span(), DType::BF16, {rows, tokens});
    py::array_t<std::uint16_t> actual({tokens, rows}), expected({tokens, rows});
    ops::linear_h512(source, w, output, policy, arena, device, device.execution_view(), {true, true});
    device.synchronize();
    y.copy_to_host(actual.mutable_data(), actual.size() * 2);
    ops::linear(reference, w, output, ops::LinearPolicy::A16Only, arena, device.execution_view());
    device.synchronize();
    y.copy_to_host(expected.mutable_data(), expected.size() * 2);
    return py::make_tuple(actual, expected);
}

PYBIND11_MODULE(_a16_projection_probe, m) {
    m.def("project", &project, py::arg("codes"), py::arg("input"), py::arg("rows"),
          py::arg("columns"), py::arg("tokens"), py::arg("scaled") = false, py::arg("split") = false);
    m.def("project_input_scale_domains", &project_input_scale_domains);
    m.def("padded_h512_projection", &padded_h512_projection);
    m.def("packed_a8_residual", &packed_a8_residual, py::arg("codes"), py::arg("input"),
          py::arg("residual"), py::arg("output_scales"), py::arg("interleaved") = false, py::arg("allow_a8") = true);
}
