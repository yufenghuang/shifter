// SPDX-License-Identifier: Apache-2.0
#include "shifter/kernels/cuda/linear/pquant/balanced_three.h"
#include "shifter/kernels/cuda/linear/pquant/a4.h"
#include "shifter/recipes/types/cuda/device_compatibility.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/weight_view.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace shifter_native::ops::detail {
DeviceBuffer shi4_three_prepare(const Weight&, cudaStream_t);
}

namespace {
using namespace shifter_native;
namespace ops_detail = shifter_native::ops::detail;

std::uint16_t bf16(float value) {
    auto word = std::bit_cast<std::uint32_t>(value);
    return std::uint16_t((word + 0x7fff + ((word >> 16) & 1)) >> 16);
}

float fp32(std::uint16_t value) {
    return std::bit_cast<float>(std::uint32_t(value) << 16);
}

void check_projection(DeviceContext& device, int rows, int columns, int tokens) {
    const std::array<std::uint64_t, 2> shape{std::uint64_t(rows), std::uint64_t(columns)};
    auto geometry = weight_geometry(QType::PQ_INT4_G8_INT4_BF16,
                                    QuantLayout::Shi4BalancedTwoDomains, shape);
    std::vector<std::byte> raw(geometry.bytes);
    for (std::size_t i = 0; i < geometry.scale_offset; ++i)
        raw[i] = std::byte((i * 73 + i / 13) & 255);
    auto* scales = reinterpret_cast<std::uint16_t*>(raw.data() + geometry.scale_offset);
    for (int i = 0; i < rows; ++i) scales[i] = bf16(.001f * (1 + i % 7));
    auto* signs = scales + rows;
    for (int i = 0; i < columns; ++i) signs[i] = bf16(i % 3 ? 1.f : -1.f);
    for (int d = 0; d < 2; ++d)
        for (int i = 0; i < columns; ++i) {
            signs[(1 + 2*d) * columns + i] = bf16((d ? .75f : 1.f) + (i % 7) * .03125f);
            signs[(2 + 2*d) * columns + i] = bf16((d ? 1.25f : .5f) + (i % 11) * .0625f);
        }

    DeviceBuffer payload(device.device(), raw.size());
    payload.copy_from_host(raw.data(), raw.size());
    WeightParent parent{geometry, device.device(), static_cast<const std::byte*>(payload.data())};
    auto full = native_weight({{shape[0], shape[1]}, {{&parent, 0, shape[0] * shape[1]}}});
    full.shi_three_base_clip[0] = .625f;
    full.shi_three_base_clip[1] = .875f;
    full.shi_three_sum_clip[0] = .75f;
    full.shi_three_sum_clip[1] = 1.f;
    auto aux = ops_detail::balanced_three_prepare(full, device.stream());
    full.shi_three_aux = aux.data();

    std::vector<std::uint16_t> host_input(std::size_t(columns) * tokens);
    for (std::size_t i = 0; i < host_input.size(); ++i)
        host_input[i] = bf16(std::sin(float(i)) + .25f * std::cos(float(i) / 31.f));
    DeviceBuffer input(device.device(), host_input.size() * 2);
    input.copy_from_host(host_input.data(), host_input.size() * 2);
    Tensor x(input.span(), DType::BF16, {columns, tokens});
    const int half = rows / 2;
    const std::size_t elements = std::size_t(half) * tokens;
    DeviceBuffer fused_out(device.device(), elements * 2);
    Tensor output(fused_out.span(), DType::BF16, {half, tokens});
    const auto scratch_bytes = ops_detail::balanced_three_workspace_bytes(rows, columns, tokens);
    DeviceBuffer scratch(device.device(), scratch_bytes);
    MemoryArena arena(scratch.span());
    ops_detail::balanced_three_projection(x, full, output, arena, device.stream(), 2);
    device.synchronize();
    std::vector<std::uint16_t> actual(elements);
    fused_out.copy_to_host(actual.data(), elements * 2);

    std::array<std::vector<std::uint16_t>, 2> separate;
    for (int d = 0; d < 2; ++d) {
        const std::uint64_t start = std::uint64_t(d) * half * columns;
        const auto end = start + std::uint64_t(half) * columns;
        auto part = native_weight({{std::uint64_t(half), shape[1]}, {{&parent, start, end}}});
        part.shi_three_base_clip[0] = full.shi_three_base_clip[d];
        part.shi_three_sum_clip[0] = full.shi_three_sum_clip[d];
        auto part_aux = ops_detail::balanced_three_prepare(part, device.stream());
        part.shi_three_aux = part_aux.data();
        ops_detail::balanced_three_projection(x, part, output, arena, device.stream(), 0);
        device.synchronize();
        separate[d].resize(elements);
        fused_out.copy_to_host(separate[d].data(), elements * 2);
    }
    double error = 0., reference = 0.;
    for (std::size_t i = 0; i < elements; ++i) {
        const float gate = fp32(separate[0][i]);
        const float up = fp32(separate[1][i]);
        const float expected = gate / (1.f + std::exp(-gate)) * up;
        const float delta = fp32(actual[i]) - expected;
        error += delta * delta;
        reference += expected * expected;
    }
    auto relative = std::sqrt(error / reference);
    if (!std::isfinite(relative) || relative > .01 || arena.peak_used() > scratch_bytes)
        throw std::runtime_error("balanced fused projection differs from separate domains");
    if (ops_detail::shi4_three_plane_operands(full, 2)) {
        auto tuned = full;
        auto tuned_aux = ops_detail::shi4_three_prepare(tuned, device.stream());
        tuned.shi_three_aux = tuned_aux.data();
        const auto tuned_bytes = ops_detail::shi4_three_workspace_bytes(rows, columns, tokens);
        DeviceBuffer tuned_scratch(device.device(), tuned_bytes);
        MemoryArena tuned_arena(tuned_scratch.span());
        ops_detail::shi4_three_projection(x, tuned, output, tuned_arena, device.stream(), 2);
        device.synchronize();
        std::vector<std::uint16_t> tuned_output(elements);
        fused_out.copy_to_host(tuned_output.data(), elements * 2);
        double squared_error = 0., squared_norm = 0.;
        for (std::size_t i = 0; i < elements; ++i) {
            const float reference = fp32(actual[i]);
            const float delta = fp32(tuned_output[i]) - reference;
            squared_error += delta * delta;
            squared_norm += reference * reference;
        }
        const double relative_error = std::sqrt(squared_error / squared_norm);
        std::cout << "RTX 5090 gate/up T=" << tokens
                  << " relative_error=" << relative_error
                  << " scratch=" << tuned_arena.peak_used() << '/' << tuned_bytes << std::endl;
        if (!std::isfinite(relative_error) || relative_error > .01 ||
            tuned_arena.peak_used() > tuned_bytes)
            throw std::runtime_error("tuned balanced projection differs from the general binding");
    }
    const auto tile_bytes = std::size_t(rows) * columns * 9 / 16;
    const auto properties = shifter_binding::device_properties(device.device().index());
    const bool three_stage = ops_detail::supports_balanced_three_stage_wide(full, 2, tokens, properties);
    DeviceBuffer tiled_scratch(device.device(), tile_bytes);
    ops_detail::prepare_balanced_tiled_weight(full, tiled_scratch.data(), tiled_scratch.size(),
                                              device.stream());
    ops_detail::balanced_three_projection(x, full, output, arena, device.stream(), 2);
    device.synchronize();
    std::vector<std::uint16_t> tiled(elements);
    fused_out.copy_to_host(tiled.data(), elements * 2);
    if (actual != tiled)
        throw std::runtime_error("tiled balanced projection changed the numerical result");
    if (three_stage) {
        full.shi_three_stage_wide = true;
        ops_detail::balanced_three_projection(x, full, output, arena, device.stream(), 2);
        device.synchronize();
        fused_out.copy_to_host(tiled.data(), elements * 2);
        if (actual != tiled)
            throw std::runtime_error("three-stage gate/up changed the BF16 output");
    }
    std::uint64_t checksum = 14695981039346656037ULL;
    for (std::uint16_t word : actual) {
        checksum ^= word;
        checksum *= 1099511628211ULL;
    }
    std::cout << rows << 'x' << columns << " T=" << tokens << " relative_error=" << relative
              << " checksum=" << checksum << " scratch=" << arena.peak_used() << '/' << scratch_bytes << '\n';
}

void check_down_projection(DeviceContext& device, int tokens) {
    constexpr int rows = 5120, columns = 17408;
    const std::array<std::uint64_t, 2> shape{rows, columns};
    auto geometry = weight_geometry(QType::PQ_INT4_G8_INT4_BF16,
                                    QuantLayout::Shi4BalancedOneDomain, shape);
    std::vector<std::byte> raw(geometry.bytes);
    for (std::size_t i = 0; i < geometry.scale_offset; ++i)
        raw[i] = std::byte((i * 73 + i / 13) & 255);
    auto* scales = reinterpret_cast<std::uint16_t*>(raw.data() + geometry.scale_offset);
    for (int i = 0; i < rows; ++i) scales[i] = bf16(.001f * (1 + i % 7));
    auto* signs = scales + rows;
    for (int i = 0; i < columns; ++i) {
        signs[i] = bf16(i % 3 ? 1.f : -1.f);
        signs[columns + i] = bf16(1.f + (i % 7) * .03125f);
        signs[2*columns + i] = bf16(.5f + (i % 11) * .0625f);
    }
    DeviceBuffer payload(device.device(), raw.size());
    payload.copy_from_host(raw.data(), raw.size());
    WeightParent parent{geometry, device.device(), static_cast<const std::byte*>(payload.data())};
    auto weight = native_weight({{rows, columns}, {{&parent, 0, std::uint64_t(rows) * columns}}});
    const bool rtx5090 = ops_detail::shi4_three_plane_operands(weight, 1);
    const auto properties = shifter_binding::device_properties(device.device().index());
    const bool three_stage = ops_detail::supports_balanced_three_stage_wide(weight, 1, tokens, properties);
    if (!rtx5090 && !three_stage) return;
    weight.shi_three_base_clip[0] = .625f;
    weight.shi_three_sum_clip[0] = .75f;

    std::vector<std::uint16_t> host_input(std::size_t(columns) * tokens);
    for (std::size_t i = 0; i < host_input.size(); ++i)
        host_input[i] = bf16(std::sin(float(i)) + .25f * std::cos(float(i) / 31.f));
    DeviceBuffer input(device.device(), host_input.size() * 2);
    input.copy_from_host(host_input.data(), host_input.size() * 2);
    Tensor x(input.span(), DType::BF16, {columns, tokens});
    const auto elements = std::size_t(rows) * tokens;
    DeviceBuffer storage(device.device(), elements * 2);
    Tensor out(storage.span(), DType::BF16, {rows, tokens});
    const std::vector<std::uint16_t> residual(elements, bf16(.125f));

    auto general_aux = ops_detail::balanced_three_prepare(weight, device.stream());
    const auto run = [&](bool tuned, const DeviceBuffer& aux, std::vector<std::uint16_t>& result) {
        storage.copy_from_host(residual.data(), elements * 2);
        weight.shi_three_aux = aux.data();
        const auto bytes = tuned ? ops_detail::shi4_three_workspace_bytes(rows, columns, tokens)
                                 : ops_detail::balanced_three_workspace_bytes(rows, columns, tokens);
        DeviceBuffer scratch(device.device(), bytes);
        MemoryArena arena(scratch.span());
        if (tuned) ops_detail::shi4_three_projection(x, weight, out, arena, device.stream(), 1);
        else ops_detail::balanced_three_projection(x, weight, out, arena, device.stream(), 1);
        device.synchronize();
        storage.copy_to_host(result.data(), elements * 2);
    };
    std::vector<std::uint16_t> general(elements), tuned(elements);
    run(false, general_aux, general);
    if (three_stage) {
        DeviceBuffer tiled_scratch(device.device(), std::size_t(rows) * columns * 9 / 16);
        weight.shi_three_aux = general_aux.data();
        ops_detail::prepare_balanced_tiled_weight(weight, tiled_scratch.data(), tiled_scratch.size(),
                                                  device.stream());
        weight.shi_three_stage_wide = true;
        run(false, general_aux, tuned);
        if (general != tuned)
            throw std::runtime_error("three-stage down projection changed the BF16 residual");
        return;
    }
    auto tuned_aux = ops_detail::shi4_three_prepare(weight, device.stream());
    run(true, tuned_aux, tuned);
    double error = 0., norm = 0.;
    for (std::size_t i = 0; i < elements; ++i) {
        const float reference = fp32(general[i]);
        const float delta = fp32(tuned[i]) - reference;
        error += delta * delta;
        norm += reference * reference;
    }
    const auto relative = std::sqrt(error / norm);
    std::cout << "RTX 5090 down T=" << tokens << " relative_error=" << relative << std::endl;
    if (!std::isfinite(relative) || relative > .01)
        throw std::runtime_error("tuned balanced down projection differs from the general binding");
}
}

int main() {
    DeviceContext device(0);
    for (const auto tokens : {128, 137, 1024, 1025}) {
        check_down_projection(device, tokens);
        check_projection(device, 34816, 5120, tokens);
        check_projection(device, 512, 6144, tokens);
        check_projection(device, 512, 2560, tokens);
    }
    for (const auto tokens : {2177, 4096}) {
        check_down_projection(device, tokens);
        check_projection(device, 34816, 5120, tokens);
    }
}
