#pragma once
#include "shifter/kernels/hip/linear/pquant/a8.h"
#include "shifter/kernels/hip/linear/pquant/dispatch.h"
#include "shifter/kernels/hip/linear/pquant/products/products.h"

#include "shifter/regions/shared/hip/gdn_input/plan.h"

namespace shifter_native::ops::detail::gdn_input {

struct Scratch {
    Tensor projected;
    MemorySpan pair_backing{};
    PquantA8Workspace integer{};
};

// The same allocation recipe runs on WorkspaceLayoutBuilder and on the call-local arena.
template <class Allocator>
Scratch allocate_workspace(Allocator& allocator, const WeightProfile& weights, ProjectionPlan plan,
                           std::int32_t columns, bool materialized_snapshot = false,
                           const WeightOperands* prepared = nullptr) {
    Scratch out;
    if (materialized_snapshot)
        out.projected = allocator.alloc(DType::BF16, {weights.geometry.channels(), columns}, 256);
    const auto extra = [&](const Weight* weight, int packed_bits) -> std::size_t {
        if (!weight) return 0;
        if (a1s1_tiled(*weight) && (columns < 3 || columns > 8))
            return std::size_t(weight->n) * weight->k * (4 * packed_bits + 1) / 32 + 256;
        if (weight->signed_product_count)
            return signed_products_use_a4(*weight, columns)
                ? std::size_t(columns) * (weight->n * 2 + weight->k + 64) + 1024 +
                  signed_product_a4_weight_scratch(*weight)
                : signed_product_a8_scratch(*weight);
        return 0;
    };
    if (weights.format == Format::PquantPair) {
        const auto additional = prepared ? extra(prepared->first, 4) + extra(prepared->second, 5) : 0;
        out.pair_backing = allocator.alloc_bytes(
            pquant_pair_capacity(4096, 12288, 5120, columns, columns, allows_a4(weights.policy))
                + additional, 256);
    }
    if (weights.format == Format::PquantInt8 && weights.signed_h512) {
        const auto& g = weights.geometry;
        out.pair_backing = allocator.alloc_bytes(
            pquant_capacity(QType::PQ_INT8_CHANNEL_BF16, g.channels()+g.value_rows,
                            g.input_rows, columns, columns, false) +
            (prepared ? extra(prepared->first, 8) : 0), 256);
        return out;
    }
    if (plan.compute == Compute::A8 && weights.format == Format::PquantInt8) {
        out.integer = allocate_pquant_a8(allocator, weights.geometry.channels() + weights.geometry.value_rows,
                                          weights.geometry.input_rows, columns, true);
    }
    if(plan.compute == Compute::BF16 && weights.format == Format::PquantInt8) {
        auto x=allocator.alloc_bytes(std::size_t(columns)*weights.geometry.input_rows*2*2,256);
        out.integer.codes=static_cast<signed char*>(x.data);
    }
    return out;
}

inline std::size_t workspace_bytes(const WeightProfile& weights, ProjectionPlan plan,
                                   std::int32_t columns, bool materialized_snapshot = false,
                                   const WeightOperands* prepared = nullptr) {
    WorkspaceLayoutBuilder layout;
    (void)allocate_workspace(layout, weights, plan, columns, materialized_snapshot, prepared);
    return layout.peak_bytes(1);
}

} // namespace shifter_native::ops::detail::gdn_input
