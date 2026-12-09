#pragma once

#include "shifter/recipes/types/cuda/native/core/memory.h"
#include "shifter/recipes/types/cuda/native/core/weight_view.h"
#include "shifter/recipes/types/cuda/native/core/layout.h"

namespace shifter_native {

namespace ops { struct PackedExpertSlots; }
namespace cuda_slots { struct ExpertSlotLayer; }

inline constexpr std::uint64_t kExpertAbsentOffset = UINT64_MAX;

struct ExpertMatrixEntryLayout {
    LayoutRegion codes, high, scales;
    friend bool operator==(const ExpertMatrixEntryLayout&,
                           const ExpertMatrixEntryLayout&) = default;
};

struct ExpertBankId {
    std::uint32_t index = UINT32_MAX;

    friend bool operator==(ExpertBankId, ExpertBankId) = default;
};

struct ExpertKey {
    ExpertBankId bank;
    std::uint32_t expert = 0;

    friend bool operator==(ExpertKey, ExpertKey) = default;
};

// Rows are measured in the flattened parent, preserving its last (K) axis.
struct WeightBankRegion {
    std::uint64_t row_begin  = 0;
    std::uint32_t count      = 0;
    std::uint64_t rows       = 0;
    std::uint64_t row_stride = 0;

    friend bool operator==(const WeightBankRegion&, const WeightBankRegion&) = default;
};

struct WeightBankPlane {
    std::uint64_t offset        = 0;
    std::uint64_t expert_bytes  = 0;
    std::uint64_t expert_stride = 0;

    friend bool operator==(const WeightBankPlane&, const WeightBankPlane&) = default;
};

// Pointer-free description. Plane offsets refer to the original encoded parent.
struct WeightBankLayout {
    WeightBankRegion region;
    QType format          = QType::BF16;
    QuantLayout layout    = QuantLayout::Contiguous;
    std::uint64_t columns = 0;
    WeightBankPlane codes, high, scales;

    friend bool operator==(const WeightBankLayout&, const WeightBankLayout&) = default;
};

// Borrows immutable backing from the model.
struct WeightBankView {
    const WeightParent* parent = nullptr;
    WeightBankLayout layout;

    [[nodiscard]] ConstMemorySpan plane(const WeightBankPlane& plane, std::uint32_t expert) const;
};

struct ExpertBankSource {
    WeightBankView gate_up;
    WeightBankView down;
    // Optional for CPU-only math; GPU replicas require registered views of both parents.
    CudaHostView gate_up_upload;
    CudaHostView down_upload;
};

// Affine planes use base + expert * stride. Indexed planes use base + offsets[expert].
// A null plane is absent.
struct ExpertMatrixDeviceView {
    const std::byte* codes    = nullptr;
    const std::byte* high     = nullptr;
    const std::byte* scales   = nullptr;
    std::uint64_t code_stride = 0, high_stride = 0, scale_stride = 0;
    const std::uint64_t* offsets = nullptr;
    // Indexed addresses refer into this backing; the owner retains selected entries through
    // execution.
    ConstMemorySpan indexed_storage;
    QType format = QType::BF16;
    const std::byte* rotation_signs = nullptr; // One shared sign domain across this bank.
    int tile_columns = 0;
    const ops::PackedExpertSlots* slots = nullptr;
};

struct ExpertBankDeviceView {
    ExpertMatrixDeviceView gate_up, down;
    std::uint32_t count = 0;
    Device device;
    const cuda_slots::ExpertSlotLayer* cache = nullptr;
};

[[nodiscard]] ExpertMatrixEntryLayout plan_expert_matrix(LayoutBuilder&, const WeightBankLayout&);
[[nodiscard]] ExpertMatrixDeviceView indexed_weight_matrix(const WeightParent&,
                                                           const std::uint64_t* offsets,
                                                           ConstMemorySpan storage);

[[nodiscard]] WeightBankLayout describe_weight_bank(const WeightGeometry& geometry,
                                                    const WeightBankRegion& region);
[[nodiscard]] WeightBankView bind_weight_bank(const WeightParent& parent,
                                              const WeightBankLayout& layout);
[[nodiscard]] Weight matrix_weight(const WeightBankView& bank, std::uint32_t expert);
// Borrows resident CUDA planes; performs no allocation.
[[nodiscard]] ExpertMatrixDeviceView device_weight_bank(const WeightBankView& bank);
[[nodiscard]] ExpertBankDeviceView device_expert_bank(const WeightBankView& gate_up,
                                                      const WeightBankView& down);

} // namespace shifter_native
