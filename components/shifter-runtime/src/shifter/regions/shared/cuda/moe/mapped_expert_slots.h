#pragma once

#include "shifter/recipes/types/cuda/native/core/weight_bank.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/regions/shared/cuda/expert_slots.h"
#include <array>

namespace shifter_native::models::moe {

// A binding for affine, channel-quantized expert banks with mapped host backing.
// A miss that cannot claim a slot reads the original registered operand.
class MappedExpertSlots {
public:
    static bool supported(const WeightBankLayout&);
    static std::size_t slot_bytes(const WeightBankLayout&);

    MappedExpertSlots(const ExpertBankSource&, Device, int slots, cuda_slots::SlotPolicy policy);
    [[nodiscard]] ExpertBankDeviceView view() const { return view_; }

private:
    std::array<DeviceBuffer, 6> planes_;
    DeviceBuffer state_, records_, operand_views_, epoch_;
    ExpertBankDeviceView view_;
};

} // namespace shifter_native::models::moe
