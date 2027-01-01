#include "hip/hip_runtime.h"
#include "shifter/regions/shared/hip/moe/mapped_expert_slots.h"
#include "shifter/regions/shared/hip/expert_slots.h"
#include "shifter/kernels/hip/linear/pquant/materialize.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <vector>

namespace shifter_native::models::moe {

bool MappedExpertSlots::supported(const WeightBankLayout& bank) {
    switch (bank.layout) {
    case QuantLayout::PquantChannelM128:
        break;
    default:
        return false;
    }
    switch (bank.format) {
    case QType::PQ_INT8_CHANNEL_BF16:
    case QType::PQ_INT4_G8_A1S1_BF16:
    case QType::PQ_INT5_G8_A1S1_BF16:
    case QType::PQ_INT6_G8_A1S1_BF16:
        break;
    default:
        return false;
    }
    if (bank.region.count < 2 || bank.region.count > unsigned(cuda_slots::kMaxSlotExperts))
        return false;
    for (auto plane : {bank.codes, bank.high, bank.scales}) {
        if (plane.expert_bytes && (plane.expert_stride != plane.expert_bytes ||
                                  plane.expert_stride % 16 || plane.offset % 16))
            return false;
    }
    return bank.codes.expert_bytes && bank.scales.expert_bytes;
}

std::size_t MappedExpertSlots::slot_bytes(const WeightBankLayout& matrix) {
    return matrix.codes.expert_stride + matrix.high.expert_stride + matrix.scales.expert_stride;
}

MappedExpertSlots::MappedExpertSlots(const ExpertBankSource& source, Device device, int slots,
                                     cuda_slots::SlotPolicy policy) {
    const auto count = source.gate_up.layout.region.count;
    if (!supported(source.gate_up.layout) || !supported(source.down.layout) ||
        count != source.down.layout.region.count || slots < 1 || unsigned(slots) > count ||
        !source.gate_up_upload.device_address || !source.down_upload.device_address)
        throw std::invalid_argument("unsupported mapped expert slot bank");

    // The first four arrays use logical expert IDs as indices. The remaining
    // fields hold epochs, quota, and the resolved copy jobs for each invocation.
    std::vector<int> state(4 * count + 5 + 2 * count, 0);
    std::fill_n(state.data(), 2 * count, -1);
    state[4 * count + 3] = slots;
    state_ = DeviceBuffer(device, state.size() * sizeof(int));
    state_.copy_from_host(state.data(), state_.size());
    auto* data = static_cast<int*>(state_.data());

    cuda_slots::ExpertSlotLayer layer{};
    layer.policy = policy;
    layer.slot_of_expert = data;
    layer.expert_of_slot = data + count;
    layer.stamp = reinterpret_cast<unsigned*>(data + 2 * count);
    // Slot stamps and decayed heat use separate fields.
    layer.clock = reinterpret_cast<unsigned*>(data + 4 * count);
    layer.quota = data + 4 * count + 3;
    layer.jobs = data + 4 * count + 4;
    layer.heat = reinterpret_cast<float*>(data + 3 * count);
    DeviceBuffer epoch(device, count * sizeof(unsigned));
    epoch.fill(0);
    layer.heat_epoch = static_cast<unsigned*>(epoch.data());

    std::array<ops::PackedExpertSlots, 2> views{};
    const auto bind = [&](const WeightBankView& bank, const CudaHostView& upload, int side) {
        const auto* mapped = static_cast<const std::byte*>(upload.device_address);
        const auto& layout = bank.layout;
        const auto plane = [&](const WeightBankPlane& field, int index) {
            if (!field.expert_bytes) return static_cast<const std::uint8_t*>(nullptr);
            auto& allocation = planes_[3 * side + index];
            allocation = DeviceBuffer(device, slots * field.expert_stride);
            auto* target = static_cast<std::uint8_t*>(allocation.data());
            layer.planes[layer.plane_count++] = {
                reinterpret_cast<const std::uint8_t*>(mapped + field.offset), target,
                static_cast<long long>(field.expert_stride), -1};
            return static_cast<const std::uint8_t*>(target);
        };
        views[side] = {layer.slot_of_expert, plane(layout.codes, 0), plane(layout.high, 1),
                       plane(layout.scales, 2), static_cast<long long>(layout.codes.expert_stride),
                       static_cast<long long>(layout.high.expert_stride),
                       static_cast<long long>(layout.scales.expert_stride)};
        ExpertMatrixDeviceView out;
        out.codes = mapped + layout.codes.offset;
        out.high = layout.high.expert_bytes ? mapped + layout.high.offset : nullptr;
        out.scales = mapped + layout.scales.offset;
        out.code_stride = layout.codes.expert_stride;
        out.high_stride = layout.high.expert_stride;
        out.scale_stride = layout.scales.expert_stride;
        out.format = layout.format;
        if (bank.parent->geometry.layout == QuantLayout::PquantChannelM128H512)
            out.rotation_signs = mapped + bank.parent->geometry.bytes - layout.columns * 2;
        return out;
    };
    view_ = {bind(source.gate_up, source.gate_up_upload, 0),
             bind(source.down, source.down_upload, 1), count, device};
    operand_views_ = DeviceBuffer(device, sizeof(views));
    operand_views_.copy_from_host(views.data(), sizeof(views));
    auto* table = static_cast<const ops::PackedExpertSlots*>(operand_views_.data());
    view_.gate_up.slots = table;
    view_.down.slots = table + 1;
    records_ = DeviceBuffer(device, sizeof(layer));
    records_.copy_from_host(&layer, sizeof(layer));
    view_.cache = static_cast<const cuda_slots::ExpertSlotLayer*>(records_.data());
    epoch_ = std::move(epoch);
}

} // namespace shifter_native::models::moe
