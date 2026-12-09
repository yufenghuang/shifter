#include "shifter/recipes/shifter/qwen4_moe/native/program_impl.h"

namespace shifter_native::models::qwen4_moe {

void Program::Impl::ensure_index(std::span<const int> index_slots, int blocks) {
    if (protected_index) blocks = (blocks + 3) / 4 * 4;
    blocks = std::min(blocks, index_storage_blocks());
    std::size_t growth = 0;
    for (int slot : index_slots) visit_index_planes(slot, [&](const DemandDeviceBuffer& plane, std::size_t stride) {
        growth += plane.growth(std::size_t(blocks) * stride);
    });
    if (!growth) return;
    auto free = device_available();
    if (free < growth + runtime_headroom() && (weights.residency().experts_tiered() || weights.residency().file_expert_slots()) && !warming) {
        rebudget(false, growth, true, false);
        free = device_available();
    }
    if (free < growth) throw LowMemory("Qwen4 index pages", growth - free);
    for (int slot : index_slots) visit_index_planes(slot, [&](DemandDeviceBuffer& plane, std::size_t stride) {
        plane.ensure(std::size_t(blocks) * stride, context.stream());
    });
}

std::array<void*, 3> Program::Impl::index_buffers(int slot, LayerState& state) {
    if (slot == active) return {state.index_keys.data(), state.index_blocks.data(), state.index_scales.data()};
    auto& other = slots[slot];
    if (&state == &draft_layer)
        return {other.draft_keys.data(), other.draft_blocks.data(), other.draft_scales.data()};
    const auto i = std::size_t(&state - layers.data());
    return {other.keys[i].data(), other.blocks[i].data(), other.scales[i].data()};
}

} // namespace shifter_native::models::qwen4_moe
