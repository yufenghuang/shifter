#pragma once

#include "drafter.h"

// The launches of the experimental baseline's drafter, between the ones of drafter.hip: matrices of INT8 codes in a Hadamard basis of
// 128 columns with a scale for every 128 columns, and an activation scale for every 128 columns. Only for BlockDrafterSetup::grouped.
namespace shifter_native::ops::pass::grouped {

inline constexpr int kScaleColumns = 128, kWidestInput = kDraftLayers * 2048, kGatedColumns = 6144;
inline constexpr int kGatedCounters = kGatedColumns / kScaleColumns * 64;

// Each returns 0, or a launch error. The context, from its concatenated taps.
int context(const BlockDrafterSetup& setup, const std::uint8_t* weights, const DraftBuffers& buffers, DraftStep step, hipStream_t stream);
// A layer up to its queries, keys and values; then, after the attention, the rest of it and the norm of the next.
int layer_in(const BlockDrafterSetup& setup, const std::uint8_t* weights, const DraftBuffers& buffers, DraftStep step, int layer, hipStream_t stream);
int layer_out(const BlockDrafterSetup& setup, const std::uint8_t* weights, const DraftBuffers& buffers, int layer, hipStream_t stream);
int selector_gate(const BlockDrafterSetup& setup, const std::uint8_t* weights, const DraftBuffers& buffers, hipStream_t stream);

} // namespace shifter_native::ops::pass::grouped
