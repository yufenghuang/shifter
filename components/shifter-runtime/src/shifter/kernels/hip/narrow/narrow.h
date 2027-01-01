#pragma once

#include "shifter/kernels/hip/linear/pquant/packed_hyperconnection.h"

// Kernels of narrow windows: one to eight rows of one step, most of whose time goes into reading weights. Each is a link of a chain
// (core/chain.h): its blocks ask for their weights first and then wait for the launch in front, so weights arrive while earlier
// launches still run. The structure comes from Radiance (Apache-2.0); the weight formats and their arithmetic are Shifter's.
namespace shifter_native::ops::narrow {

inline constexpr int kRows = 8;

struct MixerScratch {
    float* partial;              // mixer_partial_floats(rows)
    float* scale;                // 4 a row
    unsigned int* counters;      // three words, zero before the first launch and again after every one
};
inline constexpr int mixer_partial_floats(int rows) { return rows * 16 * (256 + 4); }

// residual[row][stream] += 2 sigmoid(gates[row][stream] / 4) * value[row], BF16, 2048 channels, four streams.
hipError_t write_residual(const void* value, const void* gates, void* residual, int rows, hipStream_t stream);
// The read of an SQ8 mixer whose down and inject matrices carry the signed H512. `injection` null: no gates.
hipError_t read_mixer(const PackedHcRead& args, MixerScratch scratch, int rows, hipStream_t stream);

} // namespace shifter_native::ops::narrow
