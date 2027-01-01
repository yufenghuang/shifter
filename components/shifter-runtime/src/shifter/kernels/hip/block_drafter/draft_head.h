#pragma once

#include "shifter/kernels/hip/linear/pquant/materialize.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace shifter_native::ops {

/// The shared draft head (design.md 6.5) for a method that takes the best token of a hidden row, such as MTP: the base vocabulary and the
/// sequence's context rows screened by a 2-bit proxy, the best 32 scored again with the packed rows of the target's output head.
/// DFlash2 runs the same kernels inside its chain (pass/drafter.hip).
struct DraftHeadSetup {
    PackedRows head;                          // the target's output head, 2,048 columns: SQ6 or SQ8 rows in bit planes (kHeadPlanes)
    PackedRowEncoding encoding = PackedRowEncoding::SQ6;
    std::span<const std::int32_t> ids;        // the base vocabulary, a multiple of 16 tokens
    int vocabulary = 0, sequences = 1, device = 0;
};

class DraftHead {
public:
    static constexpr int kContext = 1024, kMostRows = 32;
    explicit DraftHead(const DraftHeadSetup& setup);
    ~DraftHead();
    /// Bring a sequence's context rows up to date with its text; nothing is launched when they did not change. Not part of a recorded graph.
    void refresh(int sequence, std::span<const int> history, int pending, hipStream_t stream);
    /// Forget a sequence's text.
    void reset(int sequence);
    /// The best token of every hidden row (bf16 [sequences.size()][2048]), row i for sequences[i], into `winners`. `share`, or null: the softmax
    /// share of row 0's winner. The kernels are links of a chain; every buffer is the head's own.
    void propose(const void* hidden, std::span<const int> sequences, std::int32_t* winners, float* share, hipStream_t stream) const;
    [[nodiscard]] int rows() const;           // of the base vocabulary
    [[nodiscard]] std::size_t device_bytes() const;
    [[nodiscard]] static std::size_t required_bytes(std::size_t base_rows, int sequences);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace shifter_native::ops
