#pragma once
// A greedy verifier needs the best token of a hidden row, not every score. The screened head scores the whole vocabulary with a 1-bit copy of
// the output head, fitted once at load, and scores the rows near the top again with the head's own rows and arithmetic (head_link of
// linear/pquant/materialize.cu). The same strategy as kernels/cuda/linear/pquant/screened_head.h, on this pass's tiles and chain.
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "shifter/kernels/hip/linear/pquant/materialize.h"
#include "shifter/native/host/screened_head.h"

namespace shifter_native::ops::pass {

struct ScreenedHead {
    static constexpr int kWidth = 2048, kColumns = ScreenedHeadPlan::kColumns;
    /// The copy: the sign of every weight and one FP16 scale for every 128. `rows` is a multiple of 16.
    static constexpr std::size_t proxy_bytes(std::size_t rows) { return rows * (kWidth / 8 + kWidth / 128 * 2); }
    /// The columns' best approximate scores and the shortlist.
    static constexpr std::size_t scratch_bytes(std::size_t rows) { return 256 + rows * sizeof(std::int32_t); }
    /// INT8 activation of one column, with one scale a column behind all of them.
    static constexpr std::size_t activation_bytes(int columns) { return std::size_t(columns) * (kWidth + 16); }
    /// A row is scored again when its approximate score is within `margin` logits of the best one (see the CUDA header for the evidence).
    float margin = ScreenedHeadPlan::kMargin;
    void* proxy = nullptr;
    void* scratch = nullptr;
    int rows = 0;
    [[nodiscard]] explicit operator bool() const { return proxy; }
};

/// Whether the head's rows are in the form that both functions below take: SQ6 or SQ8 in bit planes.
bool in_planes(const PackedRows& head_rows, PackedRowEncoding encoding);
/// Fit the copy to the head's rows, in the basis they are stored in.
hipError_t fit_screened_head(const ScreenedHead& head, const PackedRows& head_rows, PackedRowEncoding encoding, hipStream_t stream);
/// Links of the pass's chain: `input` (FP32 [columns][2048], the head's basis) as BF16 into `rounded` and as INT8 into `activation`; approximate
/// BF16 scores of all rows into `scores` [columns][rows]; the shortlist; the exact scores of its rows in their place. `head_rows`: SQ6 or SQ8
/// in bit planes. `live`, or null: the columns from there on stay approximate (RoundRecord::live). hipErrorNotSupported, with nothing launched, for another form or a stream without a chain.
hipError_t screen_head(const ScreenedHead& head, const PackedRows& head_rows, PackedRowEncoding encoding, const float* input, int columns,
                       void* rounded, void* activation, void* scores, hipStream_t stream, const std::int32_t* live = nullptr);
/// Qualification: compare the best row of `exact` with that of `screened`. `audit`: five counters (rows, best row on the shortlist, same best
/// row, shortlisted rows, passes).
hipError_t audit_screened_head(const ScreenedHead& head, const void* exact, const void* screened, int columns, std::uint64_t* audit, hipStream_t stream);

} // namespace shifter_native::ops::pass
