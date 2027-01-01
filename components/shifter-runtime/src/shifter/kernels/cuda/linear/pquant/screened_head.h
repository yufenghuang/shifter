#pragma once
// A greedy verifier needs the best token of a hidden row, not every score. The screened head scores the whole vocabulary with a 1-bit copy
// of the output head, fitted once at load, and scores the rows near the top again with the packed rows and the arithmetic of the full head
// (project_listed_rows). Any packed encoding can be fitted: the fit reads BF16 rows of the head's own basis.

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

#include "shifter/native/host/screened_head.h"

namespace shifter_native::ops {

struct ScreenedHead {
    static constexpr int kWidth = 2048, kColumns = ScreenedHeadPlan::kColumns;
    /// The copy: the sign of every weight and one FP16 scale for every 128. `rows` is a multiple of 16.
    static constexpr std::size_t proxy_bytes(std::size_t rows) { return rows * (kWidth / 8 + kWidth / 128 * 2); }
    /// Histogram, thresholds and shortlist. Zeroed once before the first use.
    static std::size_t scratch_bytes(std::size_t rows);
    /// INT8 activation of one column with one scale, which stands with an offset for every 32 values behind the codes.
    static constexpr std::size_t activation_bytes(int columns) { return std::size_t(columns) * (kWidth + kWidth / 32 * 8); }

    /// A row is scored again when its approximate score is within `margin` logits of (a lower bound on) the `keep`-th best one. On six
    /// prompts margin 4 missed the exact best row 14 times in 3,902 and margin 5 five times in 3,906; 8 missed none of 4,064 and 10 none of
    /// 29,192 on 24 prompts (two checkpoints). Margin 10 lists about 1,000 of 248,320 rows a pass, 16 about a fifth of them.
    int keep = 1;
    float margin = ScreenedHeadPlan::kMargin;
    void* proxy = nullptr;
    void* scratch = nullptr;
    int rows = 0;
    [[nodiscard]] explicit operator bool() const { return proxy; }
};

/// Fit rows first .. first + count - 1 from their BF16 values. The code plane starts zeroed.
cudaError_t fit_screened_head(const ScreenedHead& head, const void* values, int first, int count, cudaStream_t stream);
/// `input` (FP32 [columns][2048], the head's basis) as BF16 for the packed rows and as INT8 for the copy.
cudaError_t prepare_screened_head(const float* input, int columns, void* rounded, void* activation, cudaStream_t stream);
/// Approximate BF16 scores of all rows into `scores` [columns][rows], and the shortlist behind them.
cudaError_t screen_head(const ScreenedHead& head, const void* activation, int columns, void* scores, cudaStream_t stream);
/// Device addresses of the shortlist: its length (int) and its row numbers.
const std::int32_t* shortlist_count(const ScreenedHead& head);
const std::int32_t* shortlist_rows(const ScreenedHead& head);

/// Qualification: compare the best row of `exact` with that of `screened`. `audit`: five counters (rows, best row on the shortlist,
/// same best row, shortlisted rows, passes).
cudaError_t audit_screened_head(const ScreenedHead& head, const void* exact, const void* screened, int columns, std::uint64_t* audit,
                                cudaStream_t stream);

} // namespace shifter_native::ops
