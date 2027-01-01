#include "shifter/kernels/hip/linear/pquant/a8.h"
#include "shifter/kernels/hip/linear/topk/dispatch.h"

#include <stdexcept>

namespace shifter_native::ops::detail {
LinearTopKProfile select_linear_topk_profile(QType qtype, std::int32_t head_rows,
                                             std::int32_t input_rows) {
    if (input_rows != kLinearTopKHidden) {
        throw std::invalid_argument("linear_topk: unsupported head profile");
    }
    if(head_rows==kLinearTopKFullRows && qtype==QType::PQ_INT8_CHANNEL_BF16) return LinearTopKProfile::PquantFull;
    throw std::invalid_argument("linear_topk: unsupported head profile");
}

LinearTopKPlan select_linear_topk(LinearTopKProfile profile, int columns) {
    if (columns < 1 || columns > kLinearTopKMaxChunkColumns)
        throw std::invalid_argument("linear_topk: invalid internal chunk size");
    switch (profile) {
    case LinearTopKProfile::PquantFull:
        return {select_topk_pquant_n248320_k5120_sliced(columns),128};
    }
    throw std::logic_error("linear_topk: unknown profile");
}

std::size_t linear_topk_capacity(LinearTopKProfile profile, int head_rows, int min_columns,
                                 int max_columns) {
    if (min_columns < 1 || max_columns < min_columns)
        throw std::invalid_argument("linear_topk workspace: invalid column interval");
    WorkspaceLayoutBuilder layout;
    for (int columns = 1; columns <= kLinearTopKMaxChunkColumns; ++columns) {
        bool reachable = columns >= min_columns && columns <= max_columns;
        if (max_columns > kLinearTopKMaxChunkColumns) {
            if (columns == kLinearTopKMaxChunkColumns)
                reachable = true;
            else {
                const auto first = static_cast<std::int64_t>(min_columns) +
                                   (columns - min_columns % kLinearTopKMaxChunkColumns +
                                    kLinearTopKMaxChunkColumns) %
                                       kLinearTopKMaxChunkColumns;
                reachable |= first <= max_columns;
            }
        }
        if (!reachable) continue;
        const auto plan = select_linear_topk(profile, columns);
        auto scope      = layout.scope();
        (void)allocate_linear_topk_workspace(layout, head_rows, columns, plan.rows_per_producer, profile==LinearTopKProfile::PquantFull);
    }
    return layout.peak_bytes();
}
} // namespace shifter_native::ops::detail
