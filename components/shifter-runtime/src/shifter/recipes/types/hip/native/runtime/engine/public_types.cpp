#include "shifter/native/include/shifter_native/types.h"

#include <utility>

namespace shifter_native {

CancellationView::CancellationView(std::function<bool()> requested)
    : requested_(std::move(requested)) {}

bool CancellationView::requested() const { return requested_ && requested_(); }

} // namespace shifter_native
