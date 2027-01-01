#include "gdn_window.h"

namespace gdn_window {
void launch(sycl::queue& queue, const Args& a) {
    check(a);
    queue.parallel_for(sycl::nd_range<1>(std::size_t(a.valueHeads) * kThreads, kThreads), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<kMaxRows * 2 * kKey * sizeof(float)>();
        window(a, u32(it.get_group(0)), u32(it.get_local_id(0)));
    });
}
}  // namespace gdn_window
