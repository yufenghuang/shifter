#pragma once
// An existing kernel body as a link of the packet queue's chain (r4d_chain.h). A kernel that runs once a round starts 7 to 20 us after the
// barrier in front of it; as a link it is launched ahead and waits on the card. The original engine chains its own such kernels
// (ngram_ids, hc_enter, the rope table). `F::run` holds the body; the launch without the queue stays as it was.
#include "shifter/kernels/hip/pass/pass.h"
#include "r4d_chain.h"
#include "r4d_emit.h"

namespace shifter_native::ops::pass {
template <class F, class... A>
__global__ __launch_bounds__(1024) void body_link(A... args, R4dTail) {
    r4d_chain_wait();
    F::run(args...);
    r4d_chain_done();
}
inline bool links(hipStream_t stream, int columns) { return columns <= kRows && aql::owns(stream); }
template <class F, class... A>
hipError_t launch_link(dim3 grid, int threads, hipStream_t stream, A... args) {
    void (*kernel)(A..., R4dTail) = body_link<F, A...>;
    return r4d_emit(stream, kernel, grid, dim3(threads), 0, args...) ? hipErrorLaunchFailure : hipSuccess;
}
} // namespace shifter_native::ops::pass
