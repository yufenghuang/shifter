#include "shifter/recipes/types/hip/native/core/chain.h"

// Whatever is submitted to a stream without being a link of its chain must be announced, or the next link could start before it has
// run (chain.h). The libraries of this backend are linked with --wrap for the calls below, so every one of them announces itself.
using shifter_native::pdl::chain::begin;

extern "C" {
#define SHIFTER_ANNOUNCE(NAME, PARAMETERS, ...)     hipError_t __real_##NAME PARAMETERS;            hipError_t __wrap_##NAME PARAMETERS {               begin(stream);                                  return __real_##NAME(__VA_ARGS__);          }

SHIFTER_ANNOUNCE(__hipPushCallConfiguration, (dim3 grid, dim3 block, size_t shared, hipStream_t stream), grid, block, shared, stream)
SHIFTER_ANNOUNCE(hipMemcpyAsync, (void* to, const void* from, size_t bytes, hipMemcpyKind kind, hipStream_t stream), to, from, bytes, kind, stream)
SHIFTER_ANNOUNCE(hipMemcpy2DAsync, (void* to, size_t to_pitch, const void* from, size_t from_pitch, size_t width, size_t height,
                                    hipMemcpyKind kind, hipStream_t stream), to, to_pitch, from, from_pitch, width, height, kind, stream)
SHIFTER_ANNOUNCE(hipMemsetAsync, (void* to, int value, size_t bytes, hipStream_t stream), to, value, bytes, stream)
SHIFTER_ANNOUNCE(hipStreamWaitEvent, (hipStream_t stream, hipEvent_t event, unsigned flags), stream, event, flags)
SHIFTER_ANNOUNCE(hipLaunchHostFunc, (hipStream_t stream, hipHostFn_t run, void* data), stream, run, data)
SHIFTER_ANNOUNCE(hipLaunchKernel, (const void* kernel, dim3 grid, dim3 block, void** args, size_t shared, hipStream_t stream),
                 kernel, grid, block, args, shared, stream)
SHIFTER_ANNOUNCE(hipGraphLaunch, (hipGraphExec_t graph, hipStream_t stream), graph, stream)
}
