// Modified for Shifter: on a stream of HIP the helper hands the chain record, or an empty one, to the launch and drops the barrier of a link.
// r4d_emit.h -- the one launch path every libr4d kernel goes through.
//
// `hipLaunchKernel` takes the arguments as an array of pointers (kernelParams) and copies each
// slot's bytes without conversion, so a `long long` passed for a `uint32_t` parameter would fill a
// four-byte slot with eight bytes and corrupt every later argument. r4d_emit takes the kernel
// typed, converts every argument to its declared parameter type, and checks the arity at compile
// time. It also traces each dispatch under RAD_R4D_TRACE and feeds r4d_record_dispatches (r4d.h).

#ifndef R4D_EMIT_H
#define R4D_EMIT_H

#include <hip/hip_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <tuple>

#include "rad_abi.h"
#include "r4d_args.h"
#include "r4d_chain.h"
#include "shifter/recipes/types/hip/native/core/chain.h"
#include "shifter/recipes/types/hip/native/aql/aql.h"
#include <hip/hip_ext.h>

// Radiance's tapes let a launch run beside the one in front when their operands do not meet (Ctx::haz_mark). The pass states it at the
// launch instead: `R4D_BESIDE` for exactly the launches that analysis finds. Behind HIP's own submission it changes nothing.
#define R4D_BESIDE(stream) (shifter_native::aql::owns(stream) ? shifter_native::aql::next_overlaps() : void())

/* r4d_record_dispatches' log (r4d_rows.cpp): while `r4d_dispatch_log` is set, each launch appends
 * its function and counts it in `r4d_dispatch_n`, which may run past `r4d_dispatch_cap`. */
extern const void** r4d_dispatch_log;
extern int          r4d_dispatch_cap;
extern int          r4d_dispatch_n;

/* `func` is the kernel's host stub; for a template, the instantiation's own symbol. */
template <class... P, class... A>
inline int r4d_emit(RadStream stream, void (*kernel)(P...), dim3 grid, dim3 block,
                    uint32_t shared_bytes, const A&... args) {
    static_assert(sizeof...(P) == sizeof...(A) + 1,
                  "a kernel argument list must match the kernel's parameter list");
    const void* func = (const void*)kernel;
    bool any_order = false;
    R4dTail tail{};
    const bool queue = shifter_native::aql::owns(stream);       // our own queue writes the record and decides on the barrier
    const auto token = queue ? shifter_native::pdl::ChainToken{}
                             : shifter_native::pdl::chain::acquire((hipStream_t)stream, grid.x * grid.y * grid.z, any_order, func);
    if (token.control) {
        R4dChainRec r;
        r.magic = RAD_CHAIN_MAGIC; r.target = token.target[0]; r.ctr = (unsigned long long*)&token.control->done;
        r.check = r.magic ^ r.target ^ (unsigned long long)(uintptr_t)r.ctr ^ RAD_CHAIN_CHECK;
        static_assert(sizeof r == 32);
        shifter_native::pdl::chain::next_record(&r);
    } else if (!queue) shifter_native::pdl::chain::no_record((hipStream_t)stream);
    std::tuple<P...> vals = [&]<size_t... I>(std::index_sequence<I...>) {
        const auto given = std::forward_as_tuple(args..., tail);
        return std::tuple<P...>(static_cast<P>(std::get<I>(given))...);
    }(std::make_index_sequence<sizeof...(P)>{});
    void* params[sizeof...(P) + 1];
    std::apply([&](P&... v) {
#if defined(__has_builtin)
#if __has_builtin(__builtin_clear_padding)
        (__builtin_clear_padding(&v), ...);
#endif
#endif
        int i = 0;
        ((params[i++] = (void*)&v), ...);
    }, vals);
    params[sizeof...(P)] = nullptr;

    /* Trace the dispatch before submitting it: a fault inside the driver leaves only this frame,
     * with the geometry in reused registers and the kernel a stub address. An `emit` with no
     * `ret` after it is the faulting dispatch; flushed because the fault may be next. Each line is
     * one write, since every rank is a thread and piecewise fprintf calls would interleave. */
    if (r4d_trace_on()) {
        static constexpr size_t kSize[] = { sizeof(P)..., 0 };
        char line[1024];
        int  o = snprintf(line, sizeof line,
                          "[r4d] emit %p grid=%ux%ux%u block=%ux%ux%u lds=%u np=%u",
                          func, grid.x, grid.y, grid.z, block.x, block.y, block.z,
                          shared_bytes, (unsigned)sizeof...(P));
        for (size_t k = 0; k < sizeof...(P) && o > 0 && o < (int)sizeof line - 32; ++k) {
            unsigned long long v = 0;
            memcpy(&v, params[k], kSize[k] > 8 ? 8 : kSize[k]);
            o += snprintf(line + o, sizeof line - (size_t)o, " %u:%llx", (unsigned)kSize[k], v);
        }
        std::fprintf(stderr, "%s\n", line);
        std::fflush(stderr);
    }
    if (queue) return hipExtLaunchKernel(func, grid, block, params, shared_bytes, (hipStream_t)stream, nullptr, nullptr, 0) == hipSuccess ? RAD_OK : RAD_E_DEVICE;
    // Not hipLaunchKernel: it announces an ordinary launch (core/chain_announce.cpp), which would end the chain this link has begun.
    shifter_native::pdl::chain::acquires_itself(any_order);
    const int rc = hipExtLaunchKernel(func, grid, block, params, shared_bytes, (hipStream_t)stream, nullptr, nullptr,
                                      any_order ? hipExtAnyOrderLaunch : 0) == hipSuccess ? RAD_OK : RAD_E_DEVICE;
    shifter_native::pdl::chain::acquires_itself(false);
    if (r4d_trace_on()) { std::fprintf(stderr, "[r4d] ret %p %d\n", func, rc); std::fflush(stderr); }
    return rc;
}

/* `kernel` is named, not passed as a value, so a template instantiation is spelled at the call
 * site exactly as the triple-chevron spelled it. A test may define R4D_EMIT to drive the same
 * sources through a host SIMT emulator, as with R4D_KLAUNCH (r4d_launch.h). */
#ifndef R4D_EMIT
#define R4D_EMIT(stream, kernel, grid, block, lds, ...) \
    r4d_emit((stream), (kernel), (grid), (block), (uint32_t)(lds), __VA_ARGS__)
#endif

#endif  /* R4D_EMIT_H */
