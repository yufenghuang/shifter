// Launches of the persistent expert kernels, taken from the experiment's routed-gate-a16.hip and routed-down-a16.hip.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "routed-gate-persist.cuh"
#include "routed-gate-persist425.cuh"
#include "routed-down-persist.cuh"
using B = __hip_bfloat16;
#if SHIFTER_HIP_ROW_SCALES
namespace row_scale {}
using namespace row_scale;
namespace row_scale {
#endif
template <bool Fuse, bool Shared = false>
static int emit_siq350_persist_impl(RadStream stream, bool chain, const B* input, const int8_t* signs,
                                    const int8_t* product_signs, const int8_t* book0, const uint8_t* const* codes,
                                    const B* const* scales, const int* sorted, const int* offsets, B* output,
                                    int routes, int topk, const routed_persist::SharedArm& arm = {}, bool wide = false) {
    if (routes > routed_persist::kMaxRoutes) return RAD_E_SHAPE;
    if (wide && Fuse && !Shared && chain)
        return R4D_EMIT(stream, (routed_persist::gate_siq350_wide<r4dchain>), dim3(std::max(routed_persist::kWideBlocks, (routes + routed_persist::kWideRoutes - 1) / routed_persist::kWideRoutes)),
                        dim3(32 * routed_persist::kWideWaves), 0, input, signs, codes, scales, book0, sorted, offsets, output, routes, topk, product_signs);
    constexpr int lead = Shared ? routed_persist::kArmBlocks : 0;
#define EMIT_PERSIST(C, BPR) R4D_EMIT(stream, (routed_persist::gate_siq350<C, BPR, Fuse, Shared>), dim3(routes * BPR + lead), dim3(routed_persist::kGateThreads), 0, \
    input, signs, codes, scales, book0, sorted, offsets, output, routes, topk, product_signs, arm DBG_ARG)
    // Blocks a route: 2 (1 and 4 exist for comparison). Four blocks a route put
    // 160..240 eight-wave blocks on the card at 40..60 routes, more than the 160 that are resident at once, and the last round
    // runs on a machine that is mostly idle (cold launch at 56 routes: 105.2 us with four, 93.8 with two).
    constexpr int bpr = 2;
    if (bpr == 1) return chain ? EMIT_PERSIST(r4dchain, 1) : EMIT_PERSIST(R4dUnchained, 1);
    if (bpr == 2) return chain ? EMIT_PERSIST(r4dchain, 2) : EMIT_PERSIST(R4dUnchained, 2);
    return chain ? EMIT_PERSIST(r4dchain, 4) : EMIT_PERSIST(R4dUnchained, 4);
#undef EMIT_PERSIST
}

int emit_routed_gate_siq350_swiglu_rot(RadStream stream, bool chain, const B* input, void* scratch, const int8_t* signs,
                                       const int8_t* product_signs, const int8_t* book0, const uint8_t* const* codes,
                                       const B* const* scales, const int* sorted, const int* offsets, B* output,
                                       int routes, int topk, int wide) {
    return emit_siq350_persist_impl<true>(stream, chain, input, signs, product_signs, book0, codes, scales,
                                          sorted, offsets, output, routes, topk, {}, wide != 0);
}

template <bool Fuse, bool Shared = false>
static int emit_siq425_persist_impl(RadStream stream, bool chain, const B* input, const int8_t* signs,
                                    const int8_t* product_signs, const int8_t* book0, const int8_t* book1,
                                    const uint8_t* const* codes, const uint8_t* const* groups, const B* const* scales,
                                    const int* sorted, const int* offsets, B* output, int routes, int topk,
                                    const routed_persist::SharedArm& arm = {}, bool wide = false) {
    if (routes > routed_persist::kMaxRoutes) return RAD_E_SHAPE;
    if (wide && Fuse && !Shared && chain)
        return R4D_EMIT(stream, (routed_persist::gate_siq425_wide<r4dchain>), dim3(std::max(routed_persist::kWideBlocks, (routes + routed_persist::kWideRoutes - 1) / routed_persist::kWideRoutes)),
                        dim3(32 * routed_persist::kWideWaves), 0, input, signs, codes, groups, scales, book0, book1, sorted, offsets, output, routes, topk, product_signs);
    constexpr int lead = Shared ? routed_persist::kArmBlocks : 0;
#define EMIT_PERSIST(C, BPR) R4D_EMIT(stream, (routed_persist::gate_siq425<C, BPR, Fuse, Shared>), dim3(routes * BPR + lead), dim3(256), 0, \
    input, signs, codes, groups, scales, book0, book1, sorted, offsets, output, routes, topk, product_signs, arm DBG_ARG)
    // Blocks a route: 2 (see the SIQ3.50 launch: cold at 40..56 routes 85.3, 98.0, 114.6 us against 90.9, 104.0, 118.6 with four).
    constexpr int bpr = 2;
    if (bpr == 1) return chain ? EMIT_PERSIST(r4dchain, 1) : EMIT_PERSIST(R4dUnchained, 1);
    if (bpr == 2) return chain ? EMIT_PERSIST(r4dchain, 2) : EMIT_PERSIST(R4dUnchained, 2);
    return chain ? EMIT_PERSIST(r4dchain, 4) : EMIT_PERSIST(R4dUnchained, 4);
#undef EMIT_PERSIST
}

int emit_routed_gate_siq425_swiglu_rot(RadStream stream, bool chain, const B* input, const int8_t* signs,
                                       const int8_t* product_signs, const int8_t* book0, const int8_t* book1,
                                       const uint8_t* const* codes, const uint8_t* const* groups,
                                       const B* const* scales, const int* sorted, const int* offsets, B* output,
                                       int routes, int topk, int wide) {
    return emit_siq425_persist_impl<true>(stream, chain, input, signs, product_signs, book0, book1, codes, groups,
                                          scales, sorted, offsets, output, routes, topk, {}, wide != 0);
}

int emit_routed_down_dyn(RadStream stream, bool chain, const B* rotated, const uint8_t* const* codes,
    const uint8_t* const* groups, const B* const* scales, const int* sorted, const int* offsets, B* output, int routes) {
    if (routes > routed_down_persist::kMaxRoutes) return RAD_E_SHAPE;
    constexpr int blocks = routed_down_persist::kDynBlocks;
    constexpr int wpe = 0;     // the compiler's own register budget; 9 or 10 a cap (slower, see down_sq4_dyn_body)
#define EMIT_DYN(K) R4D_EMIT(stream, K, dim3(blocks), \
    dim3(32 * routed_down_persist::kDynWaves), 0, rotated, codes, groups, scales, sorted, offsets, output, routes DBG_ARG)
    if (wpe == 10) return chain ? EMIT_DYN((routed_down_persist::down_sq4_dyn_w<r4dchain, 10>)) : EMIT_DYN((routed_down_persist::down_sq4_dyn_w<R4dUnchained, 10>));
    if (wpe == 9) return chain ? EMIT_DYN((routed_down_persist::down_sq4_dyn_w<r4dchain, 9>)) : EMIT_DYN((routed_down_persist::down_sq4_dyn_w<R4dUnchained, 9>));
    return chain ? EMIT_DYN((routed_down_persist::down_sq4_dyn<r4dchain>)) : EMIT_DYN((routed_down_persist::down_sq4_dyn<R4dUnchained>));
#undef EMIT_DYN
}

int emit_routed_down_xm(RadStream stream, bool chain, const B* rotated, const uint8_t* const* codes,
    const uint8_t* const* groups, const B* const* scales, const int* sorted, const int* offsets, B* output, int routes, int early) {
    if (routes > routed_down_persist::kMaxRoutes) return RAD_E_SHAPE;
    constexpr int blocks = routed_down_persist::kDynBlocks;
#define EMIT_XM(K) R4D_EMIT(stream, K, dim3(blocks), \
    dim3(32 * routed_down_persist::kDynWaves), 0, rotated, codes, groups, scales, sorted, offsets, output, routes DBG_ARG)
    if (chain && early == 1) return EMIT_XM((routed_down_persist::down_sq4_xm_early<r4dchain>));
    if (chain && early == 2) return EMIT_XM((routed_down_persist::down_sq4_xm_early_w<r4dchain, 8>));
    return chain ? EMIT_XM((routed_down_persist::down_sq4_xm<r4dchain>)) : EMIT_XM((routed_down_persist::down_sq4_xm<R4dUnchained>));
#undef EMIT_XM
}
#if SHIFTER_HIP_ROW_SCALES
} // namespace row_scale
#endif
