// Selection of the routed experts and their sort, from Radiance's r4d_moe.hip (Apache-2.0; see NOTICE). Modified for Shifter: chained.
#pragma once
#include "r4d_common.h"
#include "r4d_chain.h"
#include "r4d_moe_sort.h"

namespace route_select {
constexpr uint32_t kWave = 32;
using r4d_moesort::Protect;
using r4d_moesort::ScatterLds;
using r4d_moesort::scatter_small_place;
using r4d_moesort::sort_place;

/* One sortable u32 for (value, expert id), which removes the branches from the selection; possible
 * because the logits are bf16.
 *
 * The selection wants the largest value, ties to the lower id. As a two-register comparison gfx12
 * compiles it into exec-mask branches, and the kernel runs on one workgroup with nothing to hide
 * them. Instead the order-preserving map of the bf16 (flip the sign bit if positive, invert all
 * bits if negative; monotone including -inf) goes in the top half and `~id` in the low half, so a
 * lower id wins ties. Selection is then an unsigned max, the wave reduction carries one register,
 * and an entry is removed by zeroing its key.
 *
 * Same answer as the comparison form, with two special cases handled:
 *   - -0.0 compares equal to +0.0 but has a different pattern, so it is folded to +0.0.
 *   - NaN never wins a float comparison, but a positive NaN's pattern sorts above +inf, so NaN gets
 *     key 0 (never selected; an all-NaN row takes the `nothing left` exit).
 *
 * Inverting the map returns the original bf16, so the softmax input is unchanged.
 *
 * Note: rad-kbench's 6.354e-05 on the M=512 router case is a one-ulp difference in the weight, not
 * the selection (expert_ids are exact); every case from M=1 to M=256 is exact. */
__device__ __forceinline__ uint32_t topk_key(uint16_t raw, uint32_t e) {
    const bool nan = ((raw & 0x7F80u) == 0x7F80u) && (raw & 0x7Fu);
    uint16_t   u   = (raw == 0x8000u) ? (uint16_t)0u : raw;          /* -0.0 folds to +0.0 */
    const uint16_t k = (u & 0x8000u) ? (uint16_t)~u : (uint16_t)(u | 0x8000u);
    return nan ? 0u : (((uint32_t)k << 16) | (~e & 0xFFFFu));
}
__device__ __forceinline__ uint16_t topk_key_raw(uint32_t key) {
    const uint16_t k = (uint16_t)(key >> 16);
    return (k & 0x8000u) ? (uint16_t)(k & 0x7FFFu) : (uint16_t)~k;
}

/* The selection's wave minimum, on r4d_xor_lane's DPP/permlane exchange rather than `__shfl_xor`
 * (an LDS round trip per stage on gfx1201, run top_k times per row with nothing to hide it). An
 * unsigned minimum is order-independent. */
__device__ __forceinline__ uint32_t wave_min_u32(uint32_t b) {
    uint32_t o;
    o = r4d_xor_lane_u32<16>(b); b = b < o ? b : o;
    o = r4d_xor_lane_u32<8>(b);  b = b < o ? b : o;
    o = r4d_xor_lane_u32<4>(b);  b = b < o ? b : o;
    o = r4d_xor_lane_u32<2>(b);  b = b < o ? b : o;
    o = r4d_xor_lane_u32<1>(b);  b = b < o ? b : o;
    return b;
}

/* In the fused kernel a row also hands its slots to the sort through `e`: each slot's expert
 * relative to the slice, or -1 for another rank's. The standalone selection passes a null `e`. */
struct SlotSink {
    int32_t* e;
    int32_t  base;
    uint32_t n_local;
    Protect  prot;
};

template <uint32_t MAXOWN>
__device__ __forceinline__ void router_topk_row(
    const uint16_t* __restrict__ lg, int32_t* __restrict__ ids, uint16_t* __restrict__ w,
    uint32_t m, uint32_t n_expert, uint32_t top_k, uint32_t lg_ld, int norm, uint32_t lane,
    SlotSink snk) {

    const uint16_t* row = lg + (size_t)m * lg_ld;
    /* Up to MAXOWN experts per lane; n_expert <= MAXOWN * kWave is checked on the host, which also
     * picks the instantiation.
     *
     * The trip count is MAXOWN, not a lane-derived `n_own`: a lane-derived count makes every later
     * `v[i]` a divergent register index, which gfx12 implements as a v_movrels waterfall loop,
     * costing tens of microseconds to rank 512 numbers. Unrolled to the constant bound, the array
     * stays in registers. Slots past `n_expert` hold -INFINITY with key 0, which keeps the result
     * bit-identical: fmaxf ignores -inf, __expf(-inf - mx) is exactly zero, and the selection
     * never picks key 0 while a real entry remains. */
    /* All MAXOWN loads issue before any is waited on. A guarded `if (ok) raw = row[e]` would put
     * each load in its own exec-masked branch and serialise the round trips, so a slot past
     * `n_expert` reads the row's first logit (always in bounds) and the select discards it. */
    uint16_t raw[MAXOWN];
#pragma unroll
    for (uint32_t i = 0; i < MAXOWN; ++i) {
        const uint32_t e = lane + i * kWave;
        raw[i] = row[e < n_expert ? e : 0u];
    }
    float    v[MAXOWN];
    uint32_t key[MAXOWN];    /* (order-preserving value, ~id); 0 = absent or already chosen */
#pragma unroll
    for (uint32_t i = 0; i < MAXOWN; ++i) {
        const uint32_t e  = lane + i * kWave;
        const bool     ok = e < n_expert;
        v[i]   = ok ? bf16_to_f32(raw[i]) : -INFINITY;
        key[i] = topk_key(raw[i], e) & (0u - (uint32_t)ok);
    }

    float mx = -INFINITY;
#pragma unroll
    for (uint32_t i = 0; i < MAXOWN; ++i) mx = fmaxf(mx, v[i]);
    mx = fmaxf(mx, r4d_xor_lane<16>(mx));
    mx = fmaxf(mx, r4d_xor_lane<8>(mx));
    mx = fmaxf(mx, r4d_xor_lane<4>(mx));
    mx = fmaxf(mx, r4d_xor_lane<2>(mx));
    mx = fmaxf(mx, r4d_xor_lane<1>(mx));

    float sum = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < MAXOWN; ++i) sum += __expf(v[i] - mx);
    sum = r4d_wave_sum(sum);
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;

    /* ---- the selection stays in registers.
     *
     * The reference stores each selected probability as bf16 and, with `norm`, rescales the stored
     * value. Doing that literally would chain top_k stores and dependent loads on one lane. Instead
     * round r parks its winner on lane r (top_k <= kWave; both launchers refuse more).
     *
     * Round r takes the largest key below round r-1's, which equals zeroing the last winner (keys
     * are unique) but costs one subtraction: with P the last winner minus one, P - key is at most P
     * for keys not above P and wraps past P for taken keys, so the smallest P - key names the
     * largest untaken key. Key 0 (absent or NaN) yields P itself and is chosen only when nothing
     * real is left, the `nothing left` exit.
     *
     * Probabilities are computed after the loop on each winner's lane with the same expression, so
     * the same bits. `wsum` adds them in round order, as the reference does, and the
     * renormalisation reads the produced bf16, not the f32 behind it. */
    uint32_t P     = 0xFFFFFFFFu;     /* round 0 may take any key */
    uint32_t mykey = 0u;
    uint32_t nsel  = 0;
    for (uint32_t r = 0; r < top_k; ++r) {
        uint32_t d = 0xFFFFFFFFu;
#pragma unroll
        for (uint32_t i = 0; i < MAXOWN; ++i) {
            const uint32_t t = P - key[i];
            d = d < t ? d : t;
        }
        const uint32_t best = P - wave_min_u32(d);
        if ((best & 0xFFFFu) == 0u) break;    /* fewer live entries than top_k: nothing left */
        if (lane == r) mykey = best;
        P = best - 1u;
        ++nsel;
    }
    const float    p  = __expf(bf16_to_f32(topk_key_raw(mykey)) - mx) * inv;
    const uint16_t pb = f32_to_bf16(p);
    float wsum = 0.0f;
    for (uint32_t r = 0; r < nsel; ++r)
        wsum += __builtin_bit_cast(float,
                    __builtin_amdgcn_readlane(__builtin_bit_cast(int, p), (int)r));
    if (lane < nsel) {
        ids[(size_t)m * top_k + lane] = (int32_t)(~mykey & 0xFFFFu);
        w[(size_t)m * top_k + lane]   = (norm && wsum > 0.0f)
                                      ? f32_to_bf16(bf16_to_f32(pb) * (1.0f / wsum)) : pb;
    }
    if (snk.e && lane < top_k) {
        const int32_t e  = (int32_t)(~mykey & 0xFFFFu) - snk.base;
        const bool    ok = lane < nsel && e >= 0 && e < (int32_t)snk.n_local;
        snk.e[m * top_k + lane] = ok ? sort_place(e, snk.n_local, snk.prot) : -1;
    }
}

/* The router's product, its selection and its sort in one launch, with the shared expert's gate as one more block. An output element is `sk`
 * partial tiles summed in ascending order; the block that finishes last ranks the rows. */
constexpr int kRgKU = 8;                  /* r4d_gemm_bf16_nt_m64's KU: the unroll, not the order */

typedef __bf16 rg_v8bf __attribute__((ext_vector_type(8)));
typedef float  rg_v8f  __attribute__((ext_vector_type(8)));
/* Global-address-space pointer for the fragment loads, as r4d_gemm_bf16_nt_m64.hip holds it. */
typedef __attribute__((address_space(1))) const unsigned long long* rg_gu2;

__device__ __forceinline__ rg_v8f rg_mma(rg_v8bf a, rg_v8bf b, rg_v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}
/* r4d_gemm_bf16_nt_m64.hip's fragU: k step `u` of a K-contiguous row, two runs of four. */
__device__ __forceinline__ rg_v8bf rg_fragU(rg_gu2 p, int u) {
    union { unsigned long long w[2]; rg_v8bf f; } x;
    x.w[0] = p[4 * u];
    x.w[1] = p[4 * u + 2];
    return x.f;
}
/* r4d_gdn_wmma.h's rowGo: this lane's row, clamped to `lim`, as a 32-bit element offset. */
__device__ __forceinline__ unsigned rg_rowGo(unsigned rowstride, int row0, int lim, int lane) {
    int r = row0 + (lane & 15);
    r = r < lim ? r : lim;
    return (unsigned)r * rowstride + 4u * (unsigned)(lane >> 4);
}

/* One (tile, split) item: the 16 x 16 partial tile r4d_gemm_bf16_nt_m64_kernel's wave (n0, ks)
 * accumulates at MT = 1, with the same loads and WMMA chain from zero. */
__device__ __forceinline__ rg_v8f rg_item(const uint16_t* __restrict__ A,
                                          const uint16_t* __restrict__ W, int M, int K, int N,
                                          int n0, int m0, int ks, int SK, int lane) {
    const int Ks = K / SK, ksteps = Ks / 16, kbase = ks * Ks;
    rg_v8f acc = (rg_v8f)(0.f);
    const unsigned woff = rg_rowGo((unsigned)K, n0, N - 1, lane) + (unsigned)kbase;
    const unsigned aoff = rg_rowGo((unsigned)K, m0, M - 1, lane) + (unsigned)kbase;
    if (n0 < N) {
        rg_gu2 pw = (rg_gu2)(const unsigned long long*)(W + woff);
        rg_gu2 pa = (rg_gu2)(const unsigned long long*)(A + aoff);
        int s = 0;
        for (; s + kRgKU <= ksteps; s += kRgKU) {
#pragma unroll
            for (int u = 0; u < kRgKU; u++) {
                const rg_v8bf b = rg_fragU(pw, u);
                acc = rg_mma(rg_fragU(pa, u), b, acc);
            }
            pw += kRgKU * 4;
            pa += kRgKU * 4;
        }
        for (; s < ksteps; s++) {
            const rg_v8bf b = rg_fragU(pw, 0);
            pw += 4;
            acc = rg_mma(rg_fragU(pa, 0), b, acc);
            pa += 4;
        }
    }
    return acc;
}

/* Launch geometry: `sk` the router's split, `tpb` its 16-column tiles per block, `nrb` the
 * router's blocks along x, `skg` the gate's split (0: no gate; its block is x = nrb). Rows are
 * tiled along y, one 16-row tile per block. */
struct RgGeom {
    uint32_t M, K, n_expert, n_local, top_k, lg_ld;
    int32_t  norm, base;
    uint32_t sk, tpb, nrb, skg;
};

/* `lg` is neither const nor __restrict__: every block writes it and the last one reads it back. */
template <uint32_t MAXOWN, uint32_t NW, class CH>
__global__ __launch_bounds__(NW * kWave) void router_gemm_topk_scatter_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ Wg, uint16_t* lg, uint16_t* __restrict__ gate,
    int32_t* __restrict__ ids, uint16_t* __restrict__ w, int32_t* __restrict__ sorted,
    int32_t* __restrict__ off, int32_t* __restrict__ cnt, unsigned int* __restrict__ ctr,
    RgGeom g, Protect prot, const int32_t* live, R4dTail) {
    /* The GEMM's partial tiles, then (last block only, after two barriers) the sort's LDS; the
     * shim sizes it for the larger. */
    if (CH::on) r4d_chain_wait();
    extern __shared__ __align__(16) unsigned char rg_smem[];
    float* const red = (float*)rg_smem;
    const uint32_t tid = threadIdx.x, wave = tid / kWave, lane = tid % kWave;

    const bool      gb  = g.skg > 0 && blockIdx.x == g.nrb;
    const int       SK  = (int)(gb ? g.skg : g.sk);
    const uint32_t  nti = gb ? 1u : g.tpb;
    const int       N   = gb ? 1 : (int)g.n_expert;
    const uint32_t  nt0 = gb ? 0u : blockIdx.x * g.tpb;
    const uint16_t* Wb  = gb ? Wg : W;
    const int       m0  = (int)(blockIdx.y * 16u);

    const uint32_t items = nti * (uint32_t)SK;
    for (uint32_t it = wave; it < items; it += NW) {
        const uint32_t j = it / (uint32_t)SK, ks = it % (uint32_t)SK;
        const rg_v8f acc = rg_item(A, Wb, (int)g.M, (int)g.K, N, (int)((nt0 + j) * 16u), m0,
                                   (int)ks, SK, (int)lane);
        float* const slot = red + (size_t)it * 256;           /* it == j * SK + ks */
#pragma unroll
        for (int e = 0; e < 8; e++) slot[e * (int)kWave + (int)lane] = acc[e];
    }
    __syncthreads();
    /* The reduction, as in r4d_gemm_bf16_nt_m64_kernel: splits in ascending order from 0.f, and
     * the language's float-to-bf16 conversion (not f32_to_bf16, which differs on NaN). */
    for (uint32_t idx = tid; idx < nti * 256u; idx += NW * kWave) {
        const uint32_t j = idx >> 8, o = idx & 255u;
        float v = 0.f;
        for (int s = 0; s < SK; s++) v += red[((size_t)j * (size_t)SK + (size_t)s) * 256 + o];
        const uint32_t l = o & 31u;
        const int n = (int)((nt0 + j) * 16u + (l & 15u));
        const int m = m0 + (int)(8u * (l >> 4) + (o >> 5));
        if (n < N && m < (int)g.M) {
            if (gb) ((__hip_bfloat16*)gate)[(size_t)m * g.lg_ld] = (__hip_bfloat16)v;
            else    ((__hip_bfloat16*)lg)[(size_t)m * g.lg_ld + (size_t)n] = (__hip_bfloat16)v;
        }
    }

    /* ---- the last block ranks. Every store is made visible device-wide before the arrival is
     * published; the block completing the count resets it for the next launch and acquires the
     * other blocks' logits. */
    __threadfence();
    __syncthreads();
    __shared__ unsigned int s_arrived;
    if (tid == 0)
        s_arrived = __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (s_arrived + 1u == gridDim.x * gridDim.y) {
        if (tid == 0) __hip_atomic_store(ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __threadfence();

        /* router_topk_scatter_kernel, from here to the end. */
        ScatterLds<NW>& sl = *reinterpret_cast<ScatterLds<NW>*>(rg_smem);
        for (uint32_t e = tid; e < g.n_local; e += blockDim.x) sl.cnt[e] = 0;
        const SlotSink snk{sl.e, g.base, g.n_local, prot};
        /* Rows from *live on get no routes: their slots stay out of the list, as an expert outside the slice does. */
        const uint32_t rows = live ? min(g.M, (uint32_t)*live) : g.M;
        for (uint32_t i = rows * g.top_k + tid; i < g.M * g.top_k; i += blockDim.x) sl.e[i] = -1;
        for (uint32_t m = wave; m < rows; m += NW)
            router_topk_row<MAXOWN>(lg, ids, w, m, g.n_expert, g.top_k, g.lg_ld, g.norm, lane, snk);
        lds_barrier();
        scatter_small_place(sorted, off, cnt, g.M * g.top_k, g.n_local, sl);
    }
    if (CH::on) r4d_chain_done();
}

} // namespace route_select
