// GDN (gated delta rule) recurrence of the Intel decode, FP32 state, one 32-lane subgroup per group of value rows:
//   gdn_recurrence              gdn_recurrent_wave32 (one row per subgroup, eager single-slot path)
//   gdn_recurrence_slots  gdn_recurrent_slots_wave32 (ROWS=4, LDS_SUM=1; the B70 host builds the
//                                                   GDN_QUAD_SUM=1 file gdn_recurrent_slots_quad when matrix_subgroup16,
//                                                   which is this kernel; both spv files give the same bits)
//   gdn_recurrence_ckpt   gdn_recurrent_ckpt_wave32 / gdn_replay_wave32 (CHECKPOINT_ROWS=4)
#include "gdn_common.h"
#include <array>
#include "gdn_access.h"
#include "gdn_rec_esimd.h"
#include "../native/pass/linked.h"
#include "shifter/native/host/sycl_overrides.h"

#include <cstdlib>

namespace {

using namespace shifter_sycl::gdn;

struct SlotGeometry {
    uint32_t slots[16];
    uint32_t qkHeads, valueHeads, valueWidth, tokens;
    float queryScale, epsilon;
    uint32_t historyStride, stateStride;
};

struct RecurrenceGeometry {
    uint32_t qkHeads, valueHeads, valueWidth, tokens;
    float queryScale, epsilon;
    uint32_t snapshotStride, reserved;
};

constexpr uint32_t kRows = 4;

// The quad form (GDN_QUAD_SUM) is meant to be bit-identical to the 32-lane tree, and the originals are; this port's
// quad form is not (kk differed in 512 of 4096 rows on the B70, 2026-12-19), so both SPIR-V names run the 32-lane tree.
#ifndef GDN_SLOTS_QUAD
#define GDN_SLOTS_QUAD 0
#endif

// laneSums of gdn_recurrence_slots (LDS_SUM): every quantity summed over the 32 lanes in the XOR-butterfly tree.
template<int N>
inline void lane_sums(float (&v)[N], uint32_t lane, float* sumLds, float* reductions, const sycl::nd_item<3>& it) {
    const auto sg = it.get_sub_group();
#pragma unroll
    for (uint32_t q = 0; q < uint32_t(N); ++q) sumLds[q * 33 + lane] = v[q];
    sycl::group_barrier(it.get_group());
#if GDN_SLOTS_QUAD
    const uint32_t quantity = lane / 4, part = lane & 3;
    float total = 0;
    if (quantity < uint32_t(N)) {
        float a[8];
#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) a[j] = sumLds[quantity * 33 + part + 4 * j];
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) a[j] += a[j + 4];
        a[0] += a[2];
        a[1] += a[3];
        total = a[0] + a[1];
    }
    // QuadReadAcrossY / QuadReadAcrossX (all lanes take part in the shuffles)
    total += sycl::permute_group_by_xor(sg, total, 2);
    total += sycl::permute_group_by_xor(sg, total, 1);
    if (quantity < uint32_t(N) && part == 0) reductions[quantity] = total;
    sycl::group_barrier(it.get_group());
#pragma unroll
    for (uint32_t q = 0; q < uint32_t(N); ++q) v[q] = reductions[q];
#else
    (void)reductions;
    float total = 0;
    if (lane < uint32_t(N)) {
        float a[32];
#pragma unroll
        for (uint32_t j = 0; j < 32; ++j) a[j] = sumLds[lane * 33 + j];
#pragma unroll
        for (uint32_t j = 0; j < 16; ++j) a[j] = a[j] + a[j + 16];
#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) a[j] = a[j] + a[j + 8];
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) a[j] = a[j] + a[j + 4];
#pragma unroll
        for (uint32_t j = 0; j < 2; ++j) a[j] = a[j] + a[j + 2];
        total = a[0] + a[1];
    }
    sycl::group_barrier(it.get_group());
#pragma unroll
    for (uint32_t q = 0; q < uint32_t(N); ++q) v[q] = sycl::select_from_group(sg, total, q);
#endif
}

// lane_sums as five XOR exchanges: x[l] + x[l ^ 16], then distances 8, 4, 2 and 1. The same additions in the same order as the
// shared-memory tree above (hence the same bits; gdnbench rechash compares them), without local memory and the two barriers of a
// token. SHIFTER_GDN_XOR=0 runs the tree.
template<int N>
inline void lane_sums_xor(float (&v)[N], const sycl::sub_group& sg) {
#pragma unroll
    for (uint32_t step = 16; step > 0; step >>= 1) {
#pragma unroll
        for (uint32_t q = 0; q < uint32_t(N); ++q) v[q] += sycl::permute_group_by_xor(sg, v[q], step);
    }
}
inline bool xor_sums() {
    static const bool on = [] {
        const shifter::host::SyclOverrides options;
        const char* v = options.sycl_gdn_xor.get();
        return !v || std::atoi(v) != 0;
    }();
    return on;
}

// recurrenceSum: the XOR butterfly, lane 0's value broadcast.
// sum_i a[i] * b[i] of a lane's 4 elements as IGC compiles the original's unrolled `local += a[i] * b[i]` from zero: the first
// two terms become fma(a0, b0, a1 * b1), then one fma per term (bit-matched on the B70, 2026-12-19).
inline float igc_dot4(const float (&a)[4], const float (&b)[4]) {
    return sycl::fma(a[3], b[3], sycl::fma(a[2], b[2], sycl::fma(a[0], b[0], a[1] * b[1])));
}
// alpha * s + delta * kn as IGC contracts it (the other contraction differs in ~30% of the state words)
inline float igc_update(float alpha, float s, float delta, float kn) { return sycl::fma(alpha, s, delta * kn); }
#ifndef GDN_DEBUG
#define GDN_DEBUG 0
#endif
inline float butterfly(const sycl::sub_group& sg, float x) {
#pragma unroll
    for (uint32_t step = 16; step > 0; step >>= 1) x += sycl::permute_group_by_xor(sg, x, step);
    return sycl::group_broadcast(sg, x, 0);
}

template<bool Xor>
void recurrent_slots(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const auto g = d.constants<SlotGeometry>();
    const float* queries = d.binding<const float>(0);
    const float* keys = d.binding<const float>(1);
    const float* values = d.binding<const float>(2);
    const float* decayLog = d.binding<const float>(3);
    const float* beta = d.binding<const float>(4);
    float* state = d.binding<float>(5);
    float* result = d.binding<float>(6);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sumLds(8 * 33, h);
        sycl::local_accessor<float, 1> reductions(8, h);
        h.parallel_for(shifter_sycl::range(d.groups, 32), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const shifter_sycl::Ids id(it);
            const uint32_t lane = id.index;
            float* lds = &sumLds[0];
            float* red = &reductions[0];
            const uint32_t row0 = id.gx * kRows;
            const uint32_t valueHead = row0 / g.valueWidth;
            const uint32_t keyHead = valueHead / (g.valueHeads / g.qkHeads);
            const uint32_t rowBase0 = row0 * 128 + lane;
            float rowState[kRows][4];
#pragma unroll
            for (uint32_t r = 0; r < kRows; ++r)
#pragma unroll
                for (uint32_t i = 0; i < 4; ++i) rowState[r][i] = 0;
            uint32_t slot = 0xffffffffu;
            for (uint32_t token = 0; token < g.tokens; ++token) {
                const uint32_t next = g.slots[token];
                if (next != slot) {
                    if (slot != 0xffffffffu) {
#pragma unroll
                        for (uint32_t r = 0; r < kRows; ++r)
#pragma unroll
                            for (uint32_t i = 0; i < 4; ++i) state[slot * g.stateStride + rowBase0 + r * 128 + i * 32] = rowState[r][i];
                    }
                    slot = next;
#pragma unroll
                    for (uint32_t r = 0; r < kRows; ++r)
#pragma unroll
                        for (uint32_t i = 0; i < 4; ++i) rowState[r][i] = state[slot * g.stateStride + rowBase0 + r * 128 + i * 32];
                }
                const uint32_t qk = (token * g.qkHeads + keyHead) * 128 + lane;
                float q[4], k[4];
#pragma unroll
                for (uint32_t i = 0; i < 4; ++i) { q[i] = queries[qk + i * 32]; k[i] = keys[qk + i * 32]; }
                const uint32_t control = token * g.valueHeads + valueHead;
                const float decayValue = decayLog[control];
                const float betaValue = beta[control];
                float valueIn[kRows];
#pragma unroll
                for (uint32_t r = 0; r < kRows; ++r) valueIn[r] = values[token * g.valueHeads * g.valueWidth + row0 + r];
                float sums[2 + kRows];
                sums[0] = igc_dot4(q, q);
                sums[1] = igc_dot4(k, k);
#pragma unroll
                for (uint32_t r = 0; r < kRows; ++r) sums[2 + r] = igc_dot4(k, rowState[r]);
                if constexpr (Xor) lane_sums_xor(sums, it.get_sub_group());
                else lane_sums<2 + kRows>(sums, lane, lds, red, it);
                const float qNorm = vrsqrt(sums[0] + g.epsilon);
                const float kNorm = vrsqrt(sums[1] + g.epsilon);
                const float alpha = vexp(decayValue);
                float tails[kRows];
#pragma unroll
                for (uint32_t r = 0; r < kRows; ++r) {
                    const float dotSum = sums[2 + r];
                    const float delta = betaValue * (valueIn[r] - alpha * dotSum * kNorm);
#if GDN_DEBUG
                    if (lane == 0 && token == 0) {
                        result[(row0 + r) * 4 + 0] = sums[1]; result[(row0 + r) * 4 + 1] = dotSum;
                        result[(row0 + r) * 4 + 2] = kNorm; result[(row0 + r) * 4 + 3] = delta;
                    }
#endif
                    float qn[4];
#pragma unroll
                    for (uint32_t i = 0; i < 4; ++i) {
                        rowState[r][i] = igc_update(alpha, rowState[r][i], delta, k[i] * kNorm);
                        qn[i] = q[i] * qNorm;
                    }
                    tails[r] = igc_dot4(rowState[r], qn);
                }
                if constexpr (Xor) lane_sums_xor(tails, it.get_sub_group());
                else lane_sums<kRows>(tails, lane, lds, red, it);
#pragma unroll
                for (uint32_t r = 0; r < kRows; ++r)
                    if (!GDN_DEBUG && lane == 0) result[token * g.valueHeads * g.valueWidth + row0 + r] = round_bf16(g.queryScale * tails[r]);
            }
#pragma unroll
            for (uint32_t r = 0; r < kRows; ++r)
#pragma unroll
                for (uint32_t i = 0; i < 4; ++i) state[slot * g.stateStride + rowBase0 + r * 128 + i * 32] = rowState[r][i];
        });
    });
}

}  // namespace

SHIFTER_SYCL_KERNEL(gdn_recurrent_slots_wave32) {
    if (xor_sums()) recurrent_slots<true>(queue, d); else recurrent_slots<false>(queue, d);
}

namespace {

// recurrent<Replay> of gdn_recurrence_ckpt with CHECKPOINT_ROWS=4 (no CHECKPOINT_NORMS / CHECKPOINT_LDS), one wave.
template<bool Replay>
void checkpoint_recurrence(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const auto g = d.constants<RecurrenceGeometry>();
    const float* queries = d.binding<const float>(0);
    const float* keys = d.binding<const float>(1);
    const float* values = d.binding<const float>(2);
    const float* decayLog = d.binding<const float>(3);
    const float* beta = d.binding<const float>(4);
    float* state = d.binding<float>(5);
    float* result = d.binding<float>(6);
    float* checkpoint = d.binding<float>(7);
    queue.parallel_for(shifter_sycl::range(d.groups, 32), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
        const shifter_sycl::Ids id(it);
        const auto sg = it.get_sub_group();
        const uint32_t lane = id.index & 31u;
        const uint32_t first = id.gx * kRows;
        const uint32_t valueHead = first / g.valueWidth;
        const uint32_t keyHead = valueHead / (g.valueHeads / g.qkHeads);
        float rowState[kRows][4];
#pragma unroll
        for (uint32_t row = 0; row < kRows; ++row) {
            const uint32_t base = (first + row) * 128 + lane;
#pragma unroll
            for (uint32_t i = 0; i < 4; ++i) rowState[row][i] = Replay ? checkpoint[base + i * 32] : state[base + i * 32];
            if (!Replay) {
#pragma unroll
                for (uint32_t i = 0; i < 4; ++i) checkpoint[base + i * 32] = rowState[row][i];
            }
        }
        for (uint32_t token = 0; token < g.tokens; ++token) {
            const uint32_t qk = (token * g.qkHeads + keyHead) * 128 + lane;
            float q[4], k[4];
#pragma unroll
            for (uint32_t i = 0; i < 4; ++i) {
                q[i] = queries[qk + i * 32];
                k[i] = keys[qk + i * 32];
            }
            const float qNorm = vrsqrt(butterfly(sg, igc_dot4(q, q)) + g.epsilon);
            const float kNorm = vrsqrt(butterfly(sg, igc_dot4(k, k)) + g.epsilon);
            const uint32_t control = token * g.valueHeads + valueHead;
            const float alpha = vexp(decayLog[control]);
            const float betaValue = beta[control];
#pragma unroll
            for (uint32_t row = 0; row < kRows; ++row) {
                const float reduced = butterfly(sg, igc_dot4(k, rowState[row]));
                const uint32_t value = token * g.valueHeads * g.valueWidth + first + row;
                const float delta = betaValue * (values[value] - alpha * reduced * kNorm);
                float qn[4];
#pragma unroll
                for (uint32_t i = 0; i < 4; ++i) {
                    rowState[row][i] = igc_update(alpha, rowState[row][i], delta, k[i] * kNorm);
                    qn[i] = q[i] * qNorm;
                }
                if (!Replay) {
                    const float sum = butterfly(sg, igc_dot4(rowState[row], qn));
                    if (lane == 0) result[value] = round_bf16(g.queryScale * sum);
                }
            }
        }
#pragma unroll
        for (uint32_t row = 0; row < kRows; ++row) {
            const uint32_t base = (first + row) * 128 + lane;
#pragma unroll
            for (uint32_t i = 0; i < 4; ++i) state[base + i * 32] = rowState[row][i];
        }
    });
}

}  // namespace

SHIFTER_SYCL_KERNEL(gdn_recurrent_ckpt_wave32) { checkpoint_recurrence<false>(queue, d); }
SHIFTER_SYCL_KERNEL(gdn_replay_wave32) { checkpoint_recurrence<true>(queue, d); }

// gdn_recurrent_wave32 (gdn_recurrence, Wave32): one 32-lane subgroup per value row, the tokens in order,
// every lane sum the XOR butterfly with lane 0's value broadcast (recurrenceSum<true>).
// Bit-exact with the original (state and output) since the lane sums follow IGC's contraction (igc_dot4 / igc_update).
namespace {
struct PlainGeometry {
    uint32_t qkHeads, valueHeads, valueWidth, tokens;
    float queryScale, epsilon;
};
}  // namespace

SHIFTER_SYCL_KERNEL(gdn_recurrent_wave32) {
    const auto g = d.constants<PlainGeometry>();
    const float* queries = d.binding<const float>(0);
    const float* keys = d.binding<const float>(1);
    const float* values = d.binding<const float>(2);
    const float* decayLog = d.binding<const float>(3);
    const float* beta = d.binding<const float>(4);
    float* state = d.binding<float>(5);
    float* result = d.binding<float>(6);
    queue.parallel_for(shifter_sycl::range(d.groups, 32), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
        const shifter_sycl::Ids id(it);
        const auto sg = it.get_sub_group();
        const uint32_t lane = id.index, row = id.gx;
        const uint32_t valueHead = row / g.valueWidth;
        const uint32_t keyHead = valueHead / (g.valueHeads / g.qkHeads);
        const uint32_t base = row * 128 + lane;
        float rowState[4];
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) rowState[i] = state[base + i * 32];
        for (uint32_t token = 0; token < g.tokens; ++token) {
            const uint32_t qk = (token * g.qkHeads + keyHead) * 128 + lane;
            float q[4], k[4];
#pragma unroll
            for (uint32_t i = 0; i < 4; ++i) {
                q[i] = queries[qk + i * 32];
                k[i] = keys[qk + i * 32];
            }
            const float sx = butterfly(sg, igc_dot4(q, q)), sy = butterfly(sg, igc_dot4(k, k)), sz = butterfly(sg, igc_dot4(k, rowState));
            const float qNorm = vrsqrt(sx + g.epsilon);
            const float kNorm = vrsqrt(sy + g.epsilon);
            const uint32_t control = token * g.valueHeads + valueHead;
            const uint32_t value = token * g.valueHeads * g.valueWidth + row;
            const float alpha = vexp(decayLog[control]);
            const float delta = beta[control] * (values[value] - alpha * sz * kNorm);
            float qn[4];
#pragma unroll
            for (uint32_t i = 0; i < 4; ++i) {
                rowState[i] = igc_update(alpha, rowState[i], delta, k[i] * kNorm);
                qn[i] = q[i] * qNorm;
            }
            const float tail = igc_dot4(rowState, qn);
            const float sum = butterfly(sg, tail);
#if GDN_DEBUG
            if (lane == 0) {
                result[value * 8 + 0] = sx; result[value * 8 + 1] = sy; result[value * 8 + 2] = sz; result[value * 8 + 3] = qNorm;
                result[value * 8 + 4] = kNorm; result[value * 8 + 5] = alpha; result[value * 8 + 6] = delta; result[value * 8 + 7] = sum;
            }
#else
            if (lane == 0) result[value] = round_bf16(g.queryScale * sum);
#endif
        }
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) state[base + i * 32] = rowState[i];
    });
}

// ---- gdn_recurrent_ckpt_lds / gdn_replay_lds: CHECKPOINT_ROWS=4 CHECKPOINT_NORMS=1 CHECKPOINT_WAVES=4 CHECKPOINT_LDS=1 (the variant the
// B70 verifier runs). The query / key normalizers come from binding 8; the per-row sums go through the original's shared-memory tree
// (checkpointSums), which gives the bits of the slot kernel's 32-lane tree (lane_sums). The four subgroups of a work-group are
// independent (their own rows and shared-memory slices), so each runs here as a work-group of one subgroup.
namespace {

// The bindings of one checkpoint_lds dispatch (a layer): the multi launch of the replay carries four of them.
struct CkptArgs {
    RecurrenceGeometry g;
    const float *queries, *keys, *values, *decayLog, *beta, *normalizers;
    float *state, *result, *checkpoint;
};

inline CkptArgs ckpt_args(const shifter_sycl::Dispatch& d) {
    return {d.constants<RecurrenceGeometry>(), d.binding<const float>(0), d.binding<const float>(1), d.binding<const float>(2),
            d.binding<const float>(3), d.binding<const float>(4), d.binding<const float>(8), d.binding<float>(5),
            d.binding<float>(6), d.binding<float>(7)};
}

// The arguments of dispatch i, selected field by field (a selected reference makes every field access an indirect load in the token loop).
inline CkptArgs pick_ckpt(uint32_t i, const CkptArgs& a, const CkptArgs& b, const CkptArgs& c, const CkptArgs& d) {
    CkptArgs r;
#define SHIFTER_PICK(field) r.field = i == 0 ? a.field : i == 1 ? b.field : i == 2 ? c.field : d.field
    SHIFTER_PICK(g.qkHeads); SHIFTER_PICK(g.valueHeads); SHIFTER_PICK(g.valueWidth); SHIFTER_PICK(g.tokens);
    SHIFTER_PICK(g.queryScale); SHIFTER_PICK(g.epsilon); SHIFTER_PICK(g.snapshotStride); SHIFTER_PICK(g.reserved);
    SHIFTER_PICK(queries); SHIFTER_PICK(keys); SHIFTER_PICK(values); SHIFTER_PICK(decayLog); SHIFTER_PICK(beta);
    SHIFTER_PICK(normalizers); SHIFTER_PICK(state); SHIFTER_PICK(result); SHIFTER_PICK(checkpoint);
#undef SHIFTER_PICK
    return r;
}

// One 32-lane subgroup (a work-group) of checkpoint_lds: `gx` is its index inside its dispatch. Commit = false (hc-gdn, the
// verification of speculative tokens whose outcome the host does not know yet): neither the checkpoint nor the state is written,
// the replay over the accepted tokens advances the state (it then reads the state itself as its checkpoint).
// The token loop of one subgroup over `tokens` stored inputs, on the value rows held in registers. Replay: only the state moves.
template<bool Replay, bool Xor>
inline void ckpt_tokens(const CkptArgs& a, uint32_t tokens, const sycl::nd_item<3>& it, uint32_t lane, uint32_t first,
                        uint32_t valueHead, uint32_t keyHead, float (&rowState)[kRows][4], float* lds, float* red) {
    const auto& g = a.g;
    for (uint32_t token = 0; token < tokens; ++token) {
        const uint32_t qk = (token * g.qkHeads + keyHead) * 128 + lane;
        float q[4], k[4];
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            q[i] = a.queries[qk + i * 32];
            k[i] = a.keys[qk + i * 32];
        }
        const uint32_t norm = token * 2 * g.qkHeads + keyHead;
        const float qNorm = a.normalizers[norm], kNorm = a.normalizers[norm + g.qkHeads];
        const uint32_t control = token * g.valueHeads + valueHead;
        const float alpha = vexp(a.decayLog[control]);
        const float betaValue = a.beta[control];
        float sums[kRows];
#pragma unroll
        for (uint32_t row = 0; row < kRows; ++row) sums[row] = igc_dot4(k, rowState[row]);
        if constexpr (Xor) lane_sums_xor(sums, it.get_sub_group());
        else lane_sums<kRows>(sums, lane, lds, red, it);
        const uint32_t valueBase = token * g.valueHeads * g.valueWidth + first;
#pragma unroll
        for (uint32_t row = 0; row < kRows; ++row) {
            const float delta = betaValue * (a.values[valueBase + row] - alpha * sums[row] * kNorm);
            float qn[4];
#pragma unroll
            for (uint32_t i = 0; i < 4; ++i) {
                rowState[row][i] = igc_update(alpha, rowState[row][i], delta, k[i] * kNorm);
                qn[i] = q[i] * qNorm;
            }
            sums[row] = Replay ? 0.0f : igc_dot4(rowState[row], qn);
        }
        if (!Replay) {
            if constexpr (Xor) lane_sums_xor(sums, it.get_sub_group());
            else lane_sums<kRows>(sums, lane, lds, red, it);
            if (lane == 0) {
#pragma unroll
                for (uint32_t row = 0; row < kRows; ++row) a.result[valueBase + row] = round_bf16(g.queryScale * sums[row]);
            }
        }
    }
}

// One 32-lane subgroup (a work-group) of checkpoint_lds: `gx` is its index inside its dispatch. Commit = false (hc-gdn, the
// verification of speculative tokens whose outcome the host does not know yet): neither the checkpoint nor the state is written,
// the replay over the accepted tokens advances the state (it then reads the state itself as its checkpoint).
template<bool Replay, bool Commit, bool Xor>
inline void ckpt_group(const CkptArgs& a, const sycl::nd_item<3>& it, uint32_t gx, float* lds, float* red) {
    const auto& g = a.g;
    const uint32_t lane = uint32_t(it.get_local_linear_id()) & 31u;
    const uint32_t first = gx * kRows;
    const uint32_t valueHead = first / g.valueWidth;
    const uint32_t keyHead = valueHead / (g.valueHeads / g.qkHeads);
    float rowState[kRows][4];
#pragma unroll
    for (uint32_t row = 0; row < kRows; ++row) {
        const uint32_t base = (first + row) * 128 + lane;
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) rowState[row][i] = Replay ? a.checkpoint[base + i * 32] : a.state[base + i * 32];
        if (!Replay && Commit) {
#pragma unroll
            for (uint32_t i = 0; i < 4; ++i) a.checkpoint[base + i * 32] = rowState[row][i];
        }
    }
    ckpt_tokens<Replay, Xor>(a, g.tokens, it, lane, first, valueHead, keyHead, rowState, lds, red);
    if (!Commit) return;
#pragma unroll
    for (uint32_t row = 0; row < kRows; ++row) {
        const uint32_t base = (first + row) * 128 + lane;
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) a.state[base + i * 32] = rowState[row][i];
    }
}

// gdn_recurrent_lazy_lds (hc-gdn; off with SHIFTER_GDN_LAZY=0): the verification forward that never stores a speculative state. The state in
// memory is the one before the previous window. The previous window's accepted tokens (push word `snapshotStride` of them; their
// stored inputs lie int(`reserved`) floats from this window's) are applied first and stored through binding 7 (the state itself, or, for a pass that can be repeated,
// the other half of a double buffer), then this window runs without a store.
// Both loops are ckpt_tokens, so the state has the bits of gdn_replay_lds and the results those of gdn_recurrent_ckpt_lds.
template<bool Xor>
inline void lazy_group(const CkptArgs& a, const sycl::nd_item<3>& it, uint32_t gx, float* lds, float* red) {
    const auto& g = a.g;
    const uint32_t lane = uint32_t(it.get_local_linear_id()) & 31u;
    const uint32_t first = gx * kRows;
    const uint32_t valueHead = first / g.valueWidth;
    const uint32_t keyHead = valueHead / (g.valueHeads / g.qkHeads);
    float rowState[kRows][4];
#pragma unroll
    for (uint32_t row = 0; row < kRows; ++row) {
        const uint32_t base = (first + row) * 128 + lane;
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) rowState[row][i] = a.state[base + i * 32];
    }
    const uint32_t pending = g.snapshotStride;
    if (pending != 0) {
        CkptArgs old = a;
        const int32_t back = int32_t(g.reserved);
        old.queries += back; old.keys += back; old.values += back; old.decayLog += back; old.beta += back; old.normalizers += back;
        ckpt_tokens<true, Xor>(old, pending, it, lane, first, valueHead, keyHead, rowState, lds, red);
#pragma unroll
        for (uint32_t row = 0; row < kRows; ++row) {
            const uint32_t base = (first + row) * 128 + lane;
#pragma unroll
            for (uint32_t i = 0; i < 4; ++i) a.checkpoint[base + i * 32] = rowState[row][i];
        }
    }
    ckpt_tokens<false, Xor>(a, g.tokens, it, lane, first, valueHead, keyHead, rowState, lds, red);
}

template<bool Xor>
void lazy_lds(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const CkptArgs a = ckpt_args(d);
    const shifter_sycl::Groups groups{d.groups.x * 4, d.groups.y, d.groups.z};
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sumLds(kRows * 33, h);
        sycl::local_accessor<float, 1> reductions(kRows, h);
        h.parallel_for(shifter_sycl::range(groups, 32), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const shifter_sycl::Ids id(it);
            lazy_group<Xor>(a, it, id.gx, &sumLds[0], &reductions[0]);
        });
    });
}

template<bool Replay, bool Commit, bool Xor>
void checkpoint_lds(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const CkptArgs a = ckpt_args(d);
    const shifter_sycl::Groups groups{d.groups.x * 4, d.groups.y, d.groups.z};
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sumLds(kRows * 33, h);
        sycl::local_accessor<float, 1> reductions(kRows, h);
        h.parallel_for(shifter_sycl::range(groups, 32), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const shifter_sycl::Ids id(it);
            ckpt_group<Replay, Commit, Xor>(a, it, id.gx, &sumLds[0], &reductions[0]);
        });
    });
}

}  // namespace

SHIFTER_SYCL_KERNEL(gdn_recurrent_ckpt_lds) {
    if (xor_sums()) checkpoint_lds<false, true, true>(queue, d); else checkpoint_lds<false, true, false>(queue, d);
}
SHIFTER_SYCL_KERNEL(gdn_recurrent_peek_lds) {
    if (xor_sums()) checkpoint_lds<false, false, true>(queue, d); else checkpoint_lds<false, false, false>(queue, d);
}
SHIFTER_SYCL_KERNEL(gdn_replay_lds) {
    if (xor_sums()) checkpoint_lds<true, true, true>(queue, d); else checkpoint_lds<true, true, false>(queue, d);
}
// The lazy recurrence in its two forms with the same bits: one sub-group of 32 lanes a group, or one ESIMD thread a group
// (gdn_rec_esimd.h, which other kernels' launches also call beside their own work). The ESIMD form is the one the engine runs:
// with tokens pending it takes up to 10% less time (gdnbench lazy / esimd).
SHIFTER_SYCL_KERNEL(gdn_recurrent_lazy_sg) {
    if (xor_sums()) lazy_lds<true>(queue, d); else lazy_lds<false>(queue, d);
}
// ---- the lazy recurrence behind an awaited input (native/pass/linked.h) ----
// As Radiance's (r4d_gdn_recurrent_update...:1233) the wait comes first: nothing is loaded in front of it. Every binding it reads
// is read behind the wait and the L1 invalidate (queries, keys, values, decay, beta and normalizers of the ingress, and the state).
// The groups of the plain form, one thread each, sixteen to a work-group, so that one of them polls and they hold half of the card's
// threads at most. Every work-group signals once on every way out; one whose wait gave up writes nothing.
constexpr std::uint32_t kRecThreads = 16;
inline bool recurrence_in_esimd() {
    static const bool esimd = [] {
        const shifter::host::SyclOverrides options;
        const char* v = options.sycl_gdn_esimd.get();   // SHIFTER_GDN_ESIMD=0: the sub-group form
        return !v || std::atoi(v) != 0;
    }();
    return esimd;
}
template<bool Tree>
static void recurrent_lazy_linked(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const gdn_esimd::Args a = gdn_esimd::args(d, false);
    const shifter_sycl::chain::Link link = *d.link;
    const std::uint32_t n = gdn_esimd::groups(d);
    const sycl::range<1> all((n + kRecThreads - 1) / kRecThreads * kRecThreads);
    queue.parallel_for(sycl::nd_range<1>(all, sycl::range<1>(kRecThreads)), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        sycl::ext::intel::esimd::slm_init<64 + (Tree ? kRecThreads * gdn_esimd::kTreeRoom : 0)>();      // enter()'s verdict, the states of a tree's branches
        const std::uint32_t gx = std::uint32_t(it.get_global_id(0)), thread = std::uint32_t(it.get_local_id(0));
        if (shifter_sycl::gdn::argument_bits(link, a.qkHeads, a.valueHeads, a.valueWidth, a.tokens, a.queryScale, a.pending, a.back, a.commit, a.queries,
                                             a.keys, a.values, a.decayLog, a.beta, a.normalizers, a.state, a.result, a.checkpoint, a.walk, a.marks, a.path) == 0)      // never
            sycl::ext::intel::esimd::slm_block_store<std::uint32_t, 16>(0, sycl::ext::intel::esimd::simd<std::uint32_t, 16>(0u));
        if (shifter_sycl::chain::enter_fresh(link, thread, 0) && gx < n) gdn_esimd::recurrence<Tree>(a, gx, 64 + thread * gdn_esimd::kTreeRoom);
        shifter_sycl::chain::signal(link, thread);
    });
}
SHIFTER_SYCL_KERNEL(gdn_recurrent_lazy_esimd) {
    const gdn_esimd::Args a = gdn_esimd::args(d, false);
    if (d.link && d.link->counted() && !d.indirect) return a.walk ? recurrent_lazy_linked<true>(queue, d) : recurrent_lazy_linked<false>(queue, d);
    if (a.walk) {
        queue.parallel_for(sycl::nd_range<1>(gdn_esimd::groups(d), 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            sycl::ext::intel::esimd::slm_init<gdn_esimd::kTreeRoom>();
            gdn_esimd::recurrence<true>(a, std::uint32_t(it.get_global_id(0)));
        });
        return;
    }
    queue.parallel_for(sycl::range<1>(gdn_esimd::groups(d)), [=](sycl::item<1> it) SYCL_ESIMD_KERNEL {
        gdn_esimd::recurrence(a, std::uint32_t(it.get_id(0)));
    });
}
SHIFTER_SYCL_KERNEL(gdn_recurrent_lazy_lds) {
    if (recurrence_in_esimd()) shifter_sycl_kernel_gdn_recurrent_lazy_esimd(queue, d);
    else shifter_sycl_kernel_gdn_recurrent_lazy_sg(queue, d);
}

// The windows of several sequences in one layer: the groups of dispatch i behind those of i - 1.
SHIFTER_SYCL_MULTI(gdn_recurrent_lazy_lds) {
    const std::uint32_t each = gdn_esimd::groups(ds[0]);
    bool alike = recurrence_in_esimd();
    for (std::size_t i = 0; i < count; ++i) alike &= gdn_esimd::groups(ds[i]) == each && !(ds[i].link && ds[i].link->counted()) && !gdn_esimd::args(ds[i], false).walk;
    if (!alike) {
        for (std::size_t i = 0; i < count; ++i) shifter_sycl_kernel_gdn_recurrent_lazy_lds(queue, ds[i]);
        return;
    }
    std::array<gdn_esimd::Args, 4> a;
    for (std::size_t i = 0; i < 4; ++i) a[i] = gdn_esimd::args(ds[i < count ? i : count - 1], false);
    queue.parallel_for(sycl::range<2>(count, each), [=](sycl::item<2> it) SYCL_ESIMD_KERNEL {
        const std::uint32_t i = std::uint32_t(it.get_id(0));
        const auto pick = [&](auto field) SYCL_ESIMD_FUNCTION { return i == 0 ? a[0].*field : i == 1 ? a[1].*field : i == 2 ? a[2].*field : a[3].*field; };
        using A = gdn_esimd::Args;
        const A mine{pick(&A::qkHeads), pick(&A::valueHeads), pick(&A::valueWidth), pick(&A::tokens), pick(&A::queryScale), pick(&A::pending), pick(&A::back), false,
                     pick(&A::queries), pick(&A::keys), pick(&A::values), pick(&A::decayLog), pick(&A::beta), pick(&A::normalizers), pick(&A::state),
                     pick(&A::result), pick(&A::checkpoint), pick(&A::load_half), pick(&A::store_half), pick(&A::store), 0u, 0u, pick(&A::path)};
        gdn_esimd::recurrence(mine, std::uint32_t(it.get_id(1)));
    });
}

// The restore after a rejected draft replays every GDN layer (30 independent dispatches of one kernel): four layers per launch,
// the work-groups of dispatch i following those of i - 1 (each launch of 1,024 subgroups is latency-bound, so four run in the time of one).
template<bool Xor>
static void replay_multi(sycl::queue& queue, const shifter_sycl::Dispatch* ds, std::size_t count) {
    CkptArgs a[4];
    uint32_t start[5] = {0, 0, 0, 0, 0};
    const uint32_t n = uint32_t(count);
    for (uint32_t i = 0; i < 4; ++i) {
        a[i] = ckpt_args(ds[i < n ? i : n - 1]);
        start[i + 1] = i < n ? start[i] + ds[i].groups.x * 4 * ds[i].groups.y * ds[i].groups.z : start[i];
    }
    const CkptArgs a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3];
    const uint32_t s1 = start[1], s2 = start[2], s3 = start[3], total = start[4];
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sumLds(kRows * 33, h);
        sycl::local_accessor<float, 1> reductions(kRows, h);
        h.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, std::size_t(total) * 32), sycl::range<3>(1, 1, 32)),
                       [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const uint32_t wg = uint32_t(it.get_group(2));
            const uint32_t i = (wg >= s1 ? 1u : 0u) + (wg >= s2 ? 1u : 0u) + (wg >= s3 ? 1u : 0u);
            const uint32_t local = wg - (i == 0 ? 0u : i == 1 ? s1 : i == 2 ? s2 : s3);
            ckpt_group<true, true, Xor>(pick_ckpt(i, a0, a1, a2, a3), it, local, &sumLds[0], &reductions[0]);
        });
    });
}
SHIFTER_SYCL_MULTI(gdn_replay_lds) {
    if (xor_sums()) replay_multi<true>(queue, ds, count); else replay_multi<false>(queue, ds, count);
}

// access declarations (kernel.h)
// The sub-group form takes no link.
static shifter_sycl::LinkUse recurrent_lazy_link_use(const shifter_sycl::Dispatch& d) {
    if (d.indirect || !recurrence_in_esimd()) return shifter_sycl::LinkUse{};
    const std::uint32_t groups = (gdn_esimd::groups(d) + kRecThreads - 1) / kRecThreads;
    return shifter_sycl::LinkUse{groups, true, 0, kRecThreads, 64, 128, groups};
}
static const shifter_sycl::RegisterLinkUse gdn_recurrent_lazy_lds_link{"gdn_recurrent_lazy_lds", &recurrent_lazy_link_use};
static const shifter_sycl::RegisterLinkUse gdn_recurrent_lazy_esimd_link{"gdn_recurrent_lazy_esimd", &recurrent_lazy_link_use};
static const shifter_sycl::RegisterAccess gdn_recurrent_lazy_lds_access{"gdn_recurrent_lazy_lds", &gdn::access::recurrent_lazy};
static const shifter_sycl::RegisterAccess gdn_recurrent_lazy_esimd_access{"gdn_recurrent_lazy_esimd", &gdn::access::recurrent_lazy};
static const shifter_sycl::RegisterAccess gdn_recurrent_lazy_sg_access{"gdn_recurrent_lazy_sg", &gdn::access::recurrent_lazy};
