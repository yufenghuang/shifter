// GDN convolution front end of the Intel decode:
//   gdn_ingress             gdn_ingress (+ gdn_ingress_compact: PROJECTED_BF16), gdn_ingress_parallel,
//                                              gdn_history_commit, gdn_controls
//   gdn_ingress_slots       gdn_ingress_slots (variant gdn_ingress_control: SINGLE_CONTROLS=1, wave32)
//   gdn_ingress_snap  gdn_ingress_snap (variant gdn_ingress_snap_norms: CHECKPOINT_NORMS=1, wave32)
#include "gdn_common.h"
#include <array>
#include <stdexcept>
#include "gdn_access.h"
#include "../native/pass/linked.h"

namespace {

using namespace shifter_sycl::gdn;

struct IngressGeometry {
    uint32_t qkHeads, valueHeads, valueWidth, tokens;
    float queryScale, epsilon;
};
// For the snapshotting ingress alone: the other kernels have threads that end without their arguments, and may not load more of them (rule 7).
struct IngressTreeGeometry : IngressGeometry {
    uint32_t pending; int32_t back;       // the recurrence's (gdn_rec_esimd.h: Geometry), not read here
    uint32_t tree;                        // the window as a draft tree (window_tree.h), 0: a line. Only in passes that can be repeated.
};

struct SlotGeometry {
    uint32_t slots[16];
    uint32_t qkHeads, valueHeads, valueWidth, tokens;
    float queryScale, epsilon;
    uint32_t historyStride, stateStride;
};

// readQkv without PROJECTED_BF16.
inline float previous(const float* history, const float* projected, uint32_t token, uint32_t channel, uint32_t channels,
                      uint32_t lag) {
    if (token < lag) return history[(3 + token - lag) * channels + channel];
    return round_bf16(projected[(token - lag) * channels + channel]);
}

inline void store_activated(float* queries, float* keys, float* values, uint32_t t, uint32_t channel, uint32_t qkWidth,
                            uint32_t vWidth, float activated) {
    if (channel < qkWidth) queries[t * qkWidth + channel] = activated;
    else if (channel < 2 * qkWidth) keys[t * qkWidth + channel - qkWidth] = activated;
    else values[t * vWidth + channel - 2 * qkWidth] = activated;
}

}  // namespace

SHIFTER_SYCL_KERNEL(gdn_ingress_parallel) {
    const auto g = d.constants<IngressGeometry>();
    const float* projected = d.binding<const float>(0);
    const float* taps = d.binding<const float>(1);
    const float* history = d.binding<const float>(2);
    float* queries = d.binding<float>(3);
    float* keys = d.binding<float>(4);
    float* values = d.binding<float>(5);
    queue.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) {
        const uint32_t qkWidth = g.qkHeads * 128;
        const uint32_t vWidth = g.valueHeads * g.valueWidth;
        const uint32_t channels = 2 * qkWidth + vWidth;
        const uint32_t channel = uint32_t(it.get_global_id(2)), token = uint32_t(it.get_global_id(1));
        if (channel >= channels) return;
        const float f0 = round_bf16(taps[channel]), f1 = round_bf16(taps[channels + channel]);
        const float f2 = round_bf16(taps[2 * channels + channel]), f3 = round_bf16(taps[3 * channels + channel]);
        const float w0 = previous(history, projected, token, channel, channels, 3);
        const float w1 = previous(history, projected, token, channel, channels, 2);
        const float w2 = previous(history, projected, token, channel, channels, 1);
        const float w3 = previous(history, projected, token, channel, channels, 0);
        const float convolved = dot4(f0, f1, f2, f3, w0, w1, w2, w3);
        const float activated = round_bf16(convolved * sigmoid(convolved));
        store_activated(queries, keys, values, token, channel, qkWidth, vWidth, activated);
    });
}

SHIFTER_SYCL_KERNEL(gdn_history_commit) {
    const auto g = d.constants<IngressGeometry>();
    const float* projected = d.binding<const float>(0);
    float* history = d.binding<float>(2);
    queue.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) {
        const uint32_t channels = 256 * g.qkHeads + g.valueHeads * g.valueWidth;
        const uint32_t channel = uint32_t(it.get_global_id(2));
        if (channel >= channels) return;
        const float a = previous(history, projected, g.tokens, channel, channels, 3);
        const float b = previous(history, projected, g.tokens, channel, channels, 2);
        const float c = previous(history, projected, g.tokens, channel, channels, 1);
        history[channel] = a;
        history[channels + channel] = b;
        history[2 * channels + channel] = c;
    });
}

namespace {
// The body of gdn_controls for thread i of its dispatch (a factory, so the fused launch below runs the same code).
template <bool LINKED = false>
inline auto controls_body(const shifter_sycl::Dispatch& d) {
    const auto g = d.constants<IngressGeometry>();
    const float* projected = d.binding<const float>(0);
    const float* taps = d.binding<const float>(1);
    const float* controls = d.binding<const float>(6);
    float* decayLog = d.binding<float>(7);
    float* beta = d.binding<float>(8);
    // seen (a linked form only): nothing runs, and what the arguments are is added to it (gdn_common.h: argument_bits)
    return [=](uint32_t i, std::uint64_t* seen = nullptr) {
        if constexpr (LINKED)
            if (seen) {
                *seen |= argument_bits(g.qkHeads, g.valueHeads, g.valueWidth, g.tokens, g.queryScale, g.epsilon, projected, taps, controls, decayLog, beta);
                return;
            }
        const uint32_t count = g.tokens * g.valueHeads;
        if (i >= count) return;
        const uint32_t head = i % g.valueHeads;
        const float a = round_bf16(projected[i]) + controls[g.valueHeads + head];
        const float softplus = sycl::fmax(a, 0.0f) + vlog(1.0f + vexp(-sycl::fabs(a)));
        decayLog[i] = -vexp(controls[head]) * softplus;
        beta[i] = sigmoid(round_bf16(taps[i]));
    };
}
}  // namespace

// ---- the ingress and the controls behind an awaited input (native/pass/linked.h) ----
// The wait comes first, as in Radiance's GDN kernels (r4d_gdp.hip:348): nothing is loaded in front of it. Every work-group signals
// once, on every way out; one whose wait gave up writes nothing. Behind the wait, past the L1 invalidate: the projections of the
// window (ingress binding 0; controls bindings 0 and 1); the history, the taps and the control gains are read there too.
namespace {
// items(it, seen): with seen, adds what its arguments are to it and does nothing else; without, the work of the item.
template <class Items>
inline void linked_gdn(sycl::handler& h, const shifter_sycl::Dispatch& d, const sycl::nd_range<3>& range, const Items& items) {
    const shifter_sycl::chain::Link l = *d.link;
    sycl::local_accessor<std::uint32_t, 1> verdict(16, h);
    h.parallel_for(range, [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
        std::uint64_t seen = argument_bits(l);
        items(it, &seen);
        if (seen == 0) verdict[1] = 1u;       // never
        if (shifter_sycl::chain::enter_items(l, it, verdict)) items(it, nullptr);
        shifter_sycl::chain::publish(l, it);
    });
}
}  // namespace

SHIFTER_SYCL_KERNEL(gdn_controls) {
    if (d.link && d.link->counted() && !d.indirect) {
        const auto linked = controls_body<true>(d);
        queue.submit([&](sycl::handler& h) {
            linked_gdn(h, d, shifter_sycl::range(d.groups, 128),
                       [=](const sycl::nd_item<3>& it, std::uint64_t* seen) { linked(uint32_t(it.get_global_id(2)), seen); });
        });
        return;
    }
    const auto body = controls_body(d);
    queue.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) { body(uint32_t(it.get_global_id(2))); });
}

// One thread per convolution channel; one extra workgroup computes the decay and beta controls (SINGLE_CONTROLS).
namespace {
inline auto ingress_slots_body(const shifter_sycl::Dispatch& d) {
    const auto g = d.constants<SlotGeometry>();
    const float* projected = d.binding<const float>(0);
    const float* taps = d.binding<const float>(1);
    float* history = d.binding<float>(2);
    float* queries = d.binding<float>(3);
    float* keys = d.binding<float>(4);
    float* values = d.binding<float>(5);
    const float* controls = d.binding<const float>(6);
    float* decayLog = d.binding<float>(7);
    float* beta = d.binding<float>(8);
    const float* controlA = d.binding<const float>(9);
    const float* controlB = d.binding<const float>(10);
    return [=](sycl::nd_item<3> it) {
        const uint32_t qkWidth = g.qkHeads * 128;
        const uint32_t vWidth = g.valueHeads * g.valueWidth;
        const uint32_t channels = 2 * qkWidth + vWidth;
        const uint32_t channel = uint32_t(it.get_global_id(2));
        if (channel >= channels) {
            const uint32_t i = channel - channels;
            if (i < g.valueHeads) {
                const float a = round_bf16(controlA[i]) + controls[g.valueHeads + i];
                decayLog[i] = -vexp(controls[i]) * (sycl::fmax(a, 0.0f) + vlog(1.0f + vexp(-sycl::fabs(a))));
                beta[i] = sigmoid(round_bf16(controlB[i]));
            }
            return;
        }
        const float f0 = round_bf16(taps[channel]), f1 = round_bf16(taps[channels + channel]);
        const float f2 = round_bf16(taps[2 * channels + channel]), f3 = round_bf16(taps[3 * channels + channel]);
        float h0 = 0, h1 = 0, h2 = 0;
        uint32_t slot = 0xffffffffu;
        for (uint32_t t = 0; t < g.tokens; ++t) {
            const uint32_t next = g.slots[t];
            if (next != slot) {
                if (slot != 0xffffffffu) {
                    const uint32_t base = slot * g.historyStride + channel;
                    history[base] = h0;
                    history[base + channels] = h1;
                    history[base + 2 * channels] = h2;
                }
                slot = next;
                const uint32_t base = slot * g.historyStride + channel;
                h0 = history[base];
                h1 = history[base + channels];
                h2 = history[base + 2 * channels];
            }
            const float current = round_bf16(projected[t * channels + channel]);
            const float convolved = dot4(f0, f1, f2, f3, h0, h1, h2, current);
            const float activated = round_bf16(convolved * sigmoid(convolved));
            store_activated(queries, keys, values, t, channel, qkWidth, vWidth, activated);
            h0 = h1;
            h1 = h2;
            h2 = current;
        }
        const uint32_t base = slot * g.historyStride + channel;
        history[base] = h0;
        history[base + channels] = h1;
        history[base + 2 * channels] = h2;
    };
}
}  // namespace

SHIFTER_SYCL_KERNEL(gdn_ingress_slots) {
    const auto body = ingress_slots_body(d);
    queue.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] { body(it); });
}

// The controls dispatch follows the ingress of a verification step with no barrier between them (the original stream overlaps them):
// one launch, the controls' work-groups after the ingress's.
SHIFTER_SYCL_FUSED(gdn_ingress_slots, gdn_controls) {
    if (da.groups.y != 1 || da.groups.z != 1 || db.groups.y != 1 || db.groups.z != 1) {
        shifter_sycl_kernel_gdn_ingress_slots(queue, da);
        shifter_sycl_kernel_gdn_controls(queue, db);
        return;
    }
    const auto ingress = ingress_slots_body(da);
    const auto controls = controls_body(db);
    const uint32_t first = da.groups.x;
    queue.parallel_for(shifter_sycl::range({da.groups.x + db.groups.x, 1, 1}, 128), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
        if (uint32_t(it.get_group(2)) < first) ingress(it);
        else controls(uint32_t(it.get_global_id(2)) - first * 128);
    });
}

// The snapshotting ingress of a speculative verification step; also writes the Q/K head normalizers (CHECKPOINT_NORMS).
namespace {
// Its body (a factory, so the fused launch below runs the same code); qkTile: 128 floats of the work-group.
struct SnapArgs {
    IngressTreeGeometry g;
    const float *projected, *taps;
    float *history, *queries, *keys, *values, *snapshots, *normalizers, *after;
};
inline SnapArgs snap_args(const shifter_sycl::Dispatch& d) {
    float* history = d.binding<float>(2);
    return {d.constants<IngressTreeGeometry>(), d.binding<const float>(0), d.binding<const float>(1), history, d.binding<float>(3), d.binding<float>(4),
            d.binding<float>(5), d.binding<float>(7), d.binding<float>(8),
            // The history after the window: in place, or, for a pass that can be repeated, where binding 6 says (a history of the same size;
            // the usual binding 6, the control gains, is shorter).
            d.bindings[6].range == d.bindings[2].range ? d.binding<float>(6) : history};
}
inline std::uint64_t snap_bits(const SnapArgs& a) {
    return argument_bits(a.g.qkHeads, a.g.valueHeads, a.g.valueWidth, a.g.tokens, a.g.queryScale, a.g.epsilon, a.g.tree, a.projected, a.taps, a.history,
                         a.queries, a.keys, a.values, a.snapshots, a.normalizers, a.after);
}
inline std::uint32_t snap_channels(const IngressGeometry& g) { return 2 * g.qkHeads * 128 + g.valueHeads * g.valueWidth; }
template <bool WHOLE = false, class Tile> inline void ingress_snap_item(const SnapArgs& a, const Tile& qkTile, const sycl::nd_item<3>& it) {
    const auto& g = a.g;
    const float *projected = a.projected, *taps = a.taps;
    float *history = a.history, *queries = a.queries, *keys = a.keys, *values = a.values, *snapshots = a.snapshots, *normalizers = a.normalizers, *after = a.after;
    // Not the linear id: it would load the y and z ids for every thread, and the controls that share this launch end without waiting for them.
    const uint32_t thread = uint32_t(it.get_local_id(2));
    const uint32_t qkWidth = g.qkHeads * 128;
    const uint32_t vWidth = g.valueHeads * g.valueWidth;
    const uint32_t channels = 2 * qkWidth + vWidth;
    const uint32_t channel = uint32_t(it.get_global_id(2));
    // (No window has kInTable for a tree. Asking makes every thread use the word, which a window of one row would leave unread: rule 7.)
    if (!WHOLE && (channel >= channels || g.tree == shifter::window_tree::kInTable)) {
        // A thread past the last channel ends here, after reading its arguments: a thread must not end with a load on its way, and theirs
        // are loaded in front of this branch. Addresses are never all zero, so nothing is written.
        if (snap_bits(a) == 0) history[0] = 0;
        return;
    }
    const auto sg = it.get_sub_group();
    float h0 = history[channel];
    float h1 = history[channels + channel];
    float h2 = history[2 * channels + channel];
    const float f0 = round_bf16(taps[channel]), f1 = round_bf16(taps[channels + channel]);
    const float f2 = round_bf16(taps[2 * channels + channel]), f3 = round_bf16(taps[3 * channels + channel]);
    // Snapshot 0 is the history in front of the window, snapshot n that behind row n - 1. A row of a tree starts from the one behind its parent.
    const uint32_t rows = g.tokens, tree = g.tree;
    uint32_t t = 0;
    do {                                      // a window has a token: no path past the loop without its loads
        const uint32_t at = t * 3 * channels + channel;
        snapshots[at] = h0;
        snapshots[at + channels] = h1;
        snapshots[at + 2 * channels] = h2;
        if (tree != 0 && t != 0) {
            const uint32_t from = (((tree >> (4 * t)) & 15u) + 1u) * 3 * channels + channel;
            h0 = snapshots[from];
            h1 = snapshots[from + channels];
            h2 = snapshots[from + 2 * channels];
        }
        const float current = round_bf16(projected[t * channels + channel]);
        const float convolved = dot4(f0, f1, f2, f3, h0, h1, h2, current);
        const float activated = round_bf16(convolved * sigmoid(convolved));
        store_activated(queries, keys, values, t, channel, qkWidth, vWidth, activated);
        if (channel < 2 * qkWidth) {
            qkTile[thread] = activated;
            sycl::group_barrier(it.get_group());
            if (thread < 32) {
                float sum = 0;
#pragma unroll
                for (uint32_t i = 0; i < 4; ++i) {
                    const float x = qkTile[thread + i * 32];
                    sum += x * x;
                }
#pragma unroll
                for (uint32_t step = 16; step > 0; step >>= 1) sum += sycl::permute_group_by_xor(sg, sum, step);
                if (thread == 0) normalizers[t * 2 * g.qkHeads + channel / 128] = vrsqrt(sum + g.epsilon);
            }
            sycl::group_barrier(it.get_group());
        }
        h0 = h1;
        h1 = h2;
        h2 = current;
    } while (++t < rows);
    after[channel] = h0;
    after[channels + channel] = h1;
    after[2 * channels + channel] = h2;
}

template <bool LINKED = false, bool WHOLE = false>       // WHOLE: every work-group is full of channels, so no thread ends early
inline auto ingress_snap_body(const shifter_sycl::Dispatch& d, const sycl::local_accessor<float, 1>& qkTile) {
    const SnapArgs a = snap_args(d);
    return [=](const sycl::nd_item<3>& it, std::uint64_t* seen = nullptr) {      // seen: as controls_body
        if constexpr (LINKED)
            if (seen) {
                *seen |= snap_bits(a);
                return;
            }
        ingress_snap_item<WHOLE>(a, qkTile, it);
    };
}
}  // namespace

SHIFTER_SYCL_KERNEL(gdn_ingress_snap) {
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> qkTile(128, h);
        if (d.link && d.link->counted() && !d.indirect) {
            const auto linked = ingress_snap_body<true>(d, qkTile);
            linked_gdn(h, d, shifter_sycl::range(d.groups, 128), [=](const sycl::nd_item<3>& it, std::uint64_t* seen) { linked(it, seen); });
            return;
        }
        const auto body = ingress_snap_body(d, qkTile);
        h.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] { body(it); });
    });
}

// The windows of several sequences in one layer, one launch each for the ingress and the controls: dispatch i is row i of the grid.
namespace {
inline bool alike(const shifter_sycl::Dispatch* ds, std::size_t count) {
    bool same = true;
    for (std::size_t i = 0; i < count; ++i)
        same &= ds[i].groups.x == ds[0].groups.x && ds[i].groups.y == 1 && ds[i].groups.z == 1 && !ds[i].indirect && !(ds[i].link && ds[i].link->counted());
    return same;
}
template <class T> inline T pick(std::uint32_t i, const std::array<T, 4>& a) { return i == 0 ? a[0] : i == 1 ? a[1] : i == 2 ? a[2] : a[3]; }
}  // namespace
SHIFTER_SYCL_MULTI(gdn_ingress_snap) {
    bool same = alike(ds, count);                             // one layer: the shape and the taps are everyone's
    for (std::size_t i = 0; i < count; ++i) same &= ds[i].binding<const float>(1) == ds[0].binding<const float>(1) && ds[i].constants<IngressGeometry>().tokens < 256;
    if (!same) {
        for (std::size_t i = 0; i < count; ++i) shifter_sycl_kernel_gdn_ingress_snap(queue, ds[i]);
        return;
    }
    SnapArgs a[4];
    for (std::size_t i = 0; i < 4; ++i) a[i] = snap_args(ds[i < count ? i : count - 1]);
    // Few arguments, so that every thread uses every block of them (see the exit in ingress_snap_item): a byte a sequence for the tokens, and the
    // sizes that all of them share in one word. Each window is a tree of its own.
    const auto& one = a[0].g;
    if (one.qkHeads > 255 || one.valueHeads > 255 || one.valueWidth > 65535) throw std::invalid_argument("invalid GDN ingress windows");
    const uint32_t sizes = one.qkHeads | one.valueHeads << 8 | one.valueWidth << 16;
    const uint32_t tokens = a[0].g.tokens | a[1].g.tokens << 8 | a[2].g.tokens << 16 | a[3].g.tokens << 24;
    const float queryScale = one.queryScale, epsilon = one.epsilon;
    const std::array<uint32_t, 4> trees{a[0].g.tree, a[1].g.tree, a[2].g.tree, a[3].g.tree};
    const float* taps = a[0].taps;
#define SHIFTER_FOUR(type, field) const std::array<type, 4> field{a[0].field, a[1].field, a[2].field, a[3].field}
    SHIFTER_FOUR(const float*, projected); SHIFTER_FOUR(float*, history); SHIFTER_FOUR(float*, queries); SHIFTER_FOUR(float*, keys);
    SHIFTER_FOUR(float*, values); SHIFTER_FOUR(float*, snapshots); SHIFTER_FOUR(float*, normalizers); SHIFTER_FOUR(float*, after);
#undef SHIFTER_FOUR
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> qkTile(128, h);
        h.parallel_for(shifter_sycl::range({ds[0].groups.x, uint32_t(count), 1}, 128), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const uint32_t i = uint32_t(it.get_group(1));
            IngressTreeGeometry g{};
            g.qkHeads = sizes & 255, g.valueHeads = sizes >> 8 & 255, g.valueWidth = sizes >> 16;
            g.tokens = tokens >> (8 * i) & 255, g.queryScale = queryScale, g.epsilon = epsilon, g.tree = pick(i, trees);
            SnapArgs mine{g, pick(i, projected), taps, pick(i, history), pick(i, queries), pick(i, keys), pick(i, values), pick(i, snapshots),
                          pick(i, normalizers), pick(i, after)};
            ingress_snap_item(mine, qkTile, it);
        });
    });
}
SHIFTER_SYCL_MULTI(gdn_controls) {
    if (!alike(ds, count)) {
        for (std::size_t i = 0; i < count; ++i) shifter_sycl_kernel_gdn_controls(queue, ds[i]);
        return;
    }
    const auto a = controls_body(ds[0]), b = controls_body(ds[count > 1 ? 1 : 0]), c = controls_body(ds[count > 2 ? 2 : 0]), e = controls_body(ds[count > 3 ? 3 : 0]);
    queue.parallel_for(shifter_sycl::range({ds[0].groups.x, uint32_t(count), 1}, 128), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
        const uint32_t i = uint32_t(it.get_group(1)), at = uint32_t(it.get_global_id(2));
        if (i == 0) a(at); else if (i == 1) b(at); else if (i == 2) c(at); else e(at);
    });
}

// The controls of a single-slot verification step follow its ingress with no barrier between them: one launch, the controls'
// work-groups after the ingress's (as for the slots form above).
SHIFTER_SYCL_FUSED(gdn_ingress_snap, gdn_controls) {
    // without separate head normalizers the snapshot form writes them into beta, which the controls write too
    const bool shared = da.binding<const float>(8) == db.binding<const float>(8);
    const bool whole = da.groups.x * 128 == snap_channels(da.constants<IngressGeometry>());
    if (shared || !whole || da.groups.y != 1 || da.groups.z != 1 || db.groups.y != 1 || db.groups.z != 1) {
        shifter_sycl_kernel_gdn_ingress_snap(queue, da);
        shifter_sycl_kernel_gdn_controls(queue, db);
        return;
    }
    const auto controls = controls_body<true>(db);
    const uint32_t first = da.groups.x;
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> qkTile(128, h);
        if (da.link && da.link->counted() && !da.indirect) {
            const auto linkedIngress = ingress_snap_body<true, true>(da, qkTile);
            linked_gdn(h, da, shifter_sycl::range({first + db.groups.x, 1, 1}, 128), [=](const sycl::nd_item<3>& it, std::uint64_t* seen) {
                if (seen) { linkedIngress(it, seen); controls(0, seen); }
                else if (uint32_t(it.get_group(2)) < first) linkedIngress(it);
                else controls(uint32_t(it.get_global_id(2)) - first * 128);
            });
            return;
        }
        const SnapArgs args = snap_args(da);
        h.parallel_for(shifter_sycl::range({da.groups.x + db.groups.x, 1, 1}, 128), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            // Every thread has the arguments of both parts loaded, and must have read them when it ends (rule 7): the question asks all. They are never all zero.
            std::uint64_t seen = snap_bits(args);
            controls(0, &seen);
            if (uint32_t(it.get_group(2)) < first + uint32_t(seen == 0)) ingress_snap_item<true>(args, qkTile, it);
            else controls(uint32_t(it.get_global_id(2)) - first * 128);
        });
    });
}

// gdn_ingress (gdn_ingress): sequential convolution over the tokens of one channel per invocation, history
// in registers. gdn_ingress_compact is the PROJECTED_BF16 variant (projected values read as bf16 pairs).
namespace {
template<bool BF16>
void gdn_ingress_sequential(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const auto g = d.constants<IngressGeometry>();
    const float* projected = d.binding<const float>(0);
    const float* taps = d.binding<const float>(1);
    float* history = d.binding<float>(2);
    float* queries = d.binding<float>(3);
    float* keys = d.binding<float>(4);
    float* values = d.binding<float>(5);
    queue.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) {
        const uint32_t qkWidth = g.qkHeads * 128;
        const uint32_t vWidth = g.valueHeads * g.valueWidth;
        const uint32_t channels = 2 * qkWidth + vWidth;
        const uint32_t channel = uint32_t(it.get_global_id(2));
        if (channel >= channels) return;
        auto read = [&](uint32_t index) {
            if constexpr (BF16) {
                const uint32_t pair = sycl::bit_cast<uint32_t>(projected[index >> 1]);
                return sycl::bit_cast<float>((index & 1u) != 0 ? pair & 0xffff0000u : pair << 16);
            } else {
                return round_bf16(projected[index]);
            }
        };
        float h0 = history[channel], h1 = history[channels + channel], h2 = history[2 * channels + channel];
        const float f0 = round_bf16(taps[channel]), f1 = round_bf16(taps[channels + channel]);
        const float f2 = round_bf16(taps[2 * channels + channel]), f3 = round_bf16(taps[3 * channels + channel]);
        for (uint32_t t = 0; t < g.tokens; ++t) {
            const float current = read(t * channels + channel);
            const float convolved = dot4(f0, f1, f2, f3, h0, h1, h2, current);
            const float activated = round_bf16(convolved * sigmoid(convolved));
            store_activated(queries, keys, values, t, channel, qkWidth, vWidth, activated);
            h0 = h1;
            h1 = h2;
            h2 = current;
        }
        history[channel] = h0;
        history[channels + channel] = h1;
        history[2 * channels + channel] = h2;
    });
}
}  // namespace

SHIFTER_SYCL_KERNEL(gdn_ingress) { gdn_ingress_sequential<false>(queue, d); }
SHIFTER_SYCL_KERNEL(gdn_ingress_compact) { gdn_ingress_sequential<true>(queue, d); }

// access declarations (kernel.h)
static const shifter_sycl::RegisterAccess gdn_ingress_snap_access{"gdn_ingress_snap", &gdn::access::ingress_snap};
// 128 work-items a group in sub-groups of 32; local memory: the wait's words, and in the ingress the 128 values of its tile.
static const shifter_sycl::RegisterLinkUse gdn_controls_link{"gdn_controls", [](const shifter_sycl::Dispatch& d) {
    if (d.indirect) return shifter_sycl::LinkUse{};
    const std::uint32_t groups = d.groups.x * d.groups.y * d.groups.z;
    return shifter_sycl::LinkUse{groups, true, 0, 4, 64, 128, groups};
}};
static const shifter_sycl::RegisterLinkUse gdn_ingress_snap_link{"gdn_ingress_snap", [](const shifter_sycl::Dispatch& d) {
    if (d.indirect) return shifter_sycl::LinkUse{};
    const std::uint32_t groups = d.groups.x * d.groups.y * d.groups.z;
    return shifter_sycl::LinkUse{groups, true, 0, 4, 128 * 4 + 64, 128, groups};
}};
static const shifter_sycl::RegisterAccess gdn_controls_access{"gdn_controls", &gdn::access::controls};
