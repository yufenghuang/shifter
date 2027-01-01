#include "mixer.h"

#include "../../kernel.h"

#include <bit>
#include <cmath>
#include <stdexcept>

namespace shifter_sycl::native::pass {
namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

// The scratch, in bytes: normalized [rows][8192] floats, the two rotations [rows][8192] BF16, rank rows [rows][256] floats, the kernels' sink.
constexpr u64 kNormalized = u64(kMixerColumns) * 4, kRotation = u64(kMixerColumns) * 2, kRankRow = u64(kMixerRank) * 4, kSink = 4096;
struct Scratch {
    float *normalized, *rank;
    std::byte *rot_down, *rot_inject, *sink;
    Scratch(std::byte* at, u32 rows, bool shared_rotation) {
        normalized = reinterpret_cast<float*>(at);
        rot_down = at + rows * kNormalized;
        rot_inject = shared_rotation ? rot_down : rot_down + rows * kRotation;
        rank = reinterpret_cast<float*>(at + rows * (kNormalized + 2 * kRotation));
        sink = at + rows * (kNormalized + 2 * kRotation + kRankRow);
    }
};

// What every launch of the region is told; each entry binds what its kernel reads (the binding numbers of the present kernels).
struct Args {
    MixerWeights w;
    float* residual;
    const float *pending, *pending_gates;
    float *hidden, *gates;
    std::byte* scratch;
    u32 rows;
};

View view(const void* at, u64 bytes) {
    View v;
    v.base = static_cast<std::byte*>(const_cast<void*>(at));
    v.range = bytes;
    return v;
}
// a bank from its start to the end of this projection's rows: the kernels find their rows by a constant, the read-ahead by the view's tail
View codes(const MixerProjection& p, u64 rows, u64 columns) { return view(p.codes, (p.first + rows) * columns); }
View scales(const MixerProjection& p, u64 rows) { return view(p.scales, (p.first + rows) * 2); }

struct PrologueConstants { u32 tokens, flags, epsilon, carriers; };
struct ProjectConstants { u32 tokens, down, inject, consistent; };
struct UpConstants { u32 tokens, first, consistent, reserved; };

shifter_sycl::Groups prologue_groups(u32 rows) { return {4, rows, 1}; }
constexpr shifter_sycl::Groups kProjectGroups{17, 1, 1}, kUpGroups{128, 1, 1};

void prologue(sycl::queue& q, const Args& a, const Link* link) {
    static const auto kernel = shifter_sycl::find("hcf_prologue_wide");
    const bool update = a.pending, shared = a.w.down.signs == a.w.inject.signs;
    const Scratch s(a.scratch, a.rows, shared);
    const u64 T = a.rows;
    View v[12];
    v[0] = view(a.residual, T * kMixerColumns * 4);
    v[1] = update ? view(a.pending, T * kMixerWidth * 4) : v[0];                    // not used without an update
    v[2] = update ? view(a.pending_gates, T * kMixerStreams * 4) : view(a.gates, T * kMixerStreams * 4);
    v[3] = view(a.w.gain, u64(kMixerColumns) * 4);
    v[4] = view(s.normalized, T * kNormalized); v[5] = view(s.rot_down, T * kRotation); v[6] = view(s.rot_inject, T * kRotation);
    v[7] = view(a.w.down.signs, kMixerColumns); v[8] = view(a.w.inject.signs, kMixerColumns);
    v[9] = codes(a.w.down, kMixerRank, kMixerColumns); v[10] = codes(a.w.inject, kMixerStreams, kMixerColumns);
    v[11] = view(s.sink, kSink);
    const PrologueConstants c{a.rows, u32(update) | (shared ? 2u : 0u), std::bit_cast<u32>(a.w.epsilon), 0u};
    Dispatch d{v, &c, sizeof c, prologue_groups(a.rows)};
    d.link = link;
    kernel(q, d);
}

void project(sycl::queue& q, const Args& a, const Link* link) {
    static const auto kernel = shifter_sycl::find("hcf_project_xmx_pf");
    const Scratch s(a.scratch, a.rows, a.w.down.signs == a.w.inject.signs);
    const u64 T = a.rows;
    View v[12];
    v[0] = codes(a.w.down, kMixerRank, kMixerColumns); v[1] = scales(a.w.down, kMixerRank);
    v[2] = codes(a.w.inject, kMixerStreams, kMixerColumns); v[3] = scales(a.w.inject, kMixerStreams);
    v[4] = view(s.rot_down, T * kRotation); v[5] = view(s.rot_inject, T * kRotation);
    v[6] = view(s.rank, T * kRankRow); v[7] = view(a.gates, T * kMixerStreams * 4);
    v[8] = view(a.residual, T * kMixerColumns * 4);
    v[9] = codes(a.w.up, kMixerColumns, kMixerRank); v[10] = scales(a.w.up, kMixerColumns);
    v[11] = view(s.sink, kSink);
    const ProjectConstants c{a.rows, a.w.down.first, a.w.inject.first, 1u};
    Dispatch d{v, &c, sizeof c, kProjectGroups};
    d.link = link;
    kernel(q, d);
}

void up_mix(sycl::queue& q, const Args& a, const Link* link) {
    static const auto kernel = shifter_sycl::find("hcf_up_mix_xmx_v");
    const Scratch s(a.scratch, a.rows, a.w.down.signs == a.w.inject.signs);
    const u64 T = a.rows;
    View v[12];
    for (auto& x : v) x = view(a.residual, T * kMixerColumns * 4);
    v[0] = codes(a.w.up, kMixerColumns, kMixerRank); v[1] = scales(a.w.up, kMixerColumns);
    v[2] = view(s.rank, T * kRankRow); v[3] = view(s.normalized, T * kNormalized); v[4] = view(a.hidden, T * kMixerWidth * 4);
    const UpConstants c{a.rows, a.w.up.first, 1u, 0u};
    Dispatch d{v, &c, sizeof c, kUpGroups};
    d.link = link;
    kernel(q, d);
}

// What the kernel says it can do in a link, for this launch's groups and constants.
void link_of(Launch& l, const char* kernel, const void* constants, u32 bytes, shifter_sycl::Groups groups) {
    const auto use = shifter_sycl::link_use(shifter_sycl::find(kernel), Dispatch{nullptr, constants, bytes, groups});
    l.signals = use.signals;
    l.waits = use.waits;
    l.early_bytes = use.early_bytes;
}

bool rows_of(const MixerProjection& p, bool signs) { return p.codes && p.scales && (!signs || p.signs); }

}  // namespace

std::size_t mixer_scratch_bytes(int rows) { return std::size_t(rows) * (kNormalized + 2 * kRotation + kRankRow) + kSink; }

bool mixer_supported(const MixerWeights& w, const MixerStep& s) {
    return w.resident && w.bits == 8 && rows_of(w.down, true) && rows_of(w.inject, true) && rows_of(w.up, false) && w.gain && w.epsilon > 0 &&
           std::isfinite(w.epsilon) && s.rows >= 1 && s.rows <= int(kMixerRows) && s.residual && bool(s.pending) == bool(s.pending_gates) &&
           s.hidden && s.gates && s.scratch;
}

void mixer(const MixerWeights& w, const MixerStep& step, std::vector<Launch>& out) {
    if (!mixer_supported(w, step)) throw std::invalid_argument("native mixer: unsupported region");
    const u32 T = u32(step.rows);
    const Args a{w, step.residual, step.pending, step.pending_gates, step.hidden, step.gates, step.scratch, T};
    const Scratch s(step.scratch, T, w.down.signs == w.inject.signs);
    const u64 rows = T, columns = kMixerColumns;
    const auto constant = [](const void* at, u64 bytes) { return shifter_sycl::native::weights(static_cast<const std::byte*>(at), bytes); };
    const auto bank = [](const MixerProjection& p, u64 n, u64 wide, u32 blocks = 0, u32 block_bytes = 0) {
        return shifter_sycl::native::weights(p.codes + p.first * wide, n * wide, blocks, block_bytes);
    };
    const auto row_scales = [&](const MixerProjection& p, u64 n) { return constant(p.scales + p.first * 2ull, n * 2); };

    Launch p = make<prologue>(a);
    p.name = "hcf_prologue_wide";
    p.shape = {4 * T, 16, kMixerWidth * 4, 128};                              // the linked form's local memory
    p.ranges = {updates(step.residual, rows * columns), constant(w.gain, columns * 4), constant(w.down.signs, columns),
                constant(w.inject.signs, columns), writes(s.normalized, rows * columns), writes(s.rot_down, rows * kRotation),
                writes(s.rot_inject, rows * kRotation)};
    if (step.pending) {
        p.ranges.push_back(reads(step.pending, rows * kMixerWidth));
        p.ranges.push_back(reads(step.pending_gates, rows * kMixerStreams));
    }
    const PrologueConstants pc{T, 0u, 0u, 0u};
    link_of(p, "hcf_prologue_wide", &pc, sizeof pc, prologue_groups(T));

    Launch j = make<project>(a);
    j.name = "hcf_project_xmx_pf";
    j.shape = {kProjectGroups.x, 64, 64 * 512, 128};
    // sixteen groups read 16 rows of the down projection each, side by side; the seventeenth the four injection rows
    j.ranges = {bank(w.down, kMixerRank, columns, 16, 16 * kMixerColumns), bank(w.inject, kMixerStreams, columns),
                row_scales(w.down, kMixerRank), row_scales(w.inject, kMixerStreams), bank(w.up, kMixerColumns, kMixerRank),
                reads(s.rot_down, rows * kRotation), reads(s.rot_inject, rows * kRotation), writes(s.rank, rows * kMixerRank),
                writes(step.gates, rows * kMixerStreams)};
    const ProjectConstants jc{T, w.down.first, w.inject.first, 1u};
    link_of(j, "hcf_project_xmx_pf", &jc, sizeof jc, kProjectGroups);

    Launch u = make<up_mix>(a);
    u.name = "hcf_up_mix_xmx_v";
    u.shape = {kUpGroups.x / 4, kMixerStreams * 4, 4096, 128};    // the linked form's groups
    u.ranges = {bank(w.up, kMixerColumns, kMixerRank), row_scales(w.up, kMixerColumns), reads(s.rank, rows * kMixerRank),
                reads(s.normalized, rows * columns), writes(step.hidden, rows * kMixerWidth)};
    const UpConstants uc{T, w.up.first, 1u, 0u};
    link_of(u, "hcf_up_mix_xmx_v", &uc, sizeof uc, kUpGroups);

    for (Launch* l : {&p, &j, &u}) {
        l->layer = step.layer;
        out.push_back(std::move(*l));
    }
}

}  // namespace shifter_sycl::native::pass
