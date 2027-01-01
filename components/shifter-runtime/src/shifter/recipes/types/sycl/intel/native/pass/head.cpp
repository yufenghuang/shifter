#include "head.h"

#include "bindings.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace shifter_sycl::native::pass {
namespace {

using namespace detail;

constexpr u32 kHeadRowBytes = 1664, kHeadSlice = 32768;                     // SQ6: 64 blocks of 26 bytes; rows of a group column

// The constants of the present kernels.
struct RowConstants { u32 width, row_bytes, rows, copies; };
struct StreamConstants { u32 width, streams, rank, tokens, has_update; float epsilon; };
struct EngramConstants { u32 width, streams, tokens, taps, dilation; float epsilon; u32 tree = 0; };
struct SnapshotConstants { u32 channels, tokens, depth; float unused; u32 row_stride, round_input, snapshot_stride, reserved; };
struct NormConstants { u32 width, rows, streams; float epsilon; u32 row_stride, round_input, snapshot_stride, reserved; };
struct TapConstants { u32 tokens, tap, flags, base, positions[8]; };
struct ArgmaxConstants { u32 rows, vocab, chunks; };

// The kernels of 128 and 256 lanes without a required sub-group size run at 16 or 32 lanes a thread as the compiler likes: the larger count of
// threads is said here, the careful answer to "does it fit".
constexpr u32 kThreads128 = 8, kThreads256 = 16;

u32 groups_of(u64 lanes) { return u32((lanes + 127) / 128); }

struct Decode { PackedRows packed; float* to; u32 width, count, copies; };
void decode(sycl::queue& q, const Decode& a, const Link*) {
    static const auto kernel = shifter_sycl::find("sq4_rows_decode");
    const RowConstants c{a.width, a.packed.stride, a.count, a.copies};
    Bindings v(a.to);
    v[0] = view(a.packed.rows, (u64(a.count) * a.packed.stride + 3) & ~u64(3)); v[1] = view(a.packed.gains, u64(a.count) * 4);
    v[2] = view(a.to, u64(a.count) * a.copies * a.width * 4);
    kernel(q, Dispatch{v.v, &c, sizeof c, {groups_of(u64(a.count) * a.width / 4), 1, 1}});
}
Launch decode_launch(const Decode& d, const char* name, int layer) {
    Launch l = make<decode>(d);
    l.name = name; l.layer = layer;
    l.shape = {groups_of(u64(d.count) * d.width / 4), kThreads128, 0, 128, false};
    l.ranges = {reads(d.packed.rows, (u64(d.count) * d.packed.stride + 3) & ~u64(3)), reads(d.packed.gains, d.count), writes(d.to, u64(d.count) * d.copies * d.width)};
    return l;
}

bool whole(const AttentionWeights::Slice* slices, u32 rows) {
    u32 next = 0;
    for (int i = 0; i < kIndexSlices; ++i) {
        if (!slices[i].count) continue;
        if (!slices[i].rows || slices[i].first != next) return false;
        next += slices[i].count;
    }
    return next == rows;
}

// ---- Engram
struct EngramScratch {
    float *key, *value, *gated, *normalized;
    std::size_t floats = 0;
    EngramScratch(float* at, u64 rows) {
        const auto take = [&](u64 n) { float* p = at ? at + floats : nullptr; floats += (rows * n + 63) & ~u64(63); return p; };
        key = take(kChannels); value = take(kStreamWidth); gated = take(kChannels); normalized = take(kChannels);
    }
};
struct EngramArgs {
    EngramStep s;
    const float *key_gain, *query_gain, *conv_gain, *filter;
    u32 taps, dilation;
    float *key, *value, *gated, *normalized;
    u64 history() const { return u64(taps - 1) * dilation * kChannels; }
    EngramConstants constants() const { return {kStreamWidth, kStreams, u32(s.rows), taps, dilation, s.epsilon}; }
    u64 wide() const { return u64(s.rows) * kChannels * 4; }
};
void engram_apply(sycl::queue& q, const EngramStep& s, const Link*) {
    static const auto kernel = shifter_sycl::find("hc_apply");
    const StreamConstants c{kStreamWidth, kStreams, 0, u32(s.rows), 1, 1e-6f};          // the epsilon that the present call passes; not read
    Bindings v(s.residual);
    v[0] = view(s.residual, u64(s.rows) * kChannels * 4); v[1] = view(s.pending, u64(s.rows) * kStreamWidth * 4); v[2] = view(s.pending_gates, u64(s.rows) * kStreams * 4);
    kernel(q, Dispatch{v.v, &c, sizeof c, {kStreams, u32(s.rows), 1}});
}
void engram_prepare(sycl::queue& q, const EngramArgs& a, const Link*) {
    static const auto kernel = shifter_sycl::find("ple_prepare");
    const auto c = a.constants();
    Bindings v(a.normalized);
    v[0] = view(a.s.residual, a.wide()); v[1] = view(a.key, a.wide()); v[2] = view(a.value, u64(a.s.rows) * kStreamWidth * 4);
    v[3] = view(a.key_gain, kChannels * 4); v[4] = view(a.query_gain, kChannels * 4); v[5] = view(a.conv_gain, kChannels * 4);
    v[6] = view(a.gated, a.wide()); v[7] = view(a.normalized, a.wide());
    kernel(q, Dispatch{v.v, &c, sizeof c, {kStreams, u32(a.s.rows), 1}});
}
void engram_snapshots(sycl::queue& q, const EngramArgs& a, const Link*) {
    static const auto kernel = shifter_sycl::find("mtp_history_snapshots");
    const SnapshotConstants c{kChannels, u32(a.s.rows), (a.taps - 1) * a.dilation, 0.0f, 0, 0, u32(a.history()), a.s.tree};
    Bindings v(a.normalized);
    v[0] = view(a.s.history, a.history() * 4); v[1] = view(a.normalized, a.wide()); v[2] = view(a.s.snapshots, a.history() * a.s.rows * 4);
    kernel(q, Dispatch{v.v, &c, sizeof c, {kChannels / 128, 1, 1}});
}
void engram_convolve(sycl::queue& q, const EngramArgs& a, const Link*) {
    static const auto kernel = shifter_sycl::find("ple_convolve");
    auto c = a.constants();
    c.tree = a.s.tree;
    Bindings v(a.normalized);
    v[0] = view(a.s.residual, a.wide()); v[1] = view(a.filter, u64(kChannels) * a.taps * 4);
    v[3] = view(a.s.history_after, a.history() * 4);                // as long as binding 8: the kernel leaves `history` alone
    v[6] = view(a.gated, a.wide()); v[7] = view(a.normalized, a.wide()); v[8] = view(a.s.history, a.history() * 4);
    kernel(q, Dispatch{v.v, &c, sizeof c, {kChannels / 128, 1, 1}});
}

// ---- taps
struct Tap { const float* hidden; std::byte* ring; u32 index, frontier, rows; };
void record_tap(sycl::queue& q, const Tap& a, const Link*) {
    static const auto kernel = shifter_sycl::find("tap_record");
    const TapConstants c{a.rows, a.index, 0, a.frontier, {}};
    Bindings v(a.hidden);
    v[0] = view(a.hidden, u64(a.rows) * kStreamWidth * 4); v[1] = view(a.ring, u64(kTapLayers) * kTapPositions * kStreamWidth * 2);
    kernel(q, Dispatch{v.v, &c, sizeof c, {a.rows, 1, 1}});
}
struct Embeddings { const float *residual, *gain; float* to; float epsilon; u32 rows; };
u64 embedding_floats(u32 rows) { return u64(rows - 1) * kChannels + kStreamWidth; }
void normalize(sycl::queue& q, const Embeddings& a, const Link*) {
    static const auto kernel = shifter_sycl::find("mtp_rmsnorm_offset");
    const NormConstants c{kStreamWidth, a.rows, 0, a.epsilon, kChannels, 0, 0, 0};
    Bindings v(a.residual);
    v[0] = view(a.residual, embedding_floats(a.rows) * 4); v[1] = view(a.gain, kStreamWidth * 4); v[2] = view(a.to, u64(a.rows) * kStreamWidth * 4);
    kernel(q, Dispatch{v.v, &c, sizeof c, {a.rows, 1, 1}});
}

// ---- the last read and the output head
struct HeadScratch {
    float *normal, *turned, *rank, *mix, *hidden, *rotated, *tiles, *best;
    u32* index;
    std::size_t floats = 0;
    HeadScratch(float* at, u64 rows) {
        const auto take = [&](u64 n) { float* p = at ? at + floats : nullptr; floats += (n + 63) & ~u64(63); return p; };
        normal = take(rows * kChannels); turned = take(rows * kChannels); rank = take(rows * kHeadRank); mix = take(rows * kChannels);
        hidden = take(rows * kStreamWidth); rotated = take(rows * kStreamWidth); tiles = take((rows + 7) / 8 * 8 * kStreamWidth / 2);
        best = take(rows * kArgmaxChunks); index = reinterpret_cast<u32*>(take(rows * kArgmaxChunks));
    }
};
struct HeadArgs {
    HeadStep s;
    GdnProjection up, output;
    const float* gain;
    float epsilon;
    u32 vocab;
    float *normal, *rank, *mix, *hidden, *rotated, *tiles, *best;
    u32* index;
    StreamConstants constants() const { return {kStreamWidth, kStreams, kHeadRank, u32(s.rows), u32(s.pending != nullptr), epsilon}; }
};
void head_norm(sycl::queue& q, const HeadArgs& a, const Link*) {
    static const auto kernel = shifter_sycl::find("hc_norm");
    const auto c = a.constants();
    const u64 T = u64(a.s.rows);
    Bindings v(a.s.residual);
    v[0] = view(a.s.residual, T * kChannels * 4); v[3] = view(a.gain, kChannels * 4); v[4] = view(a.normal, T * kChannels * 4);
    if (a.s.pending) { v[1] = view(a.s.pending, T * kStreamWidth * 4); v[2] = view(a.s.pending_gates, T * kStreams * 4); }
    kernel(q, Dispatch{v.v, &c, sizeof c, {kStreams, u32(T), 1}});
}
void head_activate(sycl::queue& q, const HeadArgs& a, const Link*) {
    static const auto kernel = shifter_sycl::find("hc_activate");
    const auto c = a.constants();
    Bindings v(a.rank);
    v[5] = view(a.rank, u64(a.s.rows) * kHeadRank * 4);
    kernel(q, Dispatch{v.v, &c, sizeof c, {groups_of(u64(a.s.rows) * kHeadRank), 1, 1}});
}
void head_up(sycl::queue& q, const HeadArgs& a, const Link*) {
    static const auto kernel = shifter_sycl::find("project_narrow_b8");
    const DenseConstants c{kHeadRank, kChannels, a.up.first, 8, kHeadRank, 1, 2, 0, u32(a.s.rows), 0, kChannels, 0, 0};
    Bindings v(a.rank);
    v[0] = view(a.up.codes, u64(a.up.stored) * kHeadRank); v[1] = view(a.up.scales, u64(a.up.stored) * 2);
    v[3] = v[4] = view(a.rank, u64(a.s.rows) * kHeadRank * 4); v[5] = view(a.mix, u64(a.s.rows) * kChannels * 4);
    kernel(q, Dispatch{v.v, &c, sizeof c, {kChannels / 4, u32(a.s.rows), 1}});
}
void head_mix(sycl::queue& q, const HeadArgs& a, const Link*) {
    static const auto kernel = shifter_sycl::find("hc_mix");
    const auto c = a.constants();
    const u64 T = u64(a.s.rows);
    Bindings v(a.normal);
    v[4] = view(a.normal, T * kChannels * 4); v[6] = view(a.mix, T * kChannels * 4); v[7] = view(a.hidden, T * kStreamWidth * 4);
    kernel(q, Dispatch{v.v, &c, sizeof c, {groups_of(T * kStreamWidth), 1, 1}});
}
Groups head_groups(u32 vocab) { return {(std::min(vocab, kHeadSlice) + 15) / 16, 1, (vocab + kHeadSlice - 1) / kHeadSlice}; }
u32 tile_groups(int rows) { return u32(rows + 7) / 8 * (kStreamWidth / 16); }
void head_project(sycl::queue& q, const HeadArgs& a, const Link*) {        // two submits: the activation tiles as FP16, then the rows
    static const auto kernel = shifter_sycl::find("dense_xmx_b6");
    const u64 T = u64(a.s.rows);
    const DenseConstants c{kStreamWidth, a.vocab, a.output.first, 6, kHeadRowBytes, 26, 2, 1, u32(T), 0, a.vocab, 0, 0};
    Bindings v(a.rotated);
    v[0] = view(a.output.codes, u64(a.output.stored) * kHeadRowBytes); v[1] = view(a.output.scales, u64(a.output.stored) * 2);
    v[3] = v[4] = view(a.rotated, T * kStreamWidth * 4); v[5] = view(a.s.logits, T * a.vocab * 4); v[6] = view(a.tiles, (T + 7) / 8 * 8 * kStreamWidth * 2);
    kernel(q, Dispatch{v.v, &c, sizeof c, head_groups(a.vocab)});
}
Bindings argmax_bindings(const HeadArgs& a) {
    const u64 T = u64(a.s.rows);
    Bindings v(a.best);
    v[0] = view(a.s.logits, T * a.vocab * 4); v[1] = view(a.best, T * kArgmaxChunks * 4); v[2] = view(a.index, T * kArgmaxChunks * 4); v[3] = view(a.s.chosen, T * 4);
    return v;
}
void argmax_chunks(sycl::queue& q, const HeadArgs& a, const Link*) {
    static const auto kernel = shifter_sycl::find("argmax_partial");
    const ArgmaxConstants c{u32(a.s.rows), a.vocab, kArgmaxChunks};
    auto v = argmax_bindings(a);
    v[3] = view(a.best, 16);
    kernel(q, Dispatch{v.v, &c, sizeof c, {kArgmaxChunks, u32(a.s.rows), 1}});
}
void argmax_rows(sycl::queue& q, const HeadArgs& a, const Link*) {
    static const auto kernel = shifter_sycl::find("argmax_final");
    const ArgmaxConstants c{u32(a.s.rows), a.vocab, kArgmaxChunks};
    auto v = argmax_bindings(a);
    v[0] = view(a.best, 16);
    kernel(q, Dispatch{v.v, &c, sizeof c, {u32(a.s.rows), 1, 1}});
}

bool window(int rows) { return rows >= 2 && rows <= 8; }
bool positive(float x) { return x > 0 && std::isfinite(x); }
bool apart(const float* x, u64 n, const float* y, u64 m) { return !overlap(reads(x, n), reads(y, m)); }
void need(bool ok, const char* what) { if (!ok) throw std::invalid_argument(what); }

}  // namespace

bool packed_rows_supported(const PackedRows& p, std::uint32_t width) {
    const u32 blocks = width / 32;
    return p.rows && p.gains && width && width % 32 == 0 && (p.stride == blocks * 18 || p.stride == blocks * 22 || p.stride == blocks * 26 || p.stride == blocks * 32);
}

void token_embedding(const PackedRows& packed, float* residual, int rows, std::vector<Launch>& out) {
    need(residual && window(rows) && packed_rows_supported(packed, kStreamWidth), "native head: unsupported embedding rows");
    out.push_back(decode_launch({packed, residual, kStreamWidth, u32(rows), kStreams}, "token embedding", -1));
}
void engram_rows(const PackedRows& packed, std::uint32_t heads, std::uint32_t width, float* ngrams, int rows, int layer, std::vector<Launch>& out) {
    need(ngrams && heads && window(rows) && packed_rows_supported(packed, width), "native head: unsupported Engram rows");
    out.push_back(decode_launch({packed, ngrams, width, u32(rows) * heads, 1}, "engram rows", layer));
}

std::uint64_t engram_history_floats(const EngramWeights& w) { return u64(w.taps - 1) * w.dilation * kChannels; }
std::size_t engram_scratch_floats(int rows) { return EngramScratch(nullptr, u64(rows)).floats; }

bool engram_supported(const EngramWeights& w, const EngramStep& s) {
    if (!w.resident || !w.columns || w.columns % 64 || !whole(w.key, kChannels) || !whole(w.value, kStreamWidth) || !w.key_gain || !w.query_gain || !w.conv_gain || !w.filter ||
        w.taps < 2 || w.taps > 32 || !w.dilation || w.dilation > 32) return false;
    if (!window(s.rows) || !s.residual || !s.ngrams || !s.history || !s.history_after || !s.snapshots || !positive(s.epsilon) || (s.pending && !s.pending_gates)) return false;
    const u64 n = engram_history_floats(w);
    return apart(s.history, n, s.history_after, n) && apart(s.history, n, s.snapshots, n * s.rows) && apart(s.history_after, n, s.snapshots, n * s.rows);
}

void engram(const EngramWeights& w, const EngramStep& s, float* scratch, std::vector<Launch>& out) {
    need(scratch && engram_supported(w, s), "native head: unsupported Engram step");
    const u64 T = u64(s.rows);
    const EngramScratch t(scratch, T);
    const EngramArgs a{s, w.key_gain, w.query_gain, w.conv_gain, w.filter, w.taps, w.dilation, t.key, t.value, t.gated, t.normalized};
    const auto add = [&](Launch l, const char* name) { l.name = name; l.layer = s.layer; out.push_back(std::move(l)); };
    const auto with = [](Launch l, Shape shape, std::vector<Range> ranges) { l.shape = shape; l.ranges = std::move(ranges); return l; };
    const u64 wide = T * kChannels, past = a.history();
    if (s.pending)
        add(with(make<engram_apply>(s), {kStreams * u32(T), kThreads128, 0, 128, false},
                 {updates(s.residual, wide), reads(s.pending, T * kStreamWidth), reads(s.pending_gates, T * kStreams)}), "engram update");
    bf16_launches(w.key, s.ngrams, t.key, w.columns, kChannels, 0, u32(T), "engram key projection", s.layer, out);
    bf16_launches(w.value, s.ngrams, t.value, w.columns, kStreamWidth, 0, u32(T), "engram value projection", s.layer, out);
    add(with(make<engram_prepare>(a), {kStreams * u32(T), kThreads128, 1024, 128},
             {reads(s.residual, wide), reads(t.key, wide), reads(t.value, T * kStreamWidth), constant(w.key_gain, kChannels * 4), constant(w.query_gain, kChannels * 4),
              constant(w.conv_gain, kChannels * 4), writes(t.gated, wide), writes(t.normalized, wide)}), "engram prepare");
    add(with(make<engram_snapshots>(a), {kChannels / 128, kThreads128, 0, 128, false},
             {reads(s.history, past), reads(t.normalized, wide), writes(s.snapshots, past * T)}), "engram snapshots");
    add(with(make<engram_convolve>(a), {kChannels / 128, kThreads128, 0, 128, false},
             {updates(s.residual, wide), constant(w.filter, u64(kChannels) * w.taps * 4), reads(t.gated, wide), reads(t.normalized, wide), reads(s.history, past),
              writes(s.history_after, past)}), "engram convolution");
}

void tap(const float* hidden, std::byte* ring, std::uint32_t index, std::uint32_t frontier, int rows, int layer, std::vector<Launch>& out) {
    need(hidden && ring && index < kTapLayers && window(rows), "native head: unsupported tap");
    const u32 T = u32(rows), at = frontier % kTapPositions, front = std::min(T, kTapPositions - at);
    const u64 row = kStreamWidth * 2;
    std::byte* const own = ring + u64(index) * kTapPositions * row;
    Launch l = make<record_tap>({hidden, ring, index, frontier, T});
    l.name = "tap"; l.layer = layer; l.shape = {T, kThreads256, 0, 128, false};
    l.ranges = {reads(hidden, u64(T) * kStreamWidth), writes(own + at * row, front * row)};
    if (T > front) l.ranges.push_back(writes(own, (T - front) * row));
    out.push_back(std::move(l));
}
void embedding_tap(const float* residual, const float* gain, float epsilon, float* embeddings, int rows, std::vector<Launch>& out) {
    need(residual && gain && embeddings && positive(epsilon) && window(rows), "native head: unsupported embedding tap");
    const u32 T = u32(rows);
    Launch l = make<normalize>({residual, gain, embeddings, epsilon, T});
    l.name = "embedding tap"; l.shape = {T, kThreads256, 1024, 128};
    l.ranges = {reads(residual, embedding_floats(T)), constant(gain, kStreamWidth * 4), writes(embeddings, u64(T) * kStreamWidth)};
    out.push_back(std::move(l));
}

std::size_t head_scratch_floats(int rows) { return HeadScratch(nullptr, u64(rows)).floats; }

bool head_supported(const HeadWeights& w, const HeadStep& s) {
    if (!w.resident || w.bits != 8 || w.output_bits != 6 || w.down.map || w.up.map || w.output.map || !usable(w.down, kHeadRank) || !usable(w.up, kChannels) || !w.vocab || w.vocab % 16 || !usable(w.output, w.vocab) ||
        !w.down_signs || !w.output_signs || !w.gain || !positive(w.epsilon)) return false;
    return window(s.rows) && s.residual && s.logits && (!s.pending || s.pending_gates);
}

void head(const HeadWeights& w, const HeadStep& s, float* scratch, std::vector<Launch>& out) {
    need(scratch && head_supported(w, s), "native head: unsupported step");
    const u32 T = u32(s.rows);
    const HeadScratch t(scratch, T);
    const HeadArgs a{s, w.up, w.output, w.gain, w.epsilon, w.vocab, t.normal, t.rank, t.mix, t.hidden, t.rotated, t.tiles, t.best, t.index};
    const auto add = [&](Launch l, const char* name, Shape shape, std::vector<Range> ranges) {
        l.name = name; l.shape = shape; l.ranges = std::move(ranges);
        out.push_back(std::move(l));
    };
    const auto rows = [T](u64 n) { return T * n; };

    std::vector<Range> r{updates(s.residual, rows(kChannels)), constant(w.gain, kChannels * 4), writes(t.normal, rows(kChannels))};
    if (s.pending) { r.push_back(reads(s.pending, rows(kStreamWidth))); r.push_back(reads(s.pending_gates, rows(kStreams))); }
    add(make<head_norm>(a), "head norm", {kStreams * T, kThreads128, 512, 128}, std::move(r));
    add(make<detail::rotate>({w.down_signs, t.normal, t.turned, kChannels, T}), "head rotate streams", rotate_shape(kChannels, T),
        {constant(w.down_signs, kChannels), reads(t.normal, rows(kChannels)), writes(t.turned, rows(kChannels))});
    const Projection down{w.down, t.turned, t.rank, kHeadRank, kChannels, T};
    r = {reads(t.turned, rows(kChannels))};
    project_ranges(r, down);
    add(make<detail::project>(down), "head down projection", dense_shape(kHeadRank), std::move(r));
    add(make<head_activate>(a), "head activation", {groups_of(rows(kHeadRank)), kThreads128, 0, 128, false}, {updates(t.rank, rows(kHeadRank))});
    const Projection up{w.up, t.rank, t.mix, kChannels, kHeadRank, T};
    r = {reads(t.rank, rows(kHeadRank))};
    project_ranges(r, up);
    for (auto& x : r) x.blocks = x.block_bytes = 0;                         // the narrow kernel reads four rows a group, once a token
    add(make<head_up>(a), "head up projection", {kChannels / 4 * T, 4, 0, 128, false}, std::move(r));
    add(make<head_mix>(a), "head mix", {groups_of(rows(kStreamWidth)), kThreads128, 0, 128, false},
        {reads(t.normal, rows(kChannels)), reads(t.mix, rows(kChannels)), writes(t.hidden, rows(kStreamWidth))});

    add(make<detail::rotate>({w.output_signs, t.hidden, t.rotated, kStreamWidth, T}), "head rotate", rotate_shape(kStreamWidth, T),
        {constant(w.output_signs, kStreamWidth), reads(t.hidden, rows(kStreamWidth)), writes(t.rotated, rows(kStreamWidth))});
    const Groups g = head_groups(w.vocab);
    add(make<head_project>(a), "output head", {g.x * g.z + tile_groups(s.rows), 16, 8192, 128},
        {weights(w.output.codes + u64(w.output.first) * kHeadRowBytes, u64(w.vocab) * kHeadRowBytes, w.vocab / 16, 16 * kHeadRowBytes),
         weights(w.output.scales + u64(w.output.first) * 2, u64(w.vocab) * 2), reads(t.rotated, rows(kStreamWidth)),
         updates(t.tiles, u64(T + 7) / 8 * 8 * kStreamWidth / 2), writes(s.logits, rows(w.vocab))});
    if (!s.chosen) return;
    add(make<argmax_chunks>(a), "argmax chunks", {kArgmaxChunks * T, kThreads256, 2048, 128},
        {reads(s.logits, rows(w.vocab)), writes(t.best, rows(kArgmaxChunks)), writes(t.index, rows(kArgmaxChunks))});
    add(make<argmax_rows>(a), "argmax rows", {T, kThreads256, 2048, 128}, {reads(t.best, rows(kArgmaxChunks)), reads(t.index, rows(kArgmaxChunks)), writes(s.chosen, T)});
}

}  // namespace shifter_sycl::native::pass
