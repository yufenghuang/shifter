#pragma once
// What the regions of the pass hand to the present kernels: 12 bindings and the constants of a projection.
#include "gdn.h"
#include "../../kernel.h"

namespace shifter_sycl::native::pass::detail {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

inline View view(const void* at, u64 bytes) {
    View v;
    v.base = static_cast<std::byte*>(const_cast<void*>(at));
    v.range = bytes;
    return v;
}

// One that the kernel does not use points at memory of the call, which nothing reads through it.
struct Bindings {
    View v[12];
    explicit Bindings(const void* spare) { for (auto& x : v) x = view(spare, 16); }
    View& operator[](int i) { return v[i]; }
};

struct DenseConstants { u32 columns, rows, row_offset, bits, row_stride, block_stride, scale_stride, uses_signs, tokens, mapped_rows, output_stride, output_offset, code_layout; };

// The signs and the Hadamard rotation in blocks of 512 in front of a projection (prepare_h512).
struct Rotate { const std::byte* signs; const float* from; float* to; u32 columns, tokens; };
inline void rotate(sycl::queue& q, const Rotate& a, const Link*) {
    static const auto kernel = shifter_sycl::find("prepare_h512");
    const DenseConstants c{a.columns, a.columns, 0, 16, 0, 0, 0, 1, a.tokens, 0, 0, 0, 0};
    const u64 bytes = u64(a.tokens) * a.columns * 4;
    Bindings v(a.from);
    v[2] = view(a.signs, a.columns); v[3] = view(a.from, bytes); v[4] = view(a.to, bytes);
    kernel(q, Dispatch{v.v, &c, sizeof c, {a.columns / 512, a.tokens, 1}});
}
inline Shape rotate_shape(u32 columns, u32 tokens) { return {columns / 512 * tokens, 8, 2048, 128}; }

// SQ8 rows with signs over rotated input: dense_xmx_b8.
struct Projection { GdnProjection weights; const float* from; float* to; u32 rows, columns, tokens; };
struct Prepared {                                   // a dispatch and what it points to
    Bindings v;
    DenseConstants c;
    explicit Prepared(const Projection& p) : v(p.from) {
        const auto& w = p.weights;
        c = {p.columns, p.rows, w.map ? 0 : w.first, 8, p.columns, 1, 2, 1, p.tokens, w.map ? 1u : 0u, p.rows, 0, 0};
        v[0] = view(w.codes, u64(w.stored) * p.columns);
        v[1] = view(w.scales, u64(w.stored) * 2);
        v[3] = v[4] = view(p.from, u64(p.tokens) * p.columns * 4);
        v[5] = view(p.to, u64(p.tokens) * p.rows * 4);
        if (w.map) v[8] = view(w.map, u64(p.rows) * 4);
    }
    Dispatch dispatch() const { return {v.v, &c, sizeof c, {(c.rows + 15) / 16, 1, 1}}; }
};
inline void project(sycl::queue& q, const Projection& a, const Link*) {
    static const auto kernel = shifter_sycl::find("dense_xmx_b8");
    const Prepared p(a);
    kernel(q, p.dispatch());
}
inline constexpr Shape kDense{0, 16, 8192, 128};    // of a dense_xmx group at up to 8 rows
inline Shape dense_shape(u32 rows) { Shape s = kDense; s.groups = (rows + 15) / 16; return s; }

inline bool usable(const GdnProjection& p, u32 rows) { return p.codes && p.scales && (p.map ? p.stored != 0 : p.first + u64(rows) <= p.stored); }
inline Range constant(const void* at, u64 bytes) { return weights(static_cast<const std::byte*>(at), bytes); }
// The codes, the scales, the map and the output; not the input.
inline void project_ranges(std::vector<Range>& r, const Projection& p) {
    const auto& w = p.weights;
    const u64 row = p.columns;
    if (w.map) {
        r.push_back(weights(w.codes, w.stored * row));
        r.push_back(weights(w.scales, u64(w.stored) * 2));
        r.push_back(constant(w.map, u64(p.rows) * 4));
    } else {
        r.push_back(weights(w.codes + w.first * row, p.rows * row, p.rows % 16 ? 0 : p.rows / 16, p.rows % 16 ? 0 : u32(16 * row)));
        r.push_back(weights(w.scales + u64(w.first) * 2, u64(p.rows) * 2));
    }
    r.push_back(writes(p.to, u64(p.tokens) * p.rows));
}

// BF16 rows without signs: dense_xmx_b16. `to_row`: the piece's first row within the `rows` output columns.
struct Bf16 { const std::byte* codes; const float* from; float* to; u32 columns, rows, tokens, count, to_row; };
inline void project_bf16(sycl::queue& q, const Bf16& a, const Link*) {
    static const auto kernel = shifter_sycl::find("dense_xmx_b16");
    const DenseConstants c{a.columns, a.count, 0, 16, 2 * a.columns, 66, 2, 0, a.tokens, 0, a.rows, a.to_row, 0};
    Bindings v(a.from);
    v[0] = view(a.codes, u64(a.count) * 2 * a.columns);
    v[1] = v[2] = v[3] = v[4] = view(a.from, u64(a.tokens) * a.columns * 4);
    v[5] = view(a.to, u64(a.tokens) * a.rows * 4);
    kernel(q, Dispatch{v.v, &c, sizeof c, {(a.count + 15) / 16, 1, 1}});
}
// One launch a piece from output row `first` on, as the present engine does. They write other columns of the same rows, so each names its own.
template <class Slice, int N>
void bf16_launches(const Slice (&slices)[N], const float* from, float* to, u32 columns, u32 rows, u32 first, u32 tokens, const char* name, int layer, std::vector<Launch>& out) {
    for (const auto& s : slices) {
        if (!s.count || s.first + s.count <= first) continue;
        const u32 skip = first > s.first ? first - s.first : 0, count = s.count - skip;
        const Bf16 a{s.rows + u64(skip) * 2 * columns, from, to, columns, rows, tokens, count, s.first + skip};
        Launch l = make<project_bf16>(a);
        l.name = name; l.layer = layer;
        l.shape = dense_shape(count);
        l.ranges = {reads(from, u64(tokens) * columns), weights(a.codes, u64(count) * 2 * columns, count % 16 ? 0 : count / 16, count % 16 ? 0 : 32 * columns)};
        if (count == rows) l.ranges.push_back(writes(to, u64(tokens) * rows));
        else for (u32 t = 0; t < tokens; ++t) l.ranges.push_back(writes(to + u64(t) * rows + a.to_row, count));
        out.push_back(std::move(l));
    }
}

}  // namespace shifter_sycl::native::pass::detail
