// The linear-attention layer of a narrow window: input projection, controls, recurrence, output projection.
#include "shifter/kernels/hip/pass/pass.h"
#include "gdn-multi-a8.hip"
#include "gdn-window.hip"
#include "dense-a8-persist.hip"

namespace shifter_native::ops::pass {
namespace {
constexpr int kInner = 4096, kControls = 64, kWidth = 2048;
struct GdnScratch {
    unsigned short *z, *controls, *y;
    signed char* codes;
    float* scales;
    signed char* input_codes;                   // the rotated INT8 rows for the kernels of experts-any.h, their scales
    float* input_scales;
    unsigned short *rotated;                    // BF16 rows for SQ9: of the input, then of the output
    GdnScratch(void* p, int rows) {
        auto* at = static_cast<unsigned char*>(p);
        const auto take = [&](std::size_t bytes) { auto* r = at; at += (bytes + 255) & ~std::size_t(255); return r; };
        z = reinterpret_cast<unsigned short*>(take(std::size_t(rows) * kInner * 2));
        controls = reinterpret_cast<unsigned short*>(take(std::size_t(rows) * kControls * 2));
        y = reinterpret_cast<unsigned short*>(take(std::size_t(rows) * kInner * 2));
        codes = reinterpret_cast<signed char*>(take(std::size_t(rows) * kInner));
        scales = reinterpret_cast<float*>(take(std::size_t(rows) * 32 * 4));
        input_codes = reinterpret_cast<signed char*>(take(std::size_t(rows) * kWidth));
        input_scales = reinterpret_cast<float*>(take(std::size_t(rows) * 4));
        rotated = reinterpret_cast<unsigned short*>(take(std::size_t(rows) * (kWidth + kInner) * 2));
        bytes = std::size_t(at - static_cast<unsigned char*>(p));
    }
    std::size_t bytes;
};
}

#if !SHIFTER_HIP_ROW_SCALES
std::size_t gdn_replay_bytes() { return std::size_t(shifter_gdn_window::Heads) * shifter_gdn_window::Rec * sizeof(float); }
std::size_t gdn_scratch_bytes(int rows) { return GdnScratch(nullptr, rows).bytes; }
#else
namespace row_scale {
#endif

hipError_t gdn(const GdnWeights& w, const GdnWindow& g, void* scratch, int rows, hipStream_t stream, const ReadAhead& ahead) {
    const int width = g.sequences > 0 ? rows / g.sequences : 0;     // rows of each sequence
    const bool step = !g.key;
#if SHIFTER_HIP_ROW_SCALES
    constexpr int most = kWideRows;
#else
    constexpr int most = kRows;
#endif
    if (rows < 1 || rows > most || width < 1 || width * g.sequences != rows || (step && width != 1)) return hipErrorInvalidValue;
    const GdnScratch s(scratch, rows);
    const auto* x = static_cast<const unsigned short*>(g.input);
    const bool any_input = w.input_code != PackedRowEncoding::SQ8, float_input = float_encoding(w.input_code), float_output = w.output_code != PackedRowEncoding::SQ8;
#if !SHIFTER_HIP_ROW_SCALES
    if (any_input || float_output) return hipErrorInvalidValue;
#endif
    const any::Dense inputs{{w.input_rows[0], w.input_rows[1], w.input_rows[2], w.input_rows[3]},
                            {2 * kInner, kInner, float_input ? kControls / 2 : 0, float_input ? kControls / 2 : 0},
                            {g.projected, s.z, s.controls, s.controls + kControls / 2}, {2 * kInner, kInner, kControls, kControls}};
    int rc = float_input ? w.input_code == PackedRowEncoding::SQ9 ? any::emit_rotate_rows(stream, x, w.input_signs, s.rotated, kWidth, rows) : RAD_OK
           : any_input ? any::emit_prepare(stream, x, w.input_signs, s.input_codes, s.input_scales, rows)
                       : emit_gdn_sq8_in_a8_multi(stream, true, x, w.input_signs, w.input, static_cast<const B*>(w.input_scales),
                                                  static_cast<B*>(g.projected), reinterpret_cast<B*>(s.z), rows, w.tiled);
    if (!rc && !float_input) R4D_BESIDE(stream);
    if (!rc && !float_input) rc = emit_dense_a8(stream, true, rows, kControls, kWidth, reinterpret_cast<const B*>(x), w.control_signs, w.controls,
                                static_cast<const B*>(w.control_scales), reinterpret_cast<B*>(s.controls));
    if (!rc && float_input)
        rc = any::emit_float_dense(stream, w.input_code, w.input_code == PackedRowEncoding::SQ9 ? s.rotated : x, kWidth, inputs, rows);
    else if (!rc && any_input) rc = any::emit_dense(stream, w.input_code, s.input_codes, s.input_scales, inputs, rows);
    shifter_gdn_window::Win p{};
    p.x = static_cast<const unsigned short*>(g.projected);
    p.z = s.z; p.a = s.controls; p.b = s.controls + kControls / 2;
    p.w = static_cast<const unsigned short*>(w.taps);
    p.history = static_cast<const unsigned short*>(g.history);
    p.state = static_cast<const float*>(g.state);
    p.offsets = static_cast<const long long*>(g.offsets);
    p.alog = static_cast<const float*>(w.log_a); p.dtb = static_cast<const float*>(w.bias);
    p.gain = static_cast<const unsigned short*>(w.gain);
    p.o = s.y; p.oq = s.codes; p.os = s.scales; p.signs = float_output ? w.ones : w.output_signs; p.ctr = static_cast<unsigned*>(g.counters);
    p.key = static_cast<unsigned short*>(g.key); p.value = static_cast<unsigned short*>(g.value); p.gate = static_cast<float*>(g.gate);
    p.replay = static_cast<float*>(g.replay); p.before = static_cast<const float*>(g.before);
    p.before_x = static_cast<const unsigned short*>(g.before_projected);
    p.accepted = static_cast<const int*>(g.accepted); p.source = static_cast<const long long*>(g.source);
    p.rows = width; p.act = g.sigmoid; p.scale = 0.08838834764831845f; p.thr = 20.f; p.eps = g.eps;
    const dim3 grid(32, g.sequences), block(256);
#if SHIFTER_HIP_ROW_SCALES
#define GDN_FORM(RT, STEP, EXACT, TREE) (shifter_gdn_window::gdn_window_kernel<RT, STEP, EXACT, TREE, r4dchain>)
    p.shape = g.shape;
    if (g.shape && (!g.exact || step || (g.sequences != 1 && g.source) || !g.replay || !g.value)) return hipErrorNotSupported;
#else
#define GDN_FORM(RT, STEP, EXACT, TREE) (shifter_gdn_window::gdn_window_kernel<RT, STEP, EXACT, r4dchain>)
    if (g.shape) return hipErrorNotSupported;
#endif
#define GDN_WINDOW(RT, STEP, EXACT) R4D_EMIT(stream, GDN_FORM(RT, STEP, EXACT, false), grid, block, 0, p)
#define GDN_WIDTHS(EXACT) (step ? GDN_WINDOW(1, true, EXACT) : width == 1 ? GDN_WINDOW(1, false, EXACT) : width == 2 ? GDN_WINDOW(2, false, EXACT) \
                           : width <= 4 ? GDN_WINDOW(4, false, EXACT) : GDN_WINDOW(8, false, EXACT))
#if SHIFTER_HIP_ROW_SCALES
    if (!rc && g.shape)
        rc = width <= 4 ? R4D_EMIT(stream, GDN_FORM(4, false, true, true), grid, block, 0, p) : R4D_EMIT(stream, GDN_FORM(8, false, true, true), grid, block, 0, p);
    else
#endif
    if (!rc) rc = g.exact ? GDN_WIDTHS(true) : GDN_WIDTHS(false);
#undef GDN_WIDTHS
#undef GDN_WINDOW
#undef GDN_FORM
    if (!rc && read_ahead(ahead, stream) != hipSuccess) rc = RAD_E_DEVICE;
    if (float_output) {
        auto* rotated = s.rotated + std::size_t(rows) * kWidth;
        const bool sq9 = w.output_code == PackedRowEncoding::SQ9;
        if (!rc && sq9) rc = any::emit_rotate_rows(stream, s.y, w.output_signs, rotated, kInner, rows);
        if (!rc) rc = any::emit_float_dense(stream, w.output_code, sq9 ? rotated : s.y, kInner, {{w.output_rows}, {kWidth}, {g.output}, {kWidth}}, rows);
        return rc ? hipErrorLaunchFailure : hipSuccess;
    }
    // A speculative window requests the output matrix block by block from 1 us into the recurrence, behind the state's own traffic.
    const auto project = w.tiled ? emit_gdn_sq8_out_a8_multi_dly<true> : emit_gdn_sq8_out_a8_multi_dly<false>;
    if (!rc) rc = project(stream, true, s.codes, s.scales, w.output, static_cast<const B*>(w.output_scales), static_cast<B*>(g.output), rows,
                          rows == kRows ? 101 : 0);
    return rc ? hipErrorLaunchFailure : hipSuccess;
}
#if SHIFTER_HIP_ROW_SCALES
} // namespace row_scale
#else

hipError_t commit_gdn(const GdnCommit& c, int sequences, int layers, hipStream_t stream) {
    if (sequences < 1 || sequences > c.capacity || layers < 1 || c.width < 1 || c.width > kRows) return hipErrorInvalidValue;
    const shifter_gdn_window::Commit p{static_cast<const unsigned short*>(c.key), static_cast<const unsigned short*>(c.value),
        static_cast<const unsigned short*>(c.projected), static_cast<const float*>(c.gate), static_cast<float*>(c.state),
        static_cast<unsigned short*>(c.history), c.state_stride, c.history_stride, reinterpret_cast<const long long*>(c.offsets), c.accepted,
        c.capacity, c.width, c.paths};
    shifter_gdn_window::gdn_commit_kernel<<<dim3(32, sequences, layers), 256, 0, stream>>>(p);
    return hipGetLastError();
}
#endif
} // namespace shifter_native::ops::pass
