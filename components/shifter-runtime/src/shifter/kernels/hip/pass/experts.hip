// The routed and the shared experts of a narrow window, and the write of their sum into the residual streams.
#include "shifter/kernels/hip/pass/pass.h"
#include "shifter/kernels/hip/narrow/wave.cuh"
#include "route-select.cuh"
#include "expert-launch.hip"
#include "dense-a8-persist.hip"
#include "gated-quant.cuh"
#include "r4d_ar_hc.h"

namespace shifter_native::ops::pass {
namespace {

using Half = unsigned short;
constexpr int kWidth = 2048, kInner = 512;

#if !SHIFTER_HIP_ROW_SCALES
__global__ __launch_bounds__(32) void repack_siq350(const std::uint8_t* rows, unsigned* tiles) {
    // One lane of one 128-column group of one tile: seven words, sixteen rows of 14 bits.
    const int lane = threadIdx.x, group = blockIdx.x % 16, tile = blockIdx.x / 16 % 64;
    const std::int64_t expert = blockIdx.x / 1024;
    const int bit = (group * 32 + lane) * 14;
    unsigned words[8] = {};
    for (int k = 0; k < 16; ++k) {
        const auto* row = rows + (expert * 1024 + tile * 8 + (k & 7) + (k >> 3) * 512) * 896 + bit / 8;
        const unsigned raw = row[0] | unsigned(row[1]) << 8 | (bit / 8 + 2 < 896 ? unsigned(row[2]) << 16 : 0u);
        const unsigned long long field = static_cast<unsigned long long>((raw >> (bit % 8)) & 0x3fffu) << (k * 14 % 32);
        words[k * 14 / 32] |= unsigned(field);
        words[k * 14 / 32 + 1] |= unsigned(field >> 32);
    }
    auto* to = tiles + ((expert * 64 + tile) * 16 + group) * 224 + lane;
    for (int i = 0; i < 7; ++i) to[i * 32] = words[i];
}

__global__ __launch_bounds__(64) void repack_siq425(const std::uint8_t* rows, std::uint8_t* planes) {
    const std::int64_t row = blockIdx.x;
    const auto* from = rows + row * 1088;
    auto* base = planes + (row >> 10) * 1088 * 1024;
    const int r = int(row & 1023);
    unsigned top = 0;
    for (int i = 0; i < 8; ++i) {
        const int quad = threadIdx.x * 8 + i, bit = quad * 17;
        const unsigned raw = from[bit / 8] | unsigned(from[bit / 8 + 1]) << 8 | unsigned(from[bit / 8 + 2]) << 16;
        const unsigned field = raw >> (bit % 8) & 0x1ffffu;
        reinterpret_cast<Half*>(base)[r * 512 + quad] = Half(field);
        top |= (field >> 16) << i;
    }
    base[(1 << 20) + r * 64 + threadIdx.x] = std::uint8_t(top);
}
#endif

// routed_gather_hc_rows of routed-gather-hc.hip with Shifter's residual write (narrow/mixer.cu).
__global__ __launch_bounds__(32) void gather_write(R4dArGather gather, const Half* gates, Half* residual, int rows, R4dTail) {
    r4d_chain_wait();
    __shared__ int inverse[kPaths];
    __shared__ float weights[kPaths], gate;
    const int lane = threadIdx.x, row = blockIdx.y;
    if (lane < kPaths) inverse[lane] = -1;
    __syncthreads();
    for (int s = lane; s < rows * kPaths; s += 32) {
        const int v = gather.sorted[s];
        if (v >= 0 && (v >> 3) == row) inverse[v & 7] = s;
    }
    if (lane < kPaths) weights[lane] = bf2f(gather.ew[row * kPaths + lane]);
    if (lane == 0) gate = 1.f / (1.f + __expf(-bf2f(gather.sg[std::int64_t(row) * gather.sg_ld])));
    __syncthreads();
    const int col = (blockIdx.x * 32 + lane) * 8;
    const int4 word = r4d_ar_gather_word<false>(gather, nullptr, inverse, weights, &gate, row, 0, col);
    narrow::add_gated_word(gates + row * 4, residual + std::int64_t(row) * 4 * kWidth + col, kWidth, 4, word);
    r4d_chain_done();
}

struct Scratch {
    int *ids, *sorted, *offsets, *counts;
    Half *weights, *products, *routed, *shared_gate_up, *shared_products, *shared;
    std::uint8_t* shared_codes;
    float* shared_scales;
    std::int8_t *gate_input, *shared_input;         // rotated INT8 rows of the kernels of experts-any.h, their scales
    float *gate_input_scales, *shared_input_scales;
    std::size_t bytes = 0;
    Scratch(void* base, int rows) {
        const auto take = [&]<class T>(T*& p, std::size_t n) {
            p = reinterpret_cast<T*>(static_cast<std::byte*>(base) + bytes);
            bytes += (n * sizeof(T) + 255) & ~std::size_t(255);
        };
        const std::size_t routes = std::size_t(rows) * kPaths;
        take(ids, routes); take(sorted, routes); take(offsets, kExperts + 1); take(counts, kExperts);
        take(weights, routes); take(products, routes * kInner); take(routed, routes * kWidth);
        take(shared_gate_up, std::size_t(rows) * 2 * kInner);
        take(shared_codes, std::size_t(rows) * kInner); take(shared_scales, std::size_t(rows) * kInner / 128);
        take(shared_products, std::size_t(rows) * kInner); take(shared, std::size_t(rows) * kWidth);
        take(gate_input, std::size_t(rows) * kWidth); take(gate_input_scales, rows);
        take(shared_input, std::size_t(rows) * kWidth * 2);        // or BF16
        take(shared_input_scales, rows);
    }
};

} // namespace

#if !SHIFTER_HIP_ROW_SCALES
bool has_wave_tiles(PackedRowEncoding encoding, int rows_per_expert, int width) {
    return (encoding == PackedRowEncoding::SIQ350 || encoding == PackedRowEncoding::SIQ425) && rows_per_expert == 1024 && width == kWidth;
}

hipError_t repack_wave_tiles(PackedRowEncoding encoding, const std::uint8_t* copy, std::uint8_t* codes, int experts, hipStream_t stream) {
    if (encoding == PackedRowEncoding::SIQ350)
        repack_siq350<<<experts * 1024, 32, 0, stream>>>(copy, reinterpret_cast<unsigned*>(codes));
    else if (encoding == PackedRowEncoding::SIQ425)
        repack_siq425<<<experts * 1024, 64, 0, stream>>>(copy, codes);
    else return hipErrorInvalidValue;
    return hipGetLastError();
}

std::size_t expert_scratch_bytes(int rows) { return Scratch(nullptr, rows).bytes; }
#else
namespace row_scale {
#endif

hipError_t experts(const ExpertWeights& w, const void* input, void* logits, const void* gates, void* residual, void* scratch,
                   unsigned* arrived, int rows, hipStream_t stream, const ReadAhead& ahead, const std::int32_t* live) {
#if SHIFTER_HIP_ROW_SCALES
    constexpr int most = kExpertRows;
#else
    constexpr int most = kRows;
#endif
    if (rows < 1 || rows > most) return hipErrorInvalidValue;
    const bool any_gate = !w.gate_waves, any_down = w.down != PackedRowEncoding::SQ4 || w.down_tiled, other_shared = w.shared != PackedRowEncoding::SQ8,
               float_shared = float_encoding(w.shared), any_shared = other_shared && !float_shared;
#if !SHIFTER_HIP_ROW_SCALES
    if (any_gate || any_down || other_shared) return hipErrorInvalidValue;
#endif
    const Scratch s(scratch, rows);
    const int routes = rows * kPaths, stride = kExperts + 1;
    const auto* x = static_cast<const B*>(input);
    auto* lg = static_cast<Half*>(logits);
    const auto bytes = [&](int i) { return reinterpret_cast<const std::uint8_t* const*>(w.tables + i * kExperts); };
    const auto scales = [&](int i) { return reinterpret_cast<const B* const*>(w.tables + i * kExperts); };
    const auto half = [](const Half* p) { return reinterpret_cast<const B*>(p); };
    // One block for 16 experts, each of its waves an eighth of the input; one for the shared expert's gate, in 16 parts.
    route_select::RgGeom router{};
    router.M = rows; router.K = kWidth; router.n_expert = router.n_local = kExperts; router.top_k = kPaths; router.lg_ld = stride; router.norm = 1;
    router.sk = 8; router.tpb = 1; router.nrb = kExperts / 16; router.skg = 16;
    const auto* routing = static_cast<const Half*>(w.router);
    constexpr std::size_t lds = std::max(std::size_t(16) * 256 * sizeof(float), sizeof(route_select::ScatterLds<8>));
    int rc = R4D_EMIT(stream, (route_select::router_gemm_topk_scatter_kernel<8, 8, r4dchain>), dim3(kExperts / 16 + 1, (rows + 15) / 16), dim3(256), lds,
                      static_cast<const Half*>(input), routing, routing + kExperts * kWidth, lg, lg + kExperts, s.ids, s.weights, s.sorted,
                      s.offsets, s.counts, arrived, router, route_select::Protect{}, live);
    if (!rc && any_gate) {
        R4D_BESIDE(stream);
        rc = any::emit_prepare(stream, input, w.gate_signs, s.gate_input, s.gate_input_scales, rows);
    }
    const bool rotate_shared = w.shared == PackedRowEncoding::SQ9;
    // A BF16 shared expert has nothing to do here, and the routed experts must not start beside the router.
    if (!rc && (!float_shared || rotate_shared)) R4D_BESIDE(stream);
    if (!rc && any_shared) rc = any::emit_prepare(stream, input, w.shared_gate_signs, s.shared_input, s.shared_input_scales, rows);
    const auto* shared_x = reinterpret_cast<const std::uint16_t*>(input);
    if (!rc && rotate_shared) {
        rc = any::emit_rotate_rows(stream, input, w.shared_gate_signs, s.shared_input, kWidth, rows);
        shared_x = reinterpret_cast<const std::uint16_t*>(s.shared_input);
    }
    for (int at = 0; !rc && !other_shared && at < rows; at += kWideRows)
        rc = emit_dense_a8(stream, true, std::min(rows - at, kWideRows), 2 * kInner, kWidth, x + std::int64_t(at) * kWidth, w.shared_gate_signs,
                           w.shared_gate_up, static_cast<const B*>(w.shared_gate_up_scales), reinterpret_cast<B*>(s.shared_gate_up) + at * 2 * kInner);
    const bool wide = routes > 32;
    any::Banks gate_banks, down_banks, shared_gate, shared_down;
    gate_banks = {bytes(0), bytes(1), w.tables + 2 * kExperts, {}, w.gate_tiled};
    down_banks = {bytes(3), bytes(4), w.tables + 5 * kExperts, {}, w.down_tiled};
    shared_gate.one[0] = w.shared_rows[0]; shared_gate.one[1] = w.shared_rows[1]; shared_down.one[0] = w.shared_rows[2];
    if (!rc) rc = any_gate
        ? any::emit_gate_up(stream, w.gate, s.gate_input, s.gate_input_scales, gate_banks, w.first_book, w.second_book, s.sorted, s.offsets,
                            s.products, routes)
        : w.gate == PackedRowEncoding::SIQ350
        ? emit_routed_gate_siq350_swiglu_rot(stream, true, x, nullptr, w.gate_signs, w.down_signs, w.first_book, bytes(0), scales(2), s.sorted,
                                             s.offsets, reinterpret_cast<B*>(s.products), routes, kPaths, wide)
        : emit_routed_gate_siq425_swiglu_rot(stream, true, x, w.gate_signs, w.down_signs, w.first_book, w.second_book, bytes(0), bytes(1),
                                             scales(2), s.sorted, s.offsets, reinterpret_cast<B*>(s.products), routes, kPaths, wide);
    if (!rc) R4D_BESIDE(stream);
    for (int at = 0; !rc && float_shared && at < rows; at += kWideRows) {       // [row][gate, up], as the SQ8 projection beside the router leaves them
        auto* to = s.shared_gate_up + at * 2 * kInner;
        rc = any::emit_float_dense(stream, w.shared, shared_x + std::int64_t(at) * kWidth, kWidth,
                                   {{w.shared_rows[0], w.shared_rows[1]}, {kInner, kInner}, {to, to + kInner}, {2 * kInner, 2 * kInner}}, std::min(rows - at, kWideRows));
    }
    if (!rc && any_shared) rc = any::emit_gate_up(stream, w.shared, s.shared_input, s.shared_input_scales, shared_gate, nullptr, nullptr, nullptr,
                                                  nullptr, s.shared_products, rows);
    else if (!rc) rc = R4D_EMIT(stream, (gated::gated_quant<0, true, true, 1>), dim3(rows), dim3(kInner / 128 * 32), 0, s.shared_gate_up,
                           s.shared_products, s.shared_codes, s.shared_scales, unsigned(rows), unsigned(kInner), unsigned(kInner / 128),
                           unsigned(2 * kInner), unsigned(kInner), unsigned(kInner), unsigned(kInner / 128), 0.f, 0.f);
    if (!rc && any_gate) {
        if (float_shared) R4D_BESIDE(stream);
        rc = any::emit_rotate(stream, s.products, w.down_signs, routes);        // the other gate/up kernels do it themselves
        if (!rc && !float_shared) R4D_BESIDE(stream);
    }
    if (!rc && (any_shared || rotate_shared)) rc = any::emit_rotate(stream, s.shared_products, w.shared_down_signs, rows);
    if (!rc && any_shared) rc = any::emit_down(stream, w.shared, s.shared_products, shared_down, nullptr, nullptr, nullptr, nullptr, s.shared, rows);
    for (int at = 0; !rc && float_shared && at < rows; at += kWideRows)
        rc = any::emit_float_dense(stream, w.shared, s.shared_products + at * kInner, kInner,
                                   {{w.shared_rows[2]}, {kWidth}, {s.shared + std::int64_t(at) * kWidth}, {kWidth}}, std::min(rows - at, kWideRows));
    for (int at = 0; !rc && !other_shared && at < rows; at += kWideRows)
        rc = emit_dense_a8(stream, true, std::min(rows - at, kWideRows), kWidth, kInner, half(s.shared_products) + at * kInner, w.shared_down_signs,
                           w.shared_down, static_cast<const B*>(w.shared_down_scales), reinterpret_cast<B*>(s.shared) + std::int64_t(at) * kWidth);
    if (!rc && (other_shared || !any_gate)) R4D_BESIDE(stream);       // else the shared expert ran beside the rotation this one waits for
    if (!rc && any_down) rc = any::emit_down(stream, w.down, s.products, down_banks, w.down_first_book, w.down_second_book, s.sorted, s.offsets,
                                             s.routed, routes);
    else if (!rc) rc = emit_routed_down_xm(stream, true, half(s.products), bytes(3), bytes(4), scales(5), s.sorted, s.offsets,
                                      reinterpret_cast<B*>(s.routed), routes, 0);
    if (!rc && read_ahead(ahead, stream) != hipSuccess) rc = RAD_E_DEVICE;
    const R4dArGather gather{s.routed, s.weights, s.sorted, s.shared, lg + kExperts, kWidth, kPaths, kWidth, stride, kPaths, routes, 1};
    if (!rc) rc = R4D_EMIT(stream, gather_write, dim3(kWidth / 256, rows), dim3(32), 0, gather, static_cast<const Half*>(gates),
                           static_cast<Half*>(residual), rows);
    return rc ? hipErrorLaunchFailure : hipSuccess;
}

#if SHIFTER_HIP_ROW_SCALES
} // namespace row_scale
#endif
} // namespace shifter_native::ops::pass
