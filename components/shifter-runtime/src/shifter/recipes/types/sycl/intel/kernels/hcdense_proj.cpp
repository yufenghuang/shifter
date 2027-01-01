// packed-projection decode kernels of the Intel build:
//   prepare_h512, project_wave32           packed_projection
//   project_narrow_b8                      packed_projection_rdna4 (narrowRows<8>, 4 rows per group: the
//                                          Intel host builds project_narrow_b8, sq8_eight_rows needs native_m16_accumulator)
//   hc_inject_compact                      hc_inject_compact
//   prepare_dense_a8_rotated(_r2)          dense_a8_prepare
// All wave32 kernels run at subgroup size 32 (the host requires wave32 on Intel: enforce_wave32).
#include "../expert_lanes.h"
#include "hcdense_access.h"
#include "../native/pass/linked.h"
#include "../packed_rows.h"
#include "hcdense_common.h"

// original round() of the A8 quantizer: IGC lowers it to round-half-even (bit-exact test with x.5 ties).
#ifndef HCD_ROUND
#define HCD_ROUND sycl::rint
#endif

using namespace hcd;

namespace {

struct Projection {
    u32 columns, rows, rowOffset, bits, rowStride, blockStride, scaleStride, usesSigns, tokens, mappedRows;
    u32 outputStride, outputOffset, codeLayout;
};

struct Bytes {
    const std::byte* p;
    u32 load(u32 address) const { return *reinterpret_cast<const u32*>(p + address); }
};

inline u32 low_bits(Bytes data, u32 address, u32 bits) {
    const u32 bit = address % 32;
    u32 word = data.load(address / 32 * 4) >> bit;
    if (bit + bits > 32) word |= data.load(address / 32 * 4 + 4) << (32 - bit);
    return word & ((1u << bits) - 1);
}

inline float bf16(u32 bits) { return asf(bits << 16); }

inline u32 output_index(const Projection& a, u32 token, u32 row) {
    return token * (a.outputStride != 0 ? a.outputStride : a.rows) + a.outputOffset + row;
}

inline i32 signed_byte(u32 packed, u32 i) { return i32(((packed >> (i * 8u)) & 255u) ^ 128u) - 128; }

struct i4 { i32 x, y, z, w; };

// integerWeightsBank of packed_projection
inline i4 integer_weights(const Projection& a, Bytes bank, Bytes firstBook, Bytes secondBook, u32 row, u32 column) {
    const u32 start = row * a.rowStride;
    if (a.bits == 8u) {
        const u32 packed = bank.load(start + column);
        return {signed_byte(packed, 0), signed_byte(packed, 1), signed_byte(packed, 2), signed_byte(packed, 3)};
    }
    if (a.bits >= 12u) {
        const u32 field = low_bits(bank, start * 8 + (column / 4) * a.bits, a.bits);
        if (a.bits == 17u) {
            const u32 lo = low_bits(firstBook, (field & 255u) * 16, 16);
            const u32 hi = low_bits(secondBook, (field >> 8) * 16, 16);
            return {signed_byte(lo, 0), signed_byte(lo, 1), signed_byte(hi, 0), signed_byte(hi, 1)};
        }
        const u32 indexBits = a.bits - 4;
        const u32 index = field & ((1u << indexBits) - 1);
        const u32 packed = firstBook.load(index * 4);
        const u32 s = field >> indexBits;
        return {i32(packed & 255u) * (1 - 2 * i32(s & 1u)), i32((packed >> 8) & 255u) * (1 - 2 * i32((s >> 1) & 1u)),
                i32((packed >> 16) & 255u) * (1 - 2 * i32((s >> 2) & 1u)), i32(packed >> 24) * (1 - 2 * i32(s >> 3))};
    }
    const u32 block = (start + column / 32 * a.blockStride) * 8;
    const u32 first = column % 32;
    const u32 packed = low_bits(bank, block + first * a.bits, 4 * a.bits);
    const u32 state = low_bits(bank, block + 32 * a.bits + (first / 4) * 2, 2);
    const u32 sign = 1u << (a.bits - 1);
    const u32 mask = (1u << a.bits) - 1u;
    const i32 m = i32(1u << (state >> 1u)), lo = i32(state & 1u);
    auto q = [&](u32 v) { return ((i32(v ^ sign) - i32(sign)) * 2 + lo) * m; };
    return {q(packed & mask), q((packed >> a.bits) & mask), q((packed >> (2 * a.bits)) & mask), q((packed >> (3 * a.bits)) & mask)};
}


// D72: the same weights from a bank in the lane layout (moefuse_lanes_body.h: [block of 16 rows][iteration of 128 columns][dword][row in
// block]; the fields are split into index bytes, sign bits and high index bits). `field` is the work-item's lane: it decodes the four
// columns 4 * field.. of the 128-column `iteration` of `row` (a row of the bank, its slots numbered one after the other), with the
// values of integer_weights, for every format of expert_lanes.h. Loading and decoding are
// separate so that the loop over the iterations can issue the loads of several iterations before it uses any of them (the bank is read
// from DRAM, a load of one iteration that waits for its words stalls the lane for the whole latency).
struct LaneWords { u32 a, b, c; };

inline LaneWords lane_load(const Projection& a, const u32* bank, u32 row, u32 iteration, u32 field) {
    const u32 step = field >> 3, in_step = field & 7u;
    const u32* w = bank + ((row >> 4) * (a.columns >> 7) + iteration) * shifter_lanes::dwords(a.bits) * 16 + (row & 15u);
    if (a.bits == 12u) return {w[(3 * step + (in_step >> 2)) * 16], w[(3 * step + 2) * 16], 0u};
    if (a.bits == 14u) return {w[(3 * step + (in_step >> 2)) * 16], w[(3 * step + 2) * 16], w[(12 + (step >> 1)) * 16]};
    if (a.bits == 17u) return {w[(4 * step + (in_step >> 2)) * 16], w[(4 * step + 2 + (in_step >> 2)) * 16], w[16 * 16]};
    if (a.bits == 8u) return {w[(8 * step + in_step) * 16], 0u, 0u};
    // SQ4, SQ5, SQ6: 32 columns per step, the biased codes' nibbles in four dwords per step, the 16 state bits of two steps in one
    // dword, then the codes' bits above the nibble
    const u32 high = a.bits == 5u ? w[(18 + step) * 16] : a.bits == 6u ? w[(18 + 2 * step + (in_step >> 2)) * 16] : 0u;
    return {w[(4 * step + (in_step >> 1)) * 16], w[(16 + (step >> 1)) * 16], high};
}

inline i4 lane_decode(const Projection& a, const LaneWords& r, Bytes firstBook, Bytes secondBook, u32 field) {
    const u32 step = field >> 3, in_step = field & 7u;
    if (a.bits == 8u) return {signed_byte(r.a, 0), signed_byte(r.a, 1), signed_byte(r.a, 2), signed_byte(r.a, 3)};
    if (a.bits == 12u || a.bits == 14u) {      // (SIQ300 has no high index bits: c is zero)
        const u32 index = ((r.a >> (8 * (in_step & 3u))) & 255u) | (((r.c >> (2 * in_step + 16 * (step & 1u))) & 3u) << 8);
        const u32 signs = r.b >> in_step;
        const u32 packed = firstBook.load(index * 4);
        return {i32(packed & 255u) * (1 - 2 * i32(signs & 1u)), i32((packed >> 8) & 255u) * (1 - 2 * i32((signs >> 8) & 1u)),
                i32((packed >> 16) & 255u) * (1 - 2 * i32((signs >> 16) & 1u)), i32(packed >> 24) * (1 - 2 * i32((signs >> 24) & 1u))};
    }
    if (a.bits == 17u) {
        const u32 first = (r.a >> (8 * (in_step & 3u))) & 255u;
        const u32 second = ((r.b >> (8 * (in_step & 3u))) & 255u) | (((r.c >> (8 * step + in_step)) & 1u) << 8);
        const u32 lo = low_bits(firstBook, first * 16, 16);
        const u32 hi = low_bits(secondBook, second * 16, 16);
        return {signed_byte(lo, 0), signed_byte(lo, 1), signed_byte(hi, 0), signed_byte(hi, 1)};
    }
    const u32 nibbles = r.a >> (4 * (in_step & 1u));
    const u32 state = (r.b >> (16 * (step & 1u) + 2 * in_step)) & 3u;
    const i32 m = i32(1u << (state >> 1u)), lo = i32(state & 1u);
    const u32 high = a.bits == 5u ? ((r.c >> in_step) & 0x01010101u) << 4 : a.bits == 6u ? ((r.c >> (2 * (in_step & 3u))) & 0x03030303u) << 4 : 0u;
    const u32 codes = (nibbles & 0x0f0f0f0fu) | high;
    const i32 bias = i32(1u << (a.bits - 1u));
    auto q = [&](u32 k) { return ((i32((codes >> (8 * k)) & 255u) - bias) * 2 + lo) * m; };
    return {q(0), q(1), q(2), q(3)};
}

inline i4 lane_weights(const Projection& a, const u32* bank, Bytes firstBook, Bytes secondBook, u32 row, u32 iteration, u32 field) {
    return lane_decode(a, lane_load(a, bank, row, iteration, field), firstBook, secondBook, field);
}


constexpr float kH512Scale = 0.04419417382415922f;

}  // namespace

// ---- prepare_h512: sign flip + 512-point Hadamard in shared memory, 256 threads ------------------------------------------
namespace {
// LINKED (native/pass/linked.h): waits in its first statement, as Radiance's kernels without weights of their own do, and signals once on every way out. Behind
// the wait L1 is dropped (enter_items), so the source is read with ordinary loads. The barriers there are for local memory alone: no thread reads what another
// of its group wrote to global memory, and group_barrier would wait for all of the thread's global accesses each time.
template<bool LINKED>
void prepare_h512_launch(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const auto args = d.constants<Projection>();
    const Bytes signs{d.binding<const std::byte>(2)};
    const float* source = d.binding<const float>(3);
    float* prepared = d.binding<float>(4);
    const shifter_sycl::chain::Link link = LINKED ? *d.link : shifter_sycl::chain::Link{};
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> hadamard(512, h);
        sycl::local_accessor<u32, 1> verdict(1, h);             // LINKED only
        h.parallel_for(shifter_sycl::range(d.groups, 256), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            if constexpr (LINKED)
                if (!shifter_sycl::chain::enter_items(link, it, verdict)) return shifter_sycl::chain::publish(link, it);      // nothing is written
            const auto meet = [&] {
                if constexpr (LINKED) it.barrier(sycl::access::fence_space::local_space);
                else sycl::group_barrier(it.get_group());
            };
            const shifter_sycl::Ids id(it);
            const u32 lane = id.index;
            const u32 begin = id.gx * 512;
            const u32 row = id.gy * args.columns;
#pragma unroll
            for (u32 i = 0; i < 2; ++i) {
                const u32 column = begin + lane + 256 * i;
                const u32 sign = low_bits(signs, column * 8, 8);
                hadamard[lane + 256 * i] = source[row + column] * (sign == 255u ? -1.0f : 1.0f);
            }
            meet();
            for (u32 distance = 1; distance < 512; distance <<= 1) {
                const u32 low = 2 * lane - (lane & (distance - 1));
                const u32 high = low + distance;
                const float a = hadamard[low];
                const float b = hadamard[high];
                hadamard[low] = a + b;
                hadamard[high] = a - b;
                meet();
            }
            prepared[row + begin + lane] = round_bf16(hadamard[lane] * kH512Scale);
            prepared[row + begin + lane + 256] = round_bf16(hadamard[lane + 256] * kH512Scale);
            if constexpr (LINKED) shifter_sycl::chain::publish(link, it);
        });
    });
}
}  // namespace

SHIFTER_SYCL_KERNEL(prepare_h512) {
    if (d.link && d.link->counted() && !d.indirect) prepare_h512_launch<true>(queue, d);
    else prepare_h512_launch<false>(queue, d);
}
static const shifter_sycl::RegisterLinkUse prepare_h512_link{"prepare_h512", [](const shifter_sycl::Dispatch& d) {
    if (d.indirect) return shifter_sycl::LinkUse{};
    const std::uint32_t groups = d.groups.x * d.groups.y * d.groups.z;      // 256 work-items in sub-groups of 32
    return shifter_sycl::LinkUse{groups, true, 0, 8, 512 * 4 + 4, 128, groups};
}};

// ---- project_wave32: four output rows per group, one wave32 per row ------------------------------------------------------
namespace {
// The SQ6 LM head (2048 columns, 1,664-byte rows): each sub-group first copies its row into local memory with coalesced dword loads
// (13 per lane), then decodes the 3-byte fields from there. Reading the fields straight from memory issued ~1,500 unaligned gathers per
// row and reached ~410 GB/s. The arithmetic and its order are those of the generic path (bit-identical).
inline bool head_gather() { static const bool on = std::getenv("SHIFTER_SYCL_HEAD_GATHER") != nullptr; return on; }   // A/B: the old gathers
void project_head_sq6(sycl::queue& queue, const shifter_sycl::Dispatch& d, const Projection args) {
    const u32* words = d.binding<const u32>(0);
    const Bytes scales{d.binding<const std::byte>(1)};
    const float* prepared = d.binding<const float>(4);
    float* result = d.binding<float>(5);
    const u32* rowMap = d.binding<const u32>(8);
    constexpr u32 RG = 4u, WG = RG * 32u, RW = 416u;   // 1,664 bytes
    const std::uint64_t items = std::uint64_t(d.groups.x) * d.groups.y * d.groups.z * 128;
    const u32 parts = u32((items + 0x7ffffffeull) / 0x7fffffffull);
    const u32 step = parts > 1 ? (d.groups.y + parts - 1) / parts : d.groups.y;
    for (u32 first = 0; first < d.groups.y; first += step) {
    shifter_sycl::Groups part = d.groups;
    part.y = std::min(step, d.groups.y - first);
    queue.submit([&](sycl::handler& h) {
    sycl::local_accessor<u32, 1> slm(sycl::range<1>(RG * RW), h);
    h.parallel_for(shifter_sycl::range(part, WG), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
        const shifter_sycl::Ids id(it);
        const u32 gy = id.gy + first;
        const auto sg = it.get_sub_group();
        const u32 thread = id.index;
        const u32 outputRow = id.gx * RG + thread / 32 + id.gz * 32768;
        if (outputRow >= args.rows || outputRow >= (id.gz + 1) * 32768) return;
        const u32 lane = u32(sg.get_local_linear_id());
        u32 row = args.rowOffset + outputRow;
        if (args.mappedRows == 1) row = rowMap[outputRow];
        if (args.mappedRows >= 2) {
            const u32 slot = rowMap[gy];
            if (args.mappedRows >= 4 && slot == 0xffffffffu) return;
            row += slot * args.rows;
        }
        const u32 input = (args.mappedRows == 2 || args.mappedRows == 4 ? gy / 8 : gy) * args.columns;
        u32* local = &slm[(thread / 32) * RW];
        const u32* source = words + std::uint64_t(row) * RW;
#pragma unroll
        for (u32 k = 0; k < 13; ++k) local[lane + 32 * k] = source[lane + 32 * k];
        sycl::group_barrier(sg);
        auto load = [&](u32 address) { return local[address >> 2]; };
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        const u32 offset = (lane >> 3) * 26;
        const u32 at3 = (lane & 7) * 3;
        const u32 bits = ((offset + at3) & 3) * 8;
        const u32 shift = ((offset & 2) * 8) + (lane & 7) * 2;
#pragma unroll
        for (u32 i = 0; i < 16; ++i) {
            const u32 base = offset + 104 * i;
            const u32 px = load((base + at3) & ~3u), py = load(((base + at3) & ~3u) + 4);
            const u32 f = (px >> bits) | ((py << 1) << (31 - bits));
            const u32 state = (load((base + 24) & ~3u) >> shift) & 3u;
            const u32 lo = state & 1u, sh = state >> 1;
            auto val = [&](u32 field) { return ((i32((field & 63) ^ 32) - 32) * 2 + i32(lo)) << sh; };
            const i32 v0 = val(f), v1 = val(f >> 6), v2 = val(f >> 12), v3 = val(f >> 18);
            const u32 at = input + lane * 4 + 128 * i;
            s0 = sycl::fma(prepared[at], float(v0), s0);
            s1 = sycl::fma(prepared[at + 1], float(v1), s1);
            s2 = sycl::fma(prepared[at + 2], float(v2), s2);
            s3 = sycl::fma(prepared[at + 3], float(v3), s3);
        }
        float total;
        if (args.mappedRows >= 4u) {
            float t = (s0 + s2) + (s1 + s3);
#pragma unroll
            for (u32 k = 1; k < 32; k <<= 1) t = t + sycl::select_from_group(sg, t, lane ^ k);
            total = t;
        } else {
            total = wave_sum_tree32(sg, (s0 + s1) + (s2 + s3));
        }
        if (lane == 0) {
            const float scale = bf16(low_bits(scales, row * args.scaleStride * 8, 16));
            const float projected = total * scale;
            result[output_index(args, gy, outputRow)] = args.mappedRows == 5u ? round_bf16(projected) : projected;
        }
    });
    });
    }
}

template<bool Lanes>
void project_wave32_body(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const auto args = d.constants<Projection>();
    if (!Lanes && shifter_rows::sq6_2048(args.bits, args.columns, args.rowStride, args.blockStride, args.usesSigns != 0) && !head_gather()) {
        project_head_sq6(queue, d, args);
        return;
    }
    const Bytes weights{d.binding<const std::byte>(0)}, scales{d.binding<const std::byte>(1)};
    const u32* laneWords = d.binding<const u32>(0);
    const float* source = d.binding<const float>(3);
    const float* prepared = d.binding<const float>(4);
    float* result = d.binding<float>(5);
    const Bytes firstBook{d.binding<const std::byte>(6)}, secondBook{d.binding<const std::byte>(7)};
    const u32* rowMap = d.binding<const u32>(8);
    // The id queries are 32-bit signed (-fsycl-id-queries-range=int): a launch of 2^31 work-items or more is split along y, the
    // token rows (256 scored rows of the 248,320-row vocabulary are exactly 2^31).
    constexpr u32 RG = 4u, WG = RG * 32u;
    const std::uint64_t items = std::uint64_t(d.groups.x) * d.groups.y * d.groups.z * 128;
    const u32 parts = u32((items + 0x7ffffffeull) / 0x7fffffffull);
    const u32 step = parts > 1 ? (d.groups.y + parts - 1) / parts : d.groups.y;
    for (u32 first = 0; first < d.groups.y; first += step) {
    shifter_sycl::Groups part = d.groups;
    part.y = std::min(step, d.groups.y - first);
    queue.parallel_for(shifter_sycl::range(part, WG), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
        const shifter_sycl::Ids id(it);
        const u32 gy = id.gy + first;
        const auto sg = it.get_sub_group();
        const u32 thread = id.index;
        const u32 outputRow = id.gx * RG + thread / 32 + id.gz * 32768;
        if (outputRow >= args.rows || outputRow >= (id.gz + 1) * 32768) return;
        const u32 lane = u32(sg.get_local_linear_id());
        u32 row = args.rowOffset + outputRow;
        if (args.mappedRows == 1) row = rowMap[outputRow];
        if (args.mappedRows >= 2) {
            const u32 slot = rowMap[gy];
            if (args.mappedRows >= 4 && slot == 0xffffffffu) return;
            row += slot * args.rows;
        }
        const u32 input = (args.mappedRows == 2 || args.mappedRows == 4 ? gy / 8 : gy) * args.columns;
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        if (!Lanes && args.bits == 6 && args.columns == 2048 && args.blockStride == 26 && args.rowStride == 1664 && args.usesSigns != 0) {
            const u32 offset = row * args.rowStride + (lane >> 3) * 26;
            const u32 local = (lane & 7) * 3;
            const u32 bits = ((offset + local) & 3) * 8;
            const u32 shift = ((offset & 2) * 8) + (lane & 7) * 2;
#pragma unroll
            for (u32 i = 0; i < 16; ++i) {
                const u32 base = offset + 104 * i;
                const u32 px = weights.load((base + local) & ~3u), py = weights.load(((base + local) & ~3u) + 4);
                const u32 f = (px >> bits) | ((py << 1) << (31 - bits));
                const u32 state = (weights.load((base + 24) & ~3u) >> shift) & 3u;
                const u32 lo = state & 1u, sh = state >> 1;
                auto val = [&](u32 field) { return ((i32((field & 63) ^ 32) - 32) * 2 + i32(lo)) << sh; };
                const i32 v0 = val(f), v1 = val(f >> 6), v2 = val(f >> 12), v3 = val(f >> 18);
                const u32 at = input + lane * 4 + 128 * i;
                s0 = sycl::fma(prepared[at], float(v0), s0);
                s1 = sycl::fma(prepared[at + 1], float(v1), s1);
                s2 = sycl::fma(prepared[at + 2], float(v2), s2);
                s3 = sycl::fma(prepared[at + 3], float(v3), s3);
            }
        } else if (Lanes) {
            // U iterations of the bank are loaded before the first of them is used: the DRAM latency is paid once per U iterations
            constexpr u32 U = 4;
            const u32 iterations = args.columns >> 7;
            for (u32 first = 0; first < iterations; first += U) {
                LaneWords raw[U];
#pragma unroll
                for (u32 j = 0; j < U; ++j)
                    if (first + j < iterations) raw[j] = lane_load(args, laneWords, row, first + j, lane);
#pragma unroll
                for (u32 j = 0; j < U; ++j) {
                    if (first + j >= iterations) break;
                    const u32 at = input + (first + j) * 128 + lane * 4;
                    float a0, a1, a2, a3;
                    if (args.usesSigns != 0) { a0 = prepared[at]; a1 = prepared[at + 1]; a2 = prepared[at + 2]; a3 = prepared[at + 3]; }
                    else { a0 = source[at]; a1 = source[at + 1]; a2 = source[at + 2]; a3 = source[at + 3]; }
                    const i4 w = lane_decode(args, raw[j], firstBook, secondBook, lane);
                    s0 = sycl::fma(a0, float(w.x), s0);
                    s1 = sycl::fma(a1, float(w.y), s1);
                    s2 = sycl::fma(a2, float(w.z), s2);
                    s3 = sycl::fma(a3, float(w.w), s3);
                }
            }
        } else {
            for (u32 column = lane * 4; column < args.columns; column += 128) {
                const u32 at = input + column;
                float a0, a1, a2, a3;
                if (args.usesSigns != 0) { a0 = prepared[at]; a1 = prepared[at + 1]; a2 = prepared[at + 2]; a3 = prepared[at + 3]; }
                else { a0 = source[at]; a1 = source[at + 1]; a2 = source[at + 2]; a3 = source[at + 3]; }
                float w0, w1, w2, w3;
                if (args.bits == 16u) {
                    const u32 px = weights.load(row * args.rowStride + column * 2), py = weights.load(row * args.rowStride + column * 2 + 4);
                    w0 = bf16(px & 65535u); w1 = bf16(px >> 16u); w2 = bf16(py & 65535u); w3 = bf16(py >> 16u);
                    a0 = round_bf16(a0); a1 = round_bf16(a1); a2 = round_bf16(a2); a3 = round_bf16(a3);
                } else {
                    const i4 w = Lanes ? lane_weights(args, laneWords, firstBook, secondBook, row, column >> 7, lane)
                                       : integer_weights(args, weights, firstBook, secondBook, row, column);
                    w0 = float(w.x); w1 = float(w.y); w2 = float(w.z); w3 = float(w.w);
                }
                s0 = sycl::fma(a0, w0, s0);
                s1 = sycl::fma(a1, w1, s1);
                s2 = sycl::fma(a2, w2, s2);
                s3 = sycl::fma(a3, w3, s3);
            }
        }
        float total;
        if (args.mappedRows >= 4u) {
            float t = (s0 + s2) + (s1 + s3);
#pragma unroll
            for (u32 k = 1; k < 32; k <<= 1) t = t + sycl::select_from_group(sg, t, lane ^ k);
            total = t;
        } else {
            total = wave_sum_tree32(sg, (s0 + s1) + (s2 + s3));
        }
        if (lane == 0) {
            const float scale = args.bits == 16u ? 1.0f : bf16(low_bits(scales, row * args.scaleStride * 8, 16));
            const float projected = total * scale;
            result[output_index(args, gy, outputRow)] =
                (args.bits == 16u || args.mappedRows == 5u) ? round_bf16(projected) : projected;
        }
    });
    }
}
}  // namespace

SHIFTER_SYCL_KERNEL(project_wave32) { project_wave32_body<false>(queue, d); }
// D72: the twin the native layer runs when binding 0 is a lane bank (a capped slot bank or a full-card expert bank), selected by name + "_lanes"
SHIFTER_SYCL_KERNEL(project_wave32_lanes) { project_wave32_body<true>(queue, d); }

// ---- project_narrow_b8: narrowRows<8> (4 rows per group, batches of 8 / 4 / 1 column groups) -----------------------------
namespace {
template<int U>
inline void narrow_batch_b8(float& s0, float& s1, float& s2, float& s3, Bytes weights, const sycl::float4* x4, u32 start8,
                            u32 input, u32 column) {
    u32 w[U];
    sycl::float4 x[U];
#pragma unroll
    for (int u = 0; u < U; ++u) w[u] = weights.load(start8 / 8 + column + u * 128);
    const u32 vector = (input + column) / 4;
#pragma unroll
    for (int u = 0; u < U; ++u) x[u] = x4[vector + u * 32];
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const u32 p = w[u];
        s0 = sycl::fma(x[u].x(), float(i32(p << 24) >> 24), s0);
        s1 = sycl::fma(x[u].y(), float(i32(p << 16) >> 24), s1);
        s2 = sycl::fma(x[u].z(), float(i32(p << 8) >> 24), s2);
        s3 = sycl::fma(x[u].w(), float(i32(p) >> 24), s3);
    }
}
}  // namespace

namespace {
// One dispatch of project_narrow_b8: its bindings and constants (a fused launch carries several).
struct NarrowB8 {
    Projection args;
    Bytes weights, scales;
    const sycl::float4* source4;
    const sycl::float4* prepared4;
    float* result;
    const u32* rowMap;
};

inline NarrowB8 narrow_b8_of(const shifter_sycl::Dispatch& d) {
    return {d.constants<Projection>(), Bytes{d.binding<const std::byte>(0)}, Bytes{d.binding<const std::byte>(1)},
            d.binding<const sycl::float4>(3), d.binding<const sycl::float4>(4), d.binding<float>(5), d.binding<const u32>(8)};
}

// The work-group (gx, gy, gz) of the dispatch.
inline void narrow_b8_group(const NarrowB8& p, sycl::nd_item<3> it, u32 gx, u32 gy, u32 gz) {
    const auto& args = p.args;
    const Bytes weights = p.weights, scales = p.scales;
    const auto sg = it.get_sub_group();
    const u32 thread = u32(it.get_local_linear_id());
    const u32 outputRow = gx * 4 + gz * 32768 + thread / 32;
    if (outputRow >= args.rows) return;
    u32 row = args.rowOffset + outputRow;
    if (args.mappedRows == 1) row = p.rowMap[outputRow];
    if (args.mappedRows >= 2) {
        const u32 slot = p.rowMap[gy];
        if (args.mappedRows >= 4 && slot == 0xffffffffu) return;
        row += slot * args.rows;
    }
    const u32 input = (args.mappedRows == 2 || args.mappedRows == 4 ? gy / 8 : gy) * args.columns;
    const u32 lane = u32(sg.get_local_linear_id());
    const u32 columns = args.columns;
    const sycl::float4* x4 = args.usesSigns != 0 ? p.prepared4 : p.source4;
    const u32 start8 = row * args.rowStride * 8;
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    u32 column = lane * 4;
    for (; column + 7 * 128 + 3 < columns; column += 8 * 128) narrow_batch_b8<8>(s0, s1, s2, s3, weights, x4, start8, input, column);
    for (; column + 3 * 128 + 3 < columns; column += 4 * 128) narrow_batch_b8<4>(s0, s1, s2, s3, weights, x4, start8, input, column);
    for (; column + 3 < columns; column += 128) narrow_batch_b8<1>(s0, s1, s2, s3, weights, x4, start8, input, column);
    const float value = wave_sum_tree32(sg, (s0 + s2) + (s1 + s3));
    if (lane == 0) {
        const float scale = bf16(low_bits(scales, row * args.scaleStride * 8, 16));
        p.result[output_index(args, gy, outputRow)] = value * scale;
    }
}
}  // namespace

SHIFTER_SYCL_KERNEL(project_narrow_b8) {
    const NarrowB8 p = narrow_b8_of(d);
    queue.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
        const shifter_sycl::Ids id(it);
        narrow_b8_group(p, it, id.gx, id.gy, id.gz);
    });
}

namespace {
// Field-wise selection of dispatch i's parameters: scalar selects on kernel arguments stay in registers; indexing a captured
// array with the work-group's index would copy the whole array to scratch in every work-item (+29 us per launch measured).
template<class T> inline T pick4(u32 i, const T& a, const T& b, const T& c, const T& d) { return i == 0 ? a : i == 1 ? b : i == 2 ? c : d; }

inline NarrowB8 pick_narrow(u32 i, const NarrowB8& a, const NarrowB8& b, const NarrowB8& c, const NarrowB8& d) {
    NarrowB8 r;
#define SHIFTER_PICK(field) r.field = pick4(i, a.field, b.field, c.field, d.field)
    SHIFTER_PICK(args.columns); SHIFTER_PICK(args.rows); SHIFTER_PICK(args.rowOffset); SHIFTER_PICK(args.bits);
    SHIFTER_PICK(args.rowStride); SHIFTER_PICK(args.blockStride); SHIFTER_PICK(args.scaleStride); SHIFTER_PICK(args.usesSigns);
    SHIFTER_PICK(args.tokens); SHIFTER_PICK(args.mappedRows); SHIFTER_PICK(args.outputStride); SHIFTER_PICK(args.outputOffset);
    SHIFTER_PICK(args.codeLayout);
    SHIFTER_PICK(weights.p); SHIFTER_PICK(scales.p); SHIFTER_PICK(source4); SHIFTER_PICK(prepared4); SHIFTER_PICK(result);
    SHIFTER_PICK(rowMap);
#undef SHIFTER_PICK
    return r;
}
}  // namespace

// Unordered dispatches of project_narrow_b8 (a layer's small projections) in one launch: the work-groups of dispatch i follow those of i - 1.
SHIFTER_SYCL_MULTI(project_narrow_b8) {
    NarrowB8 p[4];
    u32 gx[4] = {1, 1, 1, 1}, gy[4] = {1, 1, 1, 1}, start[5] = {0, 0, 0, 0, 0};
    const u32 n = u32(count);
    for (u32 i = 0; i < 4; ++i) {
        p[i] = narrow_b8_of(ds[i < n ? i : n - 1]);
        gx[i] = ds[i < n ? i : n - 1].groups.x;
        gy[i] = ds[i < n ? i : n - 1].groups.y;
        start[i + 1] = i < n ? start[i] + ds[i].groups.x * ds[i].groups.y * ds[i].groups.z : start[i];
    }
    const NarrowB8 p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
    const u32 gx0 = gx[0], gx1 = gx[1], gx2 = gx[2], gx3 = gx[3], gy0 = gy[0], gy1 = gy[1], gy2 = gy[2], gy3 = gy[3];
    const u32 s1 = start[1], s2 = start[2], s3 = start[3], total = start[4];
    queue.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, std::size_t(total) * 128), sycl::range<3>(1, 1, 128)),
                       [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
        const u32 wg = u32(it.get_group(2));
        const u32 i = (wg >= s1 ? 1u : 0u) + (wg >= s2 ? 1u : 0u) + (wg >= s3 ? 1u : 0u);
        const u32 local = wg - pick4(i, 0u, s1, s2, s3);
        const u32 w = pick4(i, gx0, gx1, gx2, gx3), h = pick4(i, gy0, gy1, gy2, gy3);
        narrow_b8_group(pick_narrow(i, p0, p1, p2, p3), it, local % w, (local / w) % h, local / (w * h));
    });
}

// ---- hc_inject_compact: four injection rows over the paired BF16 stripes of hc_prepare_protected ------------------------
SHIFTER_SYCL_KERNEL(hc_inject_compact) {
    const auto args = d.constants<Projection>();
    const Bytes weights{d.binding<const std::byte>(0)}, scales{d.binding<const std::byte>(1)};
    const sycl::uint4* stripes = d.binding<const sycl::uint4>(4);
    float* result = d.binding<float>(5);
    const u32* rowMap = d.binding<const u32>(8);
    queue.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
        const shifter_sycl::Ids id(it);
        const auto sg = it.get_sub_group();
        const u32 r = id.index / 32, lane = u32(sg.get_local_linear_id());
        const u32 row = args.mappedRows == 1 ? rowMap[r] : args.rowOffset + r;
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (u32 tile = 0; tile < 64; tile += 8) {
#pragma unroll
            for (u32 j = 0; j < 8; j += 2) {
                const u32 index = (tile + j) * 32;
                const sycl::uint4 packed = stripes[id.gy * 1024 + index / 2 + lane];
#pragma unroll
                for (u32 k = 0; k < 2; ++k) {
                    const u32 ux = k == 0 ? packed.x() : packed.z(), uy = k == 0 ? packed.y() : packed.w();
                    const u32 w = weights.load(row * args.rowStride + (index + k * 32 + lane) * 4);
                    s0 = sycl::fma(asf(ux << 16), float(i32(w << 24) >> 24), s0);
                    s1 = sycl::fma(asf(ux & 0xffff0000u), float(i32(w << 16) >> 24), s1);
                    s2 = sycl::fma(asf(uy << 16), float(i32(w << 8) >> 24), s2);
                    s3 = sycl::fma(asf(uy & 0xffff0000u), float(i32(w) >> 24), s3);
                }
            }
        }
        const float value = wave_sum_tree32(sg, (s0 + s2) + (s1 + s3));
        if (lane == 0) result[output_index(args, id.gy, r)] = value * bf16(low_bits(scales, row * 16, 16));
    });
}

// ---- prepare_dense_a8_rotated(_r2): fused rotation + A8 quantization, one 128-thread group per token -------------------
namespace {

constexpr u32 kMetadataWords = 66;

struct DenseLocal {
    sycl::local_accessor<float, 1> partialEnergy;
    sycl::local_accessor<u32, 1> partialCount;   // [2][16]
    sycl::local_accessor<float, 1> partialPeak;  // [2][16]
    sycl::local_accessor<u32, 1> outlierTotal;
    sycl::local_accessor<u32, 1> outlierColumn;
    sycl::local_accessor<float, 1> outlierValue;
    explicit DenseLocal(sycl::handler& h)
        : partialEnergy(16, h), partialCount(32, h), partialPeak(32, h), outlierTotal(1, h), outlierColumn(32, h),
          outlierValue(32, h) {}
};

inline void butterfly(float& a, float& b) {
    const float low = a + b, high = a - b;
    a = low;
    b = high;
}

inline void rotate_block(const sycl::sub_group& sg, sycl::float4 (&values)[4], u32 lane) {
#pragma unroll
    for (u32 j = 0; j < 4; ++j) {
        sycl::float4 v = values[j];
        butterfly(v.x(), v.y());
        butterfly(v.z(), v.w());
        butterfly(v.x(), v.z());
        butterfly(v.y(), v.w());
        values[j] = v;
    }
#pragma unroll
    for (u32 mask = 1; mask < 32; mask <<= 1) {
        const bool lowLane = (lane & mask) == 0;
#pragma unroll
        for (u32 j = 0; j < 4; ++j) {
            const sycl::float4 v = values[j];
            sycl::float4 peer;
            if (mask < 4) {
                peer = sycl::float4(sycl::permute_group_by_xor(sg, v.x(), mask), sycl::permute_group_by_xor(sg, v.y(), mask),
                                    sycl::permute_group_by_xor(sg, v.z(), mask), sycl::permute_group_by_xor(sg, v.w(), mask));
            } else {
                peer = sycl::float4(sycl::select_from_group(sg, v.x(), lane ^ mask), sycl::select_from_group(sg, v.y(), lane ^ mask),
                                    sycl::select_from_group(sg, v.z(), lane ^ mask), sycl::select_from_group(sg, v.w(), lane ^ mask));
            }
            values[j] = lowLane ? v + peer : peer - v;
        }
    }
#pragma unroll
    for (u32 c = 0; c < 4; ++c) {
        float a0 = values[0][c], a1 = values[1][c], a2 = values[2][c], a3 = values[3][c];
        butterfly(a0, a1);
        butterfly(a2, a3);
        butterfly(a0, a2);
        butterfly(a1, a3);
        values[0][c] = a0 * kH512Scale;
        values[1][c] = a1 * kH512Scale;
        values[2][c] = a2 * kH512Scale;
        values[3][c] = a3 * kH512Scale;
    }
}

template<u32 Slots, u32 Waves>
inline void quantize_token(const sycl::nd_item<3>& it, const DenseLocal& L, const Projection& args, u32* codeWords,
                           float* metadata, u32 token, u32 thread, sycl::float4 (&values)[Slots], u32 (&vectors)[Slots]) {
    const auto sg = it.get_sub_group();
    const u32 lane = thread % 32, warp = thread / 32;
    const u32 rowVectors = args.columns / 4;

    float energy = 0;
#pragma unroll
    for (u32 s = 0; s < Slots; ++s) {
        const sycl::float4 x = values[s];
        energy = sycl::fma(x.x(), x.x(), energy);
        energy = sycl::fma(x.y(), x.y(), energy);
        energy = sycl::fma(x.z(), x.z(), energy);
        energy = sycl::fma(x.w(), x.w(), energy);
    }
    energy = wave_sum_tree32(sg, energy);
    if (lane == 0) L.partialEnergy[warp] = energy;
    if (thread == 0) L.outlierTotal[0] = 0;
    sycl::group_barrier(it.get_group());

    float totalEnergy = L.partialEnergy[0];
#pragma unroll
    for (u32 w = 1; w < Waves; ++w) totalEnergy += L.partialEnergy[w];
    float threshold = 6.0f * sycl::sqrt(totalEnergy / float(args.columns));
    u32 parity = 0, count = 0;
    float peak = 0;
    for (;;) {
        u32 above = 0;
        float largest = 0;
#pragma unroll
        for (u32 s = 0; s < Slots; ++s) {
#pragma unroll
            for (u32 k = 0; k < 4; ++k) {
                const float x = sycl::fabs(values[s][k]);
                if (x > threshold) ++above;
                else largest = sycl::fmax(largest, x);
            }
        }
        above = sycl::reduce_over_group(sg, above, sycl::plus<u32>());
        largest = sycl::reduce_over_group(sg, largest, sycl::maximum<float>());
        if (lane == 0) {
            L.partialCount[parity * 16 + warp] = above;
            L.partialPeak[parity * 16 + warp] = largest;
        }
        sycl::group_barrier(it.get_group());
        count = 0;
#pragma unroll
        for (u32 w = 0; w < Waves; ++w) count += L.partialCount[parity * 16 + w];
        if (count <= 32) {
#pragma unroll
            for (u32 w = 0; w < Waves; ++w) peak = sycl::fmax(peak, L.partialPeak[parity * 16 + w]);
            break;
        }
        threshold = threshold > 0 ? threshold * 2 : 1.17549435e-38f;
        parity ^= 1;
    }
    const float scale = sycl::fmax(peak / 127.0f, 1e-30f);

    const u32 meta = token * kMetadataWords;
    if (count != 0) {
#pragma unroll
        for (u32 s = 0; s < Slots; ++s) {
#pragma unroll
            for (u32 k = 0; k < 4; ++k) {
                const float x = values[s][k];
                if (sycl::fabs(x) > threshold) {
                    sycl::atomic_ref<u32, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space> total(L.outlierTotal[0]);
                    const u32 slot = total.fetch_add(1u);
                    L.outlierColumn[slot] = vectors[s] * 4 + k;
                    L.outlierValue[slot] = x;
                }
            }
        }
        sycl::group_barrier(it.get_group());
        if (thread < count) {
            const u32 column = L.outlierColumn[thread];
            u32 rank = 0;
            for (u32 i = 0; i < count; ++i) rank += L.outlierColumn[i] < column ? 1 : 0;
            metadata[meta + 2 + rank * 2] = asf(column);
            metadata[meta + 3 + rank * 2] = L.outlierValue[thread];
        }
    }
    if (thread == 0) {
        metadata[meta] = scale;
        metadata[meta + 1] = asf(count);
    }
#pragma unroll
    for (u32 s = 0; s < Slots; ++s) {
        if (vectors[s] >= rowVectors) continue;
        u32 word = 0;
#pragma unroll
        for (u32 k = 0; k < 4; ++k) {
            const float x = values[s][k];
            const i32 code = sycl::fabs(x) > threshold ? 0 : i32(sycl::clamp(HCD_ROUND(x / scale), -127.0f, 127.0f));
            word |= (u32(code) & 255u) << (8 * k);
        }
        u32 at = token * rowVectors + vectors[s];
        if (args.codeLayout != 0) at = (((token / 8) * (rowVectors / 8) + vectors[s] / 8) * 8 + token % 8) * 8 + vectors[s] % 8;
        codeWords[at] = word;
    }
}

template<u32 Rounds, u32 Waves>
void prepare_fused(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const auto args = d.constants<Projection>();
    const u32* signWords = d.binding<const u32>(2);
    const sycl::float4* activations = d.binding<const sycl::float4>(3);
    sycl::float4* rotated = d.binding<sycl::float4>(4);
    u32* codeWords = d.binding<u32>(6);
    float* metadata = d.binding<float>(7);
    queue.submit([&](sycl::handler& h) {
        DenseLocal L(h);
        h.parallel_for(shifter_sycl::range(d.groups, Waves * 32), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const shifter_sycl::Ids id(it);
            const auto sg = it.get_sub_group();
            const u32 token = id.gy, thread = id.index;
            const u32 lane = thread % 32, warp = thread / 32;
            const u32 rowVectors = args.columns / 4;
            sycl::float4 values[Rounds * 4];
            u32 vectors[Rounds * 4];
            if (args.usesSigns != 0) {
                const u32 blocks = args.columns / 512;
#pragma unroll
                for (u32 r = 0; r < Rounds; ++r) {
                    const u32 block = warp + Waves * r;
                    sycl::float4 block4[4];
#pragma unroll
                    for (u32 j = 0; j < 4; ++j) {
                        const u32 vector = block * 128 + j * 32 + lane;
                        vectors[r * 4 + j] = vector;
                        sycl::float4 x(0.0f);
                        if (block < blocks) {
                            x = activations[token * rowVectors + vector];
                            const u32 s = signWords[vector];
                            x.x() = (s & 255u) == 255u ? -x.x() : x.x();
                            x.y() = ((s >> 8) & 255u) == 255u ? -x.y() : x.y();
                            x.z() = ((s >> 16) & 255u) == 255u ? -x.z() : x.z();
                            x.w() = ((s >> 24) & 255u) == 255u ? -x.w() : x.w();
                        }
                        block4[j] = x;
                    }
                    if (block < blocks) rotate_block(sg, block4, lane);
#pragma unroll
                    for (u32 j = 0; j < 4; ++j) {
                        sycl::float4 v;
#pragma unroll
                        for (u32 c = 0; c < 4; ++c) v[c] = round_bf16(block4[j][c]);
                        values[r * 4 + j] = v;
                        if ((args.blockStride & 1u) != 0 && block < blocks) rotated[token * rowVectors + vectors[r * 4 + j]] = v;
                    }
                }
            } else {
#pragma unroll
                for (u32 i = 0; i < Rounds * 4; ++i) {
                    const u32 vector = thread + (Waves * 32) * i;
                    vectors[i] = vector;
                    const u32 at = token * rowVectors + vector;
                    values[i] = vector < rowVectors ? ((args.blockStride & 2u) != 0 ? rotated[at] : activations[at]) : sycl::float4(0.0f);
                }
            }
            quantize_token<Rounds * 4, Waves>(it, L, args, codeWords, metadata, token, thread, values, vectors);
        });
    });
}

}  // namespace

SHIFTER_SYCL_KERNEL(prepare_dense_a8_rotated) { prepare_fused<1, 4>(queue, d); }
SHIFTER_SYCL_KERNEL(prepare_dense_a8_rotated_r2) { prepare_fused<2, 4>(queue, d); }
SHIFTER_SYCL_KERNEL(prepare_dense_a8_rotated_r4) { prepare_fused<4, 4>(queue, d); }
SHIFTER_SYCL_KERNEL(prepare_dense_a8_wide) { prepare_fused<1, 16>(queue, d); }

// access declarations (kernel.h)
static const shifter_sycl::RegisterAccess prepare_h512_access{"prepare_h512", &hcd::access::prepare_h512};
static const shifter_sycl::RegisterAccess project_narrow_b8_access{"project_narrow_b8", &hcd::access::narrow_b8};
static const shifter_sycl::RegisterAccess project_wave32_access{"project_wave32", &hcd::access::wave32, shifter_sycl::Checked::no};
static const shifter_sycl::RegisterAccess project_wave32_lanes_access{"project_wave32_lanes", &hcd::access::wave32, shifter_sycl::Checked::no};
