// Engram / PLE kernels (ple: ple_prepare, ple_convolve, ple_convolve_tiled, ple_history;
// ple_slots: ple_prepare_fast (PLE_PREPARE, wave32), ple_convolve_slots (PLE_CONVOLVE, TAPS 4, DILATION 3)),
// plus residual_convert (residual_convert) and sq4_rows_decode (token_rows).
#include "shifter/native/host/window_tree.h"
#include "hcdense_common.h"
#include "hcdense_access.h"

using namespace hcd;

#ifndef HCD_SQRT
#define HCD_SQRT sycl::native::sqrt
#endif

namespace {
struct PleGeometry { u32 width, streams, tokens, taps, dilation; float epsilon; };
struct PleTreeGeometry : PleGeometry { u32 tree; };        // the window as a draft tree (window_tree.h), 0: a line; read by ple_convolve alone
struct PleSlotGeometry { u32 packedSlots[4]; u32 width, streams, tokens, taps, dilation; float epsilon; u32 historyStride; };

inline float bf(float v) { return round_bf16(v); }

struct PleBuffers {
    float* residual; const float* keysOrTaps; const float* values; const float* keyGain; const float* queryGain;
    const float* convGain; float* gated; float* normalized; float* history;
    explicit PleBuffers(const shifter_sycl::Dispatch& d)
        : residual(d.binding<float>(0)), keysOrTaps(d.binding<const float>(1)), values(d.binding<const float>(2)),
          keyGain(d.binding<const float>(3)), queryGain(d.binding<const float>(4)), convGain(d.binding<const float>(5)),
          gated(d.binding<float>(6)), normalized(d.binding<float>(7)), history(d.binding<float>(8)) {}
};
}  // namespace

SHIFTER_SYCL_KERNEL(ple_prepare) {
    const auto args = d.constants<PleGeometry>();
    const PleBuffers b(d);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::float2, 1> parts(128, h);
        h.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) {
            const shifter_sycl::Ids id(it);
            const u32 token = id.gy, stream = id.gx, lane = id.index;
            auto reducePair = [&](sycl::float2 value) {
                parts[lane] = value;
                sycl::group_barrier(it.get_group());
#pragma unroll
                for (u32 step = 64; step > 0; step >>= 1) {
                    if (lane < step) parts[lane] += parts[lane + step];
                    sycl::group_barrier(it.get_group());
                }
                const sycl::float2 total = parts[0];
                sycl::group_barrier(it.get_group());
                return total;
            };
            const u32 offset = (token * args.streams + stream) * args.width;
            const u32 gainOffset = stream * args.width;
            float sx = 0, sy = 0;
            for (u32 i = lane; i < args.width; i += 128) {
                const float px = bf(b.keysOrTaps[offset + i]), py = bf(b.residual[offset + i]);
                sx += px * px;
                sy += py * py;
            }
            const sycl::float2 red = reducePair({sx, sy});
            const float invx = vrsqrt(vdiv(red.x(), float(args.width)) + args.epsilon);
            const float invy = vrsqrt(vdiv(red.y(), float(args.width)) + args.epsilon);
            float sum = 0;
            for (u32 i = lane; i < args.width; i += 128) {
                const float nk = bf(bf(b.keysOrTaps[offset + i]) * invx * b.keyGain[gainOffset + i]);
                const float nq = bf(bf(b.residual[offset + i]) * invy * b.queryGain[gainOffset + i]);
                sum += bf(nk * nq);
            }
            const float score = bf(bf(reducePair({sum, 0.0f}).x()) * vrsqrt(float(args.width)));
            const float magnitude = bf(HCD_SQRT(sycl::fmax(sycl::fabs(score), 1e-6f)));
            const float scale = bf(sigmoid(score == 0 ? 0 : (score < 0 ? -magnitude : magnitude)));
            sum = 0;
            for (u32 i = lane; i < args.width; i += 128) {
                const float g = bf(scale * bf(b.values[token * args.width + i]));
                b.gated[offset + i] = g;
                sum += g * g;
            }
            const float inv = vrsqrt(vdiv(reducePair({sum, 0.0f}).x(), float(args.width)) + args.epsilon);
            for (u32 i = lane; i < args.width; i += 128) {
                const u32 at = offset + i;
                b.normalized[at] = bf(b.gated[at] * inv * b.convGain[gainOffset + i]);
            }
        });
    });
}

namespace {
template<bool TREE>
inline void ple_convolve_token(const PleGeometry& args, u32 tree, const PleBuffers& b, u32 channel, u32 channels, int depth, u32 token) {
    // a row's inputs before its own are its ancestors', then the history
    if constexpr (!TREE) tree = 0;
    const u32 place = tree ? shifter::window_tree::depth(tree, token) : token, path = shifter::window_tree::path(tree, token);
    float sum = 0;
    for (u32 tap = 0; tap < args.taps; ++tap) {
        const int lag = int((args.taps - 1 - tap) * args.dilation), step = int(place) - lag, at = tree && step >= 0 ? int(shifter::window_tree::on_path(path, u32(step))) : step;
        // one load whichever buffer it is (dflash_mtp.cpp, mtp_history_snapshots)
        const float* from = at >= 0 ? b.normalized + u32(at) * channels + channel : b.history + u32(depth + at) * channels + channel;
        const float x = *from;
        sum += bf(b.keysOrTaps[channel * args.taps + tap]) * x;
    }
    const float a = bf(sum);
    const u32 at = token * channels + channel;
    b.residual[at] = bf(bf(b.residual[at]) + bf(b.gated[at] + bf(a * sigmoid(a))));
}
}  // namespace

SHIFTER_SYCL_KERNEL(ple_convolve) {
    const auto args = d.constants<PleTreeGeometry>();
    const PleBuffers b(d);
    // The history after the step: in place, or, for a verification pass that can be repeated, a history of the same size at binding 3
    // (a gain, shorter, in every other step).
    float* after = d.bindings[3].range == d.bindings[8].range ? d.binding<float>(3) : b.history;
    queue.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) {
        const u32 channel = u32(it.get_global_id(2));
        const u32 channels = args.width * args.streams;
        if (channel >= channels) return;
        const int depth = int((args.taps - 1) * args.dilation);
        const u32 rows = args.tokens, tree = args.tree, last = rows - 1;
        for (u32 token = 0; token < rows; ++token) ple_convolve_token<true>(args, tree, b, channel, channels, depth, token);
        const u32 end = tree ? shifter::window_tree::depth(tree, last) + 1 : rows, path = shifter::window_tree::path(tree, last);       // behind the last row
        for (int i = 0; i < depth; ++i) {
            const int step = i + int(end) - depth, at = tree && step >= 0 ? int(shifter::window_tree::on_path(path, u32(step))) : step;
            after[u32(i) * channels + channel] = at >= 0 ? b.normalized[u32(at) * channels + channel]
                                                             : b.history[u32(depth + at) * channels + channel];
        }
    });
}

SHIFTER_SYCL_KERNEL(ple_convolve_tiled) {
    constexpr u32 PLE_TILE = 32;
    const auto args = d.constants<PleGeometry>();
    const PleBuffers b(d);
    queue.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) {
        const shifter_sycl::Ids id(it);
        const u32 channel = u32(it.get_global_id(2));
        const u32 channels = args.width * args.streams;
        // read by every thread, those past the last channel too (dflash_mtp.cpp, mtp_history_snapshots)
        const bool none = (args.tokens == 0) | (args.taps == 0) | (b.history == nullptr) | (b.normalized == nullptr) | (b.gated == nullptr) |
                          (b.residual == nullptr) | (b.keysOrTaps == nullptr);
        if ((channel >= channels) | none) return;
        const int depth = int((args.taps - 1) * args.dilation);
        const u32 first = id.gy * PLE_TILE;
        const u32 last = sycl::min(first + PLE_TILE, args.tokens);
        for (u32 token = first; token < last; ++token) ple_convolve_token<false>(args, 0u, b, channel, channels, depth, token);
    });
}

SHIFTER_SYCL_KERNEL(ple_history) {
    const auto args = d.constants<PleGeometry>();
    const PleBuffers b(d);
    queue.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) {
        const shifter_sycl::Ids id(it);
        const u32 channel = u32(it.get_global_id(2));
        const u32 channels = args.width * args.streams;
        if (channel >= channels) return;
        const int depth = int((args.taps - 1) * args.dilation);
        const int at = int(id.gy) + int(args.tokens) - depth;
        b.history[id.gy * channels + channel] = b.normalized[u32(at) * channels + channel];
    });
}

// ---- ple_slots ---------------------------------------------------------------------------------------------------
SHIFTER_SYCL_KERNEL(ple_prepare_fast) {
    const auto args = d.constants<PleGeometry>();
    const PleBuffers b(d);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::float2, 1> parts(3 * 128, h);
        h.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const shifter_sycl::Ids id(it);
            const auto sg = it.get_sub_group();
            const u32 token = id.gy, stream = id.gx, thread = id.index;
            const u32 lane = sg.get_local_linear_id();
            auto treeSum = [&](sycl::float2 v, u32 which) {
                const u32 o = which * 128;
                parts[o + thread] = v;
                sycl::group_barrier(it.get_group());
                const sycl::float2 a = parts[o + lane], bb = parts[o + lane + 32], c = parts[o + lane + 64], e = parts[o + lane + 96];
                float tx = (a.x() + c.x()) + (bb.x() + e.x()), ty = (a.y() + c.y()) + (bb.y() + e.y());
#pragma unroll
                for (u32 m = 16; m > 0; m >>= 1) {
                    const float ox = sycl::select_from_group(sg, tx, lane ^ m), oy = sycl::select_from_group(sg, ty, lane ^ m);
                    tx += ox;
                    ty += oy;
                }
                return sycl::float2(sycl::select_from_group(sg, tx, 0), sycl::select_from_group(sg, ty, 0));
            };
            const u32 offset = (token * args.streams + stream) * args.width;
            const u32 gainOffset = stream * args.width;
            float kx[16], rx[16], vx[16], kg[16], qg[16], cg[16];
#pragma unroll
            for (u32 j = 0; j < 16; ++j) kx[j] = b.keysOrTaps[offset + thread + 128 * j];
#pragma unroll
            for (u32 j = 0; j < 16; ++j) rx[j] = b.residual[offset + thread + 128 * j];
#pragma unroll
            for (u32 j = 0; j < 16; ++j) vx[j] = b.values[token * args.width + thread + 128 * j];
#pragma unroll
            for (u32 j = 0; j < 16; ++j) kg[j] = b.keyGain[gainOffset + thread + 128 * j];
#pragma unroll
            for (u32 j = 0; j < 16; ++j) qg[j] = b.queryGain[gainOffset + thread + 128 * j];
#pragma unroll
            for (u32 j = 0; j < 16; ++j) cg[j] = b.convGain[gainOffset + thread + 128 * j];
            float sx = 0, sy = 0;
#pragma unroll
            for (u32 j = 0; j < 16; ++j) {
                const float px = bf(kx[j]), py = bf(rx[j]);
                sx += px * px;
                sy += py * py;
            }
            const sycl::float2 red = treeSum({sx, sy}, 0);
            const float invx = vrsqrt(vdiv(red.x(), float(args.width)) + args.epsilon);
            const float invy = vrsqrt(vdiv(red.y(), float(args.width)) + args.epsilon);
            float sum = 0;
#pragma unroll
            for (u32 j = 0; j < 16; ++j) {
                const float nk = bf(bf(kx[j]) * invx * kg[j]);
                const float nq = bf(bf(rx[j]) * invy * qg[j]);
                sum += bf(nk * nq);
            }
            const float score = bf(bf(treeSum({sum, 0.0f}, 1).x()) * vrsqrt(float(args.width)));
            const float magnitude = bf(HCD_SQRT(sycl::fmax(sycl::fabs(score), 1e-6f)));
            const float scale = bf(sigmoid(score == 0 ? 0 : (score < 0 ? -magnitude : magnitude)));
            sum = 0;
            float gv[16];
#pragma unroll
            for (u32 j = 0; j < 16; ++j) {
                const float g = bf(scale * bf(vx[j]));
                gv[j] = g;
                b.gated[offset + thread + 128 * j] = g;
                sum += g * g;
            }
            const float inv = vrsqrt(vdiv(treeSum({sum, 0.0f}, 2).x(), float(args.width)) + args.epsilon);
#pragma unroll
            for (u32 j = 0; j < 16; ++j) b.normalized[offset + thread + 128 * j] = bf(gv[j] * inv * cg[j]);
        });
    });
}

SHIFTER_SYCL_KERNEL(ple_convolve_slots) {
    constexpr u32 TAPS = 4, DILATION = 3, DEPTH = (TAPS - 1) * DILATION;
    const auto args = d.constants<PleSlotGeometry>();
    float* residual = d.binding<float>(0);
    const float* taps = d.binding<const float>(1);
    const float* gated = d.binding<const float>(6);
    const float* normalized = d.binding<const float>(7);
    float* history = d.binding<float>(8);
    queue.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) {
        const shifter_sycl::Ids id(it);
        const u32 channels = args.width * args.streams;
        const u32 channel = id.gx * 128 + id.index;
        if (channel >= channels) return;
        const u32 row = id.gy;
        const u32 slot = (args.packedSlots[row >> 2] >> (8 * (row & 3))) & 255u;
        const u32 hbase = slot * args.historyStride + channel;
        const u32 at = row * channels + channel;
        float hh[DEPTH];
#pragma unroll
        for (u32 i = 0; i < DEPTH; ++i) hh[i] = history[hbase + i * channels];
        float tap[TAPS];
        const u32 tapBase = channel * TAPS;
#pragma unroll
        for (u32 t = 0; t < TAPS; ++t) tap[t] = taps[tapBase + t];
        const float cur = normalized[at];
        const float res = residual[at];
        const float gate = gated[at];
        float sum = 0;
#pragma unroll
        for (u32 t = 0; t < TAPS; ++t) {
            const float x = (t == TAPS - 1) ? cur : hh[DEPTH - (TAPS - 1 - t) * DILATION];
            sum += bf(tap[t]) * x;
        }
        const float a = bf(sum);
        residual[at] = bf(bf(res) + bf(gate + bf(a * sigmoid(a))));
#pragma unroll
        for (u32 i = 0; i < DEPTH - 1; ++i) history[hbase + i * channels] = hh[i + 1];
        history[hbase + (DEPTH - 1) * channels] = cur;
    });
}

// ---- residual_convert ------------------------------------------------------------------------------------------------
namespace {
struct ConvertArgs { u32 groups, mode; };
inline u32 bf16_bits(float v) { const u32 x = asu(v); return (x + 0x7fffu + ((x >> 16u) & 1u)) >> 16u; }
}  // namespace

SHIFTER_SYCL_KERNEL(residual_convert) {
    const auto args = d.constants<ConvertArgs>();
    sycl::float4* wide = d.binding<sycl::float4>(0);
    sycl::uint4* narrow = d.binding<sycl::uint4>(1);
    queue.parallel_for(shifter_sycl::range(d.groups, 256), [=](sycl::nd_item<3> it) {
        const u32 g = u32(it.get_global_id(2));
        if (g >= args.groups) return;
        if (args.mode >= 2) {
            const u32 base = (g / 32) * 64 + g % 32;
            if (args.mode == 2) {
                sycl::uint4 a = sycl::bit_cast<sycl::uint4>(wide[base]), bb = sycl::bit_cast<sycl::uint4>(wide[base + 32]);
                a = (a + 32767u + ((a >> 16u) & 1u)) >> 16u;
                bb = (bb + 32767u + ((bb >> 16u) & 1u)) & 0xffff0000u;
                narrow[g] = a | bb;
            } else {
                const sycl::uint4 w = narrow[g];
                wide[base] = sycl::bit_cast<sycl::float4>(sycl::uint4(w << 16u));
                wide[base + 32] = sycl::bit_cast<sycl::float4>(sycl::uint4(w & 0xffff0000u));
            }
            return;
        }
        if (args.mode == 0) {
            const sycl::float4 a = wide[2 * g], bb = wide[2 * g + 1];
            narrow[g] = sycl::uint4(bf16_bits(a.x()) | (bf16_bits(a.y()) << 16u), bf16_bits(a.z()) | (bf16_bits(a.w()) << 16u),
                                    bf16_bits(bb.x()) | (bf16_bits(bb.y()) << 16u), bf16_bits(bb.z()) | (bf16_bits(bb.w()) << 16u));
        } else {
            const sycl::uint4 w = narrow[g];
            wide[2 * g] = sycl::float4(asf(w.x() << 16u), asf(w.x() & 0xffff0000u), asf(w.y() << 16u), asf(w.y() & 0xffff0000u));
            wide[2 * g + 1] = sycl::float4(asf(w.z() << 16u), asf(w.z() & 0xffff0000u), asf(w.w() << 16u), asf(w.w() & 0xffff0000u));
        }
    });
}

// ---- sq4_rows_decode -------------------------------------------------------------------------------------------------
namespace {
struct RowGeometry { u32 width, rowBytes, rows, copies; };
inline u32 low_bits(const u32* data, u32 address, u32 bits) {
    const u32 bit = address % 32;
    u32 word = data[address / 32] >> bit;
    if (bit + bits > 32) word |= data[address / 32 + 1] << (32 - bit);
    return word & ((1u << bits) - 1);
}
}  // namespace

SHIFTER_SYCL_KERNEL(sq4_rows_decode) {
    const auto args = d.constants<RowGeometry>();
    const u32* packedRows = d.binding<const u32>(0);
    const u32* gains = d.binding<const u32>(1);
    float* decoded = d.binding<float>(2);
    queue.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) {
        const u32 x = u32(it.get_global_id(2));
        const u32 groupsPerRow = args.width / 4;
        if (x >= args.rows * groupsPerRow) return;
        const u32 row = x / groupsPerRow;
        const u32 column = (x % groupsPerRow) * 4;
        const u32 blockBytes = args.rowBytes / (args.width / 32), bits = (blockBytes - 2) / 4;      // of a base: 4, 5 or 6; 32 bytes: INT8 codes
        const u32 block = row * args.rowBytes * 8 + column / 32 * blockBytes * 8;
        const u32 lane = column % 32;
        const bool whole = blockBytes == 32;
        const u32 state = whole ? 0 : low_bits(packedRows, block + 32 * bits + (lane / 4) * 2, 2);
        const u32 packed = whole ? packedRows[(row * args.rowBytes + column) / 4] : low_bits(packedRows, block + lane * bits, 4 * bits);
        const u32 sign = 1u << (bits - 1);
        const float gain = asf((gains[row] & 0xffffu) << 16);
        float v[4];
#pragma unroll
        for (u32 c = 0; c < 4; ++c) {
            const i32 code = whole ? i32(packed << (24 - 8 * c)) >> 24 : ((i32(((packed >> (c * bits)) & (2 * sign - 1)) ^ sign) - i32(sign)) * 2 + i32(state & 1u)) * (1 << (state >> 1));
            v[c] = bf(float(code) * gain);
        }
        for (u32 copy = 0; copy < args.copies; ++copy) {
            const u32 at = (row * args.copies + copy) * args.width + column;
            decoded[at] = v[0];
            decoded[at + 1] = v[1];
            decoded[at + 2] = v[2];
            decoded[at + 3] = v[3];
        }
    });
}

// access declarations (kernel.h)
static const shifter_sycl::RegisterAccess ple_prepare_access{"ple_prepare", &hcd::access::ple_prepare};
static const shifter_sycl::RegisterAccess ple_convolve_access{"ple_convolve", &hcd::access::ple_convolve};
static const shifter_sycl::RegisterAccess sq4_rows_decode_access{"sq4_rows_decode", &hcd::access::rows_decode};
