// tap_record (the verifier's tap ring writer) and of mtp_ops (the MTP
// draft block's normalization and stream initialization, and the history snapshots of a window). No pipeline here requires a subgroup size or uses subgroup operations.
#include "shifter/native/host/window_tree.h"
#include "dflash_common.h"
#include "misc_access.h"

using namespace d2;

namespace {
struct TapArgs { u32 tokens, tap, flags, base, positions[8]; };
struct MtpGeometry { u32 width, rows, streams; float epsilon; u32 rowStride, roundInput, snapshotStride, reserved; };
}  // namespace

// tap_record: bindings 0 hidden fp32 [tokens][2048], 1 ring bf16 [5][4096][2048], 2 row table. Grid: tokens x 256 threads.
SHIFTER_SYCL_KERNEL(tap_record) {
    const auto args = d.constants<TapArgs>();
    const std::byte* hidden = d.binding<const std::byte>(0);
    std::byte* ring = d.binding<std::byte>(1);
    const std::byte* rowTable = d.binding<const std::byte>(2);
    queue.parallel_for(shifter_sycl::range(d.groups, 256), [=](sycl::nd_item<3> it) {
        const shifter_sycl::Ids id(it);
        auto bf16Bits = [](float value) { const u32 bits = asu(value); return (bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u; };
        const u32 g = id.gx * 256u + id.tx;
        const u32 t = g >> 8u, c = g & 255u;
        if (t >= args.tokens) return;
        if (args.tokens > 4096u && t < args.tokens - 4096u) return;
        const u32 position = (args.flags & 2u) != 0u ? ld(rowTable, t * 16u)
                             : (args.flags & 1u) != 0u ? args.positions[t & 7u] : args.base + t;
        const u32 slot = position & 4095u;
        const sycl::uint4 a = ld4(hidden, (t * 2048u + c * 8u) * 4u), b = ld4(hidden, (t * 2048u + c * 8u) * 4u + 16u);
        st4(ring, ((args.tap * 4096u + slot) * 2048u + c * 8u) * 2u, bf16Bits(asf(a[0])) | (bf16Bits(asf(a[1])) << 16u),
            bf16Bits(asf(a[2])) | (bf16Bits(asf(a[3])) << 16u), bf16Bits(asf(b[0])) | (bf16Bits(asf(b[1])) << 16u),
            bf16Bits(asf(b[2])) | (bf16Bits(asf(b[3])) << 16u));
    });
}

// mtp_history_snapshots: bindings 0 old window [depth][channels], 1 input rows [rows][channels], 2 snapshots. Grid: ceil(width/128).
SHIFTER_SYCL_KERNEL(mtp_history_snapshots) {
    const auto args = d.constants<MtpGeometry>();
    const u32* source = d.binding<const u32>(0);
    const u32* second = d.binding<const u32>(1);
    u32* destination = d.binding<u32>(2);
    queue.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) {
        const shifter_sycl::Ids id(it);
        const u32 channel = id.gx * 128u + id.tx;
        // read by every thread, those past the last channel too: a thread must not end while its arguments are still on their way
        const bool none = (args.rows == 0) | (args.snapshotStride == 0) | (source == nullptr) | (second == nullptr) | (destination == nullptr);
        if ((channel >= args.width) | none) return;
        // reserved: the window as a draft tree (window_tree.h), 0 for a line. Snapshot 0 is the history in front of the window, snapshot n that behind row n - 1.
        const u32 depth = args.streams, tree = args.reserved;
        for (u32 n = 0; n < args.rows; ++n) {
            const u32 row = n ? n - 1 : 0, end = n ? tree ? shifter::window_tree::depth(tree, row) + 1 : n : 0, path = shifter::window_tree::path(tree, row);
            for (u32 r = 0; r < depth; ++r) {
                const u32 back = end + r, at = back < depth ? back : depth + (tree ? shifter::window_tree::on_path(path, back - depth) : back - depth);
                // one load whichever buffer it is: with one in each branch the compiler asks ahead for a value that no path waits for
                const u32* from = at < depth ? source + at * args.width + channel : second + (at - depth) * args.width + channel;
                u32 value = *from;
                if (at >= depth && args.roundInput != 0) value = asu(roundBF16(asf(value)));
                destination[n * args.snapshotStride + r * args.width + channel] = value;
            }
        }
    });
}

// mtp_rmsnorm_offset: bindings 0 input (rows every rowStride), 1 gain [width], 2 output [rows][width]. Grid: one group of 256 a row.
SHIFTER_SYCL_KERNEL(mtp_rmsnorm_offset) {
    const auto args = d.constants<MtpGeometry>();
    const float* source = d.binding<const float>(0);
    const float* gain = d.binding<const float>(1);
    float* destination = d.binding<float>(2);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> partial(256, h);
        h.parallel_for(shifter_sycl::range(d.groups, 256), [=](sycl::nd_item<3> it) {
            const shifter_sycl::Ids id(it);
            const u32 lane = id.tx, pitch = args.rowStride != 0 ? args.rowStride : args.width;
            const u32 from = id.gx * pitch, to = id.gx * args.width;
            float sum = 0;
            for (u32 i = lane; i < args.width; i += 256) sum = sycl::fma(source[from + i], source[from + i], sum);
            partial[lane] = sum;
            sycl::group_barrier(it.get_group());
            for (u32 step = 128; step > 0; step >>= 1) {
                if (lane < step) partial[lane] += partial[lane + step];
                sycl::group_barrier(it.get_group());
            }
            const float inverse = vrsqrt(partial[0] / float(args.width) + args.epsilon);
            for (u32 i = lane; i < args.width; i += 256)
                destination[to + i] = roundBF16(source[from + i] * inverse * (1.0f + roundBF16(gain[i])));
        });
    });
}

// mtp_combine_streams: bindings 0 hidden [rows][streams][width], 1 embedding [rows][width], 2 output as hidden. Grid: ceil(total/256).
SHIFTER_SYCL_KERNEL(mtp_combine_streams) {
    const auto args = d.constants<MtpGeometry>();
    const float* hidden = d.binding<const float>(0);
    const float* embedding = d.binding<const float>(1);
    float* destination = d.binding<float>(2);
    queue.parallel_for(shifter_sycl::range(d.groups, 256), [=](sycl::nd_item<3> it) {
        const shifter_sycl::Ids id(it);
        const u32 index = id.gx * 256u + id.tx;
        if (index >= args.rows * args.streams * args.width) return;
        const u32 token = index / (args.streams * args.width), column = index % args.width;
        destination[index] = roundBF16(roundBF16(hidden[index]) + roundBF16(embedding[token * args.width + column]));
    });
}

// access declarations (kernel.h)
static const shifter_sycl::RegisterAccess tap_record_access{"tap_record", &misc::access::tap_record};
static const shifter_sycl::RegisterAccess mtp_history_snapshots_access{"mtp_history_snapshots", &misc::access::history_snapshots};
