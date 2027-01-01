// hyperconnection (hc_norm, hc_apply, hc_activate, hc_mix): the unfused HyperConnection steps.
#include "hcdense_common.h"
#include "hcdense_access.h"

using namespace hcd;

namespace {
struct StreamGeometry { u32 width, streams, rankWidth, tokens, hasUpdate; float epsilon; };
}

SHIFTER_SYCL_KERNEL(hc_norm) {
    const auto args = d.constants<StreamGeometry>();
    float* residual = d.binding<float>(0);
    const float* update = d.binding<const float>(1);
    const float* previousGates = d.binding<const float>(2);
    const float* gain = d.binding<const float>(3);
    float* normalized = d.binding<float>(4);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> partial(128, h);
        h.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) {
            const shifter_sycl::Ids id(it);
            const u32 stream = id.gx, token = id.gy, lane = id.index;
            const u32 offset = (token * args.streams + stream) * args.width;
            float sum = 0;
            float inject = 0;
            if (args.hasUpdate != 0) {
                const float gate = round_bf16(previousGates[token * args.streams + stream]);
                inject = 2 * round_bf16(sigmoid(round_bf16(vdiv(gate, float(args.streams)))));
            }
            if (args.width <= 2048) {
                float held[16], heldGain[16], delta[16];
                const u32 updateBase = token * args.width;
#pragma unroll
                for (u32 u = 0; u < 16; ++u) {
                    const u32 i = sycl::min(lane + u * 128, args.width - 1);
                    held[u] = residual[offset + i];
                    delta[u] = args.hasUpdate != 0 ? update[updateBase + i] : 0;
                    heldGain[u] = gain[stream * args.width + i];
                }
#pragma unroll
                for (u32 u = 0; u < 16; ++u) {
                    const u32 i = lane + u * 128;
                    if (i < args.width) {
                        float value = round_bf16(held[u]);
                        if (args.hasUpdate != 0) value = round_bf16(value + round_bf16(inject * round_bf16(delta[u])));
                        held[u] = value;
                        residual[offset + i] = value;
                        sum = sycl::fma(value, value, sum);
                    }
                }
                partial[lane] = sum;
                sycl::group_barrier(it.get_group());
#pragma unroll
                for (u32 step = 64; step > 0; step >>= 1) {
                    if (lane < step) partial[lane] += partial[lane + step];
                    sycl::group_barrier(it.get_group());
                }
                const float inverse = vrsqrt(vdiv(partial[0], float(args.width)) + args.epsilon);
#pragma unroll
                for (u32 u = 0; u < 16; ++u) {
                    const u32 i = lane + u * 128;
                    if (i < args.width) normalized[offset + i] = round_bf16(held[u] * inverse * heldGain[u]);
                }
                return;
            }
            for (u32 i = lane; i < args.width; i += 128) {
                float value = round_bf16(residual[offset + i]);
                if (args.hasUpdate != 0) {
                    const float delta = round_bf16(inject * round_bf16(update[token * args.width + i]));
                    value = round_bf16(value + delta);
                }
                residual[offset + i] = value;
                sum = sycl::fma(value, value, sum);
            }
            partial[lane] = sum;
            sycl::group_barrier(it.get_group());
#pragma unroll
            for (u32 step = 64; step > 0; step >>= 1) {
                if (lane < step) partial[lane] += partial[lane + step];
                sycl::group_barrier(it.get_group());
            }
            const float inverse = vrsqrt(vdiv(partial[0], float(args.width)) + args.epsilon);
            for (u32 i = lane; i < args.width; i += 128) {
                const float scale = gain[stream * args.width + i];
                normalized[offset + i] = round_bf16(residual[offset + i] * inverse * scale);
            }
        });
    });
}

SHIFTER_SYCL_KERNEL(hc_apply) {
    const auto args = d.constants<StreamGeometry>();
    float* residual = d.binding<float>(0);
    const float* update = d.binding<const float>(1);
    const float* previousGates = d.binding<const float>(2);
    queue.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) {
        const shifter_sycl::Ids id(it);
        const u32 stream = id.gx, token = id.gy, lane = id.index;
        const u32 offset = (token * args.streams + stream) * args.width;
        const float gate = round_bf16(previousGates[token * args.streams + stream]);
        const float inject = 2 * round_bf16(sigmoid(round_bf16(vdiv(gate, float(args.streams)))));
        for (u32 i = lane; i < args.width; i += 128) {
            const float value = round_bf16(residual[offset + i]);
            const float delta = round_bf16(inject * round_bf16(update[token * args.width + i]));
            residual[offset + i] = round_bf16(value + delta);
        }
    });
}

SHIFTER_SYCL_KERNEL(hc_activate) {
    const auto args = d.constants<StreamGeometry>();
    float* lowRank = d.binding<float>(5);
    queue.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) {
        const u32 i = u32(it.get_global_id(2));
        if (i >= args.tokens * args.rankWidth) return;
        const float value = round_bf16(vdiv(round_bf16(lowRank[i]), float(args.streams)));
        lowRank[i] = round_bf16(value * sigmoid(value));
    });
}

SHIFTER_SYCL_KERNEL(hc_mix) {
    const auto args = d.constants<StreamGeometry>();
    const float* normalized = d.binding<const float>(4);
    const float* mixLogits = d.binding<const float>(6);
    float* mixed = d.binding<float>(7);
    queue.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) {
        const u32 i = u32(it.get_global_id(2));
        if (i >= args.tokens * args.width) return;
        const u32 offset = i / args.width * args.streams * args.width + i % args.width;
        float sum = 0;
        for (u32 stream = 0; stream < args.streams; ++stream) {
            const u32 j = offset + stream * args.width;
            const float weight = round_bf16(sigmoid(round_bf16(mixLogits[j])));
            sum += round_bf16(weight * normalized[j]);
        }
        mixed[i] = round_bf16(vdiv(sum, float(args.streams)));
    });
}

// access declarations (kernel.h)
static const shifter_sycl::RegisterAccess hc_norm_access{"hc_norm", &hcd::access::norm};
static const shifter_sycl::RegisterAccess hc_apply_access{"hc_apply", &hcd::access::apply};
static const shifter_sycl::RegisterAccess hc_activate_access{"hc_activate", &hcd::access::activate};
static const shifter_sycl::RegisterAccess hc_mix_access{"hc_mix", &hcd::access::mix};
