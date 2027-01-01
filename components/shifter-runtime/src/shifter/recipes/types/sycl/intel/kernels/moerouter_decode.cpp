// moe_decode (moe_logits, moe_top8, moe_join), packed_projection (expert_swiglu), moe_join8 (four variants),
// moe_group_routes (moe_group_routes) and moe_group_routes_il (moe_make_jobs128 and its interleaved variants).
#include "moerouter_common.h"

using namespace mr;

namespace {

struct RouterGeometry { u32 width, experts, tokens, expertTiles, packedRoutes; };

struct Projection {
    u32 columns, rows, rowOffset, bits, rowStride, blockStride, scaleStride, usesSigns, tokens, mappedRows, outputStride, outputOffset;
};

struct JobsGeometry { u32 width, experts, tokens, expertTiles, packedRoutes, prefillDirectory, jobCapacity; };

}  // namespace

// ---- moe_decode ----------------------------------------------------------------------------------------------------
SHIFTER_SYCL_KERNEL(moe_logits) {
    const auto args = d.constants<RouterGeometry>();
    const float* routedGate = d.binding<const float>(0);
    const float* sharedGate = d.binding<const float>(1);
    const float* inputRow = d.binding<const float>(2);
    float* logits = d.binding<float>(3);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> part(128, h);
        h.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) {
            const shifter_sycl::Ids id(it);
            const u32 expert = id.gx, token = id.gy, lane = id.index;
            float sum = 0;
            for (u32 i = lane; i < args.width; i += 128) {
                const float weight = expert == args.experts ? sharedGate[i] : routedGate[expert * args.width + i];
                sum = sycl::fma(round_bf16(inputRow[token * args.width + i]), round_bf16(weight), sum);
            }
            part[lane] = sum;
            sycl::group_barrier(it.get_group());
#pragma unroll
            for (u32 offset = 64; offset > 0; offset >>= 1) {
                if (lane < offset) part[lane] += part[lane + offset];
                sycl::group_barrier(it.get_group());
            }
            if (lane == 0) logits[token * (args.experts + 1) + expert] = round_bf16(part[0]);
        });
    });
}

SHIFTER_SYCL_KERNEL(moe_top8) {
    const auto args = d.constants<RouterGeometry>();
    const float* logits = d.binding<const float>(3);
    u32* selected = d.binding<u32>(4);
    float* coefficients = d.binding<float>(5);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> score(256, h);
        sycl::local_accessor<u32, 1> ids(256, h);
        sycl::local_accessor<float, 1> numerator(8, h);
        h.parallel_for(shifter_sycl::range(d.groups, 256), [=](sycl::nd_item<3> it) {
            const shifter_sycl::Ids id(it);
            const u32 token = id.gx, lane = id.index;
            const u32 offset = token * (args.experts + 1);
            score[lane] = lane < args.experts ? logits[offset + lane] : asf(0xff800000u);
            ids[lane] = lane;
            sycl::group_barrier(it.get_group());
            for (u32 size = 2; size <= 256; size <<= 1) {
                for (u32 step = size >> 1; step > 0; step >>= 1) {
                    const u32 other = lane ^ step;
                    if (lane < other) {
                        const float left = score[lane], right = score[other];
                        const u32 lid = ids[lane], rid = ids[other];
                        const bool descending = (lane & size) == 0;
                        const bool better = right > left || (right == left && rid < lid);
                        if (better == descending) {
                            score[lane] = right;
                            ids[lane] = rid;
                            score[other] = left;
                            ids[other] = lid;
                        }
                    }
                    sycl::group_barrier(it.get_group());
                }
            }
            if (lane < 8) numerator[lane] = vexp(score[lane] - score[0]);
            sycl::group_barrier(it.get_group());
            if (lane < 8) {
                float total = 0;
                u32 rank = 0;
#pragma unroll
                for (u32 i = 0; i < 8; ++i) {
                    total += numerator[i];
                    rank += ids[i] < ids[lane] ? 1u : 0u;
                }
                selected[token * 8 + rank] = ids[lane];
                coefficients[token * 9 + rank] = vdiv(numerator[lane], total);
            }
            if (lane == 0) coefficients[token * 9 + 8] = vdiv(1.0f, 1.0f + vexp(-logits[offset + args.experts]));
        });
    });
}

SHIFTER_SYCL_KERNEL(moe_join) {
    const auto args = d.constants<RouterGeometry>();
    const float* coefficients = d.binding<const float>(5);
    const float* routedValues = d.binding<const float>(6);
    const float* sharedValues = d.binding<const float>(7);
    float* outputRow = d.binding<float>(8);
    queue.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) {
        const u32 i = u32(it.get_global_id(2));
        if (i >= args.tokens * args.width) return;
        const u32 token = i / args.width, column = i % args.width;
        float sum = 0;
#pragma unroll
        for (u32 route = 0; route < 8; ++route) {
            const u32 at = (token * 8 + route) * args.width + column;
            float routed;
            if (args.packedRoutes != 0) {
                const u32 pack = asu(routedValues[at / 2]);
                routed = asf(((pack >> ((at % 2) * 16)) & 65535u) << 16);
            } else {
                routed = round_bf16(routedValues[at]);
            }
            const float term = round_bf16(routed * round_bf16(coefficients[token * 9 + route]));
            sum = round_bf16(sum + term);
        }
        const float shared = round_bf16(round_bf16(sharedValues[i]) * round_bf16(coefficients[token * 9 + 8]));
        outputRow[i] = round_bf16(sum + shared);
    });
}

// ---- packed_projection: expert_swiglu ------------------------------------------------------------------------------
SHIFTER_SYCL_KERNEL(expert_swiglu) {
    const auto args = d.constants<Projection>();
    const float* source = d.binding<const float>(3);
    const float* prepared = d.binding<const float>(4);
    float* result = d.binding<float>(5);
    queue.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) {
        const u32 i = u32(it.get_global_id(2));
        if (i >= args.columns * args.tokens) return;
        const float gate = round_bf16(source[i]);
        const float up = round_bf16(prepared[i]);
        result[i] = round_bf16(round_bf16(vdiv(gate, 1.0f + vexp(-gate))) * up);
    });
}

// ---- moe_join8 -----------------------------------------------------------------------------------------------------
template<bool SharedBf16, bool OutBf16>
static void moe_join8_impl(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const auto args = d.constants<RouterGeometry>();
    const float* coefficients = d.binding<const float>(5);
    const sycl::uint4* routed4 = d.binding<const sycl::uint4>(6);
    const sycl::float4* shared4 = d.binding<const sycl::float4>(7);
    const sycl::uint4* sharedBf16 = d.binding<const sycl::uint4>(7);
    sycl::float4* output4 = d.binding<sycl::float4>(8);
    sycl::uint4* outputBf16 = d.binding<sycl::uint4>(8);
    queue.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) {
        const u32 chunks = args.width / 8;
        const u32 i = u32(it.get_global_id(2));
        if (i >= args.tokens * chunks) return;
        const u32 token = i / chunks, c8 = i % chunks;
        sycl::uint4 pack[8];
#pragma unroll
        for (u32 route = 0; route < 8; ++route) pack[route] = routed4[((token * 8 + route) * args.width + c8 * 8) / 8];
        float sh[8];
        if constexpr (SharedBf16) {
            const sycl::uint4 u = sharedBf16[token * chunks + c8];
#pragma unroll
            for (u32 q = 0; q < 4; ++q) {
                sh[2 * q] = asf(u[q] << 16);
                sh[2 * q + 1] = asf(u[q] & 0xFFFF0000u);
            }
        } else {
            const sycl::float4 s0 = shared4[token * (args.width / 4) + c8 * 2], s1 = shared4[token * (args.width / 4) + c8 * 2 + 1];
            sh[0] = s0.x(); sh[1] = s0.y(); sh[2] = s0.z(); sh[3] = s0.w();
            sh[4] = s1.x(); sh[5] = s1.y(); sh[6] = s1.z(); sh[7] = s1.w();
        }
        float coef[9];
#pragma unroll
        for (u32 r = 0; r < 9; ++r) coef[r] = round_bf16(coefficients[token * 9 + r]);
        float sum[8];
#pragma unroll
        for (u32 e = 0; e < 8; ++e) sum[e] = 0;
#pragma unroll
        for (u32 route = 0; route < 8; ++route) {
#pragma unroll
            for (u32 q = 0; q < 4; ++q) {
                const float lo = asf(pack[route][q] << 16), hi = asf(pack[route][q] & 0xFFFF0000u);
                sum[2 * q] = round_bf16(sum[2 * q] + round_bf16(lo * coef[route]));
                sum[2 * q + 1] = round_bf16(sum[2 * q + 1] + round_bf16(hi * coef[route]));
            }
        }
        float o[8];
#pragma unroll
        for (u32 e = 0; e < 8; ++e) o[e] = round_bf16(sum[e] + round_bf16(round_bf16(sh[e]) * coef[8]));
        if constexpr (OutBf16) {
            sycl::uint4 w;
#pragma unroll
            for (u32 p = 0; p < 4; ++p) w[p] = (asu(o[2 * p]) >> 16) | asu(o[2 * p + 1]);
            outputBf16[token * chunks + c8] = w;
        } else {
            output4[token * (args.width / 4) + c8 * 2] = sycl::float4(o[0], o[1], o[2], o[3]);
            output4[token * (args.width / 4) + c8 * 2 + 1] = sycl::float4(o[4], o[5], o[6], o[7]);
        }
    });
}

SHIFTER_SYCL_KERNEL(moe_join8) { moe_join8_impl<false, false>(queue, d); }
SHIFTER_SYCL_KERNEL(moe_join8_bf16) { moe_join8_impl<false, true>(queue, d); }
SHIFTER_SYCL_KERNEL(moe_join8_sbf16) { moe_join8_impl<true, false>(queue, d); }
SHIFTER_SYCL_KERNEL(moe_join8_sbf16_bf16) { moe_join8_impl<true, true>(queue, d); }

// ---- moe_group_routes ----------------------------------------------------------------------------------------------
// The slot order inside an expert's segment follows the atomic order (nondeterministic in the original as well).
SHIFTER_SYCL_KERNEL(moe_group_routes) {
    const auto shape = d.constants<RouterGeometry>();
    const u32* selected = d.binding<const u32>(0);
    u32* grouped = d.binding<u32>(1);
    queue.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) {
        const u32 assignment = u32(it.get_global_id(2));
        if (assignment >= shape.tokens * 8) return;
        const u32 expert = selected[assignment];
        sycl::atomic_ref<u32, sycl::memory_order::relaxed, sycl::memory_scope::device> count(grouped[expert]);
        const u32 slot = count.fetch_add(1u);
        grouped[256 + expert * shape.tokens + slot] = assignment;
    });
}

// ---- moe_group_routes_il: moe_make_jobs128 (JOB_TOKENS / JOB_ROWS variants) ----------------------------------------
template<u32 JobTokens, u32 JobRows>
static void make_jobs_impl(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const auto shape = d.constants<JobsGeometry>();
    u32* grouped = d.binding<u32>(1);
    u32* dispatch = d.binding<u32>(2);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<u32, 1> offFull(257, h), offPart(257, h), waveTotF(8, h), waveTotP(8, h);
        h.parallel_for(shifter_sycl::range(d.groups, 256), [=](sycl::nd_item<3> it) MR_SG(32) {
            const shifter_sycl::Ids id(it);
            const auto sg = it.get_sub_group();
            const bool resident = id.gx == 1u;
            if (resident && shape.prefillDirectory == 0u) return;
            const u32 thread = id.index, e = thread;
            u32 c = e < shape.experts ? grouped[e] : 0u;
            if (shape.prefillDirectory != 0u && e < shape.experts) {
                const bool device = (grouped[shape.prefillDirectory + e] & 0x80000000u) != 0u;
                if (device != resident) c = 0u;
            }
            const u32 nF = c / JobTokens, nP = (c % JobTokens) != 0 ? 1u : 0u;
            const u32 wave = thread / 32, lane = u32(sg.get_local_linear_id());
            const u32 exF = sycl::exclusive_scan_over_group(sg, nF, sycl::plus<u32>());
            const u32 exP = sycl::exclusive_scan_over_group(sg, nP, sycl::plus<u32>());
            const u32 totF = sycl::reduce_over_group(sg, nF, sycl::plus<u32>());
            const u32 totP = sycl::reduce_over_group(sg, nP, sycl::plus<u32>());
            if (lane == 0) { waveTotF[wave] = totF; waveTotP[wave] = totP; }
            sycl::group_barrier(it.get_group());
            u32 baseF = 0, baseP = 0, NF = 0, NP = 0;
#pragma unroll
            for (u32 w = 0; w < 8; ++w) {
                if (w < wave) { baseF += waveTotF[w]; baseP += waveTotP[w]; }
                NF += waveTotF[w]; NP += waveTotP[w];
            }
            offFull[e] = baseF + exF;
            offPart[e] = baseP + exP;
            if (thread == 255) { offFull[256] = NF; offPart[256] = NP; }
            const u32 N = NF + NP;
            if (thread == 0) {
                const u32 base = resident ? 6u : 0u;
                dispatch[base] = shape.expertTiles;
                dispatch[base + 1] = N;
                dispatch[base + 2] = 1;
                dispatch[base + 3] = (shape.width + JobRows - 1) / JobRows;
                dispatch[base + 4] = N;
                dispatch[base + 5] = 1;
            }
            sycl::group_barrier(it.get_group());
            const u32 jobs = 256 * (shape.tokens + 1);
            for (u32 p = thread; p < N; p += 256) {
                const u32 a = (p * NF) / N, bnext = ((p + 1) * NF) / N;
                const bool isFull = bnext > a;
                const u32 k = isFull ? a : p - a;
                u32 lo = 0, hi = 255;
                for (u32 iter = 0; iter < 8; ++iter) {
                    const u32 mid = (lo + hi + 1) / 2;
                    const u32 o = isFull ? offFull[mid] : offPart[mid];
                    if (o <= k) lo = mid; else hi = mid - 1;
                }
                const u32 tile = isFull ? k - offFull[lo] : grouped[lo] / JobTokens;
                const u32 index = resident ? shape.jobCapacity - 1u - p : p;
                grouped[jobs + index] = lo | (tile << 8);
            }
        });
    });
}

SHIFTER_SYCL_KERNEL(moe_make_jobs128) { make_jobs_impl<128, 128>(queue, d); }
SHIFTER_SYCL_KERNEL(moe_make_jobs64_interleaved) { make_jobs_impl<64, 64>(queue, d); }
SHIFTER_SYCL_KERNEL(moe_make_jobs32_interleaved) { make_jobs_impl<32, 64>(queue, d); }
