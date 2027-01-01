// fused HyperConnection read chain of the Intel decode (width 2048, 4 streams, rank 256):
//   hcf_prologue_wide     hcf_prologue, HC_THREADS=512 (LDS_HAD=1)
//   hcf_project_direct_4  hcf_project_direct, HC_DIRECT_GROUP_ROWS=4 (also hcf_project_direct)
//   hcf_up_mix_t1/2/4/8   hcf_up_mix
// All wave32 (the host builds them with requires_wave32(), true on Intel).
#include "../native/pass/linked.h"
#include "hcdense_access.h"
#include "hcdense_common.h"


using namespace hcd;

namespace {

constexpr u32 HC_W = 2048, HC_S = 4, HC_K = 8192, HC_RANK = 256;
constexpr float H512_SCALE = 0.04419417382415922f;

struct PrologueArgs { u32 tokens, flags; float epsilon; u32 carriers; };

inline sycl::uint2 pack_bf16x4(float a, float b, float c, float e) {
    auto r = [](float v) { const u32 x = asu(v); return (x + 0x7fffu + ((x >> 16u) & 1u)) >> 16u; };
    return {r(a) | (r(b) << 16u), r(c) | (r(e) << 16u)};
}

// signedLoad of the original for the 512-thread variant (one sign dword per lane, q = 0)
inline float signed_elem(u32 s, u32 c, float v) { return ((s >> (8 * c)) & 0xffu) == 255u ? -v : v; }

}  // namespace

// ---- hcf_prologue (HC_THREADS = 512, ITEMS = 4, LDS_HAD = 1) --------------------------------------------------------
namespace {
// Rule 7: the groups past HC_S (prefetch carriers, asked for by some captured passes) leave with a load of a constant still outstanding, so they
// are not launched; they only read. The launch and the count its waiter expects (prologue_wide_link) both take the groups from here.
inline shifter_sycl::Groups prologue_groups(const shifter_sycl::Dispatch& d) {
    shifter_sycl::Groups groups = d.groups;
    groups.x = std::min<u32>(groups.x, HC_S);
    return groups;
}

// LINKED: the launch counts its groups on the link (native/pass/linked.h) and, where the chain holds it in the kernel (Link::pause),
// waits before the body: residual, pending and the previous gates are what other launches of the pass write, and as in Radiance
// (r4d_hc_bf16.hip: hc_read_a_kernel, hc_write_kernel) the wait is the first thing done. A wait that gave up skips the body.
// The linked form takes 8 KB of local memory a group, not 25: one half of the exchange buffer for both transforms, the RMS values and
// the partial sums in it (a lane reads back only what no other lane overwrites), the verdict too, with a barrier where a use ends.
// The arithmetic and its order are those of the plain form.
template<bool LINKED, bool STAMPED = false>
void prologue_wide(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const shifter_sycl::chain::Link link = LINKED ? *d.link : shifter_sycl::chain::Link{};
    constexpr u32 THREADS = 512, ITEMS = 2048 / THREADS;
    const auto args = d.constants<PrologueArgs>();
    float* residual = d.binding<float>(0);
    const float* pending = d.binding<const float>(1);
    const float* previousGates = d.binding<const float>(2);
    const float* gain = d.binding<const float>(3);
    float* normalized = d.binding<float>(4);
    sycl::uint2* rotDown = d.binding<sycl::uint2>(5);
    sycl::uint2* rotInj = d.binding<sycl::uint2>(6);
    const std::byte* signsDown = d.binding<const std::byte>(7);
    const std::byte* signsInj = d.binding<const std::byte>(8);
    const std::byte* pfDown = d.binding<const std::byte>(9);
    const std::byte* pfInj = d.binding<const std::byte>(10);
    u32* pfSink = d.binding<u32>(11);
    const std::uint64_t pfDownBytes = d.bindings[9].range, pfInjBytes = d.bindings[10].range;
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> residualLds(HC_W, h);       // the plain form's; the linked form names them nowhere
        sycl::local_accessor<float, 1> partial(128, h);
        sycl::local_accessor<float, 1> exchange(LINKED ? HC_W : 2 * 2048, h);
        // The body (its carrier groups leave early) as a function, so that every way out of it passes the signal.
        const auto body = [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const shifter_sycl::Ids id(it);
            const u32 thread = id.index;
            if (id.gx >= HC_S) {
                if (id.gy == 0 && thread < 128) {
                    const u32 carrier = id.gx - HC_S;
                    u32 acc = carrier_touch(pfDown, pfDownBytes, carrier, args.carriers, thread);
                    if (carrier < 4) acc ^= carrier_touch(pfInj, pfInjBytes, carrier, 4, thread);
                    if (acc == 0x6d2b79f5u) pfSink[thread] = acc;
                }
                return;
            }
            const auto sg = it.get_sub_group();
            const u32 stream = id.gx, token = id.gy;
            const u32 lane = sg.get_local_linear_id();
            const u32 base = thread;                                        // thread * (ITEMS / 4)
            const u32 q0 = (token * HC_S + stream) * (HC_W / 4) + base;   // float4 index
            const u32 g0 = stream * (HC_W / 4) + base;
            const u32 u0 = token * (HC_W / 4) + base;
            const u32 sbase = stream * HC_W + base * 4;

            const float gateRaw = previousGates[token * HC_S + stream];
            const sycl::float4 r4 = reinterpret_cast<const sycl::float4*>(residual)[q0];
            const bool hasUpdate = (args.flags & 1u) != 0;
            // LINKED: a thread must end with no load in flight (in a chain another launch takes over its registers at once), and
            // without an update nothing reads this one: it is then not asked for.
            sycl::float4 p4(0.0f, 0.0f, 0.0f, 0.0f);
            if (!LINKED || hasUpdate) p4 = reinterpret_cast<const sycl::float4*>(pending)[u0];
            const sycl::float4 g4 = reinterpret_cast<const sycl::float4*>(gain)[g0];
            const bool sharedRotation = (args.flags & 2u) != 0;
            const u32 signD = (args.flags & 4u) != 0 ? 0u : load32(signsDown, sbase);
            const u32 signI = sharedRotation ? signD : load32(signsInj, sbase);
            float inject = 0;
            if (hasUpdate) {
                const float gate = round_bf16(gateRaw);
                inject = 2 * round_bf16(sigmoid(round_bf16(vdiv(gate, float(HC_S)))));
            }
            float v[ITEMS];
            const float rr[4] = {r4.x(), r4.y(), r4.z(), r4.w()};
            const float pp[4] = {p4.x(), p4.y(), p4.z(), p4.w()};
            const float gg[4] = {g4.x(), g4.y(), g4.z(), g4.w()};
#pragma unroll
            for (u32 c = 0; c < 4; ++c) {
                float value = round_bf16(rr[c]);
                if (hasUpdate) value = round_bf16(value + round_bf16(inject * round_bf16(pp[c])));
                v[c] = value;
            }
            reinterpret_cast<sycl::float4*>(residual)[q0] = sycl::float4(v[0], v[1], v[2], v[3]);
            // RMS in hc_norm's order
            const auto rms = [&]() -> const sycl::local_accessor<float, 1>& { if constexpr (LINKED) return exchange; else return residualLds; };
            const auto sums = [&]() -> const sycl::local_accessor<float, 1>& { if constexpr (LINKED) return exchange; else return partial; };
#pragma unroll
            for (u32 j = 0; j < ITEMS; ++j) rms()[thread * ITEMS + j] = v[j];
            sycl::group_barrier(it.get_group());
            if (thread < 128) {
                float sum = 0;
#pragma unroll
                for (u32 u = 0; u < 16; ++u) {
                    const float value = rms()[thread + u * 128];
                    sum = sycl::fma(value, value, sum);
                }
                sums()[thread] = sum;       // linked: over a value that only this lane read
            }
            sycl::group_barrier(it.get_group());
            float tsum = (sums()[lane] + sums()[lane + 64]) + (sums()[lane + 32] + sums()[lane + 96]);
            {
                // D78: every subgroup holds the same 32 lane sums; the transpose into one register file is a broadcast per lane, not a
                // round trip through local memory with a barrier (the sums and their order are unchanged)
                float a[32];
#pragma unroll
                for (u32 j = 0; j < 32; ++j) a[j] = sycl::select_from_group(sg, tsum, j);
#pragma unroll
                for (u32 j = 0; j < 16; ++j) a[j] = a[j] + a[j + 16];
#pragma unroll
                for (u32 j = 0; j < 8; ++j) a[j] = a[j] + a[j + 8];
#pragma unroll
                for (u32 j = 0; j < 4; ++j) a[j] = a[j] + a[j + 4];
#pragma unroll
                for (u32 j = 0; j < 2; ++j) a[j] = a[j] + a[j + 2];
                tsum = a[0] + a[1];
            }
            const float inverse = vrsqrt(vdiv(tsum, float(HC_W)) + args.epsilon);

            float nrm[ITEMS];
#pragma unroll
            for (u32 c = 0; c < 4; ++c) nrm[c] = round_bf16(v[c] * inverse * gg[c]);
            reinterpret_cast<sycl::float4*>(normalized)[q0] = sycl::float4(nrm[0], nrm[1], nrm[2], nrm[3]);

            // D78: the butterflies over masks 1..16 stay inside a subgroup (shuffles, no barrier); masks 32 and 64 reach the other three
            // subgroups of the 128-thread block through one local-memory exchange. Every output is the same two-operand sum or difference
            // of the same values in the same order as one exchange per mask, so the result is bit-identical. `half` picks the exchange
            // buffer, so the second transform needs no barrier between it and the first.
            auto hadamard512 = [&](float (&x)[ITEMS], u32 half) {
#pragma unroll
                for (u32 dd = 1; dd < ITEMS; dd <<= 1) {
#pragma unroll
                    for (u32 j = 0; j < ITEMS; ++j) {
                        if ((j & dd) == 0) {
                            const float a = x[j], b = x[j | dd];
                            x[j] = a + b;
                            x[j | dd] = a - b;
                        }
                    }
                }
#pragma unroll
                for (u32 mask = 1; mask <= 16; mask <<= 1) {
#pragma unroll
                    for (u32 j = 0; j < ITEMS; ++j) {
                        const float other = sycl::permute_group_by_xor(sg, x[j], mask);
                        x[j] = sycl::fma((lane & mask) != 0 ? -1.0f : 1.0f, x[j], other);
                    }
                }
                float* const buffer = &exchange[(LINKED ? 0u : half) * 2048];
                // linked: the partial sums, or the other transform, have been read by every subgroup before this one writes over them
                if constexpr (LINKED) sycl::group_barrier(it.get_group());
#pragma unroll
                for (u32 j = 0; j < ITEMS; ++j) buffer[j * THREADS + thread] = x[j];
                sycl::group_barrier(it.get_group());
#pragma unroll
                for (u32 j = 0; j < ITEMS; ++j) {
                    const float own = x[j], x32 = buffer[j * THREADS + (thread ^ 32)];
                    const float x64 = buffer[j * THREADS + (thread ^ 64)], x96 = buffer[j * THREADS + (thread ^ 96)];
                    const float y = sycl::fma((thread & 32) != 0 ? -1.0f : 1.0f, own, x32);        // mask 32 at this thread
                    const float y64 = sycl::fma((thread & 32) != 0 ? -1.0f : 1.0f, x64, x96);      // mask 32 at thread ^ 64
                    x[j] = sycl::fma((thread & 64) != 0 ? -1.0f : 1.0f, y, y64);                   // mask 64
                }
            };
            if ((args.flags & 4u) != 0) {      // plain BF16 projections: no rotation
                rotDown[q0] = pack_bf16x4(nrm[0], nrm[1], nrm[2], nrm[3]);
                return;
            }
            float xd[ITEMS];
#pragma unroll
            for (u32 c = 0; c < 4; ++c) xd[c] = signed_elem(signD, c, nrm[c]);
            hadamard512(xd, 0);
            rotDown[q0] = pack_bf16x4(xd[0] * H512_SCALE, xd[1] * H512_SCALE, xd[2] * H512_SCALE, xd[3] * H512_SCALE);
            if (!sharedRotation) {
                float xi[ITEMS];
#pragma unroll
                for (u32 c = 0; c < 4; ++c) xi[c] = signed_elem(signI, c, nrm[c]);
                hadamard512(xi, 1);
                rotInj[q0] = pack_bf16x4(xi[0] * H512_SCALE, xi[1] * H512_SCALE, xi[2] * H512_SCALE, xi[3] * H512_SCALE);
            }
        };
        h.parallel_for(shifter_sycl::range(prologue_groups(d), THREADS), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            std::uint64_t started = 0, waited = 0;
            if constexpr (STAMPED) started = shifter_sycl::chain::now(it);
            if constexpr (LINKED) {
                if (shifter_sycl::chain::enter_items(link, it, exchange)) {       // word 0 of it carries the verdict
                    if constexpr (STAMPED) waited = shifter_sycl::chain::now(it);
                    sycl::group_barrier(it.get_group());                             // read by every subgroup: the body writes over it
                    body(it);
                } else {    // rule 7: every argument is read before the thread ends, or the load that brought it stays open
                    const auto bits = [](const void* at) { return u32(reinterpret_cast<std::uintptr_t>(at)); };
                    exchange[1 + it.get_sub_group().get_group_linear_id() % 15] = sycl::bit_cast<float>(
                        args.tokens ^ args.flags ^ args.carriers ^ sycl::bit_cast<u32>(args.epsilon) ^ bits(residual) ^ bits(pending) ^
                        bits(previousGates) ^ bits(gain) ^ bits(normalized) ^ bits(rotDown) ^ bits(rotInj) ^ bits(signsDown) ^ bits(signsInj) ^
                        bits(pfDown) ^ bits(pfInj) ^ bits(pfSink) ^ u32(pfDownBytes) ^ u32(pfInjBytes) ^ bits(&exchange[0]));
                }
            } else body(it);
            if constexpr (STAMPED) shifter_sycl::chain::stamped(link, it, started, waited);
            else if constexpr (LINKED) shifter_sycl::chain::publish(link, it);
        });
    });
}
}  // namespace

SHIFTER_SYCL_KERNEL(hcf_prologue_wide) {
    if (d.link && d.link->stamps) prologue_wide<true, true>(queue, d);
    else if (d.link) prologue_wide<true>(queue, d);
    else prologue_wide<false>(queue, d);
}
static const shifter_sycl::RegisterLinkUse prologue_wide_link{"hcf_prologue_wide", [](const shifter_sycl::Dispatch& d) {
    // 16 threads a group; local memory: the one buffer of the linked form
    const auto g = prologue_groups(d);
    const u32 groups = g.x * g.y * g.z;
    return shifter_sycl::LinkUse{groups, true, 0, 16, HC_W * 4, 128, groups};
}};

// ---- hcf_project_direct (width one; one wave per rank/injection row) ---------------------------------------------------
#ifndef HCD_DIRECT_SUM
#define HCD_DIRECT_SUM wave_sum_tree32
#endif
namespace {
struct ProjectArgs { u32 tokens, downRowOffset, injRowOffset, carriers; };

inline float direct_row(const sycl::sub_group& sg, const std::byte* weights, const std::byte* scales, const sycl::uint2* input,
                        u32 row, u32 lane) {
    float ax = 0, ay = 0, az = 0, aw = 0;
    const float scale = row_scale(scales, row);
#pragma unroll
    for (u32 i = 0; i < HC_K / 128; ++i) {
        const u32 index = i * 32 + lane;
        const sycl::uint2 u = input[index];
        const float x0 = asf(u.x() << 16), x1 = asf(u.x() & 0xffff0000u), x2 = asf(u.y() << 16), x3 = asf(u.y() & 0xffff0000u);
        const f4 w = decode_i8x4(load32(weights, row * HC_K + index * 4));
        ax = sycl::fma(x0, w.x, ax);
        ay = sycl::fma(x1, w.y, ay);
        az = sycl::fma(x2, w.z, az);
        aw = sycl::fma(x3, w.w, aw);
    }
    return HCD_DIRECT_SUM(sg, (ax + az) + (ay + aw)) * scale;
}

template<u32 GROUP_ROWS>
void project_direct(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const auto args = d.constants<ProjectArgs>();
    const std::byte* downWeights = d.binding<const std::byte>(0);
    const std::byte* downScales = d.binding<const std::byte>(1);
    const std::byte* injWeights = d.binding<const std::byte>(2);
    const std::byte* injScales = d.binding<const std::byte>(3);
    const sycl::uint2* rotDown = d.binding<const sycl::uint2>(4);
    const sycl::uint2* rotInj = d.binding<const sycl::uint2>(5);
    float* rankOut = d.binding<float>(6);
    float* gatesOut = d.binding<float>(7);
    queue.parallel_for(shifter_sycl::range(d.groups, GROUP_ROWS * 32), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
        const shifter_sycl::Ids id(it);
        const auto sg = it.get_sub_group();
        const u32 lane = sg.get_local_linear_id();
        const u32 projection = id.gx * GROUP_ROWS + id.index / 32;
        if (projection >= HC_RANK + HC_S) return;
        if (projection < HC_RANK) {
            const float r = direct_row(sg, downWeights, downScales, rotDown, args.downRowOffset + projection, lane);
            if (lane == 0) {
                const float a = round_bf16(vdiv(round_bf16(r), float(HC_S)));
                rankOut[projection] = round_bf16(a * sigmoid(a));
            }
        } else {
            const u32 row = projection - HC_RANK;
            const float r = direct_row(sg, injWeights, injScales, rotInj, args.injRowOffset + row, lane);
            if (lane == 0) gatesOut[row] = r;
        }
    });
}

// D76: four waves per row (each a quarter of the 8,192 columns, summed through local memory): 1,040 waves instead of 260 keep more
// loads in flight on the B70's 256 vector engines. The sum order differs from the original's (not bit-identical to the original engine).
template<u32 TOK, int BITS = 8>
void project_split(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const auto args = d.constants<ProjectArgs>();
    const std::byte* downWeights = d.binding<const std::byte>(0);
    const std::byte* downScales = d.binding<const std::byte>(1);
    const std::byte* injWeights = d.binding<const std::byte>(2);
    const std::byte* injScales = d.binding<const std::byte>(3);
    const sycl::uint2* rotDown = d.binding<const sycl::uint2>(4);
    const sycl::uint2* rotInj = d.binding<const sycl::uint2>(5);
    float* rankOut = d.binding<float>(6);
    float* gatesOut = d.binding<float>(7);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> partial(4 * TOK, h);
        h.parallel_for(sycl::nd_range<1>((HC_RANK + HC_S) * 128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const auto sg = it.get_sub_group();
            const u32 lane = sg.get_local_linear_id(), wave = sg.get_group_linear_id();
            const u32 projection = u32(it.get_group_linear_id());
            const bool down = projection < HC_RANK;
            const u32 row = down ? args.downRowOffset + projection : args.injRowOffset + projection - HC_RANK;
            const std::byte* weights = down ? downWeights : injWeights;
            const sycl::uint2* input = down ? rotDown : rotInj;
            const u32 last = args.tokens - 1;
            float ax[TOK], ay[TOK], az[TOK], aw[TOK];
#pragma unroll
            for (u32 t = 0; t < TOK; ++t) ax[t] = ay[t] = az[t] = aw[t] = 0;
#pragma unroll
            for (u32 i = wave * (HC_K / 512); i < (wave + 1) * (HC_K / 512); ++i) {
                const u32 index = i * 32 + lane;
                const f4 w = decode_columns4<BITS>(load_columns4<BITS>(weights, row * (HC_K / 8 * BITS), index), index);
#pragma unroll
                for (u32 t = 0; t < TOK; ++t) {
                    const sycl::uint2 u = input[sycl::min(t, last) * (HC_K / 4) + index];
                    const float x0 = asf(u.x() << 16), x1 = asf(u.x() & 0xffff0000u), x2 = asf(u.y() << 16), x3 = asf(u.y() & 0xffff0000u);
                    ax[t] = sycl::fma(x0, w.x, ax[t]);
                    ay[t] = sycl::fma(x1, w.y, ay[t]);
                    az[t] = sycl::fma(x2, w.z, az[t]);
                    aw[t] = sycl::fma(x3, w.w, aw[t]);
                }
            }
#pragma unroll
            for (u32 t = 0; t < TOK; ++t) {
                const float sum = HCD_DIRECT_SUM(sg, (ax[t] + az[t]) + (ay[t] + aw[t]));
                if (lane == 0) partial[t * 4 + wave] = sum;
            }
            sycl::group_barrier(it.get_group());
            const u32 t = it.get_local_linear_id();
            if (t < TOK && t <= last) {
                const float r = ((partial[t * 4] + partial[t * 4 + 1]) + (partial[t * 4 + 2] + partial[t * 4 + 3])) *
                                format_scale<BITS>(down ? downScales : injScales, row);
                if (down) {
                    const float a = round_bf16(vdiv(round_bf16(r), float(HC_S)));
                    rankOut[t * HC_RANK + projection] = round_bf16(a * sigmoid(a));
                } else gatesOut[t * HC_S + projection - HC_RANK] = r;
            }
        });
    });
}
const bool hcf_split = std::getenv("SHIFTER_HCF_SPLIT") == nullptr || std::getenv("SHIFTER_HCF_SPLIT")[0] != '0';
}  // namespace

SHIFTER_SYCL_KERNEL(hcf_project_direct) { if (hcf_split) project_split<1>(queue, d); else project_direct<1>(queue, d); }
SHIFTER_SYCL_KERNEL(hcf_project_direct_4) { if (hcf_split) project_split<1>(queue, d); else project_direct<4>(queue, d); }
// D76: hcf_project_xmx (hcdense_xmx.cpp) runs only 17 work-groups; for two tokens it calls this instead
void hcf_project_split2(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const u32 tokens = d.constants<ProjectArgs>().tokens;
    if (tokens <= 2) project_split<2>(queue, d);
    else if (tokens <= 4) project_split<4>(queue, d);
    else project_split<8>(queue, d);
}

template<int BITS> void hcf_project_split_wide(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const u32 tokens = d.constants<ProjectArgs>().tokens;
    if (tokens <= 1) project_split<1, BITS>(queue, d);
    else if (tokens <= 2) project_split<2, BITS>(queue, d);
    else project_split<4, BITS>(queue, d);
}
void hcf_project_split_b9(sycl::queue& queue, const shifter_sycl::Dispatch& d) { hcf_project_split_wide<9>(queue, d); }
void hcf_project_split_b16(sycl::queue& queue, const shifter_sycl::Dispatch& d) { hcf_project_split_wide<16>(queue, d); }

// ---- hcf_up_mix_t<TOK> ---------------------------------------------------------------------------------------------------
namespace {
struct UpMixArgs { u32 tokens, rowOffset; };

template<int K, int M>
inline void exchange_level(const sycl::sub_group& sg, float (&v)[32], u32 lane) {
    const bool hi = (lane & (1u << K)) != 0;
#pragma unroll
    for (int j = 0; j < M / 2; ++j) {
        const float a = v[2 * j], b = v[2 * j + 1];
        const float send = hi ? a : b;
        const float keep = hi ? b : a;
        v[j] = keep + sycl::select_from_group(sg, send, lane ^ (1u << K));
    }
}

// x with its bits OR-ed with a runtime zero: IGC otherwise pattern-matches the shuffle-add chain into its own reduction and
// adds the lanes at distance 16, 8, 4 instead of the original's 4, 8, 16 (one bf16 ulp in ~1 of 2048 columns, 2026-12-19)
inline float pinned(float x, u32 zero) { return sycl::bit_cast<float>(sycl::bit_cast<u32>(x) | zero); }

// D80: at one token a wave runs two columns (1,024 waves instead of 2,048): 6.64 -> 5.72 us per launch in hcbench, hash-identical. Not at 3-4
// tokens (6.85 -> 7.74 us), where the longer per-wave chain loses; four columns lose at every width (7.98 us).
template<u32 TOK, int BITS = 8>
void up_mix(sycl::queue& queue, const shifter_sycl::Dispatch& given) {
    constexpr u32 CPW = TOK == 1 ? 2 : 1;
    shifter_sycl::Dispatch d = given;
    d.groups.x = (given.groups.x + CPW - 1) / CPW;
    const auto args = d.constants<UpMixArgs>();
    const std::byte* upWeights = d.binding<const std::byte>(0);
    const std::byte* upScales = d.binding<const std::byte>(1);
    const sycl::float4* rank4 = d.binding<const sycl::float4>(2);
    const float* normalized = d.binding<const float>(3);
    float* hidden = d.binding<float>(4);
    queue.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
        const shifter_sycl::Ids id(it);
        const auto sg = it.get_sub_group();
        const u32 lane = sg.get_local_linear_id();
        const u32 wave = sg.get_group_linear_id();
        const u32 sl = lane & 3;
        const u32 tl = (lane >> 2) & (TOK - 1);
        const u32 last = args.tokens - 1;
        const u32 zero = args.tokens >> 4;   // 0 at run time (tokens <= 8), opaque to the compiler
        sycl::float4 x0[TOK], x1[TOK];
#pragma unroll
        for (u32 t = 0; t < TOK; ++t) {
            const u32 tc = sycl::min(t, last);
            x0[t] = rank4[tc * 64 + lane];
            x1[t] = rank4[tc * 64 + 32 + lane];
        }
        Columns4<BITS> w0[CPW][HC_S], w1[CPW][HC_S];
        float scale[CPW], mixIn[CPW];
        u32 dep = 0;
#pragma unroll
        for (u32 c = 0; c < CPW; ++c) {
            const u32 column = (id.gx * 4 + wave) * CPW + c;
#pragma unroll
            for (u32 s = 0; s < HC_S; ++s) {
                const u32 row = args.rowOffset + s * HC_W + column;
                const u32 base = row * (HC_RANK / 8 * BITS) + dep;
                w0[c][s] = load_columns4<BITS>(upWeights, base, lane);
                w1[c][s] = load_columns4<BITS>(upWeights, base, lane + 32);
            }
            scale[c] = format_scale<BITS>(upScales, args.rowOffset + sl * HC_W + column + dep);
            mixIn[c] = normalized[(sycl::min(tl, last) * HC_S + sl) * HC_W + column];
            dep = (w0[c][0].w[0] >> 24) & (args.tokens >> 4);
        }
#pragma unroll
        for (u32 c = 0; c < CPW; ++c) {
            const u32 column = (id.gx * 4 + wave) * CPW + c;
            f4 d0[HC_S], d1[HC_S];
#pragma unroll
            for (u32 s = 0; s < HC_S; ++s) {
                d0[s] = decode_columns4<BITS>(w0[c][s], lane);
                d1[s] = decode_columns4<BITS>(w1[c][s], lane + 32);
            }
            float v[32];
#pragma unroll
            for (u32 t = 0; t < TOK; ++t) {
#pragma unroll
                for (u32 s = 0; s < HC_S; ++s) {
                    // The original's (acc.x + acc.z) + (acc.y + acc.w) over acc = fma(x1, d1, fma(x0, d0, 0)) is not what the B70's
                    // Mesa runs: it re-associates the adds into ONE serial chain per (token, stream), a mul and seven mads
                    // (hcf_up_mix_t1 disassembly, INTEL_DEBUG=cs): w0, w1, y1, y0, z0, z1, x1, x0. 2048 of 2048 tree sums of
                    // random operands and of two real dispatches match this chain (dev/upsim4.py), none match the source order.
                    float p = x0[t].w() * d0[s].w;
                    p = sycl::fma(x1[t].w(), d1[s].w, p);
                    p = sycl::fma(x1[t].y(), d1[s].y, p);
                    p = sycl::fma(x0[t].y(), d0[s].y, p);
                    p = sycl::fma(x0[t].z(), d0[s].z, p);
                    p = sycl::fma(x1[t].z(), d1[s].z, p);
                    p = sycl::fma(x1[t].x(), d1[s].x, p);
                    p = sycl::fma(x0[t].x(), d0[s].x, p);
                    v[t * 4 + s] = p;
                }
            }
            if constexpr (TOK >= 8) exchange_level<0, 32>(sg, v, lane); else if constexpr (TOK >= 4) exchange_level<0, 16>(sg, v, lane);
            else if constexpr (TOK >= 2) exchange_level<0, 8>(sg, v, lane); else exchange_level<0, 4>(sg, v, lane);
            if constexpr (TOK >= 8) exchange_level<1, 16>(sg, v, lane); else if constexpr (TOK >= 4) exchange_level<1, 8>(sg, v, lane);
            else if constexpr (TOK >= 2) exchange_level<1, 4>(sg, v, lane); else exchange_level<1, 2>(sg, v, lane);
            if constexpr (TOK >= 8) exchange_level<2, 8>(sg, v, lane); else if constexpr (TOK >= 4) exchange_level<2, 4>(sg, v, lane);
            else if constexpr (TOK >= 2) exchange_level<2, 2>(sg, v, lane); else v[0] = pinned(v[0] + sycl::permute_group_by_xor(sg, v[0], 4u), zero);
            if constexpr (TOK >= 8) exchange_level<3, 4>(sg, v, lane); else if constexpr (TOK >= 4) exchange_level<3, 2>(sg, v, lane);
            else v[0] = pinned(v[0] + sycl::permute_group_by_xor(sg, v[0], 8u), zero);
            if constexpr (TOK >= 8) exchange_level<4, 2>(sg, v, lane); else v[0] = pinned(v[0] + sycl::permute_group_by_xor(sg, v[0], 16u), zero);
            const float logit = v[0] * scale[c];
            const float weight = round_bf16(sigmoid(round_bf16(logit)));
            const float product = round_bf16(weight * mixIn[c]);
            float sum = 0;
#pragma unroll
            for (u32 s = 0; s < HC_S; ++s) sum += sycl::select_from_group(sg, product, (lane & ~3u) | s);
            if (sl == 0 && lane < 4 * TOK && tl < args.tokens
#ifdef HCF_DEBUG_COLUMN
                && column < 2032   // the last 16 columns' slots carry the debug values
#endif
            ) hidden[tl * HC_W + column] = round_bf16(vdiv(sum, float(HC_S)));
#ifdef HCF_DEBUG_COLUMN
            if (column == HCF_DEBUG_COLUMN && lane < 4) {
                hidden[2032 + lane * 4 + 0] = v[0]; hidden[2032 + lane * 4 + 1] = logit; hidden[2032 + lane * 4 + 2] = weight; hidden[2032 + lane * 4 + 3] = product;
            }
#endif
        }
    });
}
}  // namespace

SHIFTER_SYCL_KERNEL(hcf_up_mix_t1) { up_mix<1>(queue, d); }
SHIFTER_SYCL_KERNEL(hcf_up_mix_t2) { up_mix<2>(queue, d); }
// D76: hcf_up_mix_xmx (128 groups) for two tokens can run as the wave kernel over 512 groups (D76: 2-4 tokens by default; SHIFTER_HCF_UP2=0 keeps the XMX kernel)
void hcf_up_mix_wave2(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    shifter_sycl::Dispatch wave = d;
    wave.groups.x = 512; wave.groups.y = 1; wave.groups.z = 1;
    const u32 tokens = d.constants<UpMixArgs>().tokens;
    if (tokens <= 2) up_mix<2>(queue, wave);
    else if (tokens <= 4) up_mix<4>(queue, wave);
    else up_mix<8>(queue, wave);
}
template<int BITS> void hcf_up_mix_wave_wide(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    shifter_sycl::Dispatch wave = d;
    wave.groups.x = 512; wave.groups.y = 1; wave.groups.z = 1;
    const u32 tokens = d.constants<UpMixArgs>().tokens;
    if (tokens <= 1) up_mix<1, BITS>(queue, wave);
    else if (tokens <= 2) up_mix<2, BITS>(queue, wave);
    else up_mix<4, BITS>(queue, wave);
}
void hcf_up_mix_wave_b9(sycl::queue& queue, const shifter_sycl::Dispatch& d) { hcf_up_mix_wave_wide<9>(queue, d); }
void hcf_up_mix_wave_b16(sycl::queue& queue, const shifter_sycl::Dispatch& d) { hcf_up_mix_wave_wide<16>(queue, d); }
SHIFTER_SYCL_KERNEL(hcf_up_mix_t4) { up_mix<4>(queue, d); }
SHIFTER_SYCL_KERNEL(hcf_up_mix_t8) { up_mix<8>(queue, d); }

// access declarations (kernel.h)
static const shifter_sycl::RegisterAccess hcf_prologue_wide_access{"hcf_prologue_wide", &hcd::access::prologue_wide};
