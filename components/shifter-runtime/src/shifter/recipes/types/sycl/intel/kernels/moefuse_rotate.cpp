// Hadamard-512 rotations of the gate/up output in moefuse (required subgroup size 32):
//   moe_rotate_wide               one 128-thread workgroup per intermediate (LDS_ROT = 1), grid (9, 1)
//   moe_rotate_wide_mailbox       + SLOT_MAILBOX=1: the workgroup of a CPU-owned rank copies the CPU reply (binding 11 = mailbox)
//   moe_rotate_gate_output_bf16   MOE_GATE_ROTATION_LDS=1 MOE_PACK_DOWN_INPUT=1: one wave per intermediate, packed bf16 output,
//                                 grid ((9 * tokens + 3) / 4, 1)
#include "moefuse_common.h"
#include "moefuse_access.h"
#include "../native/pass/linked.h"
#include "moefuse_down_xmx.h"
#include "mailbox_io.h"

namespace {

using namespace moefuse;

inline f4 add4(f4 a, f4 b) { return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; }
inline f4 sub4(f4 a, f4 b) { return {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w}; }
inline f4 mul4(f4 a, float s) { return {a.x * s, a.y * s, a.z * s, a.w * s}; }
inline f4 bf4(f4 a) { return {round_bf16(a.x), round_bf16(a.y), round_bf16(a.z), round_bf16(a.w)}; }

template<bool MAILBOX>
void rotate_wide(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const auto args = d.constants<Args>();
    const u32* aux = d.binding<const u32>(4);
    u32* scratch = d.binding<u32>(7);
    u32* box = d.binding<u32>(11);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::float4, 1> stripes(128, h);
        h.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const shifter_sycl::Ids id(it);
            const u32 pair = id.gx, tid = id.index, lane = tid & 31, wave = tid / 32;
            if constexpr (MAILBOX) {
                if (pair < 8 && scratch[REC_DIST + pair] == 0xffffffffu) {
                    if (tid == 0) {
                        const u32 ticket = args.flags >> 16;
                        bool ready = false;
                        for (u32 i = 0; i < 262144; ++i) {
                            sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
                            if (shifter_mailbox::load(box, 4112) == ticket) { ready = true; break; }   // the CPU's reply
                        }
                        if (!ready) shifter_mailbox::store(box, 4128, ticket);
                    }
                    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
                    sycl::group_barrier(it.get_group());
                    for (u32 i = tid; i < 2048; i += 128) scratch[SCR_CPU_REPLY + i] = shifter_mailbox::load(box, i);
                    return;
                }
            }
            const u32 sb = pair == 8 ? AUX_SIGN_SD : AUX_SIGN_RD;
            const u32 sign = ld(aux, sb + 4 * tid);
            f4 v = apply_signs(load4(reinterpret_cast<const float*>(scratch) + SCR_ACT + pair * 512 + 4 * tid), sign);
            const f4 plain = v;
            const f4 b{v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w};
            v = f4{b.x + b.z, b.y + b.w, b.x - b.z, b.y - b.w};
            // The five lane stages as the original's LDS_ROT=0 path (WaveReadLaneAt): the same values, operations and stage order.
            // The LDS_ROT=1 shared-memory double buffer gave results that varied run to run on the B70 (SIMD32 + barriers).
            const auto sg = it.get_sub_group();
#pragma unroll
            for (u32 m = 1; m < 32; m <<= 1) {
                const f4 other{sycl::permute_group_by_xor(sg, v.x, m), sycl::permute_group_by_xor(sg, v.y, m),
                               sycl::permute_group_by_xor(sg, v.z, m), sycl::permute_group_by_xor(sg, v.w, m)};
                v = (lane & m) ? sub4(other, v) : add4(v, other);
            }
            sycl::float4* st = &stripes[0];
            st[tid] = sycl::float4(v.x, v.y, v.z, v.w);
            sycl::group_barrier(it.get_group());
            auto get = [&](u32 i) { const sycl::float4 q = st[i]; return f4{q.x(), q.y(), q.z(), q.w()}; };
            const f4 a = get(lane), c = get(lane + 64), p = get(lane + 32), q = get(lane + 96);
            const f4 low = (wave & 1) ? sub4(a, p) : add4(a, p);
            const f4 high = (wave & 1) ? sub4(c, q) : add4(c, q);
            const f4 y = bf4(sign == PLAIN_SIGN ? plain : mul4((wave & 2) ? sub4(low, high) : add4(low, high), H512));
            u32* out = scratch + SCR_ACTR + pair * 512 + 4 * tid;
            out[0] = asu(y.x); out[1] = asu(y.y); out[2] = asu(y.z); out[3] = asu(y.w);
        });
    });
}

}  // namespace

SHIFTER_SYCL_KERNEL(moe_rotate_wide) { rotate_wide<false>(queue, d); }
SHIFTER_SYCL_KERNEL(moe_rotate_wide_mailbox) { rotate_wide<true>(queue, d); }

namespace {

template<bool WIDE, bool STAMPED = false>
void rotate_gate_output(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    constexpr u32 IN = WIDE ? wide::ACT : SCR_ACT, OUT = WIDE ? wide::ACTR : SCR_ACTR;
    const auto args = d.constants<Args>();
    const u32* aux = d.binding<const u32>(4);
    u32* scratch = d.binding<u32>(7);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::float4, 1> rotation(2 * 512, h);
        h.parallel_for(shifter_sycl::range(d.groups, 128), shifter_sycl::chain::timed<STAMPED>(d.link, [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const shifter_sycl::Ids id(it);
            const auto sg = it.get_sub_group();
            const u32 thread = id.index;
            const u32 pair = id.gx * 4 + thread / 32;
            if (pair >= args.tokens * 9) return;
            const u32 sign_base = pair % 9 == 8 ? AUX_SIGN_SD : AUX_SIGN_RD;
            const u32 lane = thread & 31;
            const u32 tile = (thread / 32) * 128;
            const float* act = reinterpret_cast<const float*>(scratch) + IN + pair * 512;
            if (pair % 9 == 8 && ld(aux, sign_base) == PLAIN_SIGN) {
#pragma unroll
                for (u32 stripe = 0; stripe < 4; ++stripe) {
                    const f4 r = bf4(load4(act + 4 * (stripe * 32 + lane)));
                    const u32 at = OUT + 2 * (pair * 128 + stripe * 32 + lane);
                    scratch[at] = (asu(r.x) >> 16) | asu(r.y);
                    scratch[at + 1] = (asu(r.z) >> 16) | asu(r.w);
                }
                return;
            }
            f4 v[4];
#pragma unroll
            for (u32 stripe = 0; stripe < 4; ++stripe) {
                const f4 x = apply_signs(load4(act + 4 * (stripe * 32 + lane)), ld(aux, sign_base + stripe * 128 + lane * 4));
                const f4 p{x.x + x.y, x.x - x.y, x.z + x.w, x.z - x.w};
                v[stripe] = f4{p.x + p.z, p.y + p.w, p.x - p.z, p.y - p.w};
            }
            sycl::float4* rot = &rotation[0];
#pragma unroll
            for (u32 stage = 0; stage < 5; ++stage) {
                const u32 mask = 1u << stage;
                const float sign = (lane & mask) ? -1.0f : 1.0f;
                if (stage < 2) {
#pragma unroll
                    for (u32 stripe = 0; stripe < 4; ++stripe) {
                        const f4 peer{sycl::permute_group_by_xor(sg, v[stripe].x, mask), sycl::permute_group_by_xor(sg, v[stripe].y, mask),
                                      sycl::permute_group_by_xor(sg, v[stripe].z, mask), sycl::permute_group_by_xor(sg, v[stripe].w, mask)};
                        v[stripe] = fma4(v[stripe], f4{sign, sign, sign, sign}, peer);
                    }
                } else {
                    const u32 buffer = stage & 1;
#pragma unroll
                    for (u32 stripe = 0; stripe < 4; ++stripe)
                        rot[buffer * 512 + tile + stripe * 32 + lane] = sycl::float4(v[stripe].x, v[stripe].y, v[stripe].z, v[stripe].w);
                    sycl::group_barrier(sg);
#pragma unroll
                    for (u32 stripe = 0; stripe < 4; ++stripe) {
                        const sycl::float4 q = rot[buffer * 512 + tile + stripe * 32 + (lane ^ mask)];
                        v[stripe] = fma4(v[stripe], f4{sign, sign, sign, sign}, f4{q.x(), q.y(), q.z(), q.w()});
                    }
                }
            }
            const f4 a = add4(v[0], v[1]), b = sub4(v[0], v[1]);
            const f4 c = add4(v[2], v[3]), e = sub4(v[2], v[3]);
            v[0] = add4(a, c); v[1] = add4(b, e); v[2] = sub4(a, c); v[3] = sub4(b, e);
#pragma unroll
            for (u32 stripe = 0; stripe < 4; ++stripe) {
                const f4 r = bf4(mul4(v[stripe], H512));
                const u32 at = OUT + 2 * (pair * 128 + stripe * 32 + lane);
                scratch[at] = (asu(r.x) >> 16) | asu(r.y);
                scratch[at + 1] = (asu(r.z) >> 16) | asu(r.w);
            }
        }));
    });
}

}  // namespace

SHIFTER_SYCL_KERNEL(moe_rotate_gate_output_bf16) {
    if (const u32 rows = d.constants<Args>().tokens; rows >= 2 && rows <= 8 && (d.constants<Args>().flags & ROTATE_HERE) && down_form().rotate) return;     // the down launch does it
    if (d.constants<Args>().tokens > 8) rotate_gate_output<true>(queue, d);
    else d.link && d.link->stamps ? rotate_gate_output<false, true>(queue, d) : rotate_gate_output<false>(queue, d);
}
static const shifter_sycl::RegisterAccess rotate_gate_output_access{"moe_rotate_gate_output_bf16", &moefuse::access::rotate_gate_output};
