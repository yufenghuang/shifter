#pragma once
#include <cstring>
// Shared helpers of the DFlash2 drafter kernels (dflash_*.cpp).
// Buffers are byte-addressed (ByteAddressBuffer): every access names a byte offset, loads are 32-bit words.
#include "../kernel.h"

#include <sycl/ext/oneapi/matrix/matrix.hpp>

namespace d2 {

using u32 = std::uint32_t;

constexpr u32 H = 2048, HEADS = 16, KVH = 2, HD = 128, FF = 6144, ROWS = 8, QKV = 2560;
constexpr u32 TAPS = 5, TAPW = 10240, TAPRING = 4096, KVRING = 4096, WINDOW = 2048;
constexpr u32 GROUPS = 128, GS = 16, TOPK = 16, RANK = 256, CHUNKS = 64;
constexpr float EPS = 1e-6f;
constexpr float THETA = 1.0e7f;
constexpr u32 CTL_HIST = 0, CTL_FIRST = 4, CTL_ANCHOR = 8, CTL_ROW = 16, CTL_PEN = 4112, CTL_PACKED = 4224, CTL_RESULT = 7936;

// The d2_bind table: 0 W, 1 WS, 2 CTL, 3 KV, 4 TAP, 5 JOBS, 6 CB, 7 SEL.
struct Bind {
    std::byte *w, *ws, *ctl, *kv, *tap, *jobs, *cb, *sel;
    Bind() = default;
    explicit Bind(const shifter_sycl::Dispatch& d)
        : w(d.binding<std::byte>(0)), ws(d.binding<std::byte>(1)), ctl(d.binding<std::byte>(2)), kv(d.binding<std::byte>(3)),
          tap(d.binding<std::byte>(4)), jobs(d.binding<std::byte>(5)), cb(d.binding<std::byte>(6)), sel(d.binding<std::byte>(7)) {}
};

struct P16 { u32 u[16]; };

// The bindings that differ between sequences which draft together, for up to four of them; the weights, jobs and codebooks are shared.
struct Sequences {
    Bind shared;
    std::byte *ws[4], *ctl[4], *kv[4], *tap[4], *sel[4];
    Sequences(const shifter_sycl::Dispatch* ds, std::size_t count) : shared(ds[0]) {
        for (std::size_t i = 0; i < 4; ++i) {
            const Bind b(ds[i < count ? i : 0]);
            ws[i] = b.ws; ctl[i] = b.ctl; kv[i] = b.kv; tap[i] = b.tap; sel[i] = b.sel;
        }
    }
    static std::byte* pick(std::byte* const (&of)[4], u32 i) { return i == 0 ? of[0] : i == 1 ? of[1] : i == 2 ? of[2] : of[3]; }
    Bind of(u32 i) const {
        Bind b = shared;
        b.ws = pick(ws, i); b.ctl = pick(ctl, i); b.kv = pick(kv, i); b.tap = pick(tap, i); b.sel = pick(sel, i);
        return b;
    }
};

// Whether dispatches of one kernel differ in nothing but the buffers of their sequence.
inline bool one_step(const shifter_sycl::Dispatch* ds, std::size_t count) {
    const Bind first(ds[0]);
    const auto pc = ds[0].constants<P16>();
    bool same = count <= 4;
    for (std::size_t i = 0; i < count; ++i) {
        const Bind b(ds[i]);
        const auto other = ds[i].constants<P16>();
        same &= b.w == first.w && b.jobs == first.jobs && b.cb == first.cb && std::memcmp(&other, &pc, sizeof(pc)) == 0 && !ds[i].indirect &&
                ds[i].groups.x == ds[0].groups.x && ds[i].groups.y == ds[0].groups.y && ds[i].groups.z == ds[0].groups.z;
    }
    return same;
}

// The kernels between the matrix products are given as `make(handler)`, which declares the shared memory and returns the body of a work item,
// body(it, ids, bindings, constants). One sequence, or several in one launch: sequence i has the work-groups of z = i.
template<class Make> void step_of_one(sycl::queue& queue, const shifter_sycl::Dispatch& d, u32 local, const Make& make) {
    const Bind b(d);
    const auto pc = d.constants<P16>();
    queue.submit([&](sycl::handler& h) {
        const auto body = make(h);
        h.parallel_for(shifter_sycl::range(d.groups, local), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] { body(it, shifter_sycl::Ids(it), b, pc); });
    });
}
template<class Make> void step_of_several(sycl::queue& queue, const shifter_sycl::Dispatch* ds, std::size_t count, u32 local, const Make& make) {
    if (ds[0].groups.z != 1 || !one_step(ds, count)) {
        for (std::size_t i = 0; i < count; ++i) step_of_one(queue, ds[i], local, make);
        return;
    }
    const Sequences all(ds, count);
    const auto pc = ds[0].constants<P16>();
    queue.submit([&](sycl::handler& h) {
        const auto body = make(h);
        h.parallel_for(shifter_sycl::range({ds[0].groups.x, ds[0].groups.y, u32(count)}, local), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            shifter_sycl::Ids id(it);
            const Bind b = all.of(id.gz);
            id.gz = 0;
            body(it, id, b, pc);
        });
    });
}

inline float asf(u32 u) { return sycl::bit_cast<float>(u); }
inline u32 asu(float f) { return sycl::bit_cast<u32>(f); }

// ByteAddressBuffer Load / Load2 / Load4 / Store / ...
inline u32 ld(const std::byte* b, u32 at) { return *reinterpret_cast<const u32*>(b + at); }
inline sycl::uint2 ld2(const std::byte* b, u32 at) {
    const u32* p = reinterpret_cast<const u32*>(b + at);
    return {p[0], p[1]};
}
inline sycl::uint4 ld4(const std::byte* b, u32 at) {
    const u32* p = reinterpret_cast<const u32*>(b + at);
    return {p[0], p[1], p[2], p[3]};
}
inline void st(std::byte* b, u32 at, u32 v) { *reinterpret_cast<u32*>(b + at) = v; }
inline void st2(std::byte* b, u32 at, u32 x, u32 y) {
    u32* p = reinterpret_cast<u32*>(b + at);
    p[0] = x; p[1] = y;
}
inline void st4(std::byte* b, u32 at, u32 x, u32 y, u32 z, u32 w) {
    u32* p = reinterpret_cast<u32*>(b + at);
    p[0] = x; p[1] = y; p[2] = z; p[3] = w;
}

inline float roundBF16(float value) {
    const u32 bits = asu(value);
    return asf((bits + 0x7fffu + ((bits >> 16u) & 1u)) & 0xffff0000u);
}
inline float rb(float v) { return roundBF16(v); }   // D2_BF16_ROUND = 1
inline float bfLo(u32 w) { return asf(w << 16u); }
inline float bfHi(u32 w) { return asf(w & 0xffff0000u); }
// f32tof16 (PackHalf2x16) on the B70: round to nearest even, fp16 subnormals kept (measured with xe2_d2_gemv_gu and d2_attn_combine).
// A half(x) conversion that feeds a DPAS flushes them instead (esimd_common.h to_half / flush_f16_pairs).
// The SPMD half(x) conversion is built with -cl-denorms-are-zero and flushes them, so results below 2^-14 are rounded here (exact: the
// product by 2^24 is a power-of-two scaling, rint rounds to nearest even).
inline u32 f32tof16(float v) {
    const float a = sycl::fabs(v);
    if (a < 6.103515625e-05f) return ((asu(v) >> 16u) & 0x8000u) | u32(sycl::rint(a * 16777216.0f));
    return u32(sycl::bit_cast<std::uint16_t>(sycl::half(v)));
}
inline float f16tof32(u32 w) { return float(sycl::bit_cast<sycl::half>(std::uint16_t(w & 0xffffu))); }
inline u32 pack2h(float a, float b) { return f32tof16(rb(a)) | (f32tof16(rb(b)) << 16u); }
inline float hLo(u32 w) { return f16tof32(w & 0xffffu); }
inline float hHi(u32 w) { return f16tof32(w >> 16u); }
inline u32 bf2h(u32 w) { return f32tof16(bfLo(w)) | (f32tof16(bfHi(w)) << 16u); }
inline float clamph(float v) { return sycl::clamp(v, -65504.0f, 65504.0f); }
inline u32 pack2hc(float a, float b) { return f32tof16(clamph(rb(a))) | (f32tof16(clamph(rb(b))) << 16u); }

// Transcendentals as IGC lowers the GLSL.std.450 ops of the original build (hardware math unit).
inline float vexp(float x) { return sycl::native::exp(x); }
inline float vexp2(float x) { return sycl::native::exp2(x); }
inline float vrsqrt(float x) { return sycl::native::rsqrt(x); }
inline float vsin(float x) { return sycl::native::sin(x); }
inline float vcos(float x) { return sycl::native::cos(x); }
inline float vdiv(float a, float b) { return a / b; }

// HLSL dot(float4, float4) as the original build evaluates it.
inline float dot4(float ax, float ay, float az, float aw, float bx, float by, float bz, float bw) {
    return sycl::fma(aw, bw, sycl::fma(az, bz, sycl::fma(ay, by, ax * bx)));
}

template<class SG> inline float wsum(const SG& sg, float x) { return sycl::reduce_over_group(sg, x, sycl::plus<float>()); }
template<class SG> inline float wmax(const SG& sg, float x) { return sycl::reduce_over_group(sg, x, sycl::maximum<float>()); }
template<class SG> inline u32 wminu(const SG& sg, u32 x) { return sycl::reduce_over_group(sg, x, sycl::minimum<u32>()); }

}  // namespace d2

// Registers the kernel `name` from its body `name_step`, alone and for the sequences that draft together.
#define D2_STEP(name, local)                                                                  \
    SHIFTER_SYCL_KERNEL(name) { d2::step_of_one(queue, d, local, name##_step); }              \
    SHIFTER_SYCL_MULTI(name) { d2::step_of_several(queue, ds, count, local, name##_step); }
