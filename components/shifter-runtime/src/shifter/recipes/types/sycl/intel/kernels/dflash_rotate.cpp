// d2_rotate (wave32): the inputs of matrices stored in a signed Hadamard basis,
// y[t] = H(signs * x[t]) / sqrt(512) over blocks of 512 columns, fp16 in and out without a BF16 rounding. fp16 subnormal outputs are
// written as signed zeros, which is what the GEMVs' fp16 reads make of them (the SQ4 kernels read y without flushing it again).
#include "dflash_common.h"

using namespace d2;

// ---- rotate: grid (K / 512, 8) x 128. u0 = in (WS, fp16 [8][K]), u1 = out (WS, fp16 [8][K]), u2 = K, u3 = signs (W, int8 [K]).
const auto d2_rotate_step = [](sycl::handler& h) {
    sycl::local_accessor<sycl::float4, 1> rows(128, h);
    return [=](const sycl::nd_item<3>& it, const shifter_sycl::Ids& id, const Bind& b, const P16& pc) {
        const auto sg = it.get_sub_group();
        const u32 thread = id.tx, lane = thread & 31u, wave = thread >> 5u;
        const u32 column = id.gx * 512u + thread * 4u, at = (id.gy * pc.u[2] + column) * 2u;
        const sycl::uint2 x = ld2(b.ws, pc.u[0] + at);
        const u32 signs = ld(b.w, pc.u[3] + column);
        sycl::float4 v(hLo(x[0]), hHi(x[0]), hLo(x[1]), hHi(x[1]));
#pragma unroll
        for (u32 i = 0; i < 4; ++i)
            if ((signs >> (i * 8u)) & 0x80u) v[i] = -v[i];
        v = sycl::float4(v[0] + v[1], v[0] - v[1], v[2] + v[3], v[2] - v[3]);
        v = sycl::float4(v[0] + v[2], v[1] + v[3], v[0] - v[2], v[1] - v[3]);
#pragma unroll
        for (u32 bit = 1; bit < 32; bit <<= 1) {
            const sycl::float4 other = sycl::permute_group_by_xor(sg, v, bit);
            v = (lane & bit) != 0 ? other - v : v + other;
        }
        rows[thread] = v;
        sycl::group_barrier(it.get_group());
        const sycl::float4 r0 = rows[lane], r1 = rows[lane + 32u], r2 = rows[lane + 64u], r3 = rows[lane + 96u];
        const sycl::float4 low = (wave & 1u) != 0 ? r0 - r1 : r0 + r1, high = (wave & 1u) != 0 ? r2 - r3 : r2 + r3;
        v = ((wave & 2u) != 0 ? low - high : low + high) * 0.044194173824159216f;
        auto pack = [](float lo, float hi) {
            u32 w = f32tof16(clamph(lo)) | (f32tof16(clamph(hi)) << 16u);
            if ((w & 0x00007c00u) == 0) w &= 0xffff8000u;
            if ((w & 0x7c000000u) == 0) w &= 0x8000ffffu;
            return w;
        };
        st2(b.ws, pc.u[1] + at, pack(v[0], v[1]), pack(v[2], v[3]));
    };
};
D2_STEP(d2_rotate, 128)
