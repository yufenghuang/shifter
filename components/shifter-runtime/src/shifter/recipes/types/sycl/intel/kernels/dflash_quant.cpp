// d2_quant: d2_quantize_rows (bf16 [rows][K] -> packed offset-binary INT8 + fp32 scale), wave32.
// Bindings: 0 = source (bf16), 1 = destination.  Grid: rows x 256.
#include "dflash_common.h"

using namespace d2;

SHIFTER_SYCL_KERNEL(d2_quantize_rows) {
    const auto pc = d.constants<P16>();
    const std::byte* SRC = d.binding<const std::byte>(0);
    std::byte* DST = d.binding<std::byte>(1);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> part(8, h);
        h.parallel_for(shifter_sycl::range(d.groups, 256), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const shifter_sycl::Ids id(it);
            const u32 row = id.gx, K = pc.u[1], tid = id.tx;
            const u32 src = pc.u[0] + row * K * 2u;
            float amax = 0;
            for (u32 k = tid * 2u; k < K; k += 512u) {
                const u32 w = ld(SRC, src + k * 2u);
                amax = sycl::max(amax, sycl::max(sycl::fabs(bfLo(w)), sycl::fabs(bfHi(w))));
            }
            amax = wmax(it.get_sub_group(), amax);
            if ((tid & 31u) == 0) part[tid >> 5] = amax;
            sycl::group_barrier(it.get_group());
            float big = 0;
#pragma unroll
            for (u32 i = 0; i < 8; ++i) big = sycl::max(big, part[i]);
            const float s = big > 0.0f ? vdiv(big, 127.0f) : 1.0f, inv = vdiv(1.0f, s);
            for (u32 k = tid * 4u; k < K; k += 1024u) {
                const sycl::uint2 w = ld2(SRC, src + k * 2u);
                const float v[4] = {bfLo(w[0]), bfHi(w[0]), bfLo(w[1]), bfHi(w[1])};
                u32 q[4];
#pragma unroll
                for (u32 i = 0; i < 4; ++i) q[i] = u32(sycl::clamp(int(sycl::rint(v[i] * inv)), -127, 127) + 128);
                st(DST, pc.u[2] + row * K + k, q[0] | (q[2] << 8u) | (q[1] << 16u) | (q[3] << 24u));
            }
            if (tid == 0) st(DST, pc.u[3] + row * 4u, asu(s));
        });
    });
}
