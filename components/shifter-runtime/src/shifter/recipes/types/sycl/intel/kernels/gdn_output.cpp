// gdn_output_fast: the gated RMS norm of the GDN output (valueWidth == 128, wave32).
//   gdn_output_fast    32 threads per (value head, token)
//   gdn_output_rotate  ROTATE_OUTPUT=1 (LDS_ROT=1): 128 threads = four heads, sign flip and the 512-point Hadamard rotation of
//                      the SQ8 input block
#include "gdn_common.h"
#include "gdn_access.h"
#include "../native/pass/linked.h"

namespace {

using namespace shifter_sycl::gdn;

struct NormGeometry {
    uint32_t valueHeads, valueWidth, tokens, sigmoidGate;
    float epsilon;
};

inline float gated(float r, float z, float g, float normalization, uint32_t sigmoidGate) {
    const float zz = round_bf16(z);
    float gate = vrecip(1.0f + vexp(-zz));
    if (sigmoidGate == 0) gate *= zz;
    return round_bf16(r * normalization * round_bf16(g) * gate);
}

}  // namespace

SHIFTER_SYCL_KERNEL(gdn_output_fast) {
    const auto geo = d.constants<NormGeometry>();
    const float* recurrent = d.binding<const float>(0);
    const float* projectionZ = d.binding<const float>(1);
    const float* gain = d.binding<const float>(2);
    float* output = d.binding<float>(3);
    queue.parallel_for(shifter_sycl::range(d.groups, 32), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
        const shifter_sycl::Ids id(it);
        const auto sg = it.get_sub_group();
        const uint32_t lane = id.index % 32;
        const uint32_t base = (id.gy * geo.valueHeads + id.gx) * geo.valueWidth;
        float r[4], z[4], g[4];
#pragma unroll
        for (uint32_t k = 0; k < 4; ++k) r[k] = recurrent[base + lane + 32 * k];
#pragma unroll
        for (uint32_t k = 0; k < 4; ++k) z[k] = projectionZ[base + lane + 32 * k];
#pragma unroll
        for (uint32_t k = 0; k < 4; ++k) g[k] = gain[lane + 32 * k];
        float sum = 0.0f;
#pragma unroll
        for (uint32_t k = 0; k < 4; ++k) sum = sycl::fma(r[k], r[k], sum);
#pragma unroll
        for (uint32_t step = 16; step > 0; step >>= 1) sum += sycl::permute_group_by_xor(sg, sum, step);
        sum = sycl::group_broadcast(sg, sum, 0);
        const float normalization = vrsqrt(vdiv(sum, float(geo.valueWidth)) + geo.epsilon);
#pragma unroll
        for (uint32_t k = 0; k < 4; ++k) output[base + lane + 32 * k] = gated(r[k], z[k], g[k], normalization, geo.sigmoidGate);
    });
}

// The norm and the rotation in one launch: a thread holds one head (128 values: lane bits 0-4 of the 512-point block, its four
// registers bits 5-6), the four threads of a group the block (bits 7-8). The butterfly stages run 1, 2, ..., 256 as prepare_h512
// runs them (the same bits): 1-16 by lane exchange, 32 and 64 between the thread's registers, 128 and 256 between the threads
// through shared memory, with one barrier.
namespace {
// LINKED (native/pass/linked.h): every group may wait for the launches in front of it (as r4d_gdp.hip:1437, the wait first) and
// signals. Behind the wait, past the L1 invalidate: binding 0 (the recurrence's outputs) and 1 (the input projection z); the
// gains and signs are constants and are read there too. A group whose wait gave up writes nothing.
template<bool LINKED>
void gdn_output_rotate_launch(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const auto geo = d.constants<NormGeometry>();
    const float* recurrent = d.binding<const float>(0);
    const float* projectionZ = d.binding<const float>(1);
    const float* gain = d.binding<const float>(2);
    float* output = d.binding<float>(3);
    const std::uint8_t* signs = d.binding<const std::uint8_t>(4);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> block(512, h);
        shifter_sycl::chain::linked_items<LINKED>(h, d.link, shifter_sycl::range(d.groups, 128), [=](const sycl::nd_item<3>& it) {      // nothing ahead of the wait
            const shifter_sycl::Ids id(it);
            const auto sg = it.get_sub_group();
            const uint32_t lane = id.index % 32, t = id.index / 32;
            const uint32_t head = id.gx * 4 + t;
            const uint32_t base = (id.gy * geo.valueHeads + head) * geo.valueWidth;
            float r[4], z[4], g[4];
#pragma unroll
            for (uint32_t k = 0; k < 4; ++k) r[k] = recurrent[base + lane + 32 * k];
#pragma unroll
            for (uint32_t k = 0; k < 4; ++k) z[k] = projectionZ[base + lane + 32 * k];
#pragma unroll
            for (uint32_t k = 0; k < 4; ++k) g[k] = gain[lane + 32 * k];
            float sum = 0.0f;
#pragma unroll
            for (uint32_t k = 0; k < 4; ++k) sum = sycl::fma(r[k], r[k], sum);
#pragma unroll
            for (uint32_t step = 16; step > 0; step >>= 1) sum += sycl::permute_group_by_xor(sg, sum, step);
            sum = sycl::group_broadcast(sg, sum, 0);
            const float normalization = vrsqrt(vdiv(sum, float(geo.valueWidth)) + geo.epsilon);
            float v[4];
#pragma unroll
            for (uint32_t k = 0; k < 4; ++k) {
                const float value = gated(r[k], z[k], g[k], normalization, geo.sigmoidGate);
                const uint32_t sign = signs[head * geo.valueWidth + lane + 32 * k];   // every token of a row has the same signs
                v[k] = sign == 255 ? -value : value;
            }
#pragma unroll
            for (uint32_t dd = 1; dd < 32; dd <<= 1)
#pragma unroll
                for (uint32_t k = 0; k < 4; ++k) {
                    const float partner = sycl::permute_group_by_xor(sg, v[k], dd);
                    v[k] = (lane & dd) ? partner - v[k] : v[k] + partner;
                }
            {   // dd = 32 between registers 0/1 and 2/3, dd = 64 between 0/2 and 1/3
                const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
                v[0] = a0 + a2;
                v[1] = a1 + a3;
                v[2] = a0 - a2;
                v[3] = a1 - a3;
            }
#pragma unroll
            for (uint32_t k = 0; k < 4; ++k) block[t * 128 + lane + 32 * k] = v[k];
            sycl::group_barrier(it.get_group());
#pragma unroll
            for (uint32_t k = 0; k < 4; ++k) {
                const float h0 = block[lane + 32 * k], h1 = block[128 + lane + 32 * k];
                const float h2 = block[256 + lane + 32 * k], h3 = block[384 + lane + 32 * k];
                const float a = (t & 1) ? h0 - h1 : h0 + h1;   // dd = 128
                const float b = (t & 1) ? h2 - h3 : h2 + h3;
                const float u = (t & 2) ? a - b : a + b;       // dd = 256
                output[base + lane + 32 * k] = round_bf16(u * 0.04419417382415922f);
            }
        });
    });
}
}  // namespace

SHIFTER_SYCL_KERNEL(gdn_output_rotate) {
    if (d.link && d.link->counted() && !d.indirect) gdn_output_rotate_launch<true>(queue, d);
    else gdn_output_rotate_launch<false>(queue, d);
}
static const shifter_sycl::RegisterLinkUse gdn_output_rotate_link{"gdn_output_rotate", [](const shifter_sycl::Dispatch& d) {
    if (d.indirect) return shifter_sycl::LinkUse{};
    const std::uint32_t groups = d.groups.x * d.groups.y * d.groups.z;      // 128 work-items in sub-groups of 32
    return shifter_sycl::LinkUse{groups, true, 0, 4, 512 * 4 + 64, 128, groups};     // local memory: the block and the wait's words
}};

// access declarations (kernel.h)
static const shifter_sycl::RegisterAccess gdn_output_rotate_access{"gdn_output_rotate", &gdn::access::output<true>};
static const shifter_sycl::RegisterAccess gdn_output_fast_access{"gdn_output_fast", &gdn::access::output<false>};
