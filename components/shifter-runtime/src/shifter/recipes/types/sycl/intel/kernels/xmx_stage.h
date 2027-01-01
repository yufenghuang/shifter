#pragma once
// Cooperative-matrix fragments of the Xe2 XMX ports (16-lane subgroups, 8x16 A x 16x16 B -> 8x16 fp32 C), built the one way
// IGC handles reliably (the native prefill's pattern): each subgroup writes its A tile (row major) and B tile (Intel packed,
// k pairs interleaved) into its own slice of shared memory and loads them with joint_matrix_load. Element access to A / B
// fragments (get_wi_data, joint_matrix_apply with coordinates) crashes or hangs IGC on the B70, so the ports never use it.
//
// The original kernels build the same matrices in registers (lane = column of A's 16 k / row n of B; element = row m of A /
// k of B). Only where the values come from differs: the matrices, the DPAS sequence and the k order are the original's, so
// results stay bit-identical.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

#include <cstdint>

namespace xmx {

namespace jm = sycl::ext::oneapi::experimental::matrix;
using half = sycl::half;
using A = jm::joint_matrix<sycl::sub_group, half, jm::use::a, 8, 16, jm::layout::row_major>;
using B = jm::joint_matrix<sycl::sub_group, half, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
using C = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

// fp32 -> fp16 as the original's half(x) on the graphics driver: round to nearest even, fp16 subnormals flushed to signed
// zero (measured: without the flush the XMX kernels differ wherever an operand falls below 2^-14).
inline half to_half(float x) {
    const half h(x);
    return sycl::fabs(float(h)) < 6.103515625e-05f ? half(sycl::copysign(0.0f, x)) : h;
}

// Shared-memory halves per subgroup: A (8 x 16) then B (16 x 16).
constexpr std::uint32_t STAGE = 8 * 16 + 16 * 16;

using LocalHalf = sycl::multi_ptr<half, sycl::access::address_space::local_space, sycl::access::decorated::no>;

// One subgroup's tiles. a(m) is A[m][lane] (lane = k column), b(k) is B[k][lane] (lane = n column).
struct Stage {
    LocalHalf base;
    std::uint32_t lane;
    half& a(std::uint32_t m) const { return base[m * 16 + lane]; }
    half& b(std::uint32_t k) const { return base[128 + (k / 2) * 32 + lane * 2 + (k & 1)]; }
};

// The slice of subgroup `sg` in `lds` (STAGE halves per subgroup of the work-group).
inline Stage stage(const sycl::local_accessor<half, 1>& lds, const sycl::sub_group& sg) {
    return {lds.template get_multi_ptr<sycl::access::decorated::no>() + sg.get_group_linear_id() * STAGE,
            std::uint32_t(sg.get_local_linear_id())};
}

// Loads the written tiles into fragments; the tiles may be written again after it returns.
inline void load(const sycl::sub_group& sg, A& a, B& b, const Stage& s) {
    sycl::group_barrier(sg);
    jm::joint_matrix_load(sg, a, s.base, 16);
    jm::joint_matrix_load(sg, b, s.base + 128, 32);
    sycl::group_barrier(sg);
}

// Stores C row major (element [m][n] at m * stride + n).
template<class Ptr>
inline void store(const sycl::sub_group& sg, C& c, Ptr p, std::uint32_t stride) {
    jm::joint_matrix_store(sg, c, p, stride, jm::layout::row_major);
}

}  // namespace xmx
