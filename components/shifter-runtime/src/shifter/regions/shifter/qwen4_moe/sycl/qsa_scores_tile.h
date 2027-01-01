// The scores of 32 index blocks for a tile of rows, shared by the kernels that store them and those that list the best. The order of the
// dot products (ascending 16-column steps of one DPAS chain a head) is that of the joint-matrix kernel, so all agree bit for bit.
#pragma once

#include <sycl/ext/intel/esimd.hpp>

#include <cstdint>
#include <functional>

namespace shifter_native::models::qwen4_moe::sycl_backend::qsa_tile {

namespace es = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using es::simd;
using BF = sycl::ext::oneapi::bfloat16;

constexpr int kTokenTile = 16, kBlockTile = 32, kGroup = 16, kThreadsPerVector = 4, kIndexWidth = 128;

struct Surfaces {
    const std::uint16_t *rotated, *pooled;
    unsigned a_width, a_height, b_width, b_height;       // of the 2D loads, less one
};

// total[m][n]: rows row0 + 8 m ..., blocks block0 + 16 n ... The pooled keys are transposed on the way in, the VNNI layout of the B operand.
// A slice of them is read once for all heads: the reads, not the matrix unit, limit these kernels. Rows is 16, or 1 with 16 scores a tile.
constexpr int kHeads = 4;
template<int Rows, int Repeat = (Rows < 8 ? Rows : 8), int Tiles = Rows / Repeat>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void score_tile(const Surfaces& s, int row0, int block0,
                                                                         simd<float, 16 * Repeat> (&total)[Tiles][2]) {
    simd<float, 16 * Repeat> acc[kHeads][Tiles][2];
    #pragma unroll
    for (int head = 0; head < kHeads; ++head)
        #pragma unroll
        for (int m = 0; m < Tiles; ++m)
            #pragma unroll
            for (int n = 0; n < 2; ++n) acc[head][m][n] = 0.0f;
    #pragma unroll
    for (int step = 0; step < kIndexWidth / 16; ++step) {
        simd<std::uint32_t, 128> b[2];
        #pragma unroll
        for (int n = 0; n < 2; ++n)      // 16 blocks x 16 columns, transposed to [column pair][block][2]
            b[n] = es::load_2d<std::uint32_t, 8, 16, 1, true, false>(reinterpret_cast<const std::uint32_t*>(s.pooled), s.b_width, s.b_height,
                                                                    s.b_width, 8 * step, block0 + 16 * n);
        #pragma unroll
        for (int head = 0; head < kHeads; ++head) {
            simd<std::uint16_t, Rows * 16> a = es::load_2d<std::uint16_t, 16, Rows, 1>(
                s.rotated, s.a_width, s.a_height, s.a_width, head * kIndexWidth + 16 * step, row0);
            #pragma unroll
            for (int m = 0; m < Tiles; ++m) {
                simd<std::uint16_t, 16 * Repeat> tile = a.template select<16 * Repeat, 1>(16 * Repeat * m).read();
                #pragma unroll
                for (int n = 0; n < 2; ++n)
                    acc[head][m][n] = xmx::dpas<8, Repeat, float, float, BF, BF>(acc[head][m][n], b[n].template bit_cast_view<BF>().read(),
                                                                                tile.template bit_cast_view<BF>().read());
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < Tiles; ++m)
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            total[m][n] = 0.0f;
            #pragma unroll
            for (int head = 0; head < kHeads; ++head) {
                simd<float, 16 * Repeat> positive = acc[head][m][n];
                positive.merge(simd<float, 16 * Repeat>(0.0f), positive < 0.0f);     // max(x, 0)
                total[m][n] += positive;
            }
        }
}

SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void score_row(const Surfaces& s, int row, int block0, simd<float, 16> (&total)[2]) {
    simd<float, 16> tile[1][2];
    score_tile<1>(s, row, block0, tile);
    total[0] = tile[0][0];
    total[1] = tile[0][1];
}

}  // namespace shifter_native::models::qwen4_moe::sycl_backend::qsa_tile
