// multi-token dense GEMMs of the decode/prefill:
//   project_dense_a8_gemm_m8_direct  dense_a8_gemm (GEMM_MAT_ROWS=8 BM=64 BN=128 WARPS 4x4 DIRECT_M8)
//   pack_dense_k_sg16, mul_dense_k_sg16, mul_dense_k_sg16_ap  dense_a8_gemm16 (GEMM_APACK 0 / 1)
//   pack_f16_b8/_b16, mul_f16_k_b8/_b16  dense_f16_gemm16 (F16_WMODE / ACTROUND / OUTROUND)
//   probeDenseM8, probeMoeM8  (fragment layout probes; here they check the joint_matrix layout the kernels rely on)
// Cooperative matrices become sycl joint_matrix on 16-lane subgroups with the same DPAS shapes (int8 8x16x32 with int32
// accumulation, fp16 8x16x16 with fp32 accumulation) and the same K order, so the sums are the same: INT8 sums are exact
// in any order, and every fp16 K step is the same DPAS on the same fragments. The kernel names came with the first build.
#include "hcdense_common.h"
#include "shifter/kernels/sycl/linear/pquant/sq_codes.h"

#include <sycl/ext/oneapi/matrix/matrix.hpp>

using namespace hcd;
namespace jm = sycl::ext::oneapi::experimental::matrix;

namespace {

struct Projection {
    u32 columns, rows, rowOffset, bits, rowStride, blockStride, scaleStride, usesSigns, tokens, mappedRows, outputStride,
        outputOffset;
};

using sg_t = sycl::sub_group;
using CmA8 = jm::joint_matrix<sg_t, std::int8_t, jm::use::a, 8, 32, jm::layout::row_major>;
using CmB8 = jm::joint_matrix<sg_t, std::int8_t, jm::use::b, 32, 16, jm::layout::col_major>;
using CmC8 = jm::joint_matrix<sg_t, std::int32_t, jm::use::accumulator, 8, 16>;
using CmAh = jm::joint_matrix<sg_t, sycl::half, jm::use::a, 8, 16, jm::layout::row_major>;
using CmBh = jm::joint_matrix<sg_t, sycl::half, jm::use::b, 16, 16, jm::layout::col_major>;
using CmCf = jm::joint_matrix<sg_t, float, jm::use::accumulator, 8, 16>;

template<class T> inline auto gptr(const T* p) {
    return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(const_cast<T*>(p));
}
template<class T> inline auto lptr(T* p) {
    return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(p);
}

// The 8 elements of a work item's 8x16 accumulator (Xe2, 16 lanes): element e = row e, column = lane.
template<class T, class M> inline void elements(const sg_t& sg, M& m, T (&out)[8]) {
    int e = 0;
    jm::joint_matrix_apply(sg, m, [&](T& x) { out[e++] = x; });
}

inline float bf16_to_float(u32 bits) { return asf(bits << 16); }

inline u32 physical_row(const Projection& a, const u32* rowMap, u32 row) {
    return a.mappedRows == 1 ? rowMap[row] : a.rowOffset + row;
}

constexpr u32 metadataWords = 66;

}  // namespace

// ================================================================================================================
// project_dense_a8_gemm_m8_direct: BM = 64 tokens, BN = 128 rows, 512 threads, BK = 64, PITCH 4 (uint4), shared-memory
// staged operands (ping-pong, register prefetch issued after the matrix instructions). The 16 32-lane warps (4 x 4, each
// 2 token tiles x 2 row tiles) become 16-lane subgroups over the same tiles, the same INT8 sums and the same epilogue
// arithmetic per (token, row), in one of two layouts (the result is identical):
//   - 32 subgroups (4 x 8, each 2 token tiles x 1 row tile, 512 threads) when the grid is small (decode widths, narrow
//     projections): more threads per tile hide the K loop's latency;
//   - 16 subgroups (4 x 4, each 2 x 2 tiles, 256 threads) from 128 workgroups up (the 1,024-token prefill): one fragment
//     load per DPAS as in a 32-lane warp, against 1.5 in the 2 x 1 layout (that layout ran 1.3-1.8x the original's time).
// ================================================================================================================
namespace {
template<u32 THREADS, u32 WARPS_N>
void dense_a8_gemm_m8(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    constexpr u32 BM = 64, BN = 128, BK = 64, CPR = BK / 16, PITCH = CPR, STAGE_ROWS = BM + BN;
    constexpr u32 WARPS_M = 4, MT = BM / WARPS_M / 8, NT = BN / WARPS_N / 16, STEPS = BK / 32;
    constexpr u32 XCH = (BM * CPR + THREADS - 1) / THREADS, WCH = (BN * CPR + THREADS - 1) / THREADS, GROUP_M = 8;
    const auto args = d.constants<Projection>();
    const sycl::uint4* weightVectors = d.binding<const sycl::uint4>(0);
    const u32* scaleWords = d.binding<const u32>(1);
    float* directOutput = d.binding<float>(5);
    const sycl::uint4* codeVectors = d.binding<const sycl::uint4>(6);
    const float* metadata = d.binding<const float>(7);
    const u32* rowMap = d.binding<const u32>(8);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::uint4, 1> tiles(2 * STAGE_ROWS * PITCH, h);
        sycl::local_accessor<float, 1> rowScaleTile(BN, h);
        sycl::local_accessor<u32, 1> rowPhysicalTile(BN, h);
        sycl::local_accessor<float, 1> tokenScaleTile(BM, h);
        sycl::local_accessor<u32, 1> tokenCountTile(BM, h);
        h.parallel_for(shifter_sycl::range(d.groups, THREADS), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
            const shifter_sycl::Ids id(it);
            const auto sg = it.get_sub_group();
            const u32 thread = id.index;
            const u32 tilesN = (args.rows + BN - 1) / BN;
            const u32 tilesM = (args.tokens + BM - 1) / BM;
            const u32 inGroup = GROUP_M * tilesN;
            const u32 firstM = (id.gx / inGroup) * GROUP_M;
            const u32 sizeM = sycl::min(tilesM - firstM, GROUP_M);
            const u32 local = id.gx % inGroup;
            const u32 t0 = (firstM + local % sizeM) * BM;
            const u32 r0 = (local / sizeM) * BN;
            const u32 lane = thread % 16;
            const u32 warp = thread / 16;
            const u32 warpM = warp / WARPS_N, warpN = warp % WARPS_N;
            const u32 kChunks = args.columns / 16;
            const u32 kTiles = args.columns / BK;

            for (u32 i = thread; i < BN; i += THREADS) {
                const u32 row = sycl::min(r0 + i, args.rows - 1);
                const u32 physical = physical_row(args, rowMap, row);
                rowPhysicalTile[i] = physical;
                rowScaleTile[i] = bf16_to_float((scaleWords[physical / 2] >> ((physical & 1u) * 16)) & 0xffffu);
            }
            for (u32 i = thread; i < BM; i += THREADS) {
                const u32 token = sycl::min(t0 + i, args.tokens - 1);
                tokenScaleTile[i] = metadata[token * metadataWords];
                tokenCountTile[i] = asu(metadata[token * metadataWords + 1]);
            }
            u32 xBase[XCH], xDest[XCH], wBase[WCH], wDest[WCH];
#pragma unroll
            for (u32 i = 0; i < XCH; ++i) {
                const u32 c = thread + THREADS * i, row = c / CPR, part = c % CPR;
                const u32 token = sycl::min(t0 + row, args.tokens - 1);
                xBase[i] = token * kChunks + part;
                xDest[i] = row * PITCH + part;
            }
#pragma unroll
            for (u32 i = 0; i < WCH; ++i) {
                const u32 c = thread + THREADS * i, row = c / CPR, part = c % CPR;
                const u32 physical = physical_row(args, rowMap, sycl::min(r0 + row, args.rows - 1));
                wBase[i] = physical * kChunks + part;
                wDest[i] = (BM + row) * PITCH + part;
            }
            CmC8 acc[MT * NT];
#pragma unroll
            for (u32 i = 0; i < MT * NT; ++i) jm::joint_matrix_fill(sg, acc[i], 0);
            sycl::uint4 xr[XCH], wr[WCH];
#pragma unroll
            for (u32 i = 0; i < XCH; ++i) xr[i] = codeVectors[xBase[i]];
#pragma unroll
            for (u32 i = 0; i < WCH; ++i) wr[i] = weightVectors[wBase[i]];
#pragma unroll
            for (u32 i = 0; i < XCH; ++i)
                if (thread + THREADS * i < BM * CPR) tiles[xDest[i]] = xr[i];
#pragma unroll
            for (u32 i = 0; i < WCH; ++i) tiles[wDest[i]] = wr[i];
            sycl::group_barrier(it.get_group());
            std::int8_t* tileBytes = reinterpret_cast<std::int8_t*>(&tiles[0]);
            for (u32 kt = 0; kt < kTiles; ++kt) {
                const u32 stage = (kt & 1u) * (STAGE_ROWS * PITCH);
                const bool more = kt + 1 < kTiles;
#pragma unroll
                for (u32 step = 0; step < STEPS; ++step) {
                    CmA8 a[MT];
#pragma unroll
                    for (u32 i = 0; i < MT; ++i)
                        jm::joint_matrix_load(sg, a[i], lptr(tileBytes + (stage + (warpM * MT + i) * 8 * PITCH + step * 2) * 16),
                                              PITCH * 16);
#pragma unroll
                    for (u32 j = 0; j < NT; ++j) {
                        CmB8 b;
                        jm::joint_matrix_load(sg, b, lptr(tileBytes + (stage + (BM + warpN * NT * 16 + j * 16) * PITCH + step * 2) * 16),
                                              PITCH * 16);
#pragma unroll
                        for (u32 i = 0; i < MT; ++i) jm::joint_matrix_mad(sg, acc[i * NT + j], a[i], b, acc[i * NT + j]);
                    }
                }
                if (more) {
#pragma unroll
                    for (u32 i = 0; i < XCH; ++i) xr[i] = codeVectors[xBase[i] + (kt + 1) * CPR];
#pragma unroll
                    for (u32 i = 0; i < WCH; ++i) wr[i] = weightVectors[wBase[i] + (kt + 1) * CPR];
                    const u32 next = ((kt + 1) & 1u) * (STAGE_ROWS * PITCH);
#pragma unroll
                    for (u32 i = 0; i < XCH; ++i)
                        if (thread + THREADS * i < BM * CPR) tiles[next + xDest[i]] = xr[i];
#pragma unroll
                    for (u32 i = 0; i < WCH; ++i) tiles[next + wDest[i]] = wr[i];
                }
                sycl::group_barrier(it.get_group());
            }
            const u32 outStride = args.outputStride == 0 ? args.rows : args.outputStride;
            const u32* weightWords = reinterpret_cast<const u32*>(weightVectors);
            std::int32_t cv[MT * NT][8];
#pragma unroll
            for (u32 i = 0; i < MT * NT; ++i) elements(sg, acc[i], cv[i]);
#pragma unroll
            for (u32 i = 0; i < MT; ++i) {
#pragma unroll
                for (u32 e = 0; e < 8; ++e) {
                    const u32 m = (warpM * MT + i) * 8 + e;
                    const u32 token = t0 + m;
                    if (token >= args.tokens) continue;
                    float v[NT];
#pragma unroll
                    for (u32 j = 0; j < NT; ++j) v[j] = float(cv[i * NT + j][e]) * tokenScaleTile[m];
                    const u32 meta = token * metadataWords + 2;
                    for (u32 k = 0; k < tokenCountTile[m]; ++k) {
                        const u32 column = asu(metadata[meta + k * 2]);
                        const float outlier = metadata[meta + k * 2 + 1];
#pragma unroll
                        for (u32 j = 0; j < NT; ++j) {
                            const u32 n = (warpN * NT + j) * 16 + lane;
                            const u32 at = rowPhysicalTile[n] * args.columns + column;
                            const u32 bits = weightWords[at / 4];
                            const i32 weight = i32(bits << (24 - (column % 4) * 8)) >> 24;
                            v[j] = sycl::fma(outlier, float(weight), v[j]);
                        }
                    }
#pragma unroll
                    for (u32 j = 0; j < NT; ++j) {
                        const u32 n = (warpN * NT + j) * 16 + lane;
                        if (r0 + n < args.rows) directOutput[token * outStride + args.outputOffset + r0 + n] = v[j] * rowScaleTile[n];
                    }
                }
            }
        });
    });
}
}  // namespace
SHIFTER_SYCL_KERNEL(project_dense_a8_gemm_m8_direct) {
    if (std::uint64_t(d.groups.x) * d.groups.y * d.groups.z >= 128) dense_a8_gemm_m8<256, 4>(queue, d);
    else dense_a8_gemm_m8<512, 8>(queue, d);
}

// ================================================================================================================
// dense_a8_gemm16: pack_dense_k (32 threads) and mul_dense_k (256 threads = 4 x 4 16-lane subgroups, MA 4 x MB 2,
// 128 x 128 tiles, fragments straight from device memory).
// ================================================================================================================
SHIFTER_SYCL_KERNEL(pack_dense_k_sg16) {
    const auto args = d.constants<Projection>();
    const u32* weightWords = d.binding<const u32>(0);
    std::byte* panel = d.binding<std::byte>(2);
    const u32* rowMap = d.binding<const u32>(8);
    queue.parallel_for(shifter_sycl::range(d.groups, 32), [=](sycl::nd_item<3> it) {
        const shifter_sycl::Ids id(it);
        const u32 lane = id.index;
        const u32 row = id.gx * 32 + lane;
        const u32 source = physical_row(args, rowMap, row) * (args.columns / 4) + id.gy * 8;
        const u32 tile = (row / 16) * (args.columns / 32) + id.gy;
        const u32 target = tile * 512 + (row % 16) * 32;
        const sycl::uint4 lo(weightWords[source], weightWords[source + 1], weightWords[source + 2], weightWords[source + 3]);
        const sycl::uint4 hi(weightWords[source + 4], weightWords[source + 5], weightWords[source + 6], weightWords[source + 7]);
        *reinterpret_cast<sycl::uint4*>(panel + target) = lo;
        *reinterpret_cast<sycl::uint4*>(panel + target + 16) = hi;
    });
}

template<bool APACK>
static void mul_dense_k_sg16(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    constexpr u32 MA = 4, MB = 2, WARPS_M = 4, WARPS_N = 4, GROUP_M = 8, BM = WARPS_M * MA * 8, BN = WARPS_N * MB * 16;
    const auto args = d.constants<Projection>();
    const u32* weightWords = d.binding<const u32>(0);
    const u32* scaleWords = d.binding<const u32>(1);
    const std::int8_t* panelBytes = d.binding<const std::int8_t>(2);
    float* directOutput = d.binding<float>(5);
    const std::int8_t* codeBytes = d.binding<const std::int8_t>(6);
    const float* metadata = d.binding<const float>(7);
    const u32* rowMap = d.binding<const u32>(8);
    queue.parallel_for(shifter_sycl::range(d.groups, 16 * WARPS_M * WARPS_N), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
        const shifter_sycl::Ids id(it);
        const auto sg = it.get_sub_group();
        const u32 thread = id.index;
        const u32 tilesN = (args.rows + BN - 1) / BN;
        const u32 tilesM = (args.tokens + BM - 1) / BM;
        const u32 inGroup = GROUP_M * tilesN;
        const u32 firstM = (id.gx / inGroup) * GROUP_M;
        const u32 sizeM = sycl::min(tilesM - firstM, GROUP_M);
        const u32 local = id.gx % inGroup;
        const u32 t0 = (firstM + local % sizeM) * BM;
        const u32 r0 = (local / sizeM) * BN;
        const u32 lane = thread % 16, warp = thread / 16;
        const u32 warpM = warp / WARPS_N, warpN = warp % WARPS_N;
        const u32 kSteps = args.columns / 32;
        const u32 groups = (args.tokens + 7) / 8;
        u32 tokenBase[MA], aOffset[MA];
#pragma unroll
        for (u32 i = 0; i < MA; ++i) {
            const u32 group8 = t0 / 8 + warpM * MA + i;
            tokenBase[i] = group8 * 8;
            aOffset[i] = APACK ? sycl::min(group8, groups - 1) * kSteps * 256 : sycl::min(group8, groups - 1) * 8 * args.columns;
        }
        u32 bOffset[MB];
#pragma unroll
        for (u32 j = 0; j < MB; ++j) bOffset[j] = ((r0 / 16) + warpN * MB + j) * kSteps * 512;
        CmC8 acc[MA * MB];
#pragma unroll
        for (u32 i = 0; i < MA * MB; ++i) jm::joint_matrix_fill(sg, acc[i], 0);
        for (u32 k = 0; k < kSteps; ++k) {
            CmA8 a[MA];
#pragma unroll
            for (u32 i = 0; i < MA; ++i) {
                if constexpr (APACK) jm::joint_matrix_load(sg, a[i], gptr(codeBytes + aOffset[i] + k * 256), 32);
                else jm::joint_matrix_load(sg, a[i], gptr(codeBytes + aOffset[i] + k * 32), args.columns);
            }
#pragma unroll
            for (u32 j = 0; j < MB; ++j) {
                CmB8 b;
                jm::joint_matrix_load(sg, b, gptr(panelBytes + bOffset[j] + k * 512), 32);
#pragma unroll
                for (u32 i = 0; i < MA; ++i) jm::joint_matrix_mad(sg, acc[i * MB + j], a[i], b, acc[i * MB + j]);
            }
        }
        u32 physical[MB];
        float rowScale[MB];
#pragma unroll
        for (u32 j = 0; j < MB; ++j) {
            const u32 n = r0 + (warpN * MB + j) * 16 + lane;
            physical[j] = physical_row(args, rowMap, sycl::min(n, args.rows - 1));
            rowScale[j] = bf16_to_float((scaleWords[physical[j] / 2] >> ((physical[j] & 1u) * 16)) & 0xffffu);
        }
        const u32 outStride = args.outputStride == 0 ? args.rows : args.outputStride;
        u32 withOutliers = 0;
        std::int32_t cv[MA * MB][8];
#pragma unroll
        for (u32 i = 0; i < MA * MB; ++i) elements(sg, acc[i], cv[i]);
#pragma unroll
        for (u32 i = 0; i < MA; ++i) {
#pragma unroll
            for (u32 e = 0; e < 8; ++e) {
                const u32 token = tokenBase[i] + e;
                if (token >= args.tokens) continue;
                const u32 meta = token * metadataWords;
                const float tokenScale = metadata[meta];
                const bool plain = asu(metadata[meta + 1]) == 0;
#pragma unroll
                for (u32 j = 0; j < MB; ++j) {
                    const u32 n = r0 + (warpN * MB + j) * 16 + lane;
                    const float v = float(cv[i * MB + j][e]) * tokenScale;
                    if (n < args.rows) directOutput[token * outStride + args.outputOffset + n] = plain ? v * rowScale[j] : v;
                }
                if (!plain) withOutliers |= 1u << (i * 8 + e);
            }
        }
        while (withOutliers != 0) {
            const u32 slot = u32(sycl::ctz(withOutliers));
            withOutliers &= withOutliers - 1;
            const u32 token = t0 + warpM * MA * 8 + slot;
            const u32 meta = token * metadataWords;
            const u32 count = asu(metadata[meta + 1]);
            float v[MB];
#pragma unroll
            for (u32 j = 0; j < MB; ++j) {
                const u32 n = r0 + (warpN * MB + j) * 16 + lane;
                v[j] = directOutput[token * outStride + args.outputOffset + sycl::min(n, args.rows - 1)];
            }
            for (u32 k = 0; k < count; ++k) {
                const u32 column = asu(metadata[meta + 2 + k * 2]);
                const float outlier = metadata[meta + 3 + k * 2];
#pragma unroll
                for (u32 j = 0; j < MB; ++j) {
                    const u32 bits = weightWords[(physical[j] * args.columns + column) / 4];
                    const i32 weight = i32(bits << (24 - (column % 4) * 8)) >> 24;
                    v[j] = sycl::fma(outlier, float(weight), v[j]);
                }
            }
#pragma unroll
            for (u32 j = 0; j < MB; ++j) {
                const u32 n = r0 + (warpN * MB + j) * 16 + lane;
                if (n < args.rows) directOutput[token * outStride + args.outputOffset + n] = v[j] * rowScale[j];
            }
        }
    });
}
SHIFTER_SYCL_KERNEL(mul_dense_k_sg16) { mul_dense_k_sg16<false>(queue, d); }
SHIFTER_SYCL_KERNEL(mul_dense_k_sg16_ap) { mul_dense_k_sg16<true>(queue, d); }

// ================================================================================================================
// dense_f16_gemm16: pack_f16 (256 threads) and mul_f16_k (256 threads, MA 4 x MB 2, 128 x 128 tiles, K chunks of
// 32 halves staged through double-buffered shared memory, PITCH 4 uint4).
// ================================================================================================================
namespace {
inline u32 half_bits(float x) { return u32(sycl::bit_cast<std::uint16_t>(sycl::half(x))); }
inline u32 pack_halves(float a, float b) { return half_bits(a) | (half_bits(b) << 16); }

inline u32 low_bits(const std::byte* data, u32 address, u32 bits) {
    const u32 bit = address % 32;
    u32 word = load32(data, address / 32 * 4) >> bit;
    if (bit + bits > 32) word |= load32(data, address / 32 * 4 + 4) << (32 - bit);
    return word & ((1u << bits) - 1);
}

template<int WMODE, bool ACTROUND>
void pack_f16(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    constexpr u32 BM = 128, BN = 128;
    const auto args = d.constants<Projection>();
    const std::byte* weights = d.binding<const std::byte>(0);
    std::byte* packedWeights = d.binding<std::byte>(2);
    const sycl::float4* source4 = d.binding<const sycl::float4>(3);
    const sycl::float4* prepared4 = d.binding<const sycl::float4>(4);
    std::byte* packedActs = d.binding<std::byte>(6);
    const u32* rowMap = d.binding<const u32>(8);
    queue.parallel_for(shifter_sycl::range(d.groups, 256), [=](sycl::nd_item<3> it) {
        const shifter_sycl::Ids id(it);
        auto act = [](float x) { return ACTROUND ? round_bf16(x) : x; };
        const u32 pieces = args.columns / 8;
        const u32 index = id.gx * 256 + id.index;
        const u32 row = index / pieces;
        const u32 k = (index % pieces) * 8;
        if (id.gy == 0) {
            if (row >= ((args.tokens + BM - 1) / BM) * BM) return;
            const u32 at = (sycl::min(row, args.tokens - 1) * args.columns + k) / 4;
            sycl::float4 lo, hi;
            if (args.usesSigns != 0) { lo = prepared4[at]; hi = prepared4[at + 1]; }
            else { lo = source4[at]; hi = source4[at + 1]; }
            const sycl::uint4 packed(pack_halves(act(lo.x()), act(lo.y())), pack_halves(act(lo.z()), act(lo.w())),
                                     pack_halves(act(hi.x()), act(hi.y())), pack_halves(act(hi.z()), act(hi.w())));
            *reinterpret_cast<sycl::uint4*>(packedActs + std::size_t(row * args.columns + k) * 2) = packed;
        } else {
            if (row >= ((args.rows + BN - 1) / BN) * BN) return;
            const u32 physical = physical_row(args, rowMap, sycl::min(row, args.rows - 1));
            sycl::uint4 packed;
            if constexpr (WMODE == 2) {                 // SQ9: eight signed nine-bit fields from byte 9 * (k / 8) on
                const u32 at = k / 8 * 9, shift = (at & 3u) * 8u;
                const u32* w = reinterpret_cast<const u32*>(weights + physical * args.rowStride + (at & ~3u));
                const u32 a = w[0], b = w[1], c = w[2];        // 72 bits after at most 24: within three dwords
                const u32 lo = shift ? (a >> shift) | (b << (32 - shift)) : a, mid = shift ? (b >> shift) | (c << (32 - shift)) : b, hi = c >> shift;
                const auto value = [&](u32 j) {
                    const u32 bit = 9 * j, e = bit >> 5, s = bit & 31u, x = e == 0 ? lo : e == 1 ? mid : hi, y = e == 0 ? mid : hi;
                    return float(i32((s ? (x >> s) | (y << (32 - s)) : x) << 23) >> 23);
                };
                packed = sycl::uint4(pack_halves(value(0), value(1)), pack_halves(value(2), value(3)),
                                     pack_halves(value(4), value(5)), pack_halves(value(6), value(7)));
            } else if constexpr (WMODE == 1) {
                const sycl::uint4 w = *reinterpret_cast<const sycl::uint4*>(weights + physical * args.rowStride + k * 2);
                packed = sycl::uint4(pack_halves(asf(w.x() << 16), asf(w.x() & 0xffff0000u)),
                                     pack_halves(asf(w.y() << 16), asf(w.y() & 0xffff0000u)),
                                     pack_halves(asf(w.z() << 16), asf(w.z() & 0xffff0000u)),
                                     pack_halves(asf(w.w() << 16), asf(w.w() & 0xffff0000u)));
            } else {
                const sycl::uint2 w = *reinterpret_cast<const sycl::uint2*>(weights + physical * args.rowStride + k);
                packed = sycl::uint4(pack_halves(float(i32(w.x() << 24) >> 24), float(i32(w.x() << 16) >> 24)),
                                     pack_halves(float(i32(w.x() << 8) >> 24), float(i32(w.x()) >> 24)),
                                     pack_halves(float(i32(w.y() << 24) >> 24), float(i32(w.y() << 16) >> 24)),
                                     pack_halves(float(i32(w.y() << 8) >> 24), float(i32(w.y()) >> 24)));
            }
            *reinterpret_cast<sycl::uint4*>(packedWeights + std::size_t(row * args.columns + k) * 2) = packed;
        }
    });
}

template<int WMODE, bool OUTROUND>
void mul_f16_k(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    constexpr u32 MA = 4, MB = 2, WARPS_M = 4, WARPS_N = 4, GROUP_M = 16, KC = 32, PAD = 0;
    constexpr u32 BM = WARPS_M * MA * 8, BN = WARPS_N * MB * 16;
    constexpr u32 PIECES = KC / 8, PITCH = PIECES + PAD, THREADS = 32 * WARPS_M * WARPS_N / 2;
    constexpr u32 ROWS_PER_PASS = THREADS / PIECES, PASSES_A = BM / ROWS_PER_PASS, PASSES_B = BN / ROWS_PER_PASS;
    constexpr u32 STEPS = KC / 16;
    const auto args = d.constants<Projection>();
    const std::byte* scales = d.binding<const std::byte>(1);
    const std::byte* packedWeights = d.binding<const std::byte>(2);
    float* result = d.binding<float>(5);
    const std::byte* packedActs = d.binding<const std::byte>(6);
    const u32* rowMap = d.binding<const u32>(8);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::uint4, 1> tileA(2 * BM * PITCH, h);
        sycl::local_accessor<sycl::uint4, 1> tileB(2 * BN * PITCH, h);
        // 256 GRFs: eight fp32 accumulator fragments, four A fragments and the staged next chunk stay in registers (the
        // default 128-GRF mode left this loop at twice the original's time).
        h.parallel_for(shifter_sycl::range(d.groups, 16 * WARPS_M * WARPS_N),
                       sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                       [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
            const shifter_sycl::Ids id(it);
            const auto sg = it.get_sub_group();
            const u32 thread = id.index;
            const u32 tilesN = (args.rows + BN - 1) / BN;
            const u32 tilesM = (args.tokens + BM - 1) / BM;
            const u32 inGroup = GROUP_M * tilesN;
            const u32 firstM = (id.gx / inGroup) * GROUP_M;
            const u32 sizeM = sycl::min(tilesM - firstM, GROUP_M);
            const u32 local = id.gx % inGroup;
            const u32 t0 = (firstM + local % sizeM) * BM;
            const u32 r0 = (local / sizeM) * BN;
            const u32 lane = thread % 16, warp = thread / 16;
            const u32 warpM = warp / WARPS_N, warpN = warp % WARPS_N;
            const u32 columns = args.columns;
            const u32 chunks = columns / KC;
            const u32 piece = thread % PIECES, row0 = thread / PIECES;
            auto ld = [&](const std::byte* base, u32 row, u32 kk) {
                return *reinterpret_cast<const sycl::uint4*>(base + std::size_t(row * columns + piece * 8 + kk) * 2);
            };
            sycl::uint4 stagedA[PASSES_A], stagedB[PASSES_B];
#pragma unroll
            for (u32 i = 0; i < PASSES_A; ++i) stagedA[i] = ld(packedActs, t0 + row0 + ROWS_PER_PASS * i, 0);
#pragma unroll
            for (u32 i = 0; i < PASSES_B; ++i) stagedB[i] = ld(packedWeights, r0 + row0 + ROWS_PER_PASS * i, 0);
#pragma unroll
            for (u32 i = 0; i < PASSES_A; ++i) tileA[(row0 + ROWS_PER_PASS * i) * PITCH + piece] = stagedA[i];
#pragma unroll
            for (u32 i = 0; i < PASSES_B; ++i) tileB[(row0 + ROWS_PER_PASS * i) * PITCH + piece] = stagedB[i];
            sycl::group_barrier(it.get_group());
            sycl::half* hA = reinterpret_cast<sycl::half*>(&tileA[0]);
            sycl::half* hB = reinterpret_cast<sycl::half*>(&tileB[0]);
            CmCf acc[MA * MB];
#pragma unroll
            for (u32 i = 0; i < MA * MB; ++i) jm::joint_matrix_fill(sg, acc[i], 0.0f);
            for (u32 c = 0; c < chunks; ++c) {
                const u32 cur = c & 1u;
                const bool more = c + 1 < chunks;
                if (more) {
#pragma unroll
                    for (u32 i = 0; i < PASSES_A; ++i) stagedA[i] = ld(packedActs, t0 + row0 + ROWS_PER_PASS * i, (c + 1) * KC);
#pragma unroll
                    for (u32 i = 0; i < PASSES_B; ++i) stagedB[i] = ld(packedWeights, r0 + row0 + ROWS_PER_PASS * i, (c + 1) * KC);
                }
#pragma unroll
                for (u32 s = 0; s < STEPS; ++s) {
                    CmAh a[MA];
#pragma unroll
                    for (u32 i = 0; i < MA; ++i)
                        jm::joint_matrix_load(sg, a[i], lptr(hA + ((cur * BM + (warpM * MA + i) * 8) * PITCH + s * 2) * 8), PITCH * 8);
#pragma unroll
                    for (u32 j = 0; j < MB; ++j) {
                        CmBh b;
                        jm::joint_matrix_load(sg, b, lptr(hB + ((cur * BN + (warpN * MB + j) * 16) * PITCH + s * 2) * 8), PITCH * 8);
#pragma unroll
                        for (u32 i = 0; i < MA; ++i) jm::joint_matrix_mad(sg, acc[i * MB + j], a[i], b, acc[i * MB + j]);
                    }
                }
                if (more) {
                    const u32 next = cur ^ 1u;
#pragma unroll
                    for (u32 i = 0; i < PASSES_A; ++i) tileA[(next * BM + row0 + ROWS_PER_PASS * i) * PITCH + piece] = stagedA[i];
#pragma unroll
                    for (u32 i = 0; i < PASSES_B; ++i) tileB[(next * BN + row0 + ROWS_PER_PASS * i) * PITCH + piece] = stagedB[i];
                }
                sycl::group_barrier(it.get_group());
            }
            const u32 outStride = args.outputStride == 0 ? args.rows : args.outputStride;
            float cv[MA * MB][8];
#pragma unroll
            for (u32 i = 0; i < MA * MB; ++i) elements(sg, acc[i], cv[i]);
#pragma unroll
            for (u32 j = 0; j < MB; ++j) {
                const u32 n = r0 + (warpN * MB + j) * 16 + lane;
                if (n >= args.rows) continue;
                float rowScale = 1.0f;
                if constexpr (WMODE == 0) rowScale = asf(low_bits(scales, physical_row(args, rowMap, n) * args.scaleStride * 8, 16) << 16);
#pragma unroll
                for (u32 i = 0; i < MA; ++i) {
#pragma unroll
                    for (u32 e = 0; e < 8; ++e) {
                        const u32 token = t0 + (warpM * MA + i) * 8 + e;
                        if (token >= args.tokens) continue;
                        float v = cv[i * MB + j][e];
                        if constexpr (WMODE == 0) v *= rowScale;
                        if constexpr (OUTROUND) v = round_bf16(v);
                        result[token * outStride + args.outputOffset + n] = v;
                    }
                }
            }
        });
    });
}
}  // namespace

SHIFTER_SYCL_KERNEL(pack_f16_b16) { pack_f16<1, true>(queue, d); }
SHIFTER_SYCL_KERNEL(pack_f16_b8) { pack_f16<0, false>(queue, d); }
SHIFTER_SYCL_KERNEL(pack_f16_b9) { pack_f16<2, false>(queue, d); }

// Packed SQ4, SQ5 or SQ6 rows to the signed bytes the INT8 GEMMs read (their SQ8 rows), 64 columns a work-item.
template<int N>
static void expand_rows(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const auto args = d.constants<Projection>();
    const u32* source = d.binding<const u32>(0);
    u32* target = d.binding<u32>(2);
    queue.parallel_for(shifter_sycl::range(d.groups, 256), [=](sycl::nd_item<3> it) {
        using namespace shifter_native::ops::sycl_backend;
        constexpr u32 WORDS = 2 * N + 1, STEP_BITS = 32 * N + 16;
        const shifter_sycl::Ids id(it);
        const u32 pieces = args.columns / 64, index = id.gx * 256 + id.index, line = index / pieces, piece = index % pieces;
        if (line >= args.rows) return;
        const std::size_t row = args.rowOffset + line;
        const u32* from = source + row * (args.rowStride / 4) + piece * WORDS;
        u32 w[WORDS + 1];
        #pragma unroll
        for (u32 i = 0; i < WORDS; ++i) w[i] = from[i];
        w[WORDS] = 0;
        const auto word = [&](u32 bit) { const u32 e = bit >> 5, s = bit & 31u; return s ? (w[e] >> s) | (w[e + 1] << (32 - s)) : w[e]; };
        u32* to = target + row * (args.columns / 4) + piece * 16;
        #pragma unroll
        for (u32 g = 0; g < 16; ++g) {
            const u32 step = (g >> 3) * STEP_BITS, j = g & 7u;
            to[g] = sq_weights<N, u32>(sq_spread<N, u32>(word(step + 4 * N * j)), word(step + 32 * N + 2 * j));
        }
    });
}
SHIFTER_SYCL_KERNEL(expand_rows_b4) { expand_rows<4>(queue, d); }
SHIFTER_SYCL_KERNEL(expand_rows_b5) { expand_rows<5>(queue, d); }
SHIFTER_SYCL_KERNEL(expand_rows_b6) { expand_rows<6>(queue, d); }
SHIFTER_SYCL_KERNEL(mul_f16_k_b16) { mul_f16_k<1, true>(queue, d); }
SHIFTER_SYCL_KERNEL(mul_f16_k_b8) { mul_f16_k<0, false>(queue, d); }

// ================================================================================================================
// Layout probes. The original probes check the 32-lane cooperative-matrix fragment maps the original kernels index by hand; the
// kernels index joint_matrix accumulators as (row = element, column = lane) on 16-lane subgroups and load A/B the
// way the GEMMs above do. Each probe runs those loads + one product on known tiles and writes the number of mismatches
// (0 = the layout the kernel relies on holds), like the original verdict.
// ================================================================================================================
SHIFTER_SYCL_KERNEL(probeDenseM8) {
    float* result = d.binding<float>(0);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> a(8 * 16, h), b(16 * 16, h);
        h.parallel_for(sycl::nd_range<1>(16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const u32 lane = u32(it.get_local_id(0));
            for (u32 i = lane; i < 128; i += 16) a[i] = sycl::half(float(i % 7) - 3.0f);       // A[m][k] = a[m*16+k]
            for (u32 i = lane; i < 256; i += 16) b[i] = sycl::half(float(i % 5) - 2.0f);       // B[k][n] = b[n*16+k]
            sycl::group_barrier(it.get_group());
            CmAh ma;
            CmBh mb;
            CmCf mc;
            jm::joint_matrix_load(sg, ma, lptr(&a[0]), 16);
            jm::joint_matrix_load(sg, mb, lptr(&b[0]), 16);
            jm::joint_matrix_fill(sg, mc, 0.0f);
            jm::joint_matrix_mad(sg, mc, ma, mb, mc);
            u32 errors = 0;
            float cv[8];
            elements(sg, mc, cv);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float ref = 0;
                for (u32 k = 0; k < 16; ++k) ref += float(a[e * 16 + k]) * float(b[lane * 16 + k]);
                errors += u32(cv[e] != ref);
            }
            errors = sycl::reduce_over_group(sg, errors, sycl::plus<u32>());
            if (lane == 0) result[0] = float(errors);
        });
    });
}

SHIFTER_SYCL_KERNEL(probeMoeM8) {
    float* result = d.binding<float>(0);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<std::int8_t, 1> a(8 * 32, h), b(32 * 16, h);
        h.parallel_for(sycl::nd_range<1>(16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const u32 lane = u32(it.get_local_id(0));
            for (u32 i = lane; i < 256; i += 16) a[i] = std::int8_t(int(i % 13) - 6);          // A[m][k] = a[m*32+k]
            for (u32 i = lane; i < 512; i += 16) b[i] = std::int8_t(int((i * 7) % 11) - 5);    // B[k][n] = b[n*32+k]
            sycl::group_barrier(it.get_group());
            CmA8 ma;
            CmB8 mb;
            CmC8 mc;
            jm::joint_matrix_load(sg, ma, lptr(&a[0]), 32);
            jm::joint_matrix_load(sg, mb, lptr(&b[0]), 32);
            jm::joint_matrix_fill(sg, mc, 0);
            jm::joint_matrix_mad(sg, mc, ma, mb, mc);
            u32 errors = 0;
            std::int32_t cv[8];
            elements(sg, mc, cv);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                i32 ref = 0;
                for (u32 k = 0; k < 32; ++k) ref += i32(a[e * 32 + k]) * i32(b[lane * 32 + k]);
                errors += u32(cv[e] != ref);
            }
            errors = sycl::reduce_over_group(sg, errors, sycl::plus<u32>());
            if (lane == 0) result[0] = float(errors);
        });
    });
}
