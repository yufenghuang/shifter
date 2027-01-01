// hc_prepare_protected (with rotateBlock / quantizeToken<4, 16> of
// dense_a8_prepare): hyper-connection residual update + RMS norm of the four streams, H512 rotation of
// the 8192 normalized columns and their A8 quantization (scale, <= 32 outliers, int8 codes). 512 threads, wave32.
#include "attn_common.h"

using namespace attn;

namespace {

struct Projection {
    u32 columns, rows, rowOffset, bits, rowStride, blockStride, scaleStride, usesSigns, tokens, mappedRows, outputStride,
        outputOffset, codeLayout;
};

constexpr u32 metadataWords = 66;
constexpr float h512Scale = 0.04419417382415922f;

inline void butterfly(float& a, float& b) {
    const float low = a + b, high = a - b;
    a = low;
    b = high;
}

template<class SG> inline void rotate_block(const SG& sg, sycl::float4 (&values)[4], u32 lane) {
#pragma unroll
    for (u32 j = 0; j < 4; ++j) {
        float x = values[j].x(), y = values[j].y(), z = values[j].z(), w = values[j].w();
        butterfly(x, y);
        butterfly(z, w);
        butterfly(x, z);
        butterfly(y, w);
        values[j] = {x, y, z, w};
    }
#pragma unroll
    for (u32 mask = 1; mask < 32; mask <<= 1) {
        const bool lowLane = (lane & mask) == 0;
#pragma unroll
        for (u32 j = 0; j < 4; ++j) {
            const sycl::float4 v = values[j];
            const sycl::float4 peer{sycl::permute_group_by_xor(sg, v.x(), mask), sycl::permute_group_by_xor(sg, v.y(), mask),
                                    sycl::permute_group_by_xor(sg, v.z(), mask), sycl::permute_group_by_xor(sg, v.w(), mask)};
            values[j] = lowLane ? v + peer : peer - v;
        }
    }
#pragma unroll
    for (u32 c = 0; c < 4; ++c) {
        float a0 = values[0][c], a1 = values[1][c], a2 = values[2][c], a3 = values[3][c];
        butterfly(a0, a1);
        butterfly(a2, a3);
        butterfly(a0, a2);
        butterfly(a1, a3);
        values[0][c] = a0 * h512Scale;
        values[1][c] = a1 * h512Scale;
        values[2][c] = a2 * h512Scale;
        values[3][c] = a3 * h512Scale;
    }
}

}  // namespace

SHIFTER_SYCL_KERNEL(hc_prepare_protected) {
    const auto args = d.constants<Projection>();
    float* hcResidual = d.binding<float>(0);
    const float* hcUpdate = d.binding<const float>(1);
    const u32* signWords = d.binding<const u32>(2);
    const float* activations = d.binding<const float>(3);
    sycl::float4* rotated = d.binding<sycl::float4>(4);
    const float* hcGates = d.binding<const float>(5);
    u32* codeWords = d.binding<u32>(6);
    float* metadata = d.binding<float>(7);
    float* hcNormal = d.binding<float>(8);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> hcEnergy(512, h);
        sycl::local_accessor<u32, 1> hcTile(4096, h);
        sycl::local_accessor<float, 1> partialEnergy(16, h), partialPeak(32, h), outlierValue(32, h);
        sycl::local_accessor<u32, 1> partialCount(32, h), outlierColumn(32, h), outlierTotal(1, h);
        h.parallel_for(shifter_sycl::range(d.groups, 512), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const shifter_sycl::Ids id(it);
            const auto sg = it.get_sub_group();
            const auto group = it.get_group();
            const u32 tid = id.index, token = id.gy, stream = tid / 128, col = tid % 128;
            const u32 base = stream * 2048 + col, row = token * 8192;
            float inject = 0;
            if (args.mappedRows != 0) {
                const float g = bf(hcGates[token * 4 + stream]);
                inject = 2 * bf(rcp(1.0f + vexp(-bf(g * 0.25f))));
            }
            float x[16], sum;
            if (args.outputOffset != 0) {
#pragma unroll
                for (u32 j = 0; j < 8; j++) {
                    const u32 at = token * 4096 + stream * 1024 + j * 128 + col;
                    const u32 w = as_uint(hcResidual[at]);
                    float a = as_float(w << 16), b = as_float(w & 0xffff0000u);
                    if (args.mappedRows != 0) {
                        const u32 uu = token * 2048 + col + j * 256;
                        a = bf(a + bf(inject * bf(hcUpdate[uu])));
                        b = bf(b + bf(inject * bf(hcUpdate[uu + 128])));
                        hcResidual[at] = as_float((as_uint(a) >> 16) | as_uint(b));
                    }
                    x[2 * j] = a;
                    x[2 * j + 1] = b;
                    sum = j == 0 ? a * a : sycl::fma(a, a, sum);
                    sum = sycl::fma(b, b, sum);
                }
            } else {
#pragma unroll
                for (u32 i = 0; i < 16; i++) {
                    const u32 index = row + base + i * 128;
                    float v = bf(hcResidual[index]);
                    if (args.mappedRows != 0) v = bf(v + bf(inject * bf(hcUpdate[token * 2048 + col + i * 128])));
                    hcResidual[index] = v;
                    x[i] = v;
                    sum = i == 0 ? v * v : sycl::fma(v, v, sum);
                }
            }
            hcEnergy[tid] = sum;
            sycl::group_barrier(group);
            if (col < 32) {
                float v = (hcEnergy[tid] + hcEnergy[tid + 64]) + (hcEnergy[tid + 32] + hcEnergy[tid + 96]);
#pragma unroll
                for (u32 dd = 16; dd > 0; dd >>= 1) v += sycl::permute_group_by_xor(sg, v, dd);
                if (col == 0) hcEnergy[tid] = sycl::native::rsqrt(sycl::fma(v, 1.0f / 2048.0f, as_float(args.rowOffset)));
            }
            sycl::group_barrier(group);
            const float inv = hcEnergy[stream * 128];
            if (args.outputStride == 4097 && col == 0) hcNormal[token * 4 + stream] = inv;
#pragma unroll
            for (u32 i = 0; i < 8; i++) {
                const u32 k = base + i * 256;
                const float a = bf(x[2 * i] * inv * activations[k]);
                const float b = bf(x[2 * i + 1] * inv * activations[k + 128]);
                const u32 pair = (as_uint(a) >> 16) | as_uint(b);
                const u32 slot = stream * 1024 + i * 128 + col;
                if (args.outputStride == 4097) {
                } else if (args.outputStride == 4096) {
                    hcNormal[token * 4096 + slot] = as_float(pair);
                } else {
                    hcNormal[row + k] = a;
                    hcNormal[row + k + 128] = b;
                }
                hcTile[slot] = pair;
            }
            sycl::group_barrier(group);
            sycl::float4 values[4];
            u32 vectors[4];
            const u32 lane = tid % 32, block = tid / 32;
#pragma unroll
            for (u32 j = 0; j < 4; j++) {
                const u32 vec = block * 128 + j * 32 + lane;
                vectors[j] = vec;
                const u32 signs = signWords[vec];
#pragma unroll
                for (u32 k = 0; k < 4; k++) {
                    const u32 pair = hcTile[block * 256 + (j / 2) * 128 + lane * 4 + k];
                    const float a = as_float((j & 1) ? pair & 0xffff0000u : pair << 16);
                    values[j][k] = ((signs >> (k * 8)) & 255u) == 255u ? -a : a;
                }
            }
            rotate_block(sg, values, lane);
#pragma unroll
            for (u32 j = 0; j < 4; j++) {
#pragma unroll
                for (u32 k = 0; k < 4; k++) values[j][k] = bf(values[j][k]);
                if (args.blockStride == 1) rotated[token * 2048 + vectors[j]] = values[j];
            }
            if (args.blockStride == 2) {
#pragma unroll
                for (u32 j = 0; j < 4; j += 2) {
                    const sycl::float4 a = values[j], b = values[j + 1];
                    const sycl::uint4 words{(as_uint(a.x()) >> 16) | as_uint(a.y()), (as_uint(a.z()) >> 16) | as_uint(a.w()),
                                            (as_uint(b.x()) >> 16) | as_uint(b.y()), (as_uint(b.z()) >> 16) | as_uint(b.w())};
                    rotated[token * 1024 + block * 64 + (j / 2) * 32 + lane] = sycl::bit_cast<sycl::float4>(words);
                }
            }
            // ---- quantizeToken<4, 16> ----
            const u32 thread = tid, warp = block;
            const u32 rowVectors = args.columns / 4;
            float energy = 0;
#pragma unroll
            for (u32 s = 0; s < 4; ++s) {
                const sycl::float4 xx = values[s];
                energy = s == 0 ? xx.x() * xx.x() : sycl::fma(xx.x(), xx.x(), energy);
                energy = sycl::fma(xx.y(), xx.y(), energy);
                energy = sycl::fma(xx.z(), xx.z(), energy);
                energy = sycl::fma(xx.w(), xx.w(), energy);
            }
            energy = wave_sum32(sg, energy);
            if (lane == 0) partialEnergy[warp] = energy;
            if (thread == 0) outlierTotal[0] = 0;
            sycl::group_barrier(group);
            float totalEnergy = partialEnergy[0];
#pragma unroll
            for (u32 w = 1; w < 16; ++w) totalEnergy += partialEnergy[w];
            float threshold = 6.0f * sycl::native::sqrt(totalEnergy * rcp(float(args.columns)));
            u32 parity = 0, count = 0;
            float peak = 0;
            for (;;) {
                u32 above = 0;
                float largest = 0;
#pragma unroll
                for (u32 s = 0; s < 4; ++s) {
#pragma unroll
                    for (u32 k = 0; k < 4; ++k) {
                        const float xa = sycl::fabs(values[s][k]);
                        if (xa > threshold) ++above;
                        else largest = sycl::fmax(largest, xa);
                    }
                }
                above = sycl::reduce_over_group(sg, above, sycl::plus<u32>());
                largest = wave_max(sg, largest);
                if (lane == 0) {
                    partialCount[parity * 16 + warp] = above;
                    partialPeak[parity * 16 + warp] = largest;
                }
                sycl::group_barrier(group);
                count = 0;
#pragma unroll
                for (u32 w = 0; w < 16; ++w) count += partialCount[parity * 16 + w];
                if (count <= 32) {
#pragma unroll
                    for (u32 w = 0; w < 16; ++w) peak = sycl::fmax(peak, partialPeak[parity * 16 + w]);
                    break;
                }
                threshold = threshold > 0 ? threshold * 2 : 1.17549435e-38f;
                parity ^= 1;
            }
            const float scale = sycl::fmax(peak * (1.0f / 127.0f), 1e-30f);
            const u32 meta = token * metadataWords;
            if (count != 0) {
                sycl::atomic_ref<u32, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>
                    total(outlierTotal[0]);
#pragma unroll
                for (u32 s = 0; s < 4; ++s) {
#pragma unroll
                    for (u32 k = 0; k < 4; ++k) {
                        const float xv = values[s][k];
                        if (sycl::fabs(xv) > threshold) {
                            const u32 slot = total.fetch_add(1u);
                            outlierColumn[slot] = vectors[s] * 4 + k;
                            outlierValue[slot] = xv;
                        }
                    }
                }
                sycl::group_barrier(group);
                if (thread < count) {
                    const u32 column = outlierColumn[thread];
                    u32 rank = 0;
                    for (u32 i = 0; i < count; ++i) rank += outlierColumn[i] < column ? 1 : 0;
                    metadata[meta + 2 + rank * 2] = as_float(column);
                    metadata[meta + 3 + rank * 2] = outlierValue[thread];
                }
            }
            if (thread == 0) {
                metadata[meta] = scale;
                metadata[meta + 1] = as_float(count);
            }
#pragma unroll
            for (u32 s = 0; s < 4; ++s) {
                if (vectors[s] >= rowVectors) continue;
                u32 word = 0;
#pragma unroll
                for (u32 k = 0; k < 4; ++k) {
                    const float xv = values[s][k];
                    const int code = sycl::fabs(xv) > threshold ? 0 : int(sycl::clamp(sycl::rint(xv * rcp(scale)), -127.0f, 127.0f));
                    word |= (u32(code) & 255u) << (8 * k);
                }
                u32 at = token * rowVectors + vectors[s];
                if (args.codeLayout != 0)
                    at = (((token / 8) * (rowVectors / 8) + vectors[s] / 8) * 8 + token % 8) * 8 + vectors[s] % 8;
                codeWords[at] = word;
            }
        });
    });
}
