#include "hip/hip_runtime.h"
#include "shifter/kernels/hip/linear/pquant/float_rows.h"
#include "shifter/kernels/hip/linear/pquant/dispatch.h"
#include "shifter/kernels/hip/linear/pquant/float_rows.cuh"
#include "shifter/recipes/types/hip/native/core/device.h"
#include <algorithm>
#include <stdexcept>

namespace shifter_native::ops::detail {
void pquant_bf16_blas(const __hip_bfloat16*, const __hip_bfloat16*, __hip_bfloat16*, int, int, int, int, void*, hipStream_t);
namespace {

using B = __hip_bfloat16;
// Rows decoded into scratch at a time by the wide path.
constexpr int kDecodedRows = 4096;

void packed_product(const void* matrix, const void* x, void* output, int rows, int width, int tokens, int stride, void* library, hipStream_t stream) {
    pquant_bf16_blas(static_cast<const B*>(matrix), static_cast<const B*>(x), static_cast<B*>(output), rows, width, tokens, stride, library, stream);
}

struct RowRanges {
    B* data[4];
    int first[5];
    __device__ __forceinline__ B* at(int row, int token) const {
        int range = 0;
        while (row >= first[range + 1]) ++range;
        return data[range] + std::int64_t(token) * (first[range + 1] - first[range]) + row - first[range];
    }
};

// Columns a block takes. Blocks of the same rows are neighbours in the grid and share one read from memory.
template<int K> constexpr int kColumns = K == 2048 ? 32 : 8;
// Blocks on an SM. Eight columns need few registers, and more blocks keep the memory busy while others compute.
template<int K, int Columns> constexpr int kBlocks = Columns == 8 && K <= 2048 ? 4 : 2;

// Two steps of 128 columns: the 256 columns of a warp, for the lane's pair of the 16 rows starting at `row`.
template<PackedRowEncoding E, int K>
struct HeldRows {
    float_rows::Codes<E> a[2], b[2];
    __device__ __forceinline__ void load(const std::uint8_t* codes, int row, int k0) {
        const auto* from = codes + std::int64_t(row) * float_rows::bytes<E>(K) + float_rows::bytes<E>(k0);
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            a[s].load(from + s * float_rows::bytes<E>(128));
            b[s].load(from + 8 * float_rows::bytes<E>(K) + s * float_rows::bytes<E>(128));
        }
    }
};

// Add up the warps' partial sums of 16 rows, one thread a row, and write columns base..base+7.
template<int K, int Warps>
__device__ __forceinline__ void write_rows(const float (&partial)[Warps][16][8], const B* scales, int row, int base, int tokens, const RowRanges& out) {
    if (threadIdx.x >= 16) return;
    const int r = row + threadIdx.x;
    const float scale = float_rows::scale(scales, std::int64_t(r / 128) * (128 + K) + r % 128);
    for (int j = 0; j < 8 && base + j < tokens; ++j) {
        float sum = 0.f;
        #pragma unroll
        for (int w = 0; w < Warps; ++w) sum += partial[w][threadIdx.x][j];
        *out.at(r, base + j) = __float2bfloat16_rn(sum * scale);
    }
}

// A block owns 16 rows and splits K across its warps, 256 columns each.
template<PackedRowEncoding E, int K, int Columns>
__global__ __launch_bounds__(K / 8, (kBlocks<K, Columns>)) void float_window(const std::uint8_t* codes, const B* scales, const B* x,
                                                       int tokens, RowRanges out) {
    constexpr int Warps = K / 256, Steps = 2;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int row = blockIdx.y * 16, first = blockIdx.x * Columns, k0 = warp * 256 + 32 * t;
    HeldRows<E, K> held;
    held.load(codes, row + g, k0);
    __shared__ float partial[Warps][16][8];
    const auto pass = [&](int base) {
        const bool live = base + g < tokens;
        const auto* xs = x + std::int64_t(live ? base + g : 0) * K + k0;
        float acc[4] = {};
        #pragma unroll
        for (int s = 0; s < Steps; ++s) {
            float_rows::Values values;
            if (live) values.load(xs + 128 * s);
            else values.clear();
            float_rows::multiply(acc, held.a[s], held.b[s], values);
        }
        *reinterpret_cast<float2*>(&partial[warp][g][2 * t]) = make_float2(acc[0], acc[1]);
        *reinterpret_cast<float2*>(&partial[warp][g + 8][2 * t]) = make_float2(acc[2], acc[3]);
        __syncthreads();
        write_rows<K>(partial, scales, row, base, tokens, out);
    };
    if constexpr (Columns == 8) pass(first);
    else {
        #pragma unroll 1
        for (int base = first; base < min(tokens, first + Columns); base += 8) {
            if (base > first) __syncthreads();   // this pass writes the partial sums again
            pass(base);
        }
    }
}

// The same products and sums as float_window for up to eight columns of SQ9 rows. Decoding takes long enough that blocks waiting
// for one load each leave the memory idle. A block here takes a run of 16-row groups and requests the next before it decodes
// the current one. The grid has two blocks an SM, or a block a group when there are fewer.
template<PackedRowEncoding E, int K>
__global__ __launch_bounds__(K / 8, 2) void float_step(const std::uint8_t* codes, const B* scales, const B* x, int rows, int tokens, RowRanges out) {
    constexpr int Warps = K / 256;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int groups = rows / 16, k0 = warp * 256 + 32 * t;
    const int first = blockIdx.x * groups / gridDim.x * 16, last = (blockIdx.x + 1) * groups / gridDim.x * 16;
    HeldRows<E, K> held;
    held.load(codes, first + g, k0);
    const bool live = g < tokens;
    const auto* xs = x + std::int64_t(live ? g : 0) * K + k0;
    float_rows::Values values[2];
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        if (live) values[s].load(xs + 128 * s);
        else values[s].clear();
    }
    __shared__ float partial[2][Warps][16][8];      // in turn: one is read while the next group writes the other
    #pragma unroll 1
    for (int row = first; row < last; row += 16) {
        HeldRows<E, K> next;
        if (row + 16 < last) next.load(codes, row + 16 + g, k0);
        float acc[4] = {};
        #pragma unroll
        for (int s = 0; s < 2; ++s) float_rows::multiply(acc, held.a[s], held.b[s], values[s]);
        auto& sums = partial[row / 16 & 1];
        *reinterpret_cast<float2*>(&sums[warp][g][2 * t]) = make_float2(acc[0], acc[1]);
        *reinterpret_cast<float2*>(&sums[warp][g + 8][2 * t]) = make_float2(acc[2], acc[3]);
        __syncthreads();
        write_rows<K>(sums, scales, row, 0, tokens, out);
        held = next;
    }
}

// Consecutive rows as BF16 weights, codes times scale. A thread writes 32 columns.
__global__ void sq9_decode(const std::uint8_t* codes, const B* scales, int width, int stride, B* output, int threads) {
    constexpr auto E = PackedRowEncoding::SQ9;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= threads) return;
    const int row = i / (width / 32);
    const float scale = float_rows::scale(scales, stride ? std::int64_t(row / 128) * stride + row % 128 : row);
    float_rows::Codes<E> c;
    c.load(codes + std::int64_t(i) * 36);
    const auto scaled = [&](int j) {
        const unsigned two = c.pair(j);
        const auto v = __bfloat1622float2(*reinterpret_cast<const __hip_bfloat162*>(&two));
        const auto r = __floats2bfloat162_rn(v.x * scale, v.y * scale);
        return *reinterpret_cast<const unsigned*>(&r);
    };
    auto* to = reinterpret_cast<uint4*>(output + std::int64_t(i) * 32);
    #pragma unroll
    for (int j = 0; j < 4; ++j) to[j] = make_uint4(scaled(8 * j), scaled(8 * j + 2), scaled(8 * j + 4), scaled(8 * j + 6));
}

// Wide batches: SQ9 rows are decoded into scratch once, and the library multiplies them with every column.
void float_wide(const Tensor& x, const Weight& w, std::span<const Tensor> outputs, MemoryArena& workspace, hipStream_t stream) {
    auto shared = workspace.scope();
    void* library = workspace.alloc_bytes(4 << 20, 256).data;
    const bool plain = w.qtype == QType::BF16_ROWS;
    const int stride = 128 + w.k;
    int first = 0;
    for (const auto& output : outputs) {
        if (w.scales && output.ne[0] % 128) throw std::invalid_argument("a wide SQ9 output must cover whole scale panels");
        // Tiles of whole 128-row scale panels bound the scratch.
        for (int done = 0; done < output.ne[0];) {
            const int rows = plain ? int(output.ne[0]) : std::min<int>(kDecodedRows, output.ne[0] - done);
            auto scope = workspace.scope();
            const auto* codes = static_cast<const std::uint8_t*>(w.qdata) +
                (first + done) * (plain ? float_rows::bytes<PackedRowEncoding::BF16>(w.k) : float_rows::bytes<PackedRowEncoding::SQ9>(w.k));
            const auto* scales = w.scales ? static_cast<const B*>(w.scales) + std::int64_t((first + done) / 128) * stride : nullptr;
            const auto* matrix = float_matrix(codes, scales, plain, rows, w.k, true, workspace, stream);
            packed_product(matrix, x.data, static_cast<B*>(output.data) + done, rows, w.k, x.ne[1], output.ne[0], library, stream);
            done += rows;
        }
        first += output.ne[0];
    }
}

}  // namespace

const void* float_matrix(const void* codes, const void* scales, bool plain, int rows, int width, bool paneled,
                         MemoryArena& workspace, hipStream_t stream) {
    if (plain) return codes;
    auto* decoded = static_cast<B*>(workspace.alloc_bytes(std::size_t(rows) * width * sizeof(B), 256).data);
    const int threads = rows * (width / 32);
    sq9_decode<<<(threads + 255) / 256, 256, 0, stream>>>(static_cast<const std::uint8_t*>(codes), static_cast<const B*>(scales),
        width, paneled ? 128 + width : 0, decoded, threads);
    CUDA_CHECK(hipGetLastError());
    return decoded;
}

void float_product(const void* matrix, const void* x, void* output, int rows, int width, int tokens, void* library, hipStream_t stream) {
    packed_product(matrix, x, output, rows, width, tokens, rows, library, stream);
}

void float_split(const Tensor& x, const Weight& w, std::span<const Tensor> outputs, MemoryArena* workspace,
               hipStream_t stream) {
    RowRanges out{};
    if (!float_rows_weight(w) || !w.unit_pquant_input_scales || !float_window_supported(w.n, w.k) ||
        x.ne[0] != w.k || !x.is_contiguous() || outputs.empty() || outputs.size() > 4)
        throw std::invalid_argument("unsupported BF16 row projection");
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        if (!outputs[i].is_contiguous() || outputs[i].ne[0] % 8 || outputs[i].ne[1] != x.ne[1]) throw std::invalid_argument("invalid BF16 row output");
        out.data[i] = static_cast<B*>(outputs[i].data);
        out.first[i + 1] = out.first[i] + outputs[i].ne[0];
    }
    if (out.first[outputs.size()] != w.n) throw std::invalid_argument("BF16 row outputs must cover every row");
    const auto run = [&](const Tensor& input) {
        if (x.ne[1] > kFloatWindow) {
            if (!workspace) throw std::invalid_argument("a wide BF16 row projection requires scratch");
            return float_wide(input, w, outputs, *workspace, stream);
        }
        const auto run_columns = [&]<PackedRowEncoding E, int K, int Columns>() {
            const dim3 grid((x.ne[1] + Columns - 1) / Columns, w.n / 16);
            float_window<E, K, Columns><<<grid, K / 8, 0, stream>>>(static_cast<const std::uint8_t*>(w.qdata),
                static_cast<const B*>(w.scales), static_cast<const B*>(input.data), x.ne[1], out);
        };
        const auto launch = [&]<PackedRowEncoding E, int K>() {
            if constexpr (E == PackedRowEncoding::SQ9 && K == 2048) {
                if (x.ne[1] <= 8) {
                    const int blocks = std::min(w.n / 16, 2 * usable_multiprocessors(w.device.index()));
                    float_step<E, K><<<blocks, K / 8, 0, stream>>>(static_cast<const std::uint8_t*>(w.qdata),
                        static_cast<const B*>(w.scales), static_cast<const B*>(input.data), w.n, x.ne[1], out);
                    return;
                }
            } else if (x.ne[1] <= 8) return run_columns.template operator()<E, K, 8>();
            run_columns.template operator()<E, K, kColumns<K>>();
        };
        const auto by_width = [&]<PackedRowEncoding E>() {
            if (w.k == 512) launch.template operator()<E, 512>();
            else if (w.k == 2048) launch.template operator()<E, 2048>();
            else launch.template operator()<E, 4096>();
        };
        if (w.qtype == QType::BF16_ROWS) by_width.template operator()<PackedRowEncoding::BF16>();
        else by_width.template operator()<PackedRowEncoding::SQ9>();
        CUDA_CHECK(hipGetLastError());
    };
    if (!w.rotation_signs) return run(x);
    if (!workspace) throw std::invalid_argument("H512 projection requires scratch");
    auto scope = workspace->scope();
    auto rotated = workspace->alloc(DType::BF16, {w.k, x.ne[1]}, 256);
    rotate_pquant_bf16_input(x, w, rotated, stream);
    run(rotated);
}

}  // namespace shifter_native::ops::detail
