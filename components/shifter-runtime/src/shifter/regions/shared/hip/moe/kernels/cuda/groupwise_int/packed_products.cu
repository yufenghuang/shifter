#include "hip/hip_runtime.h"
#include "shifter/regions/shared/hip/moe/kernels/cuda/groupwise_int/packed_products.h"

#include "shifter/kernels/hip/common/host/launch.h"
#include "shifter/kernels/hip/common/cuda/mma.cuh"
#include "shifter/kernels/hip/common/cuda/pipeline.cuh"
#include "shifter/kernels/hip/linear/pquant/packed_codes.cuh"
#include "shifter/kernels/hip/linear/pquant/channel_quant.cuh"
#include "shifter/regions/shared/hip/moe/kernels/cuda/groupwise_int/workspace.h"
#include "shifter/recipes/types/hip/native/core/device_capabilities.h"

#include "direct_job_map.h"

#include <utility>
#include <algorithm>
#include <cstdlib>
#include <string_view>
#include <hip/hip_bf16.h>

namespace shifter_native::ops {
namespace {

namespace group = detail::moe_cuda::groupwise_int;
using S = detail::moe_cuda::SwiGLUH2048I512E256K8;
using B = __hip_bfloat16;
using detail::PquantA8Workspace;
constexpr int kTileTokens = 64;
constexpr int kNarrowTileTokens = 16;
constexpr int kThreads = 256;
constexpr int kMaxDownParts = 8;

PquantA8Workspace quantize(const Tensor& input, const std::int8_t* signs, MemoryArena& work,
                         CudaExecutionView exec, bool fragment = false) {
    const int k = input.ne[0], count = input.ne[1];
    auto buffer = work.alloc_bytes(packed_a8_bytes(k, count));
    CUDA_CHECK(prepare_packed_a8(input.data, signs, buffer.data, nullptr,
                                 k, count, exec.stream(), fragment));
    return group::channel_quant_storage(buffer.data, count, k);
}

template<int C>
__device__ int swizzle(int row, int column) {
    return row * C + (column ^ ((row & (C / 16 - 1)) * 16));
}

template<PackedRowEncoding Format, bool Down, int TileRows, int C, int TileTokens, bool SlotBacked,
         bool TwoRowTiles = TileTokens == 128>
__global__ __launch_bounds__(kThreads, 2)
void packed_group_gemm(PackedRows weights, group::GroupedStorage groups,
                       PquantA8Workspace activations, B* result) {
#if SHIFTER_HIP_CUDA_ARCH >= 800
    constexpr int K = Down ? S::intermediate : S::hidden;
    constexpr int N = Down ? S::hidden : 2 * S::intermediate;
    const int job = blockIdx.y;
    if (job >= groups.info->jobs) return;

    const int expert = groups.job_experts[job];
    const int first = groups.offsets[expert] + groups.job_columns[job];
    const int count = min(TileTokens, groups.offsets[expert + 1] - first);
    constexpr bool pair = !Down && TwoRowTiles;
    const int row_base = blockIdx.x * (pair ? TileRows/2 : TileRows);
    int physical = expert;
    if constexpr (SlotBacked) physical = resolve_packed_expert(weights, expert);
    const int bank_base = physical * N + row_base;
    const auto weight_row = [&](int row) {
        if constexpr (pair) return bank_base + (row%64) + (row>=64 ? S::intermediate : 0);
        else return bank_base+row;
    };
    const int thread = threadIdx.x, lane = thread % 32, warp = thread / 32;
    constexpr int RowTiles = TwoRowTiles ? 2 : 1;
    constexpr int RowWarps = TileRows / (16 * RowTiles);
    constexpr int per_warp = TileTokens * RowWarps / (kThreads / 32);
    const int warp_row = warp % RowWarps * 16, warp_token = warp / RowWarps * per_warp;
    // Short expert tiles can refill the packed staging area as soon as
    // unpacking finishes. Longer tiles retain two stages to cover copy latency.
    constexpr bool Direct = Format == PackedRowEncoding::SQ4 && !Down && TileTokens == 128;
    constexpr bool ReusePackedStage = !Direct && ((TileTokens == kNarrowTileTokens && C == 128) ||
        (TwoRowTiles && (TileTokens == 64 ||
         (TileTokens == 128 && (Format == PackedRowEncoding::SQ4 || Format == PackedRowEncoding::SQ5)))));
    constexpr bool VectorUnpack = ReusePackedStage && (C == 128 || C == 64) &&
        (Format == PackedRowEncoding::SQ4 || Format == PackedRowEncoding::SQ5);
    constexpr int PackedStages = ReusePackedStage ? 1 : 2;
    constexpr bool StageWeights = !VectorUnpack && !codebook_encoding(Format);
    constexpr bool HasStates = StageWeights && Format != PackedRowEncoding::SQ8;
    constexpr int QB = StageWeights ? C * static_cast<int>(Format) / 8 : 0, RB = C / 16;
    __shared__ __align__(16) std::int8_t w[Direct ? 1 : TileRows * C], x[2][TileTokens * C];
    __shared__ __align__(16) std::uint8_t q[PackedStages][StageWeights ? TileRows * QB : 1];
    __shared__ __align__(16) std::uint8_t r[PackedStages][HasStates ? TileRows * RB : 1];
    constexpr bool FullBookTile = Format == PackedRowEncoding::SIQ425 && ReusePackedStage && C == 128;
    constexpr bool StageBook = Format == PackedRowEncoding::SIQ425 && C==64;
    __shared__ __align__(16) unsigned char book_bytes[PackedStages][FullBookTile ? TileRows * 68 : StageBook ? TileRows*48 : 1];
    __shared__ int source[TileTokens];
    __shared__ __align__(4) unsigned short cached_books[FullBookTile ? 768 : 1];
    if constexpr (FullBookTile) {
        const auto* first_book = reinterpret_cast<const unsigned*>(weights.first_book);
        const auto* second_book = reinterpret_cast<const unsigned*>(weights.second_book);
        if (thread < 128) reinterpret_cast<unsigned*>(cached_books)[thread] = first_book[thread];
        reinterpret_cast<unsigned*>(cached_books + 256)[thread] = second_book[thread];
    }
    if (thread < count) source[thread] = Down ? first + thread : groups.tokens[first + thread];
    __syncthreads();

    constexpr int BitsPerWeight = VectorUnpack ? static_cast<int>(Format) : 1;
    constexpr int Segments = VectorUnpack ? TileRows * (C / 32) / kThreads : 1;
    unsigned lanes[Segments][BitsPerWeight];
    unsigned states_by_segment[Segments];
    std::int64_t segment_offsets[Segments];
    if constexpr (VectorUnpack) {
        #pragma unroll
        for (int part = 0; part < Segments; ++part) {
            const int i = thread + part * kThreads;
            segment_offsets[part] = packed::tile_element(
                weights, weight_row(i / (C / 32)), i % (C / 32) * 32, K) / 32;
        }
    }
    const std::int64_t segment_stride = weights.tile_columns ? 16 : 1;
    const auto stage = [&](int slot, int base) {
        if constexpr (VectorUnpack) {
            #pragma unroll
            for (int part = 0; part < Segments; ++part) {
                const int advance = C == 128 ? base / 32 * segment_stride :
                    weights.tile_columns ? (base / 128) * 64 + (base % 128) / 32 : base / 32;
                const auto offset = segment_offsets[part] + advance;
                const auto* raw = reinterpret_cast<const unsigned*>(weights.codes) + offset * BitsPerWeight;
                if constexpr (BitsPerWeight == 4) {
                    const auto fields = *reinterpret_cast<const uint4*>(raw);
                    lanes[part][0] = fields.x;
                    lanes[part][1] = fields.y;
                    lanes[part][2] = fields.z;
                    lanes[part][3] = fields.w;
                } else {
                    #pragma unroll
                    for (int n = 0; n < BitsPerWeight; ++n) lanes[part][n] = raw[n];
                }
                states_by_segment[part] = reinterpret_cast<const unsigned short*>(weights.groups)[offset];
            }
        }
        const int packed_slot = ReusePackedStage ? 0 : slot;
        if constexpr (FullBookTile) {
            if (weights.tile_columns) {
                // In the prepared layout sixteen consecutive rows span 1,088 bytes.
                // The entire slab can be copied in aligned 16-byte transactions.
                constexpr int segments = 16 * 68 / 16;
                for (int i = thread; i < TileRows / 16 * segments; i += kThreads) {
                    const int row = i / segments * 16, part = i % segments;
                    const auto byte = packed::tile_element(weights, weight_row(row), base, K) / 32 * 17;
                    common::cp_async<16, Cache::cg>(book_bytes[packed_slot] + i * 16,
                                                    weights.codes + byte + part * 16);
                }
            }
        } else if constexpr (StageBook) {
            for(int i=thread;i<TileRows*3;i+=kThreads) {
                const int row=i/3,part=i%3;
                const auto at=packed::tile_element(weights,weight_row(row),base,K)*17/32;
                const auto start=at&~std::int64_t(15);
                common::cp_async_zfill<16,Cache::cg>(book_bytes[packed_slot]+48*row+16*part,
                        weights.codes+start+16*part,min(16,int(at-start)+34-16*part));
            }
        }
        if constexpr (StageWeights) {
            constexpr int Bytes = QB % 16 == 0 ? 16 : 8;
            constexpr int Parts = QB / Bytes;
            for (int i = thread; i < TileRows * Parts; i += kThreads) {
                const int row = i / Parts, part = i % Parts;
                const auto offset = packed::tile_element(weights, weight_row(row), base, K) * static_cast<int>(Format) / 8;
                common::cp_async<Bytes,Bytes==16 ? Cache::cg : Cache::ca>(&q[packed_slot][row * QB + part * Bytes], weights.codes + offset + part * Bytes);
            }
        }
        if constexpr (HasStates) {
            if (thread < TileRows)
                common::cp_async<RB>(&r[packed_slot][thread * RB],
                    weights.groups + packed::tile_element(weights, weight_row(thread), base, K) / 16);
        }
        for (int i = thread; i < ((count+7)/8*8) * (C / 16); i += kThreads) {
            const int token = i / (C / 16), col = i % (C / 16) * 16;
            const auto* input = activations.codes + std::int64_t(token < count ? source[token] : 0) * K;
            common::cp_async_zfill<16,Cache::cg>(&x[slot][swizzle<C>(token, col)], input + base + col,
                                      token < count ? 16 : 0);
        }
        common::cp_commit();
    };

    int output[RowTiles][per_warp / 8][4]{};
    stage(0, 0);
    if constexpr (!ReusePackedStage) stage(1, C);
    for (int base = 0; base < K; base += C) {
        const int slot = base / C % 2;
        if constexpr (ReusePackedStage) common::cp_wait<0>();
        else if (base + C < K) common::cp_wait<1>();
        else common::cp_wait<0>();
        __syncthreads();
        const int packed_slot = ReusePackedStage ? 0 : slot;
        PackedRows tile = weights;
        if constexpr (StageWeights) {
            tile.codes = q[packed_slot];
            tile.groups = r[packed_slot];
            tile.tile_columns = 0;
        }
        if constexpr (Direct) {
            // The warp decodes its A fragments from packed shared storage.
        } else if constexpr (VectorUnpack) {
            // Unpack a contiguous 32-weight group per lane. All four octets share
            // one state load, and SQ5 fields are extracted from aligned words.
            constexpr int Bits = static_cast<int>(Format);
            for (int i = thread; i < TileRows * (C / 32); i += kThreads) {
                const int row = i / (C / 32), col = (i % (C / 32)) * 32;
                const unsigned states = states_by_segment[i / kThreads];
                const auto& fields = lanes[i / kThreads];
                #pragma unroll
                for (int octet = 0; octet < 4; ++octet) {
                    unsigned words[2];
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int g = 2 * octet + h;
                        const int bit = 4 * Bits * g, index = bit / 32;
                        const unsigned data = __funnelshift_r(fields[index], fields[(index + 1) % Bits], bit % 32);
                        words[h] = packed::packed_group<Bits, true>(data, (states >> (g * 2)) & 3);
                    }
                    *reinterpret_cast<uint2*>(w + swizzle<C>(row, col + octet * 8)) =
                        make_uint2(words[0], words[1]);
                }
            }
        } else for (int i = thread; i < TileRows * (C / 8); i += kThreads) {
            const int row = i / (C / 8), col = i % (C / 8) * 8;
            const int tile_row = StageWeights ? row : weight_row(row);
            const int tile_col = StageWeights ? col : base + col;
            const int tile_width = StageWeights ? C : K;
            if constexpr(Format==PackedRowEncoding::SIQ425) {
                const auto at=packed::tile_element(weights,tile_row,tile_col,K);
                const auto bit=(at/4)*17;
                const unsigned *words;
                unsigned offset;
                if constexpr(StageBook) {
                    const auto first_bit=bit-(col/4)*17;
                    const auto position=(first_bit%128)+(col/4)*17;
                    words=reinterpret_cast<const unsigned*>(book_bytes[packed_slot]+48*row)+position/32;
                    offset=position%32;
                } else if constexpr (FullBookTile) {
                    const int local = (row * C + col) / 4 * 17;
                    words = weights.tile_columns
                        ? reinterpret_cast<const unsigned*>(book_bytes[packed_slot]) + local / 32
                        : reinterpret_cast<const unsigned*>(weights.codes) + bit / 32;
                    offset = weights.tile_columns ? local % 32 : bit % 32;
                } else {
                    words=reinterpret_cast<const unsigned*>(weights.codes)+bit/32;
                    offset=bit%32;
                }
                const unsigned first=words[0],second=words[1];
                // The second 17-bit index pair ends within these two words:
                // octets start at an even bit in [0,30].
                const unsigned low=__funnelshift_r(first,second,offset);
                const unsigned high=(offset+17>=32) ? (second>>(offset+17-32)) :
                    __funnelshift_r(first,second,offset+17);
                const auto* book0=FullBookTile ? cached_books : reinterpret_cast<const unsigned short*>(weights.first_book);
                const auto* book1=FullBookTile ? cached_books + 256 : reinterpret_cast<const unsigned short*>(weights.second_book);
                const unsigned lo=book0[low&255]|(unsigned(book1[(low>>8)&511])<<16);
                const unsigned hi=book0[high&255]|(unsigned(book1[(high>>8)&511])<<16);
                *reinterpret_cast<uint2*>(w+swizzle<C>(row,col))=make_uint2(lo,hi);
            } else {
                *reinterpret_cast<uint2*>(w + swizzle<C>(row, col)) =
                    packed::packed_octet_words<Format>(tile, tile_row, tile_col, tile_width);
            }
        }
        __syncthreads();
        // The expanded weight tile lives separately from the packed staging
        // buffer. Refill that buffer while the warps contract the current tile.
        if constexpr (ReusePackedStage) {
            if (base + C < K) stage(slot ^ 1, base + C);
        }
        if (warp_token < count) {
            #pragma unroll
            for (int k = 0; k < C; k += 32) {
                const int quad = lane / 8;
                const int ai = warp_row + (lane % 8) + (quad % 2) * 8;
                const int aj = k + quad / 2 * 16;
                unsigned a[RowTiles][4];
                #pragma unroll
                for (int m=0; m<RowTiles; ++m) {
                    auto& r=a[m];
                    if constexpr (Direct) {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int row = warp_row + m * 16 * RowWarps + lane / 4 + (i % 2) * 8;
                            const int col = k + (i / 2) * 16 + (lane % 4) * 4;
                            const auto bits = *reinterpret_cast<const unsigned short*>(tile.codes + row * QB + col / 2);
                            const unsigned flags = tile.groups[row * RB + col / 16];
                            r[i] = packed::packed_group<4, true>(bits, (flags >> ((lane % 4) * 2)) & 3);
                        }
                    } else {
                    common::ldmatrix_x4(r[0],r[1],r[2],r[3], common::smem_addr(
                        w + swizzle<C>(ai+m*16*RowWarps, aj)));
                    }
                }
                #pragma unroll
                for (int half=0; half<per_warp/8; ++half) {
                    if (warp_token+half*8 >= count) continue;
                    const int bi=warp_token+half*8+lane%8, bj=k+(quad%2)*16;
                    unsigned b0,b1;
                    common::ldmatrix_x2(b0,b1,common::smem_addr(x[slot]+swizzle<C>(bi,bj)));
                    #pragma unroll
                    for (int m=0; m<RowTiles; ++m) {
                        auto& c=output[m][half];
                        auto& r=a[m];
                        common::mma_s8(c[0],c[1],c[2],c[3],r[0],r[1],r[2],r[3],b0,b1);
                    }
                }
            }
        }
        if constexpr (!ReusePackedStage) __syncthreads();
        if constexpr (!ReusePackedStage) {
            if (base + 2 * C < K) stage(slot, base + 2 * C);
        }
    }

    if (warp_token >= count) return;
    int rows[2][RowTiles];
    float gains[2][RowTiles];
    #pragma unroll
    for (int high = 0; high < 2; ++high) {
        #pragma unroll
        for (int m = 0; m < RowTiles; ++m) {
            const int row = warp_row + m * 16 * RowWarps + lane / 4 + high * 8;
            rows[high][m] = weight_row(row);
            gains[high][m] = __bfloat162float(static_cast<const B*>(weights.scales)[rows[high][m]]);
        }
    }
    #pragma unroll
    for (int half = 0; half < per_warp / 8; ++half) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int token = warp_token + half * 8 + lane % 4 * 2 + j;
            if (token >= count) continue;
            const int index = source[token];
            const float scale = activations.scales[index];
            float sums[2][RowTiles];
            #pragma unroll
            for (int high = 0; high < 2; ++high) {
                #pragma unroll
                for (int m = 0; m < RowTiles; ++m)
                    sums[high][m] = float(output[m][half][j + 2 * high]) * scale;
            }
            for (int i = 0; i < activations.outliers.counts[index]; ++i) {
                const int at = index * 32 + i;
                const int column = activations.outliers.columns[at];
                const float value = activations.outliers.values[at];
                #pragma unroll
                for (int high = 0; high < 2; ++high) {
                    #pragma unroll
                    for (int m = 0; m < RowTiles; ++m) {
                        const int code = packed::packed_code<Format>(weights, rows[high][m], column, K);
                        sums[high][m] = fmaf(float(code), value, sums[high][m]);
                    }
                }
            }
            #pragma unroll
            for (int high = 0; high < 2; ++high) {
                B values[RowTiles];
                #pragma unroll
                for (int m = 0; m < RowTiles; ++m) {
                    const int row = warp_row + m * 16 * RowWarps + lane / 4 + high * 8;
                    values[m] = __float2bfloat16_rn(sums[high][m] * gains[high][m]);
                    if constexpr (!pair)
                        result[std::int64_t(first + token) * N + row_base + row] = values[m];
                }
                if constexpr(pair) {
                    const float g=__bfloat162float(values[0]);
                    const B silu=__float2bfloat16_rn(g/(1.f+expf(-g)));
                    result[std::int64_t(first+token)*S::intermediate+row_base+warp_row+lane/4+high*8]=
                        __float2bfloat16_rn(__bfloat162float(silu)*__bfloat162float(values[1]));
                }
            }
        }
    }
#endif
}

#include "shifter/regions/shared/hip/moe/kernels/cuda/groupwise_int/direct_gemm.cuh"
#include "shifter/regions/shared/hip/moe/kernels/cuda/groupwise_int/direct_gemm_wmma.cuh"

// Persistent direct-decode grouped GEMM (direct_gemm.cuh) for wide prefill: fragment-ordered activations,
// Dynamically claimed (job, row-block) items, with the token tile chosen for the packed formats.
constexpr int kDirectTokens = 96;
constexpr int kDirectWarps = 8;

template<PackedRowEncoding Code, bool Down, int Warps = kDirectWarps, int Tokens = kDirectTokens, int CTAS = 2, bool Flat = false>
void launch_direct_t(PackedRows packed, const group::GroupedStorage& groups, int* job_meta, int* counter,
                     const PquantA8Workspace& activations, Tensor& result, CudaExecutionView exec,
                     int rb_first = 0, int rb_count = 0, const unsigned* signed_codebook = nullptr) {
    using Cfg = direct::PConfig<Code, Down, Warps, Tokens>;
    if (!rb_count) rb_count = Cfg::row_blocks;
    const int sms = shifter_native::ops::common::per_device([] {
        int device = 0;
        CUDA_CHECK(hipGetDevice(&device));
        return usable_multiprocessors(device);
    });
    const auto run = [&]<bool SlotBacked, bool SignedBook = false>() {
        using Pipeline = direct::WmmaPipeline<Code, Down, Warps, Tokens, SlotBacked, Flat>;
        constexpr bool register_weights = Pipeline::register_weights;
        constexpr bool single_slot = Pipeline::single_slot;
        constexpr int book_bytes = SignedBook ? direct::kSignedSiq300Entries * sizeof(unsigned) - Cfg::book_bytes : 0;
        constexpr int epilogue_bytes = SignedBook ? Cfg::epi_bytes / 2 : Pipeline::epilogue_bytes;
        constexpr int shared_bytes = (single_slot ? 1 : 2) * (Cfg::x_bytes + (register_weights ? Warps * Pipeline::turned_bytes : Cfg::w_bytes)) +
            (single_slot ? epilogue_bytes : 0) + Cfg::meta_bytes + book_bytes + Pipeline::decode_table_bytes;
        // gfx12: the WMMA form of the direct kernel (direct_gemm_wmma.cuh), same items and layout.
        auto kernel = direct::direct_persistent_wmma<Code, Down, Warps, Tokens, CTAS, SlotBacked, SignedBook, Flat>;
        shifter_native::ops::common::per_device([&] {
            CUDA_CHECK(hipFuncSetAttribute(reinterpret_cast<const void*>(kernel), hipFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
            return 0;
        });
        // Single-slot jobs fit three CTAs (24 waves, within 7 waves per SIMD at the kernel's VGPR count) in a WGP's
        // 128 KiB of shared memory instead of two.
        constexpr int resident = (single_slot || (register_weights && 3 * shared_bytes <= 128 * 1024)) ? 3 : CTAS;
        static_assert(!SignedBook || 3 * shared_bytes <= 128 * 1024);
        // Use the same job capacity as the grouping workspace. The kernel skips jobs outside the actual count.
        const int blocks = Pipeline::static_jobs ? (result.ne[1] / Tokens + S::experts) * rb_count : sms * resident;
        kernel<<<blocks, Cfg::threads, shared_bytes, exec.stream()>>>(packed, groups, job_meta, activations,
            static_cast<B*>(result.data), counter, rb_first, rb_count, signed_codebook);
    };
    if constexpr (Flat) run.template operator()<false>();
    else if (packed.expert_slots) run.template operator()<true>();
    else if constexpr (!Down && Tokens == 128 && Code == PackedRowEncoding::SIQ300) {
        if (signed_codebook) run.template operator()<false, true>();
        else run.template operator()<false>();
    }
    else run.template operator()<false>();
    CUDA_CHECK(hipGetLastError());
}

// Direct tile geometries: wider jobs for high-volume SIQ3 experts, narrower
// tiles when experts receive few tokens.
template<PackedRowEncoding Code, bool Down>
void launch_direct(PackedRows packed, const group::GroupedStorage& groups, int* job_meta, int* counter,
                   const PquantA8Workspace& activations, Tensor& result, CudaExecutionView exec,
                   int tile_tokens, int rb_first, int rb_count, const unsigned* signed_codebook) {
    if constexpr (direct::kFlatLayout<Code, Down>) {
        if (packed.tile_columns != 128) {   // the narrow pass's layout
            const auto flat = [&]<int Warps, int Tokens, int CTAS>(int scale) {
                launch_direct_t<Code, Down, Warps, Tokens, CTAS, true>(packed, groups, job_meta, counter, activations, result, exec,
                                                                              rb_first * scale, rb_count * scale);
            };
            if (tile_tokens == 128) flat.template operator()<8, 128, 2>(1);
            else if (tile_tokens == 96) flat.template operator()<8, 96, 2>(1);
            else if (tile_tokens == 32) flat.template operator()<8, 32, 3>(1);
            else flat.template operator()<4, 16, 6>(2);
            return;
        }
    }
    if (tile_tokens == 128) launch_direct_t<Code, Down, 8, 128, 2>(packed, groups, job_meta, counter, activations, result, exec,
        rb_first, rb_count, signed_codebook);
    else if (tile_tokens == 96) launch_direct_t<Code, Down>(packed, groups, job_meta, counter, activations, result, exec, rb_first, rb_count);
    else if (tile_tokens == 32) launch_direct_t<Code, Down, 8, 32, 3>(packed, groups, job_meta, counter, activations, result, exec,
        rb_first, rb_count);
    else launch_direct_t<Code, Down, 4, 16, 6>(packed, groups, job_meta, counter, activations, result, exec,
        rb_first * 2, rb_count * 2);
}

// The direct kernels for any routed codec; false when the codec has none.
template<bool Down>
bool launch_direct_any(PackedRowEncoding format, PackedRows packed, const group::GroupedStorage& groups, int* job_meta,
                       int* counter, const PquantA8Workspace& activations, Tensor& result,
                       CudaExecutionView exec, int tile_tokens, int rb_first, int rb_count,
                       const unsigned* signed_codebook = nullptr) {
    switch (format) {
#define SHIFTER_DIRECT_CASE(E) case PackedRowEncoding::E: \
        launch_direct<PackedRowEncoding::E, Down>(packed, groups, job_meta, counter, activations, result, exec, \
                                                  tile_tokens, rb_first, rb_count, signed_codebook); return true;
        SHIFTER_DIRECT_CASE(SQ4) SHIFTER_DIRECT_CASE(SQ5) SHIFTER_DIRECT_CASE(SQ6) SHIFTER_DIRECT_CASE(SQ8)
        SHIFTER_DIRECT_CASE(SIQ425) SHIFTER_DIRECT_CASE(SIQ300) SHIFTER_DIRECT_CASE(SIQ350)
#undef SHIFTER_DIRECT_CASE
        default: return false;
    }
}

constexpr bool direct_codec(PackedRowEncoding format) {
    using E = PackedRowEncoding;
    return format == E::SQ4 || format == E::SQ5 || format == E::SQ6 || format == E::SQ8 ||
           format == E::SIQ425 || format == E::SIQ300 || format == E::SIQ350;
}

template<bool Down>
void launch(PackedRows packed, PackedRowEncoding format, const group::GroupedStorage& groups,
            const PquantA8Workspace& activations, int count, int tile_tokens, Tensor& result, CudaExecutionView exec) {
    const int jobs = std::min(count, count / tile_tokens + S::experts);
    auto* dest = static_cast<B*>(result.data);
    const auto run = [&]<PackedRowEncoding Code, bool SlotBacked>() {
        if (tile_tokens >= kTileTokens) {   // paired gate/up schedule
            const dim3 grid(result.ne[0] / (Down ? 128 : 64), jobs);
            if (tile_tokens == 128)
                packed_group_gemm<Code, Down, 128, 64, 128, SlotBacked><<<grid, kThreads, 0, exec.stream()>>>(
                    packed, groups, activations, dest);
            else packed_group_gemm<Code, Down, 128,
                Code == PackedRowEncoding::SQ4 || Code == PackedRowEncoding::SQ5 || Code == PackedRowEncoding::SIQ425 ? 128 : 64,
                64, SlotBacked, true><<<grid, kThreads, 0, exec.stream()>>>(
                packed, groups, activations, dest);
        } else {
            const dim3 grid(result.ne[0] / 64, jobs);
            if (count <= S::experts) {
                const dim3 narrow_grid(result.ne[0] / (Down ? 128 : 64), jobs);
                packed_group_gemm<Code, Down, 128, 128, kNarrowTileTokens, SlotBacked, true>
                    <<<narrow_grid, kThreads, 0, exec.stream()>>>(packed, groups, activations, dest);
                return;
            }
            packed_group_gemm<Code, Down, 64, 128, kNarrowTileTokens, SlotBacked>
                <<<grid, kThreads, 0, exec.stream()>>>(packed, groups, activations, dest);
        }
    };
    const auto dispatch = [&]<bool SlotBacked>() {
        switch (format) {
            case PackedRowEncoding::SQ4: run.template operator()<PackedRowEncoding::SQ4, SlotBacked>(); break;
            case PackedRowEncoding::SQ5: run.template operator()<PackedRowEncoding::SQ5, SlotBacked>(); break;
            case PackedRowEncoding::SQ6: run.template operator()<PackedRowEncoding::SQ6, SlotBacked>(); break;
            case PackedRowEncoding::SQ8: run.template operator()<PackedRowEncoding::SQ8, SlotBacked>(); break;
            case PackedRowEncoding::SIQ425: run.template operator()<PackedRowEncoding::SIQ425, SlotBacked>(); break;
            case PackedRowEncoding::SIQ300: run.template operator()<PackedRowEncoding::SIQ300, SlotBacked>(); break;
            case PackedRowEncoding::SIQ350: run.template operator()<PackedRowEncoding::SIQ350, SlotBacked>(); break;
        }
    };
    if (packed.expert_slots) dispatch.template operator()<true>();
    else dispatch.template operator()<false>();
    CUDA_CHECK(hipGetLastError());
}

// Adds a gated addend to a combined octet with the roundings of a separate pass:
// output = bf16(sum + bf16(addend * bf16(gate))).
template<class Octet>
__device__ __forceinline__ void add_gated(Octet& sum, const Octet& addend, float gate) {
    const float g = __bfloat162float(__float2bfloat16_rn(gate));
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 s = __bfloat1622float2(sum.vals[j]), a = __bfloat1622float2(addend.vals[j]);
        const float lo = __bfloat162float(__float2bfloat16_rn(a.x * g));
        const float hi = __bfloat162float(__float2bfloat16_rn(a.y * g));
        sum.vals[j] = __floats2bfloat162_rn(s.x + lo, s.y + hi);
    }
}

// Combine one column range of the expert partials; used after each half of the direct down GEMM so the
// partials are still L2-resident when they are summed (same per-element arithmetic and order as combine).
// Without an L2 that holds half of the partials the down GEMM runs whole and one combine follows.
template<bool Addend, bool LastUse = false>
__global__ void combine_columns(const B* banks, const int* order, const float* weights, B* output, int tokens,
                                int first_column, int columns, const B* addend, const float* gates) {
    constexpr int pairs = 4;
    struct alignas(16) Octet { __hip_bfloat162 vals[pairs]; };
    const int octet = blockIdx.x * blockDim.x + threadIdx.x;
    if (octet >= tokens * (columns / 8)) return;
    const int token = octet / (columns / 8), route = token * S::top_k;
    const int col = first_column / 8 + octet % (columns / 8);
    Octet sum{};
    int slots[S::top_k];
    #pragma unroll
    for (int r = 0; r < S::top_k; ++r) {
        const int slot = slots[r] = order[route + r];
        const auto scale = __float2bfloat162_rn(weights[route + r]);
        const auto* source = reinterpret_cast<const Octet*>(banks) + std::int64_t(slot) * (S::hidden / 8) + col;
        Octet v;
#if defined(__gfx1200__) || defined(__gfx1201__)
        if constexpr (LastUse) {
            // A wave consumes complete cache lines. Each partial belongs to one route and one column range.
            using Words = unsigned __attribute__((ext_vector_type(4)));
            Words bytes;
            asm volatile("global_load_b128 %0, %1, off scope:SCOPE_DEV th:TH_LOAD_LU\n\t"
                         "s_wait_loadcnt 0" : "=&v"(bytes) : "v"(source) : "memory");
            __builtin_memcpy(static_cast<void*>(&v), &bytes, sizeof(v));
        } else
#endif
        v = *source;
        #pragma unroll
        for (int j = 0; j < pairs; ++j)
            sum.vals[j] = __hadd2_rn(sum.vals[j], __hmul2_rn(v.vals[j], scale));
    }
    const auto at = std::int64_t(token) * (S::hidden / 8) + col;
    if constexpr (Addend) add_gated(sum, reinterpret_cast<const Octet*>(addend)[at], gates[token]);
    reinterpret_cast<Octet*>(output)[at] = sum;
#if SHIFTER_HIP_CUDA_ARCH >= 800
    // The partials are scratch read once: drop their lines from L2 instead of writing them back. A
    // warp covers whole 128-byte lines of one token (combine_parts keeps a range to 32 octets or more).
    __syncwarp(__activemask());
    if (threadIdx.x % 8 == 0) {
        #pragma unroll
        for (int r = 0; r < S::top_k; ++r)
            ((void)0);
    }
#endif
}

template<bool Addend>
__global__ void combine(const B* banks, const int* order, const float* weights, B* output, int n,
                        const B* addend, const float* gates) {
    constexpr int pairs = 4;
    struct alignas(16) Octet { __hip_bfloat162 vals[pairs]; };
    const int octet = blockIdx.x * blockDim.x + threadIdx.x;
    if (octet >= n / 8) return;
    const int route = (octet / (S::hidden / 8)) * S::top_k;
    const int col = octet % (S::hidden / 8);
    Octet sum{};
    #pragma unroll
    for (int r = 0; r < S::top_k; ++r) {
        const int slot = order[route + r];
        const auto scale = __float2bfloat162_rn(weights[route+r]);
        const auto v = reinterpret_cast<const Octet*>(banks)[std::int64_t(slot) * (S::hidden / 8) + col];
        #pragma unroll
        for (int j=0; j<pairs; ++j)
            sum.vals[j] = __hadd2_rn(sum.vals[j], __hmul2_rn(v.vals[j], scale));
    }
    if constexpr (Addend) add_gated(sum, reinterpret_cast<const Octet*>(addend)[octet], gates[route / S::top_k]);
    reinterpret_cast<Octet*>(output)[octet] = sum;
}

} // namespace

PackedRoutedSchedule select_packed_routed_schedule(int tokens, PackedRowEncoding gate_format,
                                                    PackedRowEncoding down_format, int gate_tile, int down_tile,
                                                    const DeviceCapabilities& device) {
    const int count = tokens * S::top_k;
    const bool paired = count >= 2048;   // paired 64-token gate/up tiles win from 256 tokens (SQ4 banks)
    const bool direct_enabled = direct_codec(gate_format) && direct_codec(down_format);
    // Codebook and higher-bit packed formats have different decode costs, so their
    // direct-kernel thresholds and tile sizes differ from the SQ4 schedule.
    constexpr int sq56_min = 512;
    const bool siq = codebook_encoding(gate_format);
    const bool sq56 = gate_format == PackedRowEncoding::SQ5 || gate_format == PackedRowEncoding::SQ6;
    // Codebook banks use direct kernels for narrow batches. SM86 also uses them
    // for SQ4 banks, where the direct schedule is preferred across these widths.
    const bool sq4_direct = gate_format == PackedRowEncoding::SQ4 && device.capability == 86;
    const int direct_min = siq || sq4_direct ? 9 : sq56 ? sq56_min : 768;
    // 128 tokens a tile, but 96 with SQ6, whose decoding leaves too few registers, and with SQ5 up to 4,096 tokens, beside which the
    // shared expert runs.
    const auto either = [&](PackedRowEncoding format) { return gate_format == format || down_format == format; };
    const bool wide_direct = !either(PackedRowEncoding::SQ6) && (tokens > 4096 || !either(PackedRowEncoding::SQ5));
    const int direct_tile = tokens >= 1536 ? (wide_direct ? 128 : kDirectTokens)
                                           : (siq || sq56 || sq4_direct) && tokens < 128 ? 16 : 32;
    const bool narrow_gap = !siq && !sq56 && tokens >= 1408 && tokens < 1536;   // SQ4: the 32-token tile loses here
    constexpr int direct_max = 8192;
    // The narrow pass's layouts have direct kernels only, for every number of tokens.
    const bool flat = gate_tile == kWaveTiles;
    const bool readable = (gate_tile == 128 || flat || (gate_tile == 0 && reads_file_rows(gate_format))) &&
        (down_tile == 128 || (down_tile == 0 && reads_file_rows(down_format)));
    const bool direct = direct_enabled && readable && (flat || (tokens >= direct_min && !narrow_gap && tokens <= direct_max));
    // Narrow batches have few assignments per expert. Use smaller tiles for
    // them while retaining the paired gate/up schedule for larger batches.
    const bool paired_gu = paired || direct || count <= S::experts;   // the direct gate/up epilogue applies SwiGLU itself
    const int tile_tokens = direct ? direct_tile : !paired ? kNarrowTileTokens : tokens > 4096 ? 128 : kTileTokens;
    return {tile_tokens, direct, paired_gu};
}

std::size_t packed_routed_swiglu_workspace(int tokens) {
    const int count = tokens * S::top_k;
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::BF16, {S::hidden, count});
    (void)group::allocate_grouping(layout, tokens, kNarrowTileTokens);
    (void)layout.alloc_bytes(packed_a8_bytes(S::intermediate, count));
    (void)layout.alloc_bytes(sizeof(int) * (count / kNarrowTileTokens + S::experts + 1 + kMaxDownParts));
    (void)layout.alloc(DType::BF16, {2 * S::intermediate, count});
    (void)layout.alloc_bytes(packed_a8_bytes(S::hidden, tokens));
    if (tokens >= 1536) (void)layout.alloc_bytes(direct::kSignedSiq300Entries * sizeof(unsigned));
    return layout.peak_bytes();
}

static __global__ void expand_siq300_sign_table(const unsigned* book, unsigned* expanded) {
    const unsigned index = threadIdx.x + blockIdx.x * blockDim.x;
    const unsigned magnitudes = book[index & 255u], signs = index >> 8;
    const unsigned selectors = 0x03020100u | ((signs * 0x00810204u) & 0x04040404u);
    const unsigned negated = (0x80808080u - magnitudes) ^ 0x80808080u;
    expanded[index] = __builtin_amdgcn_perm(negated, magnitudes, selectors);
}

// The direct down GEMM writes per-route partials, and combine_columns sums each column range of them
// right after it. Split the columns so a range's partials fit in three quarters of the L2, beside the
// weights streaming through it: otherwise they are written back and read again from DRAM (an RTX 4090
// with 4096-token chunks: 67 MB halves in its 72 MB L2). At least two ranges, at most eight (whole
// 128-byte lines per warp in combine_columns).
int combine_parts(int count, std::size_t l2) {
    const auto bytes = std::size_t(count) * S::hidden * sizeof(B);
    if (bytes / kMaxDownParts > l2 / 4 * 3) return 1;
    int parts = 2;
    while (parts < kMaxDownParts && std::size_t(count) * (S::hidden / parts) * sizeof(B) > std::size_t(l2) / 4 * 3) parts *= 2;
    return parts;
}

PackedRoutedSchedule packed_routed_swiglu_a8(const Tensor& input, const PackedRows& gate, PackedRowEncoding gate_format,
                            const PackedRows& down, PackedRowEncoding down_format,
                            const ExpertRoutes& routes, Tensor& output, MemoryArena& workspace,
                            CudaExecutionView execution, void* prepared_input,
                            const RoutedCombineCompanion* companion, const RoutedAddend* addend) {
    const int tokens = input.ne[1], count = tokens * S::top_k;
    const auto* addend_values = addend ? static_cast<const B*>(addend->values) : nullptr;
    const auto* addend_gates = addend ? addend->gates : nullptr;
    // HIP dispatch reports the mirrored SM86 code path. The build targets gfx12,
    // and combine_columns selects the last-use instruction in device code.
    const bool last_use = tokens >= 1536 &&
        gate_format == PackedRowEncoding::SIQ300 &&
        (down_format == PackedRowEncoding::SIQ350 || down_format == PackedRowEncoding::SIQ425);
    const auto combine_columns_kernel = last_use
        ? (addend ? combine_columns<true, true> : combine_columns<false, true>)
        : (addend ? combine_columns<true> : combine_columns<false>);
    auto scope = workspace.scope();
    auto values = workspace.alloc(DType::BF16, {S::hidden, count});
    const auto [tile_tokens, direct, paired_gu] = select_packed_routed_schedule(
        tokens, gate_format, down_format, gate.tile_columns, down.tile_columns, execution.capabilities());
    const auto grouping = group::allocate_grouping(workspace, tokens, tile_tokens);
    auto down_input = workspace.alloc_bytes(packed_a8_bytes(S::intermediate, count));
    const int parts = direct ? combine_parts(count, execution.capabilities().l2_bytes) : 0;
    group::DirectJobMap job_map;
    if (direct) {
        const int capacity = count / tile_tokens + S::experts;
        const int counters = 1 + parts;
        auto* jobs = static_cast<int*>(workspace.alloc_bytes(sizeof(int) * (capacity + counters)).data);
        job_map = {jobs, jobs + capacity, counters};
    }
    if (count <= S::experts) {
        group::launch_group_narrow(routes, tile_tokens, grouping, execution, job_map);
    } else {
        group::launch_group_count(routes, {ExpertSubsetKind::All, {}}, grouping, execution);
        group::launch_group_scan(routes, {.columns = tile_tokens}, grouping, execution, job_map);
        group::launch_group_index(routes, grouping, execution);
    }
    {
        auto temporary = workspace.scope();
        auto gu = workspace.alloc(DType::BF16, {(paired_gu ? 1 : 2)*S::intermediate, count});
        auto prepared = prepared_input && !direct
            ? group::channel_quant_storage(prepared_input, tokens, S::hidden)
            : quantize(input, gate.signs, workspace, execution, direct);
        const unsigned* signed_codebook = nullptr;
        if (direct && tile_tokens == 128 && gate_format == PackedRowEncoding::SIQ300 && !gate.expert_slots) {
            auto* table = static_cast<unsigned*>(workspace.alloc_bytes(direct::kSignedSiq300Entries * sizeof(unsigned)).data);
            constexpr int threads = 256;
            expand_siq300_sign_table<<<direct::kSignedSiq300Entries / threads, threads, 0, execution.stream()>>>(
                reinterpret_cast<const unsigned*>(gate.first_book), table);
            CUDA_CHECK(hipGetLastError());
            signed_codebook = table;
        }
        if (direct) launch_direct_any<false>(gate_format, gate, grouping, job_map.jobs, job_map.counters, prepared, gu, execution,
                                             tile_tokens, 0, direct::PConfig<PackedRowEncoding::SQ4, false, 8, 96>::row_blocks,
                                             signed_codebook);
        else launch<false>(gate, gate_format, grouping, prepared, count, tile_tokens, gu, execution);
        CUDA_CHECK(prepare_routed_swiglu_a8(gu.data, down.signs, down_input.data, count, execution.stream(), !paired_gu, direct));
    }
    {
        auto prepared = group::channel_quant_storage(down_input.data, count, S::intermediate);
        if (direct) {
            const int row_blocks = S::hidden / 128 / parts, columns = S::hidden / parts;
            for (int h = 0; h < parts; ++h) {
                launch_direct_any<true>(down_format, down, grouping, job_map.jobs, job_map.counters + 1 + h, prepared, values,
                                        execution, tile_tokens, h * row_blocks, row_blocks);
                // The halves write disjoint columns of the partials, so the first half's combine may run beside
                // the second half's GEMM.
                const bool aside = companion && h + 1 < parts;
                if (aside) {
                    companion->half_ready->record(execution.stream());
                    companion->half_ready->wait(companion->execution.stream());
                }
                const auto stream = aside ? companion->execution.stream() : execution.stream();
                if (addend && stream != addend->producer) addend->ready->wait(stream);
                combine_columns_kernel<<<(tokens * columns / 8 + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
                    static_cast<const B*>(values.data), grouping.inverse,
                    static_cast<const float*>(routes.coefficients.data), static_cast<B*>(output.data), tokens,
                    h * columns, columns, addend_values, addend_gates);
                CUDA_CHECK(hipGetLastError());
                if (aside) companion->half_combined->record(companion->execution.stream());
            }
            if (companion && parts > 1) companion->half_combined->wait(companion->join);
            return {tile_tokens, direct, paired_gu};
        }
        launch<true>(down, down_format, grouping, prepared, count, tile_tokens, values, execution);
    }
    if (addend && execution.stream() != addend->producer) addend->ready->wait(execution.stream());
    (addend ? combine<true> : combine<false>)<<<(output.numel() / 8 + kThreads - 1) / kThreads, kThreads, 0,
                                                execution.stream()>>>(
        static_cast<const B*>(values.data), grouping.inverse,
        static_cast<const float*>(routes.coefficients.data), static_cast<B*>(output.data), output.numel(),
        addend_values, addend_gates);
    CUDA_CHECK(hipGetLastError());
    return {tile_tokens, direct, paired_gu};

}

} // namespace shifter_native::ops
