#include "hip/hip_runtime.h"
#include "shifter/kernels/hip/softmax_attention/kernels/causal/int8/protected_query.cuh"
#pragma once
#include "shifter/kernels/hip/common/quant/integer.cuh"
#include "shifter/kernels/hip/kv_cache/kernels/hadamard.cuh"
#include "shifter/kernels/hip/kv_cache/kernels/layout.cuh"
#include "shifter/kernels/hip/softmax_attention/kernels/causal/tile_io.cuh"
#include "shifter/kernels/hip/softmax_attention/kernels/causal/operands.h"
#include "shifter/kernels/hip/softmax_attention/kernels/causal/int8/schedule.cuh"
#include "shifter/kernels/hip/softmax_attention/kernels/causal/partition.h"
#include "shifter/kernels/hip/softmax_attention/kernels/causal/epilogue.cuh"
#include "shifter/kernels/hip/softmax_attention/kernels/softmax.cuh"

namespace shifter_native::ops::detail {

// Native INT8 QK accumulates each G64 group, or the complete vector, in INT32.
// The vector specialization has one shared/register scale slot per row.
// PV dequantizes represented V to FP16 and accumulates in FP32.
template <class Geometry, class Schedule, bool MultiBatch, bool Masked, class CacheInput,
          bool ParallelQueries = false, bool Vector = false>
__launch_bounds__(Schedule::kThreads, Schedule::kMinBlocks) __global__
    void int8_kv_grouped_mma_kernel(
        const __hip_bfloat16* q, CacheInput input, const std::int32_t* pos,
        typename Int8KvCacheView<CacheInput::writes_cache>::Code* cache_k_i8,
        typename Int8KvCacheView<CacheInput::writes_cache>::Code* cache_v_i8,
        typename Int8KvCacheView<CacheInput::writes_cache>::KeyScale* cache_k_scale,
        typename Int8KvCacheView<CacheInput::writes_cache>::ValueScale* cache_v_scale,
        const std::int64_t* block_tables, const std::int32_t* valid_columns,
        const std::int32_t* table_rows, std::int32_t table_stride, std::int32_t full_width,
        std::int32_t logical_capacity, CausalKvPartition partition, float scale, float* partial_acc,
        float* partial_m, float* partial_l, bool protect_query) {
    constexpr int TokenTile            = Schedule::kTokenTile;
    constexpr int WarpsPerCta          = Schedule::kWarps;
    constexpr int KeyBlock             = Schedule::kKeyRows;
    constexpr bool DynamicArena        = Schedule::kDynamicArena;
    constexpr int Wc                   = WarpsPerCta;
    constexpr int RowCount             = TokenTile * Geometry::GroupSize;
    constexpr int RowTiles             = (RowCount + 15) / 16;
    constexpr int Br                   = RowTiles * 16;
    constexpr int Bc                   = KeyBlock;
    constexpr int D                    = 256;
    constexpr int DB16                 = D / 2;
    constexpr int Threads              = Wc * 32;
    constexpr int Groups               = Vector ? 1 : kv::kInt8Groups;
    constexpr int GroupKc              = Vector ? 8 : kv::kInt8Group / 32;
    constexpr int ComputeGroups        = Vector ? 1 : Groups;
    constexpr int QKKs                 = D / 32;
    constexpr int QKNt                 = Bc / 8;
    constexpr int ConsumerWarpsPerTile = Wc / RowTiles;
    constexpr int PVNtPerWarp          = D / (ConsumerWarpsPerTile * 8);
    constexpr int PVKs                 = Bc / 16;
    constexpr int ProducerThreads      = RowTiles * 32;
    constexpr int VLoaderThreads       = Threads - ProducerThreads;
    constexpr float Log2E              = common::kLog2E;
    constexpr unsigned FullMask        = 0xffffffffu;

    static_assert(TokenTile >= 1 && TokenTile * Geometry::GroupSize <= 64);
    static_assert(Bc == 32 || Bc == 64);
    static_assert(RowTiles >= 1 && RowTiles <= 4);
    static_assert(Wc % RowTiles == 0);
    static_assert(PVNtPerWarp == 2 || PVNtPerWarp == 4 || PVNtPerWarp == 8 || PVNtPerWarp == 16);
    static_assert(QKKs == ComputeGroups * GroupKc);

    // Keep Q in a compact dedicated tile so the producer can reload one
    // 64-dimension group at a time instead of carrying all eight fragments in
    // registers across the whole kernel. The main arena holds K i8, V i8, and
    // V FP16 during the key loop.
    __shared__ __align__(16) std::int8_t q_s[Br * D];
    __shared__ __align__(16) std::int8_t static_r_s[DynamicArena ? 16 : 4 * Bc * D];
    extern __shared__ __align__(16) std::int8_t dynamic_r_s[];
    std::int8_t* r_s     = DynamicArena ? dynamic_r_s : static_r_s;
    std::int8_t* q_i8    = q_s;
    float* q_scale_tmp   = reinterpret_cast<float*>(r_s);
    std::int8_t* k_i8    = r_s;
    __hip_bfloat16* q_b16 = reinterpret_cast<__hip_bfloat16*>(q_i8);
    __hip_bfloat16* k_b16 = reinterpret_cast<__hip_bfloat16*>(k_i8);
    std::int8_t* v_i8    = r_s + Bc * D;
    // The shared-selection path uses this space as a second INT8 V tile.
    // The other layouts stage widened values here.
    __half* v_f16        = reinterpret_cast<__half*>(r_s + 2 * Bc * D);
    __shared__ __align__(16) __half p_s[Br * Bc];
    __shared__ float alpha_s[Br];
    __shared__ __align__(16) __half k_scale_s[Bc * Groups];
    constexpr bool SharedSelection = requires { input.groups; input.stride; };
    // The shared-selection QK/softmax stage of one row tile is split across QkSplit producer warps, one 16-key
    // tile each; they exchange the tile maximum through LDS.
    constexpr int QkSplit = SharedSelection ? Bc / 16 : 1;
    static_assert(!SharedSelection || (QkSplit == 2 && RowTiles * QkSplit <= Wc));
    __shared__ __align__(16) __half v_scale_s[(SharedSelection ? 2 : 1) * Bc * Groups];

    __shared__ int q_outlier_dim[Vector ? Br : 1];
    __shared__ float q_outlier_residual[Vector ? Br : 1];

    static_assert(!ParallelQueries || !CacheInput::writes_cache);
    const int kv_head      = ParallelQueries ? blockIdx.x % Geometry::KVHeads : blockIdx.x;
    const int column_begin = ParallelQueries ? (blockIdx.x / Geometry::KVHeads) * TokenTile : 0;
    const int tile_tokens = ParallelQueries ? min(TokenTile, full_width - column_begin) : TokenTile;
    const int partial_width = full_width;
    const int partial_begin = column_begin;
    const int split         = static_cast<int>(blockIdx.y);
    const int batch         = MultiBatch ? static_cast<int>(blockIdx.z) : 0;
    const int split_count   = static_cast<int>(gridDim.y);
    const int tid           = static_cast<int>(threadIdx.x);
    // The shared-selection QK/softmax stage is done by the first RowTiles * QkSplit warps (two waves per row tile, one
    // 16-key tile each). Co-resident CTAs would put those producers on the same SIMDs, so alternate which warps
    // produce between CTAs that dispatch 64 apart.
#ifndef GROUPED_PRODUCER_FLIP
#define GROUPED_PRODUCER_FLIP 3
#endif
    const int warp          = (tid >> 5) ^ (SharedSelection ? GROUPED_PRODUCER_FLIP * static_cast<int>((blockIdx.x >> 6) & 1) : 0);
    const int lane          = tid & 31;

    int valid_tokens = tile_tokens;
    if constexpr (Masked) {
        const int remaining = valid_columns[batch] - column_begin;
        valid_tokens        = remaining <= 0 ? 0 : min(remaining, tile_tokens);
    }
    std::int64_t column_base = column_begin;
    if constexpr (MultiBatch) { column_base += static_cast<std::int64_t>(batch) * full_width; }
    q += static_cast<std::int64_t>(256) * Geometry::QHeads * column_base;
    const int last_pos = pos[(MultiBatch ? batch * full_width : 0) + full_width - 1];
    pos += column_base;
    static_assert(!Vector || !CacheInput::writes_cache, "vector append uses the owned writer");
    if constexpr (CacheInput::writes_cache) {
        input.k += static_cast<std::int64_t>(256) * Geometry::KVHeads * column_base;
        input.v += static_cast<std::int64_t>(256) * Geometry::KVHeads * column_base;
    }
    const int table_row = table_rows == nullptr ? 0 : table_rows[batch];
    const std::int64_t* block_table =
        block_tables + static_cast<std::int64_t>(table_row) * table_stride;
    if constexpr (MultiBatch) {
        partial_acc +=
            static_cast<std::int64_t>(batch) * 256 * Geometry::QHeads * partial_width * split_count;
        partial_m +=
            static_cast<std::int64_t>(batch) * Geometry::QHeads * partial_width * split_count;
        partial_l +=
            static_cast<std::int64_t>(batch) * Geometry::QHeads * partial_width * split_count;
    }

    if (valid_tokens == 0) return; // Merge writes exact zero for masked columns.
    if (pos[0] < 0 || last_pos < 0 || last_pos >= logical_capacity) return;
    constexpr bool Indexed = requires { input.selected; input.stride; };
    static_assert(!Indexed || (TokenTile == 1 && ParallelQueries && Vector));
    static_assert(!SharedSelection || (ParallelQueries && Vector));
    constexpr bool CompactSelection = [] {
        if constexpr (Indexed) return CacheInput::block_width > 1;
        return false;
    }();
    constexpr bool WarpKvAddressing = Bc == 32 && (SharedSelection || CompactSelection);
    const int* selection = nullptr;
    int window = last_pos + 1;
    if constexpr (Indexed) {
        selection = input.selected + column_base * input.stride;
        window = selection[input.stride - 1];
    }
    const int2* blocks = nullptr;
    if constexpr (SharedSelection) {
        blocks = input.groups + (column_begin / TokenTile) * input.stride;
        window = 4 * blocks[input.stride - 1].x;
    }
    const auto physical_position = [&](int key) {
        if constexpr (SharedSelection) return 4 * blocks[key / 4].x + key % 4;
        else if constexpr (Indexed) {
            constexpr int block_width = CacheInput::block_width;
            return block_width * selection[key / block_width] + key % block_width;
        }
        else return key;
    };
    // Per-key query masks (one byte per key) and, for protected queries, the K code at each row's outlier dimension
    // laid out [row][key]; the QK epilogue reads eight consecutive keys of either with one LDS load.
    __shared__ __align__(8) std::uint8_t tile_masks[SharedSelection ? Bc : 1];
    __shared__ __align__(8) std::int8_t outlier_codes_s[SharedSelection ? Br * Bc : 1];
    __shared__ float tmax_s[SharedSelection ? QkSplit * Br : 1];
    // Per row: the first key tile's summed probabilities (4), then the second tile's two half-row partial sums (2x4).
    __shared__ __align__(16) float psum_s[SharedSelection ? Br * 12 : 1];
    const auto matches_query = [&](int key, int token, int position) {
        if constexpr (SharedSelection)
            return (tile_masks[key % Bc] & (1u << token)) != 0;
        else return key <= position;
    };
    const int active_split_count = partition.active(window);
    if (split >= active_split_count) return;
    const int logical_tiles    = common::div_up(window, Bc);
    const int first_owned_tile = split * logical_tiles / active_split_count;
    const int end_owned_tile   = (split + 1) * logical_tiles / active_split_count;
    const int split_start      = first_owned_tile * Bc;
    const int split_end        = min(end_owned_tile * Bc, window);
    const int first_tile       = split_start;
    const int key_blocks       = common::div_up(split_end - first_tile, Bc);

    if constexpr (CacheInput::writes_cache) {
        // Decompose H256 as H4 over four independently transformed H64 groups. The existing
        // (token, group) warp schedule computes all H64 fragments in parallel; the FP32 main arena
        // is the exchange point for the final H4 stage. This retains the complete transform's
        // butterfly/rounding order while shortening the fused append critical path. V stays in
        // the original coordinates and retains the existing G64 codec.
        float* k_h64_s = reinterpret_cast<float*>(r_s);
        for (int pair = warp; pair < valid_tokens * Groups; pair += Wc) {
            const int token    = pair / Groups;
            const int grp      = pair - token * Groups;
            const int position = pos[token];
            if (position < split_start || position >= split_end) { continue; }
            const int d0            = grp * kv::kInt8Group + lane;
            const int d1            = d0 + 32;
            const std::int64_t src0 = causal_new_index<Geometry>(kv_head, d0, token);
            const std::int64_t src1 = causal_new_index<Geometry>(kv_head, d1, token);
            float k_h64[2] = {__bfloat162float(input.k[src0]), __bfloat162float(input.k[src1])};
            kv::hadamard_d64_fragment_inplace(k_h64, lane);
            k_h64_s[token * D + d0] = k_h64[0];
            k_h64_s[token * D + d1] = k_h64[1];
        }
        __syncthreads();

        for (int pair = warp; pair < valid_tokens * Groups; pair += Wc) {
            const int token    = pair / Groups;
            const int grp      = pair - token * Groups;
            const int position = pos[token];
            if (position < split_start || position >= split_end) { continue; }
            const std::int64_t record_offset = block_table[position >> kv::kPageShift];
            const int page_offset            = position & kv::kPageMask;
            const int d0                     = grp * kv::kInt8Group + lane;
            const int d1                     = d0 + 32;
            const std::int64_t src0          = causal_new_index<Geometry>(kv_head, d0, token);
            const std::int64_t src1          = causal_new_index<Geometry>(kv_head, d1, token);

            float k_out[2];
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int dh   = lane + half * 32;
                const float x0 = k_h64_s[token * D + dh];
                const float x1 = k_h64_s[token * D + kv::kInt8Group + dh];
                const float x2 = k_h64_s[token * D + 2 * kv::kInt8Group + dh];
                const float x3 = k_h64_s[token * D + 3 * kv::kInt8Group + dh];
                k_out[half] =
                    kv::normalized_hadamard_d256_group_value_from_h64(x0, x1, x2, x3, grp);
            }

            const float kv0    = k_out[0];
            const float kv1    = k_out[1];
            const float vv0    = __bfloat162float(input.v[src0]);
            const float vv1    = __bfloat162float(input.v[src1]);
            float kamax        = fmaxf(fabsf(kv0), fabsf(kv1));
            float vamax        = fmaxf(fabsf(vv0), fabsf(vv1));
            kamax              = common::warp_max(kamax, FullMask);
            vamax              = common::warp_max(vamax, FullMask);
            const auto k_quant = common::int8_fp16_scale(kamax);
            const auto v_quant = common::int8_fp16_scale(vamax);
            cache_k_i8[kv::Int8G64Layout::code_offset(record_offset, kv_head, d0, page_offset)] =
                common::int8_quant_code(kv0, k_quant.inverse_scale);
            cache_k_i8[kv::Int8G64Layout::code_offset(record_offset, kv_head, d1, page_offset)] =
                common::int8_quant_code(kv1, k_quant.inverse_scale);
            cache_v_i8[kv::Int8G64Layout::code_offset(record_offset, kv_head, d0, page_offset)] =
                common::int8_quant_code(vv0, v_quant.inverse_scale);
            cache_v_i8[kv::Int8G64Layout::code_offset(record_offset, kv_head, d1, page_offset)] =
                common::int8_quant_code(vv1, v_quant.inverse_scale);
            if (lane == 0) {
                const std::int64_t so =
                    kv::Int8G64Layout::scale_offset(record_offset, kv_head, grp, page_offset);
                cache_k_scale[so] = k_quant.scale;
                cache_v_scale[so] = v_quant.scale;
            }
        }
        __syncthreads();
    }

    for (int i = tid; i < Br * D; i += Threads) { q_i8[i] = 0; }
    for (int i = tid; i < RowCount * Groups; i += Threads) { q_scale_tmp[i] = 0.0f; }
    __syncthreads();

    for (int row = warp; row < RowCount; row += Wc) {
        int q_head = 0;
        int token  = 0;
        causal_row_to_qt<Geometry>(row, kv_head, q_head, token);
        float q_values[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d = lane + 32 * r;
            q_values[r] = token < valid_tokens
                              ? __bfloat162float(q[causal_q_index<Geometry>(q_head, d, token)])
                              : 0.0f;
        }
        kv::normalized_hadamard_d256_inplace(q_values, lane);
        if constexpr (Vector) {
            float peak = 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) peak = fmaxf(peak, fabsf(q_values[r]));
            int outlier_dim = 0;
            float outlier = 0.0f;
            if (protect_query) {
                remove_query_peak(q_values,lane,peak,outlier_dim,outlier);
            }
            peak = common::warp_max(peak, FullMask);
            const float qs = peak > 0.0f ? peak/127.0f : 0.0f;
            const float inverse = qs > 0.0f ? 1.0f/qs : 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r)
                causal_store_query_code(q_i8, row, lane+32*r,
                                        common::int8_quant_code(q_values[r], inverse));
            if (lane == 0) {
                q_scale_tmp[row] = qs;
                if (protect_query) {
                    q_outlier_dim[row] = outlier_dim;
                    q_outlier_residual[row] =
                        outlier - float(common::int8_quant_code(outlier, inverse)) * qs;
                }
            }
        } else {
#pragma unroll
            for (int grp = 0; grp < Groups; ++grp) {
            const int d0    = grp * kv::kInt8Group + lane;
            const int d1    = d0 + 32;
            const float x0  = q_values[2 * grp];
            const float x1  = q_values[2 * grp + 1];
            float amax      = fmaxf(fabsf(x0), fabsf(x1));
            amax            = common::warp_max(amax, FullMask);
            const float qs  = amax > 0.0f ? amax / 127.0f : 0.0f;
            const float inv = qs > 0.0f ? 1.0f / qs : 0.0f;
            causal_store_query_code(q_i8, row, d0, common::int8_quant_code(x0, inv));
            causal_store_query_code(q_i8, row, d1, common::int8_quant_code(x1, inv));
            if (lane == 0) { q_scale_tmp[row * Groups + grp] = qs; }
        }
        }
    }
    __syncthreads();

    const int gid = lane >> 2;
    const int lid = lane & 3;

    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;

    float q_scale_r0[Groups];
    float q_scale_r1[Groups];
    const int qk_row_tile = warp % RowTiles;
    const int qk_key_tile = warp / RowTiles;
    const bool qk_producer = warp < RowTiles * QkSplit;
    const int native_row = qk_row_tile * 16 + (lane & 15);
    const int native_half = lane >> 4;
    float native_q_scale = 0.f;
    if constexpr (SharedSelection) {
        if (qk_producer && native_row < tile_tokens * Geometry::GroupSize)
            native_q_scale = q_scale_tmp[native_row];
    }
    if (!SharedSelection && warp < RowTiles) {
        const int producer_row0 = warp * 16 + gid;
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            float qs0     = (lid == 0 && producer_row0 < tile_tokens * Geometry::GroupSize)
                                ? q_scale_tmp[producer_row0 * Groups + g]
                                : 0.0f;
            float qs1     = (lid == 0 && producer_row0 + 8 < RowCount)
                                ? q_scale_tmp[(producer_row0 + 8) * Groups + g]
                                : 0.0f;
            q_scale_r0[g] = __shfl_sync(FullMask, qs0, gid * 4);
            q_scale_r1[g] = __shfl_sync(FullMask, qs1, gid * 4);
        }
    }
    __syncthreads();

    using common::mma_detail::v8f;
    using common::mma_detail::v8h;
    v8f native_pv[SharedSelection ? PVNtPerWarp / 2 : 1]{};
    float acc[PVNtPerWarp][4];
#pragma unroll
    for (int n = 0; n < PVNtPerWarp; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[n][i] = 0.0f; }
    }

    float m0 = -HIP_INF_F, m1 = -HIP_INF_F;
    float l0 = 0.0f, l1 = 0.0f;

    float native_max = -HIP_INF_F;
    float native_sum = 0.f;

    // The producer waves reuse these query operands for every key tile.
    uint4 native_query[SharedSelection ? D / 32 : 1];
    if constexpr (SharedSelection) {
        if (qk_producer) {
#pragma unroll
            for (int s = 0; s < D / 32; ++s) {
                const int segment = 2 * s + native_half;
                const int offset = native_row * D + 2 * common::swizzle_xor_64(native_row, 8 * segment);
                native_query[s] = common::load_vec<uint4>(q_i8 + offset);
            }
        }
    }

    auto issue_kv_tile = [&](int tile_k0, std::int64_t record_offset, int value_buffer) {
        auto* tile_v_i8 = v_i8 + (SharedSelection ? value_buffer * Bc * D : 0);
        auto* tile_v_scale = v_scale_s + (SharedSelection ? value_buffer * Bc * Groups : 0);
        std::int64_t lane_page = 0;
        int lane_position = 0;
        if constexpr (WarpKvAddressing) {
            const int key = tile_k0 + lane;
            if (key >= split_start && key < split_end) {
                lane_position = physical_position(key);
                lane_page = block_table[lane_position >> kv::kPageShift];
            }
        }
        if constexpr (SharedSelection) {
            if (tid < Bc) {
                const int key = tile_k0 + tid;
                tile_masks[tid] = key < split_end ? (unsigned(blocks[key / 4].y) >> (8 * (key % 4))) & 255u : 0;
            }
        }
        for (int key_l = tid; key_l < Bc; key_l += Threads) {
            const int key = tile_k0 + key_l;
            if (key >= split_start && key < split_end) {
                const int physical = physical_position(key);
                const auto record = Indexed || SharedSelection ? block_table[physical >> kv::kPageShift] : record_offset;
                if constexpr(Vector){
                    const auto off=kv::Int8VectorLayout::scale_offset(record,kv_head,physical&kv::kPageMask);
                    const auto ks=cache_k_scale[off],vs=cache_v_scale[off];
#pragma unroll
                    for(int g=0;g<Groups;++g){k_scale_s[key_l*Groups+g]=ks;tile_v_scale[key_l*Groups+g]=vs;}
                }else{
                const std::int64_t off =
                    kv::Int8G64Layout::scale_offset(record, kv_head, 0, physical & kv::kPageMask);
                common::cp_async<8>(&k_scale_s[key_l * Groups], &cache_k_scale[off]);
                common::cp_async<8>(&tile_v_scale[key_l * Groups], &cache_v_scale[off]);
                }
            } else {
                if constexpr (Vector) {
                    k_scale_s[key_l] = __float2half_rn(0.0f);
                    tile_v_scale[key_l] = __float2half_rn(0.0f);
                } else {
                    common::store_vec(&k_scale_s[key_l * Groups], make_int2(0, 0));
                    common::store_vec(&tile_v_scale[key_l * Groups], make_int2(0, 0));
                }
            }
        }
#pragma unroll 1
        for (int chunk = tid; chunk < Bc * (D / 16); chunk += Threads) {
            const int key_l = chunk / (D / 16);
            const int dc    = chunk - key_l * (D / 16);
            const int d     = dc * 16;
            const int key   = tile_k0 + key_l;
            int physical = 0;
            std::int64_t record = record_offset;
            if constexpr (WarpKvAddressing) {
                physical = __shfl_sync(0xffffffffu, lane_position, key_l);
                record = __shfl_sync(0xffffffffu, lane_page, key_l);
            }
            if (key >= split_start && key < split_end) {
                if constexpr (!WarpKvAddressing) {
                    physical = physical_position(key);
                    if constexpr (Indexed || SharedSelection) record = block_table[physical >> kv::kPageShift];
                }
                const std::int64_t off =
                    kv::Int8G64Layout::code_offset(record, kv_head, d, physical & kv::kPageMask);
                std::int8_t* dst = &k_i8[key_l * D + common::swizzle_xor_64(key_l, dc * 8) * 2];
                common::cp_async<16>(dst, &cache_k_i8[off]);
                common::cp_async<16>(&tile_v_i8[key_l * D + d], &cache_v_i8[off]);
            } else {
                std::int8_t* dst = &k_i8[key_l * D + common::swizzle_xor_64(key_l, dc * 8) * 2];
                common::store_vec(dst, make_int4(0, 0, 0, 0));
                common::store_vec(&tile_v_i8[key_l * D + d], make_int4(0, 0, 0, 0));
            }
        }
        common::cp_commit();
    };

    // gfx12 has no asynchronous global-to-LDS copy, so cp_async above is a synchronous load/store pair and its
    // latency (descriptor, page table, then data) is fully exposed. The shared-selection path therefore runs a
    // two-stage software pipeline: while tile kb is processed, the K/V codes and scales of tile kb + 1 travel
    // through registers and are written to LDS after the QK barrier; the descriptor and page-table loads of
    // tile kb + 2 overlap the QK and PV products of tile kb.
    constexpr int kStageChunks = Bc * (D / 16);
    // Shared selection stages V transposed: a tile is eight key-quad planes of D words, each word holding one
    // dimension of four consecutive keys. Odd planes are rotated by 16 words so that the two half-waves of a PV
    // fragment read disjoint banks; a thread's eight transposed words are contiguous and stored as two vectors.
    static_assert(!SharedSelection || (Bc == 32 && Threads == 256));
    std::int8_t* const v_t = v_i8;
    constexpr int kStageChunksPer = (kStageChunks + Threads - 1) / Threads;
    constexpr int kOutlierPer = (Br * Bc + Threads - 1) / Threads;
    static_assert(!SharedSelection || (Threads % Bc == 0 && Br * Bc % Threads == 0));
    struct KvStage { uint4 k[kStageChunksPer]; uint2 vt[4]; __half ks, vs; unsigned mask;
                     std::int8_t outlier[kOutlierPer]; };
    // The outlier dimension of the rows this thread gathers for (row = (tid + i * Threads) / Bc).
    int outlier_dims[kOutlierPer] = {};
    if constexpr (SharedSelection) {
        if (protect_query) {
#pragma unroll
            for (int i = 0; i < kOutlierPer; ++i) outlier_dims[i] = q_outlier_dim[(tid + i * Threads) / Bc];
        }
    }
    struct KeyAddress { int2 block; int position; std::int64_t page; std::int64_t code_base; bool live; };
    // Stage A1: the lane of key tile_k0 + lane reads its four-token block descriptor.
    const auto load_key_block = [&](KeyAddress& a, int tile_k0) {
        a.live = tile_k0 + lane < split_end;
        a.block = a.live ? blocks[(tile_k0 + lane) / 4] : make_int2(0, 0);
    };
    // Stage A2: resolve the physical position and the page record of that key.
    const auto load_key_page = [&](KeyAddress& a, int tile_k0) {
        a.position = a.live ? 4 * a.block.x + (tile_k0 + lane) % 4 : 0;
        a.page = a.live ? block_table[a.position >> kv::kPageShift] : 0;
        // Offset of the first code of this key's K and V rows; a chunk adds its dimension.
        a.code_base = a.live ? kv::Int8G64Layout::code_offset(a.page, kv_head, 0, a.position & kv::kPageMask) : 0;
    };
    // Stage D: global loads of the K/V codes, scales and query mask of the tile.
    const auto fetch_kv_tile = [&](KvStage& g, int tile_k0, const KeyAddress& a) {
        if constexpr (SharedSelection) {
            static_assert(Bc == 32 && D == 256 && (kv::kPageMask + 1) % 4 == 0);
            const auto read_base = [&](int key) {
                const auto address = static_cast<std::uint64_t>(a.code_base);
                const auto lo = static_cast<std::uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(address), key));
                const auto hi = static_cast<std::uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(address >> 32), key));
                return static_cast<std::int64_t>((std::uint64_t(hi) << 32) | lo);
            };
            if (tid < Bc) {
                const int key = tile_k0 + tid;
                g.mask = key < split_end ? (unsigned(a.block.y) >> (8 * (key % 4))) & 255u : 0u;
                g.ks = g.vs = __float2half_rn(0.0f);
                if (a.live) {
                    const auto off = kv::Int8VectorLayout::scale_offset(
                        a.page, kv_head, a.position & kv::kPageMask);
                    g.ks = cache_k_scale[off];
                    g.vs = cache_v_scale[off];
                }
            }
            // This thread's key is lane tid % Bc, so its own descriptor addresses the K code of each row's outlier.
            if (protect_query) {
#pragma unroll
                for (int i = 0; i < kOutlierPer; ++i) {
                    g.outlier[i] = 0;
                    if (a.live) {
                        g.outlier[i] = cache_k_i8[a.code_base + outlier_dims[i]];
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < kStageChunksPer; ++i) {
                const int chunk = tid + i * Threads;
                const int key_l = chunk / (D / 16);
                const int d = (chunk % (D / 16)) * 16;
                // Both keys owned by this wave lie within one aligned four-token block.
                const int pair = __builtin_amdgcn_readfirstlane(key_l & ~1);
                const std::int64_t base = read_base(pair) + (key_l & 1) * D;
                g.k[i] = make_uint4(0, 0, 0, 0);
                if (chunk < kStageChunks && tile_k0 + key_l < split_end) {
                    g.k[i] = *reinterpret_cast<const uint4*>(&cache_k_i8[base + d]);
                }
            }
            // V: this thread owns key quad (tid / 32) and the eight dimensions 8 * (tid % 32) .. + 7. The quad is
            // the same for every lane of the wave, so its descriptors are read with scalar lane reads.
            const int quad_key = 4 * __builtin_amdgcn_readfirstlane(tid >> 5);
            const auto quad_base = read_base(quad_key);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int key_l = quad_key + r;
                g.vt[r] = make_uint2(0, 0);
                if (tile_k0 + key_l < split_end) {
                    g.vt[r] = *reinterpret_cast<const uint2*>(&cache_v_i8[quad_base + r * D + 8 * (tid & 31)]);
                }
            }
        }
    };
    // Write the staged tile to LDS where the synchronous path issued its copy.
    const auto commit_kv_tile = [&](const KvStage& g, int value_buffer) {
        if constexpr (SharedSelection) {
            if (tid < Bc) {
                tile_masks[tid] = static_cast<std::uint8_t>(g.mask);
                k_scale_s[tid] = g.ks;
                v_scale_s[value_buffer * Bc + tid] = g.vs;
            }
            if (protect_query) {
#pragma unroll
                for (int i = 0; i < kOutlierPer; ++i) outlier_codes_s[tid + i * Threads] = g.outlier[i];
            }
#pragma unroll
            for (int i = 0; i < kStageChunksPer; ++i) {
                const int chunk = tid + i * Threads;
                if (chunk < kStageChunks) {
                    const int key_l = chunk / (D / 16);
                    const int dc = chunk % (D / 16);
                    *reinterpret_cast<uint4*>(
                        &k_i8[key_l * D + common::swizzle_xor_64(key_l, dc * 8) * 2]) = g.k[i];
                }
            }
            {
                const auto transpose = [](unsigned w0, unsigned w1, unsigned w2, unsigned w3, unsigned (&o)[4]) {
                    const unsigned t0 = __builtin_amdgcn_perm(w1, w0, 0x05010400u), t1 = __builtin_amdgcn_perm(w1, w0, 0x07030602u);
                    const unsigned t2 = __builtin_amdgcn_perm(w3, w2, 0x05010400u), t3 = __builtin_amdgcn_perm(w3, w2, 0x07030602u);
                    o[0] = __builtin_amdgcn_perm(t2, t0, 0x05040100u); o[1] = __builtin_amdgcn_perm(t2, t0, 0x07060302u);
                    o[2] = __builtin_amdgcn_perm(t3, t1, 0x05040100u); o[3] = __builtin_amdgcn_perm(t3, t1, 0x07060302u);
                };
                unsigned lo[4], hi[4];
                transpose(g.vt[0].x, g.vt[1].x, g.vt[2].x, g.vt[3].x, lo);
                transpose(g.vt[0].y, g.vt[1].y, g.vt[2].y, g.vt[3].y, hi);
                const int quad = tid >> 5;
                auto* dst = reinterpret_cast<uint4*>(&v_t[value_buffer * Bc * D +
                    (quad * D + ((8 * (tid & 31)) ^ (16 * (quad & 1)))) * 4]);
                dst[0] = make_uint4(lo[0], lo[1], lo[2], lo[3]);
                dst[1] = make_uint4(hi[0], hi[1], hi[2], hi[3]);
            }
        }
    };
    KvStage staged;
    KeyAddress next_address;

    std::int64_t record_offset = block_table[first_tile >> kv::kPageShift];
    if constexpr (SharedSelection) {
        KeyAddress first_address;
        load_key_block(first_address, first_tile);
        load_key_page(first_address, first_tile);
        fetch_kv_tile(staged, first_tile, first_address);
        commit_kv_tile(staged, 0);
        if (key_blocks > 1) {
            load_key_block(next_address, first_tile + Bc);
            load_key_page(next_address, first_tile + Bc);
        }
    } else {
        issue_kv_tile(first_tile, record_offset, 0);
        common::cp_wait<0>();
    }
    __syncthreads();

    for (int kb = 0; kb < key_blocks; ++kb) {
        const int k0 = first_tile + kb * Bc;
        if constexpr (SharedSelection) {
            if (kb + 1 < key_blocks) {
                fetch_kv_tile(staged, k0 + Bc, next_address);
                if (kb + 2 < key_blocks) load_key_block(next_address, k0 + 2 * Bc);
            }
        }

        // One warp per row tile produces P and alpha while the remaining warps
        // stream/dequant V.
        if constexpr (SharedSelection) {
            // Keep the native K-by-Q result layout through softmax, as in
            // Radiance's prefill kernel. A lane owns eight scores for one Q.
            using common::mma_detail::v2i;
            using common::mma_detail::v8i;
            const int n = lane & 15;
            const int h = native_half;
            const int kt = qk_key_tile;
            const bool valid = native_row < tile_tokens * Geometry::GroupSize;
            float score[8];
            float tile_max = -HIP_INF_F;
            if (qk_producer) {
                int query_head = 0, token = 0;
                causal_row_to_qt<Geometry>(native_row, kv_head, query_head, token);
                const float residual = valid && protect_query ? q_outlier_residual[native_row] : 0.f;
                v8i dots{};
#pragma unroll
                for (int s = 0; s < D / 32; ++s) {
                    const int segment = 2 * s + h;
                    const auto qv = native_query[s];
                    const int krow = 16 * kt + n;
                    const int ka = krow * D + 2 * common::swizzle_xor_64(krow, 8 * segment);
                    const auto kv = common::load_vec<uint4>(k_i8 + ka);
                    dots = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, v2i{int(kv.x), int(kv.y)}, true, v2i{int(qv.x), int(qv.y)}, dots, false);
                    dots = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, v2i{int(kv.z), int(kv.w)}, true, v2i{int(qv.z), int(qv.w)}, dots, false);
                }
                // The lane's eight keys are consecutive: one 8-byte mask load, one 16-byte scale load and
                // one 8-byte outlier-code load replace 24 scalar LDS reads per tile.
                const uint2 mask8 = *reinterpret_cast<const uint2*>(&tile_masks[16 * kt + 8 * h]);
                const uint4 scale8 = *reinterpret_cast<const uint4*>(&k_scale_s[16 * kt + 8 * h]);
                uint2 code8 = make_uint2(0, 0);
                if (protect_query)
                    code8 = *reinterpret_cast<const uint2*>(&outlier_codes_s[native_row * Bc + 16 * kt + 8 * h]);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int key = 16 * kt + 8 * h + e;
                    float value = -HIP_INF_F;
                    const unsigned mask = ((e < 4 ? mask8.x : mask8.y) >> (8 * (e & 3))) & 255u;
                    if (valid && k0 + key < split_end && (mask & (1u << token))) {
                        const unsigned scale_word = e < 2 ? scale8.x : e < 4 ? scale8.y : e < 6 ? scale8.z : scale8.w;
                        const auto ks = __half2float(__builtin_bit_cast(
                            __half, static_cast<unsigned short>((e & 1) ? scale_word >> 16 : scale_word & 0xffffu)));
                        value = native_q_scale * ks * float(dots[e]);
                        if (protect_query) {
                            const auto code = static_cast<std::int8_t>(((e < 4 ? code8.x : code8.y) >> (8 * (e & 3))) & 255u);
                            value = fmaf(residual, float(code) * ks, value);
                        }
                        value *= scale;
                    }
                    tile_max = fmaxf(tile_max, value);
                    score[e] = value;
                }
                tile_max = fmaxf(tile_max, __shfl_xor_sync(FullMask, tile_max, 16));
                if (h == 0) tmax_s[kt * Br + native_row] = tile_max;
            }
            __syncthreads();
            if (qk_producer) {
                const float block_max = fmaxf(tmax_s[native_row], tmax_s[Br + native_row]);
                const float next_max = fmaxf(native_max, block_max);
                const float alpha = native_max == -HIP_INF_F ? 0.f :
                    causal_exp_difference(native_max, next_max, Log2E);
                float probability[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    probability[e] = (next_max > -HIP_INF_F && score[e] > -HIP_INF_F) ?
                        causal_exp_difference(score[e], next_max, Log2E) : 0.f;
                }
                auto* p = p_s + native_row * Bc + causal_probability_swizzle<Bc>(n, 16 * kt + 8 * h);
                const auto p0 = common::pack_f16x2(probability[0], probability[1]);
                const auto p1 = common::pack_f16x2(probability[2], probability[3]);
                const auto p2 = common::pack_f16x2(probability[4], probability[5]);
                const auto p3 = common::pack_f16x2(probability[6], probability[7]);
                common::store_vec(p, make_uint4(p0, p1, p2, p3));
                // Sum in the original order, ((tile0 low + tile0 high) + tile1 low) + tile1 high, so that the
                // result is bitwise unchanged: the first tile's warp publishes its sum, the second tile's warp
                // publishes its two half-row sums, and the first tile's warp combines them after the barrier.
                float local[4], other[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    local[j] = probability[2 * j] + probability[2 * j + 1];
                    other[j] = __shfl_xor_sync(FullMask, local[j], 16);
                }
                if (h == 0) {
                    if (kt == 0) {
                        *reinterpret_cast<float4*>(&psum_s[native_row * 12]) =
                            make_float4(local[0] + other[0], local[1] + other[1], local[2] + other[2], local[3] + other[3]);
                        alpha_s[native_row] = alpha;
                    } else {
                        *reinterpret_cast<float4*>(&psum_s[native_row * 12 + 4]) =
                            make_float4(local[0], local[1], local[2], local[3]);
                        *reinterpret_cast<float4*>(&psum_s[native_row * 12 + 8]) =
                            make_float4(other[0], other[1], other[2], other[3]);
                    }
                }
                native_max = next_max;
            }
        } else if (warp < RowTiles) {
            const int producer_row_base = warp * 16;
            __half* p_sw                = &p_s[producer_row_base * Bc];
            float score[QKNt][4];
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                score[nt][0] = 0.0f;
                score[nt][1] = 0.0f;
                score[nt][2] = 0.0f;
                score[nt][3] = 0.0f;
            }

#pragma unroll
            for (int g = 0; g < ComputeGroups; ++g) {
                unsigned af[GroupKc][4];
#pragma unroll
                for (int kk = 0; kk < GroupKc; ++kk) {
                    const int k = g * GroupKc + kk;
                    const int acol = k * 16 + a_coloff;
                    common::ldmatrix_x4(af[kk][0], af[kk][1], af[kk][2], af[kk][3],
                        common::smem_addr(&q_b16[(producer_row_base + a_rowoff) * DB16 +
                            common::swizzle_xor_64(producer_row_base + a_rowoff, acol)]));
                }
#pragma unroll
                for (int nt = 0; nt < QKNt; ++nt) {
                    int c[4] = {};
#pragma unroll
                    for (int kk = 0; kk < GroupKc; ++kk) {
                        const int k = g * GroupKc + kk;
                        const int brow = nt * 8 + b_rin;
                        const int bcol = k * 16 + b_koff;
                        unsigned bf[2];
                        common::ldmatrix_x2(bf[0], bf[1],
                            common::smem_addr(&k_b16[brow * DB16 + common::swizzle_xor_64(brow, bcol)]));
                        common::mma_s8(c[0], c[1], c[2], c[3], af[kk][0], af[kk][1],
                                       af[kk][2], af[kk][3], bf[0], bf[1]);
                    }
                    const int keya = nt * 8 + 2 * lid;
                    const int keyb = keya + 1;
                    float ka       = 0.0f;
                    float kb2      = 0.0f;
                    if (gid == 0) {
                        ka  = __half2float(k_scale_s[keya * Groups + g]);
                        kb2 = __half2float(k_scale_s[keyb * Groups + g]);
                    }
                    ka  = __shfl_sync(FullMask, ka, lid);
                    kb2 = __shfl_sync(FullMask, kb2, lid);
                    score[nt][0] += q_scale_r0[g] * ka * static_cast<float>(c[0]);
                    score[nt][1] += q_scale_r0[g] * kb2 * static_cast<float>(c[1]);
                    score[nt][2] += q_scale_r1[g] * ka * static_cast<float>(c[2]);
                    score[nt][3] += q_scale_r1[g] * kb2 * static_cast<float>(c[3]);
                    if constexpr (Vector) {
                        if (protect_query) {
                            // K codes are already resident in this CTA's swizzled MMA tile.
                            const auto correct = [&](int row, int key, float key_scale, float s) {
                                if (row >= RowCount) return s;
                                const int d = q_outlier_dim[row];
                                const int col = 2 * common::swizzle_xor_64(key, d / 2) + d % 2;
                                return fmaf(q_outlier_residual[row],
                                            float(k_i8[key * D + col]) * key_scale, s);
                            };
                            const int row0 = producer_row_base + gid;
                            const int row1 = row0 + 8;
                            score[nt][0] = correct(row0, keya, ka, score[nt][0]);
                            score[nt][1] = correct(row0, keyb, kb2, score[nt][1]);
                            score[nt][2] = correct(row1, keya, ka, score[nt][2]);
                            score[nt][3] = correct(row1, keyb, kb2, score[nt][3]);
                        }
                    }
                }
            }

            const int row0 = producer_row_base + gid;
            const int row1 = row0 + 8;
            int q_head0 = 0, token0 = 0, q_head1 = 0, token1 = 0;
            causal_row_to_qt<Geometry>(row0, kv_head, q_head0, token0);
            causal_row_to_qt<Geometry>(row1, kv_head, q_head1, token1);
            const int qabs0 = (row0 < tile_tokens * Geometry::GroupSize) ? pos[token0] : -1;
            const int qabs1 = (row1 < tile_tokens * Geometry::GroupSize) ? pos[token1] : -1;
            float bm0 = -HIP_INF_F, bm1 = -HIP_INF_F;
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const int col0 = nt * 8 + 2 * lid;
                const int col1 = col0 + 1;
                const int key0 = k0 + col0;
                const int key1 = k0 + col1;
                score[nt][0]   = (row0 < tile_tokens * Geometry::GroupSize && key0 >= split_start &&
                                key0 < split_end && matches_query(key0, token0, qabs0))
                                     ? score[nt][0] * scale
                                     : -HIP_INF_F;
                score[nt][1]   = (row0 < tile_tokens * Geometry::GroupSize && key1 >= split_start &&
                                key1 < split_end && matches_query(key1, token0, qabs0))
                                     ? score[nt][1] * scale
                                     : -HIP_INF_F;
                score[nt][2]   = (row1 < tile_tokens * Geometry::GroupSize && key0 >= split_start &&
                                key0 < split_end && matches_query(key0, token1, qabs1))
                                     ? score[nt][2] * scale
                                     : -HIP_INF_F;
                score[nt][3]   = (row1 < tile_tokens * Geometry::GroupSize && key1 >= split_start &&
                                key1 < split_end && matches_query(key1, token1, qabs1))
                                     ? score[nt][3] * scale
                                     : -HIP_INF_F;
                bm0            = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                bm1            = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
            }
            bm0 = common::warp_max<4>(bm0, FullMask);
            bm1 = common::warp_max<4>(bm1, FullMask);

            const float nm0 = fmaxf(m0, bm0);
            const float nm1 = fmaxf(m1, bm1);
            const float alpha0 =
                (m0 == -HIP_INF_F) ? 0.0f : causal_exp_difference(m0, nm0, Log2E);
            const float alpha1 =
                (m1 == -HIP_INF_F) ? 0.0f : causal_exp_difference(m1, nm1, Log2E);

            float bl0 = 0.0f, bl1 = 0.0f;
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const int col0  = nt * 8 + 2 * lid;
                const int col1  = col0 + 1;
                const float p00 = (nm0 > -HIP_INF_F && score[nt][0] > -HIP_INF_F)
                                      ? causal_exp_difference(score[nt][0], nm0, Log2E)
                                      : 0.0f;
                const float p01 = (nm0 > -HIP_INF_F && score[nt][1] > -HIP_INF_F)
                                      ? causal_exp_difference(score[nt][1], nm0, Log2E)
                                      : 0.0f;
                const float p10 = (nm1 > -HIP_INF_F && score[nt][2] > -HIP_INF_F)
                                      ? causal_exp_difference(score[nt][2], nm1, Log2E)
                                      : 0.0f;
                const float p11 = (nm1 > -HIP_INF_F && score[nt][3] > -HIP_INF_F)
                                      ? causal_exp_difference(score[nt][3], nm1, Log2E)
                                      : 0.0f;
                bl0 += p00 + p01;
                bl1 += p10 + p11;
                p_sw[gid * Bc + causal_probability_swizzle<Bc>(gid, col0)] = __float2half_rn(p00);
                p_sw[gid * Bc + causal_probability_swizzle<Bc>(gid, col1)] = __float2half_rn(p01);
                p_sw[(gid + 8) * Bc + causal_probability_swizzle<Bc>(gid + 8, col0)] =
                    __float2half_rn(p10);
                p_sw[(gid + 8) * Bc + causal_probability_swizzle<Bc>(gid + 8, col1)] =
                    __float2half_rn(p11);
            }
            bl0 = common::warp_sum<4>(bl0, FullMask);
            bl1 = common::warp_sum<4>(bl1, FullMask);

            l0 = l0 * alpha0 + bl0;
            l1 = l1 * alpha1 + bl1;
            m0 = nm0;
            m1 = nm1;
            if (lid == 0) {
                alpha_s[row0] = alpha0;
                alpha_s[row1] = alpha1;
            }
        } else if constexpr (!SharedSelection) {
            const int loader_tid = tid - ProducerThreads;
#pragma unroll 1
            for (int chunk = loader_tid; chunk < Bc * (D / 8); chunk += VLoaderThreads) {
                const int key_l = chunk / (D / 8);
                const int dc    = chunk - key_l * (D / 8);
                const int d     = dc * 8;
                const int key   = k0 + key_l;
                __half* dst     = &v_f16[key_l * D + common::swizzle_xor_64(key_l, d)];
                if (key >= split_start && key < split_end) {
                    const int grp = Vector ? 0 : d >> 6;
                    float vs      = 0.0f;
                    if ((lane & 7) == 0) { vs = __half2float(v_scale_s[key_l * Groups + grp]); }
                    vs                = __shfl_sync(FullMask, vs, grp * 8);
                    const int2 raw    = common::load_vec<int2>(&v_i8[key_l * D + d]);
                    const auto* codes = reinterpret_cast<const std::int8_t*>(&raw);
                    int4 values;
                    values.x = common::pack_f16x2(static_cast<float>(codes[0]) * vs,
                                                  static_cast<float>(codes[1]) * vs);
                    values.y = common::pack_f16x2(static_cast<float>(codes[2]) * vs,
                                                  static_cast<float>(codes[3]) * vs);
                    values.z = common::pack_f16x2(static_cast<float>(codes[4]) * vs,
                                                  static_cast<float>(codes[5]) * vs);
                    values.w = common::pack_f16x2(static_cast<float>(codes[6]) * vs,
                                                  static_cast<float>(codes[7]) * vs);
                    common::store_vec(dst, values);
                } else {
                    common::store_vec(dst, make_int4(0, 0, 0, 0));
                }
            }
        }
        __syncthreads();

        if constexpr (SharedSelection) {
            // The first key tile's producer owns the running row sum (see the summation order above).
            if (warp < RowTiles) {
                const float4 first = *reinterpret_cast<const float4*>(&psum_s[native_row * 12]);
                const float4 low = *reinterpret_cast<const float4*>(&psum_s[native_row * 12 + 4]);
                const float4 high = *reinterpret_cast<const float4*>(&psum_s[native_row * 12 + 8]);
                const float sums[4] = {(first.x + low.x) + high.x, (first.y + low.y) + high.y,
                                       (first.z + low.z) + high.z, (first.w + low.w) + high.w};
                const float block_sum = (sums[0] + sums[2]) + (sums[1] + sums[3]);
                native_sum = native_sum * alpha_s[native_row] + block_sum;
            }
        }

        const bool has_next = kb + 1 < key_blocks;
        if constexpr (SharedSelection) {
            if (has_next) {
                commit_kv_tile(staged, (kb + 1) & 1);
                if (kb + 2 < key_blocks) load_key_page(next_address, k0 + 2 * Bc);
            }
        } else if (has_next) {
            const int next_k0 = k0 + Bc;
            if ((next_k0 & kv::kPageMask) == 0) {
                record_offset = block_table[next_k0 >> kv::kPageShift];
            }
            issue_kv_tile(next_k0, record_offset, (kb + 1) & 1);
        }

        const int consumer_tile     = warp % RowTiles;
        const int consumer_slice    = warp / RowTiles;
        const int consumer_row_base = consumer_tile * 16;
        __half* p_consumer          = &p_s[consumer_row_base * Bc];
        if constexpr (SharedSelection) {
            // A native result lane owns one value dimension and eight queries.
            // Keep that layout until the final stores, and retain the old K order
            // within each independently rounded 16-term product.
            const int output_lane = lane & 15, half = lane >> 4;
#pragma unroll
            for (int n = 0; n < PVNtPerWarp / 2; ++n)
#pragma unroll
                for (int q = 0; q < 8; ++q)
                    native_pv[n][q] *= alpha_s[consumer_row_base + 8 * half + q];
#pragma unroll
            for (int k = 0; k < PVKs; ++k) {
                const int key_base = 16 * k + 8 * half;
                const auto* packed_p = &p_consumer[output_lane * Bc +
                    causal_probability_swizzle<Bc>(output_lane, key_base)];
                const auto raw_p = common::load_vec<uint4>(packed_p);
                const v8h ordered_p = __builtin_bit_cast(v8h,
                    half ? make_uint4(raw_p.z, raw_p.w, raw_p.x, raw_p.y) : raw_p);
#pragma unroll
                for (int n = 0; n < PVNtPerWarp / 2; ++n) {
                    const int value_col = 8 * consumer_slice * PVNtPerWarp + 16 * n + output_lane;
                    v8h values{};
                    // Elements 0..3 come from key quad qa and 4..7 from qb (the order j ^ (4 * half) of the
                    // native layout). A code is exact in FP16 and its product with an FP16 scale rounds once,
                    // exactly as the FP32 product (exact in 19 bits) converted to FP16 does, so packed FP16
                    // arithmetic reproduces the value: (1024 + u) - 1152 = u - 128 with u = code + 128.
                    const int qa = 4 * k + 3 * half, qb = 4 * k + 1 + half;
                    const auto* plane = reinterpret_cast<const unsigned*>(&v_t[(kb & 1) * Bc * D]);
                    const unsigned da = plane[qa * D + (value_col ^ (16 * (qa & 1)))] ^ 0x80808080u;
                    const unsigned db = plane[qb * D + (value_col ^ (16 * (qb & 1)))] ^ 0x80808080u;
                    const uint2 sa = *reinterpret_cast<const uint2*>(&v_scale_s[(kb & 1) * Bc + 4 * qa]);
                    const uint2 sb = *reinterpret_cast<const uint2*>(&v_scale_s[(kb & 1) * Bc + 4 * qb]);
                    using v2h = _Float16 __attribute__((ext_vector_type(2)));
                    const v2h bias = {_Float16(1152.0f), _Float16(1152.0f)};
                    const auto code_pair = [&](unsigned word, unsigned select) {
                        return __builtin_bit_cast(v2h, __builtin_amdgcn_perm(0x64646464u, word, select)) - bias;
                    };
                    const v2h c0 = code_pair(da, 0x05010400u) * __builtin_bit_cast(v2h, sa.x);
                    const v2h c1 = code_pair(da, 0x05030402u) * __builtin_bit_cast(v2h, sa.y);
                    const v2h c2 = code_pair(db, 0x05010400u) * __builtin_bit_cast(v2h, sb.x);
                    const v2h c3 = code_pair(db, 0x05030402u) * __builtin_bit_cast(v2h, sb.y);
                    values = __builtin_bit_cast(v8h, make_uint4(__builtin_bit_cast(unsigned, c0),
                        __builtin_bit_cast(unsigned, c1), __builtin_bit_cast(unsigned, c2),
                        __builtin_bit_cast(unsigned, c3)));
                    native_pv[n] += __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                        ordered_p, values, v8f{});
                }
            }
        } else {
            const float alpha0          = alpha_s[consumer_row_base + gid];
            const float alpha1          = alpha_s[consumer_row_base + gid + 8];
#pragma unroll
            for (int n = 0; n < PVNtPerWarp; ++n) {
                acc[n][0] *= alpha0;
                acc[n][1] *= alpha0;
                acc[n][2] *= alpha1;
                acc[n][3] *= alpha1;
            }

            // All output slices use the same probability fragment for a given
            // key step. Reuse that fragment while preserving each dot's K order.
#pragma unroll
            for (int k = 0; k < PVKs; ++k) {
                unsigned pf[4];
                const int pcol = k * 16 + a_coloff;
                common::ldmatrix_x4(
                    pf[0], pf[1], pf[2], pf[3],
                    common::smem_addr(&p_consumer[a_rowoff * Bc +
                                                  causal_probability_swizzle<Bc>(a_rowoff, pcol)]));
#pragma unroll
                for (int n = 0; n < PVNtPerWarp; n += 2) {
                    const int global_n = consumer_slice * PVNtPerWarp + n;
                    unsigned vf[4];
                    const int vrow = k * 16 + b_koff + b_rin;
                    const int vcol = (global_n + (lane >> 4)) * 8;
                    common::ldmatrix_x4_t(
                        vf[0], vf[1], vf[2], vf[3],
                        common::smem_addr(&v_f16[vrow * D + common::swizzle_xor_64(vrow, vcol)]));
                    common::mma_f16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], pf[0], pf[1], pf[2],
                                    pf[3], vf[0], vf[1]);
                    common::mma_f16(acc[n + 1][0], acc[n + 1][1], acc[n + 1][2], acc[n + 1][3],
                                    pf[0], pf[1], pf[2], pf[3], vf[2], vf[3]);
                }
            }
        }
        if (has_next) { common::cp_wait<0>(); }
        __syncthreads();
    }

    if constexpr (SharedSelection) {
        if (warp < RowTiles && native_half == 0 && native_row < tile_tokens * Geometry::GroupSize) {
            int head = 0, token = 0;
            causal_row_to_qt<Geometry>(native_row, kv_head, head, token);
            const auto index = causal_stat_index<Geometry>(head, partial_begin + token, split, partial_width);
            partial_m[index] = native_max;
            partial_l[index] = native_sum;
        }
    } else if (warp < RowTiles && lid == 0) {
        const int row0 = warp * 16 + gid;
        const int row1 = row0 + 8;
        if (row0 < tile_tokens * Geometry::GroupSize) {
            int q_head = 0;
            int token  = 0;
            causal_row_to_qt<Geometry>(row0, kv_head, q_head, token);
            partial_m[causal_stat_index<Geometry>(q_head, partial_begin + token, split,
                                                  partial_width)] = m0;
            partial_l[causal_stat_index<Geometry>(q_head, partial_begin + token, split,
                                                  partial_width)] = l0;
        }
        if (row1 < tile_tokens * Geometry::GroupSize) {
            int q_head = 0;
            int token  = 0;
            causal_row_to_qt<Geometry>(row1, kv_head, q_head, token);
            partial_m[causal_stat_index<Geometry>(q_head, partial_begin + token, split,
                                                  partial_width)] = m1;
            partial_l[causal_stat_index<Geometry>(q_head, partial_begin + token, split,
                                                  partial_width)] = l1;
        }
    }

    if constexpr (SharedSelection) {
        const int consumer_tile = warp % RowTiles, consumer_slice = warp / RowTiles;
        const int row_begin = consumer_tile * 16 + 8 * (lane >> 4);
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            if (row_begin + q < tile_tokens * Geometry::GroupSize) {
                int q_head = 0, token = 0;
                causal_row_to_qt<Geometry>(row_begin + q, kv_head, q_head, token);
#pragma unroll
                for (int n = 0; n < PVNtPerWarp / 2; ++n) {
                    const int d = (consumer_slice * PVNtPerWarp + 2 * n) * 8 + (lane & 15);
                    const auto dst = causal_partial_index<Geometry>(
                        q_head, d, partial_begin + token, split, partial_width);
                    partial_acc[dst] = native_pv[n][q];
                }
            }
        }
    } else {
#pragma unroll
        for (int n = 0; n < PVNtPerWarp; ++n) {
            const int consumer_tile     = warp % RowTiles;
            const int consumer_slice    = warp / RowTiles;
            const int consumer_row_base = consumer_tile * 16;
            const int d0                = (consumer_slice * PVNtPerWarp + n) * 8 + 2 * lid;
            const int row0              = consumer_row_base + gid;
            const int row1              = row0 + 8;
            if (row0 < tile_tokens * Geometry::GroupSize) {
                int q_head = 0;
                int token  = 0;
                causal_row_to_qt<Geometry>(row0, kv_head, q_head, token);
                const std::int64_t dst = causal_partial_index<Geometry>(
                    q_head, d0, partial_begin + token, split, partial_width);
                causal_store_partial_pair(&partial_acc[dst], acc[n][0], acc[n][1]);
            }
            if (row1 < tile_tokens * Geometry::GroupSize) {
                int q_head = 0;
                int token  = 0;
                causal_row_to_qt<Geometry>(row1, kv_head, q_head, token);
                const std::int64_t dst = causal_partial_index<Geometry>(
                    q_head, d0, partial_begin + token, split, partial_width);
                causal_store_partial_pair(&partial_acc[dst], acc[n][2], acc[n][3]);
            }
        }
    }
}

} // namespace shifter_native::ops::detail
