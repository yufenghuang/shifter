#include "shifter/regions/shifter/qwen4_moe/sycl/qsa_gpu.h"

#include "shifter/kernels/sycl/common/dependency.h"

#include <sycl/ext/intel/esimd.hpp>

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <type_traits>

// Block scores of the quantized sparse attention index written with ESIMD (see qsa_gpu.h for the contract).
//
// A hardware thread owns a tile of 16 tokens x 32 blocks and walks the index heads: for every head it accumulates the
// 128-wide dot products of the tile on the matrix unit, applies the ReLU and adds the result to a running total. The
// operands stream through 2D block loads (the pooled keys are transposed on the way in, which is the VNNI layout of the
// B operand), the scores leave through 2D block stores. The kernel is persistent: as many threads as the device holds
// resident walk the (token tile, block tile) items in order, so thread dispatch is paid once, and the neighbouring items
// of one work group share the token tile.
//
// The summation order of the dot products (ascending 16-column steps of one DPAS chain per head) is that of the
// reference joint-matrix kernel, so the scores agree with it bit for bit.

namespace shifter_native::models::qwen4_moe::sycl_backend {
namespace {

namespace es = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using es::simd;
using BF = sycl::ext::oneapi::bfloat16;

constexpr int kTokenTile = 16, kBlockTile = 32, kGroup = 16, kThreadsPerVector = 4;

// Out = float: FP32 scores; Out = std::uint16_t: the scores rounded to FP16 (bit patterns).
template<class Out>
sycl::event block_scores(sycl::queue& queue, const QsaGeometry& g, const std::uint16_t* rotated, const std::uint16_t* pooled,
                         int pooled_rows, int tokens, int first, Out* scores, int score_stride, const sycl::event& dependency) {
    constexpr bool half_scores = std::is_same_v<Out, std::uint16_t>;
    if (!qsa_gpu_supported(g) || score_stride % kBlockTile || tokens <= 0 || pooled_rows < score_stride)
        throw std::invalid_argument("Unsupported QSA score geometry");
    const int width = g.width, heads = g.heads, ratio = g.ratio;
    const int token_tiles = (tokens + kTokenTile - 1) / kTokenTile;
    const int block_tiles = score_stride / kBlockTile;
    const unsigned items = unsigned(token_tiles) * unsigned(block_tiles);
    const int padded_tokens = token_tiles * kTokenTile;
    // One resident thread per hardware thread slot (four per vector engine in the 256-register mode), whole work groups.
    static const int resident_override = [] {
        const char* value = std::getenv("SHIFTER_B70_QSA_RESIDENT");
        return value ? std::atoi(value) : 0;
    }();
    const int slots = int(queue.get_device().get_info<sycl::info::device::max_compute_units>()) * kThreadsPerVector;
    int resident = resident_override > 0 ? resident_override : slots;
    resident = std::max(kGroup, resident / kGroup * kGroup);
    resident = int(std::min<unsigned>(unsigned(resident), (items + kGroup - 1) / kGroup * kGroup));
    // No integer division in the kernel: its helper routines are calls, which the kernel gate (rule7.py) cannot follow. The first item of a
    // thread is split by a multiplication (exact while item * block_tiles < 2^32), the others by adding the split step.
    if (std::uint64_t(resident) * unsigned(block_tiles) >= std::uint64_t(1) << 32)
        throw std::invalid_argument("Unsupported QSA score geometry");
    const std::uint32_t inverse = std::uint32_t(((std::uint64_t(1) << 32) + unsigned(block_tiles) - 1) / unsigned(block_tiles) - 1);  // less one: fits for 1
    const int step_tokens = resident / block_tiles, step_blocks = resident % block_tiles;
    return queue.submit([&](sycl::handler& h) {
        ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{std::size_t(resident), std::size_t(kGroup)}, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            const unsigned a_width = unsigned(heads * width * 2) - 1, a_height = unsigned(padded_tokens) - 1;
            const unsigned b_width = unsigned(width * 2) - 1, b_height = unsigned(pooled_rows) - 1;
            const unsigned s_width = unsigned(score_stride) * sizeof(Out) - 1, s_height = unsigned(padded_tokens) - 1;
            const std::uint32_t begin = std::uint32_t(item.get_global_linear_id());
            int next_token = int((std::uint64_t(begin) * inverse + begin) >> 32), next_block = int(begin) - next_token * block_tiles;
            #pragma unroll 1
            while (next_token < token_tiles) {
                const int token_tile = next_token, block_tile = next_block;
                next_token += step_tokens, next_block += step_blocks;
                if (next_block >= block_tiles) next_block -= block_tiles, ++next_token;
                const int token0 = token_tile * kTokenTile, block0 = block_tile * kBlockTile;
                // Blocks visible to the last token of the tile.
                const int last_visible = first + std::min(token0 + kTokenTile, tokens);
                if (last_visible < (block0 + 1) * ratio) continue;
                simd<float, 128> total[2][2];
                #pragma unroll
                for (int m = 0; m < 2; ++m)
                    #pragma unroll
                    for (int n = 0; n < 2; ++n) total[m][n] = 0.0f;
                #pragma unroll 1
                for (int head = 0; head < heads; ++head) {
                    simd<float, 128> acc[2][2];
                    #pragma unroll
                    for (int m = 0; m < 2; ++m)
                        #pragma unroll
                        for (int n = 0; n < 2; ++n) acc[m][n] = 0.0f;
                    #pragma unroll
                    for (int pair = 0; pair < 4; ++pair) {   // 4 x 32 = the 128 index columns
                        simd<std::uint16_t, kTokenTile * 32> a = es::load_2d<std::uint16_t, 32, kTokenTile, 1>(
                            rotated, a_width, a_height, a_width, head * width + 32 * pair, token0);
                        #pragma unroll
                        for (int half = 0; half < 2; ++half) {
                            simd<std::uint32_t, 128> b[2];
                            #pragma unroll
                            for (int n = 0; n < 2; ++n)   // 16 blocks x 16 columns, transposed to [column pair][block][2]
                                b[n] = es::load_2d<std::uint32_t, 8, 16, 1, true, false>(
                                    reinterpret_cast<const std::uint32_t*>(pooled), b_width, b_height, b_width,
                                    (32 * pair + 16 * half) / 2, block0 + 16 * n);
                            #pragma unroll
                            for (int m = 0; m < 2; ++m) {
                                simd<std::uint16_t, 128> tile = a.template bit_cast_view<std::uint16_t, kTokenTile, 32>()
                                    .template select<8, 1, 16, 1>(8 * m, 16 * half).read();
                                #pragma unroll
                                for (int n = 0; n < 2; ++n)
                                    acc[m][n] = xmx::dpas<8, 8, float, float, BF, BF>(
                                        acc[m][n], b[n].template bit_cast_view<BF>().read(), tile.template bit_cast_view<BF>().read());
                            }
                        }
                    }
                    #pragma unroll
                    for (int m = 0; m < 2; ++m)
                        #pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            simd<float, 128> positive = acc[m][n];
                            positive.merge(simd<float, 128>(0.0f), positive < 0.0f);   // max(x, 0)
                            total[m][n] += positive;
                        }
                }
                if constexpr (half_scores) {
                    // Two 16-block tiles of FP16 side by side make one 64-byte row of the 2D store.
                    #pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        simd<sycl::half, 128> low = total[m][0], high = total[m][1];
                        simd<std::uint16_t, 256> merged;
                        #pragma unroll
                        for (int row = 0; row < 8; ++row) {
                            merged.template select<16, 1>(row * 32) =
                                low.template select<16, 1>(row * 16).template bit_cast_view<std::uint16_t>().read();
                            merged.template select<16, 1>(row * 32 + 16) =
                                high.template select<16, 1>(row * 16).template bit_cast_view<std::uint16_t>().read();
                        }
                        es::store_2d<std::uint16_t, 32, 8>(scores, s_width, s_height, s_width, block0, token0 + 8 * m, merged);
                    }
                } else {
                    #pragma unroll
                    for (int m = 0; m < 2; ++m)
                        #pragma unroll
                        for (int n = 0; n < 2; ++n)
                            es::store_2d<float, 16, 8>(scores, s_width, s_height, s_width, block0 + 16 * n, token0 + 8 * m, total[m][n]);
                }
            }
        });
    });
}

}  // namespace

sycl::event qsa_block_scores_esimd(sycl::queue& queue, const QsaGeometry& geometry, const std::uint16_t* rotated,
                                   const std::uint16_t* pooled, int pooled_rows, int tokens, int first, float* scores,
                                   int score_stride, const sycl::event& dependency) {
    return block_scores<float>(queue, geometry, rotated, pooled, pooled_rows, tokens, first, scores, score_stride, dependency);
}

sycl::event qsa_block_scores_esimd_half(sycl::queue& queue, const QsaGeometry& geometry, const std::uint16_t* rotated,
                                        const std::uint16_t* pooled, int pooled_rows, int tokens, int first,
                                        std::uint16_t* scores, int score_stride, const sycl::event& dependency) {
    return block_scores<std::uint16_t>(queue, geometry, rotated, pooled, pooled_rows, tokens, first, scores, score_stride,
                                       dependency);
}

// ---- block selection: one hardware thread per row ----------------------------------------------------------------------
//
// A row of FP16 block scores (non-negative, so the integer order of the bit patterns is the numeric order) is held in
// registers as 32-key chunks, every key shifted up by one so that the keys outside the row (blocks that are not complete
// for this row) are zero and can never reach a threshold. The key of the keep-th best block is found bit by bit from the
// top (binary lifting: keep the bit when at least `keep` keys reach the candidate), blocks above it are chosen, and of the
// blocks that tie with it the lowest ones. The chosen blocks are compacted in ascending order: the rank of a block inside its
// chunk is the population count of the chunk's selection bits below its lane, and a masked scatter into the thread's own
// slice of local memory (no atomics or barriers) puts the ids in order, from where block stores write them to the row.

namespace {

constexpr int kSelChunk = 32;
constexpr int kSelMaxKeep = 512;          // chosen blocks per row (local memory: one dword each)
constexpr int kSelGroup = 16;             // rows (hardware threads) per work-group

// Number of keys in `key` that are at least `candidate`.
template<int NC>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline int count_reaching(const simd<std::uint16_t, kSelChunk> (&key)[NC],
                                                                              std::uint16_t candidate) {
    simd<std::uint16_t, kSelChunk> a0 = 0, a1 = 0;
    #pragma unroll
    for (int j = 0; j < NC; j += 2) {
        a0.merge(a0 + std::uint16_t(1), key[j] >= candidate);
        if (j + 1 < NC) a1.merge(a1 + std::uint16_t(1), key[j + 1] >= candidate);
    }
    simd<std::uint32_t, kSelChunk> total = simd<std::uint32_t, kSelChunk>(a0) + simd<std::uint32_t, kSelChunk>(a1);
    return int(es::reduce<std::uint32_t>(total, std::plus<>()));
}

template<bool BLOCKS>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void select_dense_row(int* row, int visible, int stride) {
    if constexpr (BLOCKS) {
        // Blocks 0 ... completed - 1, then the incomplete block when it holds tokens.
        const int listed = visible / 4 + ((visible % 4) != 0 ? 1 : 0);
        int base = 0;
        for (; base + 64 <= stride; base += 64) {
            simd<int, 64> v(base, 1);
            v.merge(simd<int, 64>(-1), v >= listed);
            es::block_store<int, 64>(row + base, v);
        }
        for (; base < stride; base += 16) {                                          // stride is a multiple of 16
            simd<int, 16> v(base, 1);
            v.merge(simd<int, 16>(-1), v >= listed);
            es::block_store<int, 16>(row + base, v);
        }
    } else {
        int base = 0;
        for (; base + 64 <= stride; base += 64) {
            simd<int, 64> v(base, 1);
            v.merge(simd<int, 64>(-1), v >= visible);
            es::block_store<int, 64>(row + base, v);
        }
        for (; base < stride; base += 4) {
            simd<int, 4> v(base, 1);
            v.merge(simd<int, 4>(-1), v >= visible);
            es::block_store<int, 4>(row + base, v);
        }
    }
}

template<int NC, bool BLOCKS>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void select_sparse_row(
    const std::uint16_t* scores_row, int completed, int keep, int tail, int stride, int* row, std::uint32_t slm_base) {
    constexpr int kRatio = 4;
    const int chunks = (completed + kSelChunk - 1) / kSelChunk;
    const simd<std::uint16_t, kSelChunk> iota(0, 1);
    simd<std::uint16_t, kSelChunk> key[NC];
    #pragma unroll
    for (int j = 0; j < NC; ++j) {
        if (j < chunks) {
            simd<std::uint16_t, kSelChunk> k = es::block_load<std::uint16_t, kSelChunk>(scores_row + kSelChunk * j);
            k += std::uint16_t(1);
            if (j == chunks - 1)
                k.merge(simd<std::uint16_t, kSelChunk>(0), (iota + std::uint16_t(kSelChunk * j)) >= std::uint16_t(completed));
            key[j] = k;
        } else {
            key[j] = 0;
        }
    }
    // Largest candidate that at least `keep` keys reach.
    std::uint32_t threshold = 0;
    int reaching = 0;
    #pragma unroll 1
    for (int bit = 15; bit >= 0; --bit) {
        const std::uint32_t candidate = threshold | (1u << bit);
        const int count = count_reaching<NC>(key, std::uint16_t(candidate));
        if (count >= keep) { threshold = candidate; reaching = count; }
    }
    const std::uint16_t t16 = std::uint16_t(threshold);
    const int above = count_reaching<NC>(key, std::uint16_t(threshold + 1));    // keys above the threshold
    const int take_ties = keep - above;                                         // tied blocks that are chosen (the lowest ones)
    const int ties = reaching - above;
    simd<std::uint32_t, NC> bits;
    if (take_ties == ties) {
        #pragma unroll
        for (int j = 0; j < NC; ++j) bits[j] = es::pack_mask<32>(key[j] >= t16);
    } else {
        std::uint32_t remaining = std::uint32_t(take_ties);
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            const std::uint32_t greater = es::pack_mask<32>(key[j] > t16);
            const std::uint32_t tied = es::pack_mask<32>(key[j] == t16);
            std::uint32_t take = 0;
            if (remaining != 0u && tied != 0u) {
                const std::uint32_t count = es::cbit(tied);
                if (count <= remaining) {
                    take = tied;
                    remaining -= count;
                } else {
                    std::uint32_t rest = tied;
                    for (std::uint32_t r = 0; r < remaining; ++r) {
                        take |= rest & (0u - rest);
                        rest &= rest - 1u;
                    }
                    remaining = 0u;
                }
            }
            bits[j] = greater | take;
        }
    }
    // Compaction in local memory: the chosen blocks of a chunk go to consecutive slots after those of the chunks before it (the
    // rank of a block inside its chunk is the population count of the selection bits below its lane); the ids are then read
    // back in order, expanded to positions and written to the row with block stores.
    const simd<std::uint32_t, kSelChunk> lane(0, 1);
    const simd<std::uint32_t, kSelChunk> below = (simd<std::uint32_t, kSelChunk>(1u) << lane) - 1u;
    std::uint32_t slot = 0;
    #pragma unroll
    for (int j = 0; j < NC; ++j) {
        const std::uint32_t word = bits[j];
        if (word != 0u) {
            const es::simd_mask<kSelChunk> chosen = es::unpack_mask<kSelChunk>(word);
            const simd<std::uint32_t, kSelChunk> rank = es::cbit<std::uint32_t, kSelChunk>(simd<std::uint32_t, kSelChunk>(word) & below);
            es::slm_scatter<std::uint32_t, kSelChunk>((rank + slot) * 4u + slm_base, lane + std::uint32_t(kSelChunk * j), chosen);
            slot += es::cbit(word);
        }
    }
    if constexpr (BLOCKS) {
        #pragma unroll 1
        for (int base = 0; base < keep; base += 64) {
            simd<std::uint32_t, 64> raw = es::slm_block_load<std::uint32_t, 64>(slm_base + 4u * std::uint32_t(base));
            simd<int, 64> ids = raw.template bit_cast_view<int>().read();
            if (base + 64 <= keep) {
                es::block_store<int, 64>(row + base, ids);
            } else {
                #pragma unroll 1
                for (int part = 0; part < 64 && base + part < keep; part += 16)
                    es::block_store<int, 16>(row + base + part, ids.template select<16, 1>(part).read());
            }
        }
        // The incomplete block (when it holds tokens), then padding.
        const int incomplete = tail != 0 ? completed : -1;
        for (int i = keep; i < stride; i += 16) {
            simd<int, 16> v(i, 1);
            simd<int, 16> value(-1);
            value.merge(simd<int, 16>(incomplete), v == keep);
            es::block_store<int, 16>(row + i, value);
        }
    } else {
        const simd<int, 256> within = simd<int, 256>(0, 1) & 3;
        #pragma unroll 1
        for (int base = 0; base < keep; base += 64) {
            const simd<std::uint32_t, 64> ids = es::slm_block_load<std::uint32_t, 64>(slm_base + 4u * std::uint32_t(base));
            simd<int, 256> positions = simd<int, 256>(ids.template replicate_vs_w_hs<64, 1, 4, 0>(0)) * kRatio + within;
            es::block_store<int, 128>(row + kRatio * base, positions.template select<128, 1>(0));
            es::block_store<int, 128>(row + kRatio * base + 128, positions.template select<128, 1>(128));
        }
        // Positions of the incomplete block, then padding.
        for (int i = 0; i < stride - keep * kRatio; i += 4) {
            simd<int, 4> v(i, 1);
            simd<int, 4> value = completed * kRatio + v;
            value.merge(simd<int, 4>(-1), v >= tail);
            es::block_store<int, 4>(row + keep * kRatio + i, value);
        }
    }
}

}  // namespace

bool qsa_select_esimd_supported(const QsaGeometry& g, int context) {
    return qsa_gpu_supported(g) && g.ratio == 4 && g.budget / g.ratio >= 1 && g.budget / g.ratio <= kSelMaxKeep &&
           context / g.ratio <= qsa_select_esimd_max_blocks;
}

namespace {

template<bool BLOCKS>
sycl::event launch_select_esimd(sycl::queue& queue, int keep, const std::uint16_t* scores, int score_stride, int tokens, int first,
                                int* selected, int stride, const sycl::event& dependency) {
    return queue.submit([&](sycl::handler& h) {
        ops::sycl_backend::depends(h, dependency);
        const std::size_t items = (std::size_t(tokens) + kSelGroup - 1) / kSelGroup * kSelGroup;
        h.parallel_for(sycl::nd_range<1>{items, std::size_t(kSelGroup)}, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            es::slm_init<kSelGroup * kSelMaxKeep * 4>();
            const int token = int(item.get_global_linear_id());
            if (token >= tokens) return;
            const std::uint32_t slm_base = std::uint32_t(item.get_local_linear_id()) * (kSelMaxKeep * 4);
            const int visible = first + token + 1;
            const int completed = visible / 4, tail = visible % 4;
            int* row = selected + std::size_t(token) * stride;
            if (completed <= keep) {
                select_dense_row<BLOCKS>(row, visible, stride);
                return;
            }
            const std::uint16_t* scores_row = scores + std::size_t(token) * score_stride;
            const int chunks = (completed + kSelChunk - 1) / kSelChunk;
            if (chunks <= 24) select_sparse_row<24, BLOCKS>(scores_row, completed, keep, tail, stride, row, slm_base);
            else if (chunks <= 36) select_sparse_row<36, BLOCKS>(scores_row, completed, keep, tail, stride, row, slm_base);
            else if (chunks <= 48) select_sparse_row<48, BLOCKS>(scores_row, completed, keep, tail, stride, row, slm_base);
            else select_sparse_row<64, BLOCKS>(scores_row, completed, keep, tail, stride, row, slm_base);
        });
    });
}

}  // namespace

sycl::event qsa_select_blocks_esimd(sycl::queue& queue, const QsaGeometry& g, const std::uint16_t* scores, int score_stride,
                                    int tokens, int first, int* selected, int stride, const sycl::event& dependency, bool blocks) {
    if (!qsa_select_esimd_supported(g, first + tokens) || stride % 4 != 0 || score_stride % 32 != 0 || tokens <= 0 ||
        g.budget / g.ratio > kSelMaxKeep || stride < (blocks ? qsa_selected_stride_blocks(g) : qsa_selected_stride(g)) ||
        (blocks && (stride % 16 != 0 || (g.budget / g.ratio) % 16 != 0)))
        throw std::invalid_argument("Unsupported QSA selection geometry");
    const int keep = g.budget / g.ratio;
    return blocks ? launch_select_esimd<true>(queue, keep, scores, score_stride, tokens, first, selected, stride, dependency)
                  : launch_select_esimd<false>(queue, keep, scores, score_stride, tokens, first, selected, stride, dependency);
}

}  // namespace shifter_native::models::qwen4_moe::sycl_backend
