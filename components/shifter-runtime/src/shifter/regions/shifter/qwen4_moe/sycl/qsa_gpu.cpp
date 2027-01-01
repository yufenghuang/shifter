#include "shifter/regions/shifter/qwen4_moe/sycl/qsa_gpu.h"

#include "shifter/kernels/sycl/common/bf16.h"
#include "shifter/kernels/sycl/common/dependency.h"

#include <sycl/ext/oneapi/matrix/matrix.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace shifter_native::models::qwen4_moe::sycl_backend {
namespace {

namespace mx = sycl::ext::oneapi::experimental::matrix;
using ops::sycl_backend::bf16_bits;
using ops::sycl_backend::bf16_value;

constexpr int lanes = 16;
constexpr int columns_per_lane = 8;  // 16 lanes x 8 columns = one 128-wide index row

float rounded(float value) { return bf16_value(bf16_bits(value)); }

struct Row8 {
    float v[columns_per_lane];
};

Row8 load_row(const std::uint16_t* row, int lane) {
    const sycl::uint4 raw = reinterpret_cast<const sycl::uint4*>(row)[lane];
    const std::uint32_t words[4] = {raw.x(), raw.y(), raw.z(), raw.w()};
    Row8 result;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        result.v[2 * i] = bf16_value(std::uint16_t(words[i] & 0xffffu));
        result.v[2 * i + 1] = bf16_value(std::uint16_t(words[i] >> 16));
    }
    return result;
}

void store_row(std::uint16_t* row, int lane, const Row8& values) {
    std::uint32_t words[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        words[i] = std::uint32_t(bf16_bits(values.v[2 * i])) | (std::uint32_t(bf16_bits(values.v[2 * i + 1])) << 16);
    reinterpret_cast<sycl::uint4*>(row)[lane] = sycl::uint4(words[0], words[1], words[2], words[3]);
}

// RMS normalization with the centered gain, then the rotary rotation of the leading `rotary` columns, on one 128-wide
// row spread over a sub-group (lane owns columns 8 * lane .. 8 * lane + 7). The input values are the bf16 row values;
// the result holds bf16-rounded values. `table` is this position's (sine, cosine) pairs for columns [0, rotary / 2).
void normalize_rotate(const sycl::sub_group& sg, int lane, Row8& row, const std::uint16_t* gain, const float* table,
                      int width, int rotary, float epsilon) {
    float square = 0.0f;
    #pragma unroll
    for (int i = 0; i < columns_per_lane; ++i) square = sycl::fma(row.v[i], row.v[i], square);
    square = sycl::reduce_over_group(sg, square, sycl::plus<float>());
    const float inverse = 1.0f / sycl::sqrt(square / float(width) + epsilon);
    const Row8 gains = load_row(gain, lane);
    #pragma unroll
    for (int i = 0; i < columns_per_lane; ++i) row.v[i] = rounded(row.v[i] * inverse * (1.0f + gains.v[i]));
    const int half = rotary / 2;
    const int partner_xor = half / columns_per_lane;
    const bool low = lane * columns_per_lane < half;
    const bool high = !low && lane * columns_per_lane < rotary;
    float other[columns_per_lane];
    #pragma unroll
    for (int i = 0; i < columns_per_lane; ++i) other[i] = sycl::permute_group_by_xor(sg, row.v[i], partner_xor);
    if (low || high) {
        #pragma unroll
        for (int i = 0; i < columns_per_lane; ++i) {
            const int col = (lane * columns_per_lane + i) % half;
            const float sine = rounded(table[2 * col]), cosine = rounded(table[2 * col + 1]);
            if (low) {
                const float a = row.v[i], b = other[i];
                row.v[i] = rounded(rounded(a * cosine) - rounded(b * sine));
            } else {
                const float a = other[i], b = row.v[i];
                row.v[i] = rounded(rounded(b * cosine) + rounded(a * sine));
            }
        }
    }
}

// ---- block selection helpers ---------------------------------------------------------------------------------------

constexpr int select_threads = 256;
constexpr int select_sub_groups = select_threads / lanes;
constexpr int select_samples = 1024;                              // strided sample of one row, sorted to estimate a threshold
constexpr int select_region = 128;                                // candidate slots of one sub-group
constexpr int select_candidates = select_sub_groups * select_region;
constexpr int select_batch = 4;                                   // 16-byte loads in flight per thread while scanning a row
constexpr int select_fast_min_blocks = 12288;                     // below this the radix selection is faster

// ---- FP16 scores: selection without sorting the row --------------------------------------------------------------------
//
// The scores of a row are FP16 bit patterns (non-negative, so the integer order is the numeric order). A strided sample
// of the row is histogrammed (8 bits: exponent and the top three mantissa bits) to pick a threshold that about
// `half_oversample` x `keep` blocks of the row reach; one scan collects every block at or above the threshold (the keep
// best blocks are among them whenever there are at least `keep`), a two-pass radix select on the collected candidates
// finds the exact key of the keep-th best, and the chosen blocks are marked in a bitmap whose scan emits them in
// ascending block order. Rows for which the sampled threshold does not give between keep and `half_capacity`
// candidates after a few attempts use an exact two-pass radix select over the whole row.

constexpr int half_threads = 256;
constexpr int half_samples = 1024;                                // strided sample of one row
constexpr int half_capacity = 2048;                               // candidate slots
constexpr int half_batch = 4;                                     // 16-byte loads (eight scores) in flight per thread
constexpr int half_equal_capacity = 64;                           // candidates that tie with the keep-th best
constexpr int half_oversample = 1;                                // aimed candidates per kept block
constexpr int half_max_blocks = 65536;                            // block numbers live in 16 bits


// Sorts a[0, n) (n a power of two) with a bitonic network in local memory; `before(x, y)` says that x goes before y.
template<class T, class Before>
void bitonic_sort(const sycl::local_accessor<T, 1>& a, int n, int lid, const sycl::group<1>& group, Before before) {
    for (int k = 2; k <= n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = lid; i < (n >> 1); i += select_threads) {
                const int low = ((i & ~(j - 1)) << 1) | (i & (j - 1));
                const int high = low | j;
                const bool ascending = (low & k) == 0;
                const T x = a[low], y = a[high];
                if (ascending ? before(y, x) : before(x, y)) { a[low] = y; a[high] = x; }
            }
            sycl::group_barrier(group);
        }
    }
}

}  // namespace

bool qsa_gpu_supported(const QsaGeometry& g) {
    const int half = g.rotary / 2;
    const int xor_step = half / columns_per_lane;
    return g.width == lanes * columns_per_lane && g.heads >= 1 && g.ratio >= 1 && g.budget % g.ratio == 0 &&
           g.rotary > 0 && g.rotary % 2 == 0 && g.rotary <= g.width && half % columns_per_lane == 0 && xor_step > 0 &&
           (xor_step & (xor_step - 1)) == 0 && g.budget / g.ratio <= 1024;
}

int qsa_selected_stride(const QsaGeometry& g) {
    return (g.budget + g.ratio - 1 + 3) / 4 * 4;
}

int qsa_selected_stride_blocks(const QsaGeometry& g) {
    return (g.budget / g.ratio + 1 + 15) / 16 * 16;
}

int qsa_rotary_base(const QsaGeometry& g, int first) {
    return std::max(0, first - g.ratio + 1);
}

sycl::event qsa_rotary_table(sycl::queue& queue, const QsaGeometry& g, const float* frequency, int base, int positions,
                             float* table, const sycl::event& dependency) {
    const int half = g.rotary / 2;
    const int rotary = g.rotary;
    return queue.submit([&](sycl::handler& h) {
        ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::range<1>{std::size_t(positions) * half}, [=](sycl::id<1> id) {
            const int position = base + int(id[0]) / half, col = int(id[0]) % half;
            const float angle = float(position) * frequency[col];
            table[std::size_t(position - base) * rotary + 2 * col] = sycl::sin(angle);
            table[std::size_t(position - base) * rotary + 2 * col + 1] = sycl::cos(angle);
        });
    });
}

sycl::event qsa_commit_blocks(sycl::queue& queue, const QsaGeometry& g, const std::uint16_t* projected, int stride,
                              int tokens, int first, const std::uint16_t* key_gain, const float* table, int table_base,
                              std::uint16_t* pending, std::uint16_t* pooled, const sycl::event& dependency) {
    if (!qsa_gpu_supported(g)) throw std::invalid_argument("Unsupported QSA index geometry");
    const int done = first / g.ratio;
    const int blocks = (first + tokens) / g.ratio - done;
    sycl::event previous = dependency;
    if (blocks > 0) {
        const int width = g.width, ratio = g.ratio, rotary = g.rotary, query_columns = g.heads * g.width;
        const float epsilon = g.epsilon;
        previous = queue.submit([&](sycl::handler& h) {
            ops::sycl_backend::depends(h, dependency);
            h.parallel_for(sycl::nd_range<1>{std::size_t(blocks) * lanes, lanes},
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
                const auto sg = item.get_sub_group();
                const int lane = int(sg.get_local_linear_id());
                const int block = done + int(item.get_group_linear_id());
                Row8 sum{};
                for (int r = 0; r < ratio; ++r) {
                    const int position = block * ratio + r;
                    const std::uint16_t* source = position < first
                        ? pending + std::size_t(position % ratio) * width
                        : projected + std::size_t(position - first) * stride + query_columns;
                    const Row8 raw = load_row(source, lane);
                    #pragma unroll
                    for (int i = 0; i < columns_per_lane; ++i) sum.v[i] += raw.v[i];
                }
                #pragma unroll
                for (int i = 0; i < columns_per_lane; ++i) sum.v[i] = rounded(sum.v[i] / float(ratio));
                const int position = block * ratio;
                normalize_rotate(sg, lane, sum, key_gain, table + std::size_t(position - table_base) * rotary, width, rotary, epsilon);
                store_row(pooled + std::size_t(block) * width, lane, sum);
            });
        });
    }
    // Keys of the incomplete block that follows the chunk. Slots are written after the block kernel read them.
    const int tail_start = (first + tokens) / g.ratio * g.ratio;
    const int begin = std::max(first, tail_start), end = first + tokens;
    if (end <= begin) return previous;
    const int width = g.width, ratio = g.ratio, query_columns = g.heads * g.width;
    return queue.submit([&](sycl::handler& h) {
        ops::sycl_backend::depends(h, previous);
        h.parallel_for(sycl::nd_range<1>{std::size_t(end - begin) * lanes, lanes},
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
            const int lane = int(item.get_sub_group().get_local_linear_id());
            const int position = begin + int(item.get_group_linear_id());
            const Row8 raw = load_row(projected + std::size_t(position - first) * stride + query_columns, lane);
            store_row(pending + std::size_t(position % ratio) * width, lane, raw);
        });
    });
}

sycl::event qsa_rotate_queries(sycl::queue& queue, const QsaGeometry& g, const std::uint16_t* projected, int stride,
                               int tokens, int first, const std::uint16_t* query_gain, const float* table, int table_base,
                               std::uint16_t* rotated, const sycl::event& dependency) {
    if (!qsa_gpu_supported(g)) throw std::invalid_argument("Unsupported QSA index geometry");
    const int width = g.width, heads = g.heads, rotary = g.rotary;
    const float epsilon = g.epsilon;
    return queue.submit([&](sycl::handler& h) {
        ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{std::size_t(tokens) * heads * lanes, lanes},
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
            const auto sg = item.get_sub_group();
            const int lane = int(sg.get_local_linear_id());
            const std::size_t row = item.get_group_linear_id();
            const int token = int(row / heads), head = int(row % heads);
            Row8 values = load_row(projected + std::size_t(token) * stride + head * width, lane);
            normalize_rotate(sg, lane, values, query_gain, table + std::size_t(first + token - table_base) * rotary, width, rotary, epsilon);
            store_row(rotated + row * width, lane, values);
        });
    });
}

sycl::event qsa_block_scores(sycl::queue& queue, const QsaGeometry& g, const std::uint16_t* rotated,
                             const std::uint16_t* pooled, int tokens, int first, float* scores, int score_stride,
                             const sycl::event& dependency) {
    if (!qsa_gpu_supported(g) || score_stride % 32) throw std::invalid_argument("Unsupported QSA score geometry");
    using BF = sycl::ext::oneapi::bfloat16;
    constexpr int token_tile = 16, block_tile = 32, sub_groups = 4;
    const int width = g.width, heads = g.heads, ratio = g.ratio;
    const int token_tiles = (tokens + token_tile - 1) / token_tile;
    const int block_groups = (score_stride + block_tile * sub_groups - 1) / (block_tile * sub_groups);
    return queue.submit([&](sycl::handler& h) {
        ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{std::size_t(token_tiles) * block_groups * sub_groups * lanes, sub_groups * lanes},
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
            const auto sg = item.get_sub_group();
            const std::size_t group = item.get_group_linear_id();
            const int token_base = int(group / block_groups) * token_tile;
            const int block_base = (int(group % block_groups) * sub_groups + int(sg.get_group_linear_id())) * block_tile;
            // Blocks visible to the last token of the tile.
            const int last_visible = first + std::min(token_base + token_tile, tokens);
            if (block_base >= last_visible / ratio) return;
            const auto global = [](const std::uint16_t* pointer) {
                return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                    const_cast<BF*>(reinterpret_cast<const BF*>(pointer)));
            };
            mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16> total[2][2], current[2][2];
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j) mx::joint_matrix_fill(sg, total[i][j], 0.0f);
            for (int head = 0; head < heads; ++head) {
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) mx::joint_matrix_fill(sg, current[i][j], 0.0f);
                #pragma unroll
                for (int k = 0; k < 128; k += 16) {
                    mx::joint_matrix<sycl::sub_group, BF, mx::use::a, 8, 16, mx::layout::row_major> a[2];
                    mx::joint_matrix<sycl::sub_group, BF, mx::use::b, 16, 16, mx::layout::col_major> b[2];
                    #pragma unroll
                    for (int i = 0; i < 2; ++i)
                        mx::joint_matrix_load(sg, a[i], global(rotated + (std::size_t(token_base + 8 * i) * heads + head) * width + k),
                                              heads * width);
                    #pragma unroll
                    for (int j = 0; j < 2; ++j)
                        mx::joint_matrix_load(sg, b[j], global(pooled + std::size_t(block_base + 16 * j) * width + k), width);
                    #pragma unroll
                    for (int i = 0; i < 2; ++i)
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) mx::joint_matrix_mad(sg, current[i][j], a[i], b[j], current[i][j]);
                }
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        auto sums = sycl::ext::oneapi::detail::get_wi_data(sg, total[i][j]);
                        auto products = sycl::ext::oneapi::detail::get_wi_data(sg, current[i][j]);
                        #pragma unroll
                        for (std::size_t e = 0; e < sums.length(); ++e) sums[e] = sums[e] + sycl::fmax(float(products[e]), 0.0f);
                    }
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    mx::joint_matrix_store(sg, total[i][j],
                        sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                            scores + std::size_t(token_base + 8 * i) * score_stride + block_base + 16 * j),
                        score_stride, mx::layout::row_major);
        });
    });
}

sycl::event qsa_select_blocks(sycl::queue& queue, const QsaGeometry& g, const float* scores, int score_stride, int tokens,
                              int first, int* selected, int stride, const sycl::event& dependency) {
    if (!qsa_gpu_supported(g) || stride < qsa_selected_stride(g)) throw std::invalid_argument("Unsupported QSA selection geometry");
    constexpr int threads = select_threads;
    const int ratio = g.ratio, keep = g.budget / g.ratio;
    // Long rows: estimate a threshold from a strided sample, collect the scores above it and sort that short list (about
    // twice `keep` entries) exactly; rows that this cannot handle (ties, overflow) use the radix selection below.
#ifdef QSA_RADIX_ONLY
    const bool fast = false;
#else
    const bool fast = (first + tokens) / ratio >= select_fast_min_blocks && keep <= 512;
#endif
    return queue.submit([&](sycl::handler& h) {
        ops::sycl_backend::depends(h, dependency);
        sycl::local_accessor<std::uint32_t, 1> histogram(sycl::range<1>(256), h);
        sycl::local_accessor<std::uint32_t, 1> state(sycl::range<1>(4), h);
        sycl::local_accessor<std::uint32_t, 1> samples(sycl::range<1>(fast ? select_samples : 1), h);
        sycl::local_accessor<std::uint64_t, 1> candidates(sycl::range<1>(fast ? select_candidates : 1), h);
        sycl::local_accessor<std::uint32_t, 1> region_counts(sycl::range<1>(select_sub_groups), h);
        h.parallel_for(sycl::nd_range<1>{std::size_t(tokens) * threads, threads},
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
            const auto group = item.get_group();
            const auto sub_group = item.get_sub_group();
            const int lid = int(item.get_local_linear_id());
            const int lane = int(sub_group.get_local_linear_id());
            const int sgid = int(sub_group.get_group_linear_id());
            const int token = int(item.get_group_linear_id());
            const int visible = first + token + 1;
            const int completed = visible / ratio, tail = visible % ratio;
            int* row = selected + std::size_t(token) * stride;
            if (completed <= keep) {  // dense row: every visible position
                for (int i = lid; i < stride; i += threads) row[i] = i < visible ? i : -1;
                return;
            }
            const float* row_scores = scores + std::size_t(token) * score_stride;
            if (fast && completed >= select_fast_min_blocks / 2) {
                // ---- 1. threshold from a strided sample, sorted by score ------------------------------------------------
                const int sample_count = completed < select_samples ? completed : select_samples;
                const int sample_stride = completed / sample_count;
                for (int i = lid; i < select_samples; i += threads)
                    samples[i] = i < sample_count ? sycl::bit_cast<std::uint32_t>(row_scores[i * sample_stride]) : 0u;
                sycl::group_barrier(group);
                bitonic_sort(samples, select_samples, lid, group, [](std::uint32_t x, std::uint32_t y) { return x > y; });
                // rank (1-based) of the sample used as the threshold: aims at about twice `keep` candidates
                int rank = int((2ll * keep * sample_count + completed - 1) / completed);
                rank = rank < 1 ? 1 : (rank > sample_count ? sample_count : rank);
                // ---- 2. candidates: every score at or above the threshold, in private regions of the sub-groups -------------
                std::uint64_t* region = &candidates[sgid * select_region];
                bool exact = false;
                const int groups = (completed + 3) >> 2;          // 16-byte groups (rows start 128-byte aligned)
                for (int attempt = 0; attempt < 6; ++attempt) {
                    const std::uint32_t threshold = samples[rank - 1];
                    std::uint32_t mine_total = 0;
                    const auto consume = [&](const sycl::float4& v, int block) {
                        const std::uint32_t k0 = sycl::bit_cast<std::uint32_t>(v.x()), k1 = sycl::bit_cast<std::uint32_t>(v.y()),
                                            k2 = sycl::bit_cast<std::uint32_t>(v.z()), k3 = sycl::bit_cast<std::uint32_t>(v.w());
                        const std::uint32_t p0 = block < completed && k0 >= threshold, p1 = block + 1 < completed && k1 >= threshold,
                                            p2 = block + 2 < completed && k2 >= threshold, p3 = block + 3 < completed && k3 >= threshold;
                        const std::uint32_t mine = p0 + p1 + p2 + p3;
                        const std::uint32_t total = sycl::reduce_over_group(sub_group, mine, sycl::plus<std::uint32_t>());
                        if (total) {
                            std::uint32_t slot = mine_total + sycl::exclusive_scan_over_group(sub_group, mine, sycl::plus<std::uint32_t>());
                            const auto put = [&](std::uint32_t p, std::uint32_t k, int b) {
                                if (p) {
                                    if (slot < select_region) region[slot] = (std::uint64_t(k) << 32) | (0xffffffffu - std::uint32_t(b));
                                    ++slot;
                                }
                            };
                            put(p0, k0, block); put(p1, k1, block + 1); put(p2, k2, block + 2); put(p3, k3, block + 3);
                            mine_total += total;
                        }
                    };
                    for (int base = 0; base < groups; base += threads * select_batch) {
                        sycl::float4 v[select_batch];
                        #pragma unroll
                        for (int u = 0; u < select_batch; ++u) {
                            const int index = base + u * threads + lid;
                            v[u] = index < groups ? *reinterpret_cast<const sycl::float4*>(row_scores + 4 * index) : sycl::float4(0.0f);
                        }
                        #pragma unroll
                        for (int u = 0; u < select_batch; ++u) consume(v[u], 4 * (base + u * threads + lid));
                    }
                    region_counts[sgid] = mine_total;
                    sycl::group_barrier(group);
                    std::uint32_t sum = 0, biggest = 0;
                    #pragma unroll
                    for (int i = 0; i < select_sub_groups; ++i) {
                        sum += region_counts[i];
                        biggest = region_counts[i] > biggest ? region_counts[i] : biggest;
                    }
                    sycl::group_barrier(group);
                    if (biggest <= std::uint32_t(select_region) && sum >= std::uint32_t(keep)) { exact = true; break; }
                    if (biggest > std::uint32_t(select_region)) {
                        if (rank <= 1) break;
                        rank = (rank + 1) / 2;                                        // higher threshold
                    } else {
                        if (rank >= sample_count) break;
                        rank = rank * 2 > sample_count ? sample_count : rank * 2;     // lower threshold
                    }
                }
                if (exact) {
                    // ---- 3. exact selection among the candidates: score descending, lower block first -------------------
                    for (int i = int(region_counts[sgid]) + lane; i < select_region; i += lanes) region[i] = 0;
                    sycl::group_barrier(group);
                    bitonic_sort(candidates, select_candidates, lid, group, [](std::uint64_t x, std::uint64_t y) { return x > y; });
                    for (int i = lid; i < 512; i += threads)
                        samples[i] = i < keep ? 0xffffffffu - std::uint32_t(candidates[i]) : 0xffffffffu;
                    sycl::group_barrier(group);
                    bitonic_sort(samples, 512, lid, group, [](std::uint32_t x, std::uint32_t y) { return x < y; });   // ascending blocks
                    for (int i = lid; i < keep; i += threads) {
                        const int block = int(samples[i]);
                        *reinterpret_cast<sycl::int4*>(row + 4 * i) = sycl::int4(block * ratio, block * ratio + 1, block * ratio + 2, block * ratio + 3);
                    }
                    for (int i = lid; i < stride - keep * ratio; i += threads) {
                        const int slot = keep * ratio + i;
                        row[slot] = i < tail ? completed * ratio + i : -1;
                    }
                    return;
                }
                sycl::group_barrier(group);
            }
            const auto key_of = [&](int block) { return sycl::bit_cast<std::uint32_t>(row_scores[block]); };
            using local_atomic = sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                                  sycl::access::address_space::local_space>;
            // Radix select of the key of the keep-th largest score: four passes of eight bits.
            std::uint32_t prefix = 0, prefix_mask = 0;
            std::uint32_t need = keep;
            for (int pass = 0; pass < 4; ++pass) {
                const int shift = 24 - 8 * pass;
                histogram[lid] = 0;
                sycl::group_barrier(group);
                for (int block = lid; block < completed; block += threads) {
                    const std::uint32_t key = key_of(block);
                    if ((key & prefix_mask) == prefix) local_atomic(histogram[(key >> shift) & 255u]).fetch_add(1u);
                }
                sycl::group_barrier(group);
                if (lid < lanes) {  // one sub-group scans the 256 bins from the top
                    const auto sg = item.get_sub_group();
                    std::uint32_t mine = 0;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) mine += histogram[lid * 16 + i];
                    // suffix[lane] = candidates in the bins of this lane and all higher lanes (reverse, scan, reverse back).
                    const std::uint32_t reversed = sycl::select_from_group(sg, mine, 15 - lid);
                    const std::uint32_t scanned = sycl::inclusive_scan_over_group(sg, reversed, sycl::plus<std::uint32_t>());
                    const std::uint32_t suffix = sycl::select_from_group(sg, scanned, 15 - lid);
                    if (suffix >= need && suffix - mine < need) {  // the lane that holds the crossing bin
                        std::uint32_t count_above = suffix - mine;
                        for (int i = 15; i >= 0; --i) {
                            const std::uint32_t bin = histogram[lid * 16 + i];
                            if (count_above + bin >= need) {
                                state[0] = std::uint32_t(lid * 16 + i);
                                state[1] = count_above;
                                break;
                            }
                            count_above += bin;
                        }
                    }
                }
                sycl::group_barrier(group);
                const std::uint32_t digit = state[0];
                need -= state[1];
                prefix |= digit << shift;
                prefix_mask |= 255u << shift;
                sycl::group_barrier(group);
            }
            // `prefix` is the key of the keep-th largest score; `need` of the blocks that tie with it are taken, lowest
            // block index first. Emit the chosen blocks in ascending order.
            std::uint32_t selected_before = 0, equal_before = 0;
            for (int base = 0; base < completed; base += threads) {
                const int block = base + lid;
                const bool valid = block < completed;
                const std::uint32_t key = valid ? key_of(block) : 0u;
                const std::uint32_t greater = valid && key > prefix ? 1u : 0u;
                const std::uint32_t equal = valid && key == prefix ? 1u : 0u;
                const std::uint32_t packed = greater | (equal << 16);
                const std::uint32_t before = sycl::exclusive_scan_over_group(group, packed, sycl::plus<std::uint32_t>());
                const std::uint32_t total = sycl::reduce_over_group(group, packed, sycl::plus<std::uint32_t>());
                const std::uint32_t greater_before = before & 0xffffu, equal_in_front = before >> 16;
                const std::uint32_t equal_rank = equal_before + equal_in_front;
                const bool take = greater || (equal && equal_rank < need);
                const std::uint32_t taken_equal_before = std::min(equal_rank, need) - std::min(equal_before, need);
                if (take) {
                    const std::uint32_t slot = selected_before + greater_before + taken_equal_before;
                    const sycl::int4 positions(block * ratio, block * ratio + 1, block * ratio + 2, block * ratio + 3);
                    // 4 consecutive ints per block; the row stride keeps 16-byte alignment (stride % 4 == 0).
                    *reinterpret_cast<sycl::int4*>(row + 4 * slot) = positions;
                }
                const std::uint32_t equal_total = total >> 16;
                selected_before += (total & 0xffffu) + std::min(equal_before + equal_total, need) - std::min(equal_before, need);
                equal_before += equal_total;
            }
            // Positions of the incomplete block, then padding.
            for (int i = lid; i < stride - keep * ratio; i += threads) {
                const int slot = keep * ratio + i;
                row[slot] = i < tail ? completed * ratio + i : -1;
            }
        });
    });
}


bool qsa_select_half_supported(const QsaGeometry& g, int context) {
    return qsa_gpu_supported(g) && g.ratio == 4 && g.budget / g.ratio <= 512 && context / g.ratio <= half_max_blocks;
}

namespace {
bool qsa_simt_select_forced() {
    static const bool forced = std::getenv("SHIFTER_B70_QSA_SIMT_SELECT") != nullptr;
    return forced;
}
}  // namespace

bool qsa_select_blocks_form_supported(const QsaGeometry& g, int first, int tokens) {
    // One hardware thread per row: windows of a few rows (decode) are latency bound and keep the work-group kernel.
    return !qsa_simt_select_forced() && tokens >= 64 && qsa_select_esimd_supported(g, first + tokens) &&
           (g.budget / g.ratio) % 16 == 0;
}

sycl::event qsa_select_blocks_half(sycl::queue& queue, const QsaGeometry& g, const std::uint16_t* scores, int score_stride,
                                   int tokens, int first, int* selected, int stride, const sycl::event& dependency, bool blocks) {
    if (blocks) {
        if (!qsa_select_blocks_form_supported(g, first, tokens) || stride < qsa_selected_stride_blocks(g) || stride % 16 != 0 ||
            score_stride % 32 != 0)
            throw std::invalid_argument("Unsupported QSA block shortlist request");
        return qsa_select_blocks_esimd(queue, g, scores, score_stride, tokens, first, selected, stride, dependency, true);
    }
    if (!qsa_simt_select_forced() && tokens >= 64 && qsa_select_esimd_supported(g, first + tokens) &&
        stride >= qsa_selected_stride(g) && stride % 4 == 0 && score_stride % 32 == 0)
        return qsa_select_blocks_esimd(queue, g, scores, score_stride, tokens, first, selected, stride, dependency);
    return qsa_select_blocks_half_simt(queue, g, scores, score_stride, tokens, first, selected, stride, dependency);
}

sycl::event qsa_select_blocks_half_simt(sycl::queue& queue, const QsaGeometry& g, const std::uint16_t* scores, int score_stride,
                                        int tokens, int first, int* selected, int stride, const sycl::event& dependency) {
    if (!qsa_select_half_supported(g, first + tokens) || stride < qsa_selected_stride(g))
        throw std::invalid_argument("Unsupported QSA selection geometry");
    constexpr int threads = half_threads;
    constexpr int sub_groups = threads / lanes;
    const int ratio = g.ratio, keep = g.budget / g.ratio;
    const int bitmap_words = ((first + tokens) / ratio + 31) / 32;
    return queue.submit([&](sycl::handler& h) {
        ops::sycl_backend::depends(h, dependency);
        sycl::local_accessor<std::uint32_t, 1> sample_bins(sycl::range<1>(256), h);
        sycl::local_accessor<std::uint32_t, 1> bins(sycl::range<1>(256), h);
        sycl::local_accessor<std::uint32_t, 1> state(sycl::range<1>(16), h);
        sycl::local_accessor<std::uint32_t, 1> candidates(sycl::range<1>(half_capacity), h);
        sycl::local_accessor<std::uint32_t, 1> bitmap(sycl::range<1>(bitmap_words), h);
        sycl::local_accessor<std::uint32_t, 1> ties(sycl::range<1>(half_equal_capacity), h);
        h.parallel_for(sycl::nd_range<1>{std::size_t(tokens) * threads, threads},
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
            const auto group = item.get_group();
            const auto sg = item.get_sub_group();
            const int lid = int(item.get_local_linear_id());
            const int token = int(item.get_group_linear_id());
            const int visible = first + token + 1;
            const int completed = visible / ratio, tail = visible % ratio;
            int* row = selected + std::size_t(token) * stride;
            if (completed <= keep) {  // dense row: every visible position
                for (int i = lid; i < stride; i += threads) row[i] = i < visible ? i : -1;
                return;
            }
            const std::uint16_t* row_scores = scores + std::size_t(token) * score_stride;
            using local_atomic = sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                                  sycl::access::address_space::local_space>;
            // Digit of the `need`-th largest entry of `histogram` (256 bins, counted from the top) and the number of entries
            // above it, into state[slot] and state[slot + 1]. One sub-group scans; the caller synchronizes before reading.
            const auto find_crossing = [&](const sycl::local_accessor<std::uint32_t, 1>& histogram, std::uint32_t need, int slot) {
                if (lid < lanes) {
                    std::uint32_t mine = 0;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) mine += histogram[lid * 16 + i];
                    // suffix = entries in the bins of this lane and all higher lanes (reverse, scan, reverse back)
                    const std::uint32_t reversed = sycl::select_from_group(sg, mine, 15 - lid);
                    const std::uint32_t scanned = sycl::inclusive_scan_over_group(sg, reversed, sycl::plus<std::uint32_t>());
                    const std::uint32_t suffix = sycl::select_from_group(sg, scanned, 15 - lid);
                    if (suffix >= need && suffix - mine < need) {  // the lane that holds the crossing bin
                        std::uint32_t count_above = suffix - mine;
                        for (int i = 15; i >= 0; --i) {
                            const std::uint32_t bin = histogram[lid * 16 + i];
                            if (count_above + bin >= need) {
                                state[slot] = std::uint32_t(lid * 16 + i);
                                state[slot + 1] = count_above;
                                break;
                            }
                            count_above += bin;
                        }
                    }
                }
            };
            std::uint32_t total_candidates = 0;
            bool exact = false;
            if (completed <= half_capacity) {  // every block is a candidate
                for (int i = lid; i < completed; i += threads)
                    candidates[i] = (std::uint32_t(row_scores[i]) << 16) | (0xffffu - std::uint32_t(i));
                total_candidates = std::uint32_t(completed);
                exact = true;
                sycl::group_barrier(group);
            } else {
                // ---- 1. histogram of a strided sample ---------------------------------------------------------------
                for (int i = lid; i < 256; i += threads) sample_bins[i] = 0;
                sycl::group_barrier(group);
                for (int i = lid; i < half_samples; i += threads)
                    local_atomic(sample_bins[(row_scores[int((std::int64_t(i) * completed) / half_samples)] >> 7) & 255u]).fetch_add(1u);
                sycl::group_barrier(group);
                int rank = int((std::int64_t(half_oversample) * keep * half_samples + completed - 1) / completed);
                rank = rank < 1 ? 1 : (rank > half_samples ? half_samples : rank);
                const int groups = (completed + 7) >> 3;          // 16-byte groups of eight scores (rows start 64-byte aligned)
                for (int attempt = 0; attempt < 3 && !exact; ++attempt) {
                    // ---- 2. every block at or above the threshold bin becomes a candidate ------------------------------
                    find_crossing(sample_bins, std::uint32_t(rank), 0);
                    if (lid == 0) state[2] = 0;
                    sycl::group_barrier(group);
                    const std::uint32_t threshold = state[0] << 7;
                    const auto consume = [&](const sycl::uint4& v, int block) {
                        const std::uint32_t words[4] = {v.x(), v.y(), v.z(), v.w()};
                        std::uint32_t keys[8];
                        std::uint32_t mine = 0;
                        #pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            keys[2 * w] = words[w] & 0xffffu;
                            keys[2 * w + 1] = words[w] >> 16;
                        }
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) mine += (block + i < completed && keys[i] >= threshold) ? 1u : 0u;
                        if (mine) {
                            std::uint32_t slot = local_atomic(state[2]).fetch_add(mine);
                            #pragma unroll
                            for (int i = 0; i < 8; ++i)
                                if (block + i < completed && keys[i] >= threshold) {
                                    if (slot < half_capacity) candidates[slot] = (keys[i] << 16) | (0xffffu - std::uint32_t(block + i));
                                    ++slot;
                                }
                        }
                    };
                    for (int base = 0; base < groups; base += threads * half_batch) {
                        sycl::uint4 v[half_batch];
                        #pragma unroll
                        for (int u = 0; u < half_batch; ++u) {
                            const int index = base + u * threads + lid;
                            v[u] = index < groups ? reinterpret_cast<const sycl::uint4*>(row_scores)[index] : sycl::uint4(0u);
                        }
                        #pragma unroll
                        for (int u = 0; u < half_batch; ++u) consume(v[u], 8 * (base + u * threads + lid));
                    }
                    sycl::group_barrier(group);
                    total_candidates = state[2];
                    sycl::group_barrier(group);
                    if (total_candidates >= std::uint32_t(keep) && total_candidates <= std::uint32_t(half_capacity)) {
                        exact = true;
                    } else if (total_candidates < std::uint32_t(keep)) {
                        if (rank >= half_samples) break;
                        rank = rank * 2 > half_samples ? half_samples : rank * 2;     // lower threshold
                    } else {
                        if (rank <= 1) break;
                        rank = (rank + 1) / 2;                                        // higher threshold
                    }
                }
            }
            if (exact) {
                // ---- 3. exact key of the keep-th best candidate: two radix passes of eight bits -----------------------
                for (int i = lid; i < 256; i += threads) bins[i] = 0;
                sycl::group_barrier(group);
                for (int i = lid; i < int(total_candidates); i += threads) local_atomic(bins[candidates[i] >> 24]).fetch_add(1u);
                sycl::group_barrier(group);
                find_crossing(bins, std::uint32_t(keep), 4);
                sycl::group_barrier(group);
                const std::uint32_t high = state[4], need_low = std::uint32_t(keep) - state[5];
                for (int i = lid; i < 256; i += threads) bins[i] = 0;
                sycl::group_barrier(group);
                for (int i = lid; i < int(total_candidates); i += threads)
                    if ((candidates[i] >> 24) == high) local_atomic(bins[(candidates[i] >> 16) & 255u]).fetch_add(1u);
                sycl::group_barrier(group);
                find_crossing(bins, need_low, 6);
                for (int i = lid; i < bitmap_words; i += threads) bitmap[i] = 0;
                if (lid == 0) state[8] = 0;
                sycl::group_barrier(group);
                const std::uint32_t boundary = (high << 8) | state[6];          // key of the keep-th best
                const std::uint32_t take_ties = need_low - state[7];            // blocks that tie with it and are chosen
                // ---- 4. mark the chosen blocks: everything above the boundary, and the lowest tied blocks -------------
                for (int i = lid; i < int(total_candidates); i += threads) {
                    const std::uint32_t c = candidates[i];
                    const std::uint32_t key = c >> 16, block = 0xffffu - (c & 0xffffu);
                    if (key > boundary) {
                        local_atomic(bitmap[block >> 5]).fetch_or(1u << (block & 31u));
                    } else if (key == boundary) {
                        const std::uint32_t slot = local_atomic(state[8]).fetch_add(1u);
                        if (slot < half_equal_capacity) ties[slot] = block;
                    }
                }
                sycl::group_barrier(group);
                const std::uint32_t tied = state[8];
                if (tied <= half_equal_capacity) {
                    if (lid < int(tied)) {
                        const std::uint32_t block = ties[lid];
                        std::uint32_t lower = 0;
                        for (std::uint32_t k = 0; k < tied; ++k) lower += ties[k] < block ? 1u : 0u;
                        if (lower < take_ties) local_atomic(bitmap[block >> 5]).fetch_or(1u << (block & 31u));
                    }
                    sycl::group_barrier(group);
                    // ---- 5. emit the marked blocks in ascending order: a thread owns consecutive bitmap words -----------
                    const int per_thread = (bitmap_words + threads - 1) / threads;
                    const int word0 = lid * per_thread, word1 = std::min(word0 + per_thread, bitmap_words);
                    std::uint32_t count = 0;
                    for (int w = word0; w < word1; ++w) count += sycl::popcount(bitmap[w]);
                    std::uint32_t slot = sycl::exclusive_scan_over_group(group, count, sycl::plus<std::uint32_t>());
                    for (int w = word0; w < word1; ++w) {
                        std::uint32_t bits = bitmap[w];
                        while (bits) {
                            const int block = w * 32 + int(sycl::ctz(bits));
                            bits &= bits - 1;
                            *reinterpret_cast<sycl::int4*>(row + 4 * slot) = sycl::int4(block * ratio, block * ratio + 1, block * ratio + 2, block * ratio + 3);
                            ++slot;
                        }
                    }
                    for (int i = lid; i < stride - keep * ratio; i += threads) {
                        const int position = keep * ratio + i;
                        row[position] = i < tail ? completed * ratio + i : -1;
                    }
                    return;
                }
                sycl::group_barrier(group);
            }
            // ---- exact fallback: two radix passes over the whole row, then the ascending emission scan ---------------------
            std::uint32_t prefix = 0, prefix_mask = 0, need = std::uint32_t(keep);
            for (int pass = 0; pass < 2; ++pass) {
                const int shift = 8 - 8 * pass;
                for (int i = lid; i < 256; i += threads) bins[i] = 0;
                sycl::group_barrier(group);
                for (int block = lid; block < completed; block += threads) {
                    const std::uint32_t key = row_scores[block];
                    if ((key & prefix_mask) == prefix) local_atomic(bins[(key >> shift) & 255u]).fetch_add(1u);
                }
                sycl::group_barrier(group);
                find_crossing(bins, need, 0);
                sycl::group_barrier(group);
                need -= state[1];
                prefix |= state[0] << shift;
                prefix_mask |= 255u << shift;
                sycl::group_barrier(group);
            }
            std::uint32_t selected_before = 0, equal_before = 0;
            for (int base = 0; base < completed; base += threads) {
                const int block = base + lid;
                const bool valid = block < completed;
                const std::uint32_t key = valid ? std::uint32_t(row_scores[block]) : 0u;
                const std::uint32_t greater = valid && key > prefix ? 1u : 0u;
                const std::uint32_t equal = valid && key == prefix ? 1u : 0u;
                const std::uint32_t packed = greater | (equal << 16);
                const std::uint32_t before = sycl::exclusive_scan_over_group(group, packed, sycl::plus<std::uint32_t>());
                const std::uint32_t total = sycl::reduce_over_group(group, packed, sycl::plus<std::uint32_t>());
                const std::uint32_t greater_before = before & 0xffffu, equal_in_front = before >> 16;
                const std::uint32_t equal_rank = equal_before + equal_in_front;
                const bool take = greater || (equal && equal_rank < need);
                const std::uint32_t taken_equal_before = std::min(equal_rank, need) - std::min(equal_before, need);
                if (take) {
                    const std::uint32_t slot = selected_before + greater_before + taken_equal_before;
                    *reinterpret_cast<sycl::int4*>(row + 4 * slot) = sycl::int4(block * ratio, block * ratio + 1, block * ratio + 2, block * ratio + 3);
                }
                const std::uint32_t equal_total = total >> 16;
                selected_before += (total & 0xffffu) + std::min(equal_before + equal_total, need) - std::min(equal_before, need);
                equal_before += equal_total;
            }
            for (int i = lid; i < stride - keep * ratio; i += threads) {
                const int position = keep * ratio + i;
                row[position] = i < tail ? completed * ratio + i : -1;
            }
        });
    });
}

}  // namespace shifter_native::models::qwen4_moe::sycl_backend
