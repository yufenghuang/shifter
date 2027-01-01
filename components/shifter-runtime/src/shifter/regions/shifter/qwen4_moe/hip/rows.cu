#include "shifter/kernels/hip/pass/link.h"
#include "hip/hip_runtime.h"
#include <cstdio>
#include <cstdlib>
#include "shifter/regions/shifter/qwen4_moe/hip/rows.h"
#include "shifter/native/host/window_tree.h"

namespace shifter_native::models::qwen4_moe {
namespace {

constexpr int kThreads = 128;
constexpr int kMaxShards = 1024;

__device__ __forceinline__ int column_token(const RowTables& t, const RowBatch& b, int row, int step) {
    if (step == 0) return b.pending[row];
    const int winner = b.drafts[(step - 1) * b.draft_stride + row];
    return t.proposal_ids ? t.proposal_ids[winner] : winner;
}

// One plane of `rows` equal rows, copied in chunks of up to 16 bytes. Sources and destinations
// are 16-byte aligned at row 0 and every row stride is a multiple of the chunk.
struct Plane {
    const unsigned char* source[kMaxEngramHeads];
    unsigned char* destination;
    int rows, row_bytes, chunk;

    __device__ int units() const { return rows * (row_bytes / chunk); }
    __device__ void copy(int unit) const {
        const int per = row_bytes / chunk, row = unit / per, offset = (unit % per) * chunk;
        const unsigned char* from = source[row] + offset;
        unsigned char* to = destination + row * row_bytes + offset;
        switch (chunk) {
        case 16: *reinterpret_cast<uint4*>(to) = *reinterpret_cast<const uint4*>(from); break;
        case 8: *reinterpret_cast<uint2*>(to) = *reinterpret_cast<const uint2*>(from); break;
        case 4: *reinterpret_cast<unsigned*>(to) = *reinterpret_cast<const unsigned*>(from); break;
        case 2: *reinterpret_cast<unsigned short*>(to) = *reinterpret_cast<const unsigned short*>(from); break;
        default: *to = *from;
        }
    }
};

__device__ __forceinline__ int chunk_of(int bytes) {
    const int low = bytes & -bytes;
    return low < 16 ? low : 16;
}

// One CTA per column: thread 0 resolves the token, the Engram hashes run one head per thread,
// then every thread copies its share of the column's rows.
struct GatherColumns { static __device__ __forceinline__ void run(const RowTables& t, const RowBatch& b); };
__global__ __launch_bounds__(kThreads) void gather_columns_kernel(const __grid_constant__ RowTables t,
                                                                  const __grid_constant__ RowBatch b) {
    GatherColumns::run(t, b);
}
__device__ __forceinline__ void GatherColumns::run(const RowTables& t, const RowBatch& b) {
    const int column = blockIdx.x, row = column / b.width, offset = column % b.width;
    const int columns = b.rows * b.width;
    __shared__ int recent[kMaxNgrams];
    __shared__ std::int64_t first_rows[kMaxShards + 1];
    __shared__ int owners[kMaxEngramHeads];
    __shared__ std::int64_t locals[kMaxEngramHeads];
    if (b.lex)
        for (int s = threadIdx.x; s <= t.shards; s += kThreads) first_rows[s] = t.shard_offsets[s];
    if (threadIdx.x == 0) {
        recent[0] = column_token(t, b, row, b.first_step + offset);
        for (int n = 1; n < t.ngrams; ++n) recent[n] = t.eos;
        const std::uint32_t tree = b.lex && b.tree ? *b.tree : 0u;
        const int depth = tree ? int(shifter::window_tree::depth(tree, offset)) : offset;
        const std::uint32_t path = shifter::window_tree::path(tree, offset);
        // As the host gather: walk back through the window, then the history, stopping at EOS.
        for (int n = 1; b.lex && n < t.ngrams; ++n) {
            const int index = depth - n;
            if (index < -b.history_size[row]) break;
            const int token = index >= 0 ? column_token(t, b, row, b.first_step + (tree ? int(shifter::window_tree::on_path(path, index)) : index))
                                         : b.history[row * 2 + 2 + index];
            if (token == t.eos) break;
            recent[n] = token;
        }
    }
    __syncthreads();
    const int token = recent[0];
    if (b.lex && threadIdx.x < t.heads) {
        const int h = threadIdx.x, order = h / t.ngram_heads + 1;
        std::uint64_t hash = std::uint64_t(recent[0]) * std::uint64_t(t.mult[0]);
        for (int n = 1; n <= order; ++n) hash ^= std::uint64_t(recent[n]) * std::uint64_t(t.mult[n]);
        auto value = static_cast<std::int64_t>(hash) % t.vocab_sizes[h];
        if (value < 0) value += t.vocab_sizes[h];
        const auto source = t.vocab_offsets[h] + value;
        int lo = 0, hi = t.shards;  // the last shard whose first row is at most source
        while (hi - lo > 1) {
            const int mid = (lo + hi) / 2;
            if (first_rows[mid] <= source) lo = mid;
            else hi = mid;
        }
        owners[h] = lo;
        locals[h] = source - first_rows[lo];
    }
    __syncthreads();

    Plane planes[6];
    int count = 0;
    if (b.tokens) {
        const int code = t.token_code_bytes, group = t.token_group_bytes;
        unsigned char* base = b.tokens;
        planes[count] = {{t.token_codes + std::size_t(token) * code}, base + std::size_t(column) * code, 1, code, chunk_of(code)};
        ++count;
        if (group) {
            planes[count] = {{t.token_groups + std::size_t(token) * group},
                             base + std::size_t(columns) * code + std::size_t(column) * group, 1, group, chunk_of(group)};
            ++count;
        }
        planes[count] = {{reinterpret_cast<const unsigned char*>(t.token_scales + token)},
                         base + std::size_t(columns) * (code + group) + std::size_t(column) * 2, 1, 2, 2};
        ++count;
    }
    if (b.lex) {
        const int code = t.lex_code_bytes, group = t.lex_group_bytes, heads = t.heads;
        const std::size_t lex_rows = std::size_t(columns) * heads, first = std::size_t(column) * heads;
        Plane codes{{}, b.lex + first * code, heads, code, chunk_of(code)};
        Plane groups{{}, b.lex + lex_rows * code + first * group, heads, group, group ? chunk_of(group) : 1};
        Plane scales{{}, b.lex + lex_rows * (code + group) + first * 2, heads, 2, 2};
        for (int h = 0; h < heads; ++h) {
            const auto local = locals[h];
            codes.source[h] = t.shard_codes[owners[h]] + local * code;
            if (group) groups.source[h] = t.shard_groups[owners[h]] + local * group;
            scales.source[h] = reinterpret_cast<const unsigned char*>(t.shard_scales[owners[h]] + local);
        }
        planes[count++] = codes;
        if (group) planes[count++] = groups;
        planes[count++] = scales;
    }
    // Flatten the planes so every thread issues its loads together (mapped host reads are slow).
    int total = 0;
    for (int p = 0; p < count; ++p) total += planes[p].units();
    for (int unit = threadIdx.x; unit < total; unit += kThreads) {
        int p = 0, u = unit;
        while (u >= planes[p].units()) u -= planes[p++].units();
        planes[p].copy(u);
    }
}

} // namespace

hipError_t gather_packed_columns(const RowTables& tables, const RowBatch& batch, hipStream_t stream) {
    const int columns = batch.rows * batch.width;
    if (columns <= 0 || (!batch.tokens && !batch.lex) || tables.shards > kMaxShards || tables.heads > kMaxEngramHeads || tables.heads > kThreads ||
        tables.ngrams > kMaxNgrams || (batch.lex && tables.heads < 1))
        return hipErrorInvalidValue;
    if (ops::pass::links(stream, columns)) return ops::pass::launch_link<GatherColumns>(dim3(columns), kThreads, stream, tables, batch);
    gather_columns_kernel<<<columns, kThreads, 0, stream>>>(tables, batch);
    return hipGetLastError();
}

} // namespace shifter_native::models::qwen4_moe
