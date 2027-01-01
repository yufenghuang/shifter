#include "hip/hip_runtime.h"
#include "shifter/regions/shared/hip/kv_blocks.h"
#include "shifter/regions/shared/hip/slot_map.cuh"

namespace shifter_native::cuda_kv {
namespace {
constexpr int kResolveThreads = 256;

__device__ void copy_block_bytes(const char* from, char* to, int bytes, int lane) {
    if (bytes % 16 == 0) {
        for (int i = lane; i < bytes / 16; i += 32)
            reinterpret_cast<uint4*>(to)[i] = reinterpret_cast<const uint4*>(from)[i];
    } else if (bytes % 8 == 0) {
        for (int i = lane; i < bytes / 8; i += 32)
            reinterpret_cast<uint2*>(to)[i] = reinterpret_cast<const uint2*>(from)[i];
    } else {
        for (int i = lane; i < bytes; i += 32) to[i] = from[i];
    }
}

__device__ int shared_cache_entry(ResolveArgs a, const std::int64_t* table, int seq, int block) {
    if (!a.shared_owner) return -1;
    const auto physical = table[block >> 4] / a.page_bytes;
    const int owner = a.shared_owner[physical];
    if (owner < 0 || owner == seq) return -1;
    const int owner_block = a.shared_logical[physical] * 16 + (block & 15);
    const int slot = a.slot_of_block[std::int64_t(owner) * a.logical_pages * 16 + owner_block];
    return slot >= 0 ? owner * a.slots + slot : -1;
}

__global__ void protect_shared_kv(ResolveArgs a, int* selected, const int* positions,
                                  const int* row_slots, int width, int sequence, int stride, int block_width) {
    const int row = blockIdx.x;
    const int seq = row_slots ? row_slots[row] : sequence;
    const int start = positions[row * width];
    const auto* table = a.tables + std::int64_t(seq) * a.logical_pages;
    for (int c = 0; c < width; ++c) {
        auto* sel = selected + std::int64_t(row * width + c) * stride;
        const int n = (sel[stride - 1] + block_width - 1) / block_width;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const int b = block_width == 4 || sel[i] < 0 ? sel[i] : sel[i] / 4;
            if (b < 0 || b >= a.logical_pages * 16 || b * 4 + 4 > start ||
                a.resident[table[b >> 4] / a.page_bytes]) continue;
            const int entry = shared_cache_entry(a, table, seq, b);
            if (entry >= 0) {
                atomicExch(a.stamp + entry, a.clock[2 * (entry / a.slots) + 1] + 1);
                const int shared = a.logical_pages * 16 + entry;
                sel[i] = block_width == 4 ? shared : shared * 4 + sel[i] % 4;
                if (a.stats) atomicAdd(a.stats, 1ull);
            }
        }
    }
}

__global__ __launch_bounds__(kResolveThreads) void resolve_kv_kernel(ResolveArgs a, int* selected,
                                                                    const int* positions, const int* row_slots, int width,
                                                                    int sequence, int stride, int block_width) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const int seq = row_slots ? row_slots[row] : sequence;
    const int start = positions[row * width], last = positions[row * width + width - 1];
    const std::int64_t* table = a.tables + std::int64_t(seq) * a.logical_pages;
    std::int64_t* ext = a.ext + std::int64_t(seq) * a.stride_ext;
    int* sob = a.slot_of_block + std::int64_t(seq) * a.logical_pages * 16;
    int* bos = a.block_of_slot + std::int64_t(seq) * a.slots;
    unsigned* stamp = a.stamp + std::int64_t(seq) * a.slots;
    unsigned char* ref = a.referenced + std::int64_t(seq) * a.slots;
    const int active_slots = a.quota ? *a.quota : a.slots;
    __shared__ int misses[kMaxFills], taken[kMaxFills];
    __shared__ int miss_count, assigned, hand, scanned;
    __shared__ unsigned epoch;
    __shared__ bool stop;
    if (tid == 0) {
        epoch = ++a.clock[2 * seq + 1];
        hand = int(a.clock[2 * seq]) % active_slots;
        miss_count = assigned = scanned = 0;
    }
    __syncthreads();
    const unsigned e = epoch;
    // Committed blocks (no position of this call) on host pages are cached; the rest stay in place.
    const auto cacheable = [&](int b) {
        return b >= 0 && b < a.logical_pages * 16 && b * 4 + 4 <= start &&
            !a.resident[table[b >> 4] / a.page_bytes];
    };
    const auto block_of = [&](int entry) { return block_width == 4 || entry < 0 ? entry : entry / 4; };
    for (int c = 0; c < width; ++c) {
        const int* sel = selected + std::int64_t(row * width + c) * stride;
        const int n = (sel[stride - 1] + block_width - 1) / block_width;
        for (int i = tid; i < n; i += kResolveThreads) {
            const int b = block_of(sel[i]);
            if (!cacheable(b)) continue;
            int prev = atomicCAS(sob + b, -1, -2);
            if (prev == -3 && atomicCAS(sob + b, -3, -2) == -3) {
                if (a.stats) atomicAdd(a.stats + 4, 1ull);
                prev = -1;
            }
            if (a.stats && prev >= 0) atomicAdd(a.stats, 1ull);
            if (prev >= 0) { stamp[prev] = e; ref[prev] = 1; }
            else if (prev == -1) {
                if (a.page_misses) atomicAdd(a.page_misses + table[b >> 4] / a.page_bytes, 1u);
                const int k = atomicAdd(&miss_count, 1);
                if (k < kMaxFills) misses[k] = b;
                else atomicExch(sob + b, -1);
            }
        }
    }
    __syncthreads();
    const int m = min(miss_count, kMaxFills);
    // Parallel CLOCK: slots used this round are kept, referenced ones get a second chance.
    const int window = min(kResolveThreads, active_slots);
    while (true) {
        if (tid == 0) stop = assigned >= m || scanned >= 2 * active_slots;
        __syncthreads();
        if (stop) break;
        if (tid < window) {
            const int s = (hand + scanned + tid) % active_slots;
            bool eligible = false;
            if (stamp[s] != e) {
                if (ref[s]) ref[s] = 0;
                else eligible = true;
            }
            if (eligible) {
                const int k = atomicAdd(&assigned, 1);
                if (k < m) {
                    const cuda_slots::Map map{sob, bos};
                    map.retire(s, a.quota != nullptr);
                    map.bind(misses[k], s);
                    stamp[s] = e; ref[s] = 1; taken[k] = s;
                }
            }
        }
        __syncthreads();
        if (tid == 0) scanned += window;
        __syncthreads();
    }
    const int got = min(assigned, m);
    for (int k = got + tid; k < m; k += kResolveThreads) sob[misses[k]] = -1;
    if (a.stats && tid == 0) {
        atomicAdd(a.stats + 1, (unsigned long long)got);
        atomicAdd(a.stats + 2, (unsigned long long)(miss_count - got));
        atomicAdd(a.stats + 3, 1ull);
    }
    if (tid == 0) a.clock[2 * seq] = unsigned((hand + scanned) % active_slots);
    int* list = a.work + std::int64_t(seq) * kWorkWords;
    for (int q = tid; q < got; q += kResolveThreads) { list[1 + 2 * q] = misses[q]; list[2 + 2 * q] = taken[q]; }
    if (tid == 0) list[0] = got;
}

// Fills the new slots (a warp per block) and points selections at cached blocks, spread over CTAs.
__global__ __launch_bounds__(kResolveThreads) void fill_kv_kernel(ResolveArgs a, int* selected,
                                                                 const int* positions, const int* row_slots, int width,
                                                                 int sequence, int stride, int block_width) {
    const int row = blockIdx.x, tid = threadIdx.x, part = blockIdx.y, parts = gridDim.y;
    const int seq = row_slots ? row_slots[row] : sequence;
    const int start = positions[row * width], last = positions[row * width + width - 1];
    const std::int64_t* table = a.tables + std::int64_t(seq) * a.logical_pages;
    std::int64_t* ext = a.ext + std::int64_t(seq) * a.stride_ext;
    const int* sob = a.slot_of_block + std::int64_t(seq) * a.logical_pages * 16;
    const int* list = a.work + std::int64_t(seq) * kWorkWords;
    // Real pages pass through: blocks that are not cached are read where they are.
    const int pages = min(a.logical_pages, last / 64 + 1);
    for (int i = part * kResolveThreads + tid; i < pages; i += parts * kResolveThreads) ext[i] = table[i];
    const int warp = part * (kResolveThreads / 32) + tid / 32, lane = tid % 32, warps = parts * (kResolveThreads / 32);
    for (int k = warp; k < list[0]; k += warps) {
        const int b = list[1 + 2 * k], s = list[2 + 2 * k];
        const int slot_page = (a.shared_owner ? seq * a.slots + s : s) / 16;
        const std::int64_t src = table[b >> 4], dst = ext[a.logical_pages + slot_page];
        const int from_row = (b & 15) * 4, to_row = (s & 15) * 4;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const auto& plane = a.planes[p];
            for (int h = 0; h < a.heads; ++h)
                copy_block_bytes(plane.base + src + std::int64_t(h) * plane.head_bytes + from_row * plane.row_bytes,
                                 plane.base + dst + std::int64_t(h) * plane.head_bytes + to_row * plane.row_bytes,
                                 4 * plane.row_bytes, lane);
        }
    }
    const auto block_of = [&](int entry) { return block_width == 4 || entry < 0 ? entry : entry / 4; };
    const auto cacheable = [&](int b) {
        return b >= 0 && b < a.logical_pages * 16 && b * 4 + 4 <= start &&
            !a.resident[table[b >> 4] / a.page_bytes];
    };
    const int slot_base = a.logical_pages * 16 + (a.shared_owner ? seq * a.slots : 0);
    for (int c = 0; c < width; ++c) {
        int* sel = selected + std::int64_t(row * width + c) * stride;
        const int n = (sel[stride - 1] + block_width - 1) / block_width;
        for (int i = part * kResolveThreads + tid; i < n; i += parts * kResolveThreads) {
            const int entry = sel[i], b = block_of(entry);
            if (!cacheable(b)) continue;
            const int s = sob[b];
            if (s >= 0) sel[i] = block_width == 4 ? slot_base + s : (slot_base + s) * 4 + entry % 4;
        }
    }
}
} // namespace

hipError_t resolve_blocks(const ResolveArgs& args, int* selected, const int* positions, const int* row_slots,
                              int rows, int width, hipStream_t stream, int sequence, int stride, int block_width) {
    if (rows < 1 || width < 1 || args.slots < 1) return hipSuccess;
    if (args.shared_owner) {
        protect_shared_kv<<<rows, kResolveThreads, 0, stream>>>(args, selected, positions, row_slots, width, sequence, stride, block_width);
        if (const auto error = hipGetLastError(); error != hipSuccess) return error;
    }
    resolve_kv_kernel<<<rows, kResolveThreads, 0, stream>>>(args, selected, positions, row_slots, width, sequence,
                                                            stride, block_width);
    fill_kv_kernel<<<dim3(rows, rows > 8 ? 8 : 32), kResolveThreads, 0, stream>>>(args, selected, positions, row_slots,
                                                                                  width, sequence, stride, block_width);
    return hipGetLastError();
}
} // namespace shifter_native::cuda_kv
